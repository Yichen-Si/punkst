#include "tileoperator.hpp"
#include "tile_work.hpp"
#include "geometry_utils.hpp"
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <fcntl.h>
#include <chrono>
#include <tbb/blocked_range.h>
#include <tbb/combinable.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>

namespace {

template<class T>
class RasterFrontier {
public:
    void setFile(std::filesystem::path path) { path_ = std::move(path); }
    bool empty() const { return size_ == 0; }
    void clear() {
        stream_.close();
        stream_.clear();
        memory_.clear();
        size_ = 0;
    }
    void append(const T* records, size_t count) {
        if (!count) return;
        if (path_.empty()) {
            memory_.insert(memory_.end(), records, records + count);
        } else {
            if (!stream_.is_open()) {
                stream_.open(path_, std::ios::binary | (size_ ? std::ios::app : std::ios::trunc));
            }
            stream_.write(reinterpret_cast<const char*>(records), sizeof(T) * count);
            if (!stream_) error("Shell surface: cannot write frontier %s", path_.c_str());
        }
        size_ += count;
    }
    void push_back(const T& record) { append(&record, 1); }

    template<class Visit>
    void visit(size_t batch, Visit visit) {
        if (empty()) return;
        if (path_.empty()) {
            for (size_t i = 0; i < size_; i += batch) {
                visit(memory_.data() + i, std::min(batch, size_ - i));
            }
            return;
        }
        if (stream_.is_open()) {
            stream_.close();
            if (!stream_) error("Shell surface: cannot close frontier %s", path_.c_str());
        }
        std::ifstream in(path_, std::ios::binary);
        std::vector<T> buffer(std::min(batch, size_));
        for (size_t i = 0; i < size_; i += batch) {
            size_t n = std::min(batch, size_ - i);
            if (!in.read(reinterpret_cast<char*>(buffer.data()), sizeof(T) * n)) {
                error("Shell surface: cannot read frontier %s", path_.c_str());
            }
            visit(buffer.data(), n);
        }
    }

private:
    std::filesystem::path path_;
    std::ofstream stream_;
    std::vector<T> memory_;
    size_t size_ = 0;
};

struct SpatialMetricsAccum {
    int32_t K = 0;
    std::vector<uint64_t> area;
    std::vector<uint64_t> perim;
    std::vector<uint64_t> shared_ij;

    explicit SpatialMetricsAccum(int32_t K_)
        : K(K_),
          area(static_cast<size_t>(K_) + 1, 0),
          perim(static_cast<size_t>(K_) + 1, 0),
          shared_ij(static_cast<size_t>(K_ + 1) * static_cast<size_t>(K_) / 2, 0) {}

    size_t triIndex(int32_t i, int32_t j) const {
        const size_t base = static_cast<size_t>(i) * static_cast<size_t>(2 * K - i + 1) / 2;
        return base + static_cast<size_t>(j - i - 1);
    }

    void add(const SpatialMetricsAccum& other) {
        for (size_t i = 0; i < area.size(); ++i) area[i] += other.area[i];
        for (size_t i = 0; i < perim.size(); ++i) perim[i] += other.perim[i];
        for (size_t i = 0; i < shared_ij.size(); ++i) shared_ij[i] += other.shared_ij[i];
    }
};

inline void spatialAccumulateEdge(SpatialMetricsAccum& m, uint8_t a, uint8_t b) {
    if (a == b) return;
    int32_t i = static_cast<int32_t>(a);
    int32_t j = static_cast<int32_t>(b);
    if (i > j) std::swap(i, j);
    const size_t base = static_cast<size_t>(i) * static_cast<size_t>(2 * m.K - i + 1) / 2;
    m.shared_ij[base + static_cast<size_t>(j - i - 1)]++;
    m.perim[static_cast<size_t>(a)]++;
    m.perim[static_cast<size_t>(b)]++;
}

} // namespace

void TileOperator::smoothTopLabels2D(const std::string& outPrefix, int32_t islandSmoothRounds, bool fillEmptyIslands) {
    requireNoFeatureIndex(__func__);
    if (!regular_labeled_raster_ || coord_dim_ != 2) {
        error("%s only supports raster 2D data with regular tiles", __func__);
    }
    if (islandSmoothRounds <= 0) {
        error("%s: islandSmoothRounds must be > 0", __func__);
    }
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    const int32_t padding = analysisBlockWidth_ > 0 ? islandSmoothRounds : 0;
    const auto haloWidth = static_cast<int64_t>(analysisBlockWidth_) + 2LL * padding;
    if (padding && (haloWidth > 65535 || haloWidth * haloWidth > maxRamBytes_ / 24)) {
        error("Smoothing halo exceeds the raster memory budget");
    }
    std::string outFile = outPrefix + ".bin";
    std::string outIndex = outPrefix + ".index";
    int fdMain = open(outFile.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (fdMain < 0) {
        error("%s: Cannot open output file %s", __func__, outFile.c_str());
    }
    int fdIndex = open(outIndex.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (fdIndex < 0) {
        close(fdMain);
        error("%s: Cannot open output index %s", __func__, outIndex.c_str());
    }

    IndexHeader idxHeader = formatInfo_;
    std::vector<uint32_t> outKvec{1};
    idxHeader.packKvec(outKvec);
    idxHeader.mode = (K_ << 16) | 0x7;
    idxHeader.pixelResolution = getRasterPixelResolution();
    if (analysisRasterBounds_) {
        const double worldWidth = analysisBlockWidth_ * static_cast<double>(idxHeader.pixelResolution);
        if (worldWidth >= 1 && worldWidth <= INT32_MAX && std::floor(worldWidth) == worldWidth) {
            idxHeader.tileSize = static_cast<int32_t>(worldWidth);
        } else {
            idxHeader.mode |= 0x8u;
        }
    }
    idxHeader.recordSize = sizeof(int32_t) * 2 + sizeof(int32_t) + sizeof(float);
    if (!write_all(fdIndex, &idxHeader, sizeof(idxHeader))) {
        close(fdMain);
        close(fdIndex);
        error("%s: Failed writing index header", __func__);
    }

    struct SmoothTileResult {
        TileOutputChunk data;
        uint32_t nOut = 0;
        size_t nCollisionIgnored = 0;
        size_t nOutOfRangeIgnored = 0;
        int32_t row = 0;
        int32_t col = 0;
    };

    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    TileOutputScratch scratch(tempDir_, maxRamBytes_, scheduler.slots());
    const size_t recSize = static_cast<size_t>(idxHeader.recordSize);
    const size_t chunkTileCount = scheduler.slots();

    auto processTile = [&](size_t bi, std::istream& in, SmoothTileResult& out) {
        const TileInfo& blk = blocks_[bi];
        TileGeom core;
        initTileGeom(blk, core);
        const auto geom = padding ? analysisHalo(core, padding) : core;
        out.row = geom.key.row;
        out.col = geom.key.col;
        const size_t width = geom.W;
        const size_t height = geom.H;
        if (height > 0 && width > std::numeric_limits<size_t>::max() / height) {
            error("%s: Raster size overflow in tile (%d, %d)", __func__, geom.key.row, geom.key.col);
        }
        const size_t nPixels = width * height;
        std::vector<int32_t> labels(nPixels, -1);
        std::vector<float> probs(nPixels, 0.0f);

        if (padding) {
            visitAnalysisHalo(geom, in, [&](uint32_t pixel, const TopProbs& rec) {
                labels[pixel] = rec.ks.front();
                probs[pixel] = rec.ps.front();
            });
        } else if (usesRasterResolutionOverride()) {
            std::map<std::pair<int32_t, int32_t>, TopProbs> pixelMap;
            loadTileToMap(geom.key, pixelMap, nullptr, dynamic_cast<std::ifstream*>(&in));
            for (const auto& kv : pixelMap) {
                if (kv.second.ks.empty() || kv.second.ps.empty()) {
                    continue;
                }
                const int32_t xpix = kv.first.first;
                const int32_t ypix = kv.first.second;
                if (xpix < geom.pixX0 || xpix >= geom.pixX1 || ypix < geom.pixY0 || ypix >= geom.pixY1) {
                    ++out.nOutOfRangeIgnored;
                    continue;
                }
                const size_t x0 = static_cast<size_t>(xpix - geom.pixX0);
                const size_t y0 = static_cast<size_t>(ypix - geom.pixY0);
                const size_t idx = y0 * width + x0;
                if (labels[idx] != -1) {
                    ++out.nCollisionIgnored;
                    continue;
                }
                labels[idx] = kv.second.ks[0];
                probs[idx] = kv.second.ps[0];
            }
        } else {
            in.clear();
            in.seekg(static_cast<std::streamoff>(blk.idx.st));
            if (!in.good()) {
                error("%s: Failed seeking input stream to tile %lu", __func__, bi);
            }
            TopProbs rec;
            int32_t xpix = 0;
            int32_t ypix = 0;
            uint64_t pos = blk.idx.st;
            while (readNextRecord2DAsPixel(in, pos, blk.idx.ed, xpix, ypix, rec)) {
                if (rec.ks.empty() || rec.ps.empty()) {
                    continue;
                }
                if (xpix < geom.pixX0 || xpix >= geom.pixX1 || ypix < geom.pixY0 || ypix >= geom.pixY1) {
                    ++out.nOutOfRangeIgnored;
                    continue;
                }
                const size_t x0 = static_cast<size_t>(xpix - geom.pixX0);
                const size_t y0 = static_cast<size_t>(ypix - geom.pixY0);
                const size_t idx = y0 * width + x0;
                if (labels[idx] != -1) {
                    ++out.nCollisionIgnored;
                    continue;
                }
                labels[idx] = rec.ks[0];
                probs[idx] = rec.ps[0];
            }
        }

        island_smoothing::Options smoothOpts;
        smoothOpts.fillEmpty = fillEmptyIslands;
        smoothOpts.updateProbFromWinnerMin = true;
        island_smoothing::Result ret = island_smoothing::smoothLabels8Neighborhood(
            labels, &probs, width, height, islandSmoothRounds, smoothOpts, threads_ > 1);
        (void)ret;

        size_t nOutLocal = 0;
        for (size_t y = 0; y < core.H; ++y) {
            const size_t row = (y + padding) * width + padding;
            nOutLocal += std::count_if(labels.begin() + row, labels.begin() + row + core.W,
                [](int32_t label) { return label >= 0; });
        }
        if (nOutLocal > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            error("%s: Too many output records in tile (%d, %d)", __func__, geom.key.row, geom.key.col);
        }
        out.nOut = static_cast<uint32_t>(nOutLocal);
        std::array<char, 3 * sizeof(int32_t) + sizeof(float)> record;
        for (size_t y = 0; y < core.H; ++y) {
            for (size_t x = 0; x < core.W; ++x) {
                const size_t idx = (y + padding) * width + x + padding;
                const int32_t label = labels[idx];
                if (label < 0) {
                    continue;
                }
                const int32_t outX = static_cast<int32_t>(x) + core.pixX0;
                const int32_t outY = static_cast<int32_t>(y) + core.pixY0;
                const float outP = probs[idx];
                std::memcpy(record.data(), &outX, sizeof(int32_t));
                std::memcpy(record.data() + sizeof(int32_t), &outY, sizeof(int32_t));
                std::memcpy(record.data() + 2 * sizeof(int32_t), &label, sizeof(int32_t));
                std::memcpy(record.data() + 3 * sizeof(int32_t), &outP, sizeof(float));
                out.data.append(record.data(), recSize, scratch, bi, 0);
            }
        }
    };

    size_t currentOffset = 0;
    const size_t nTiles = blocks_.size();
    size_t nProcessed = 0;
    for (size_t chunkBegin = 0; chunkBegin < nTiles; chunkBegin += chunkTileCount) {
        const size_t chunkEnd = std::min(nTiles, chunkBegin + chunkTileCount);
        std::vector<SmoothTileResult> chunkResults(chunkEnd - chunkBegin);
        scheduler.run(chunkResults.size(), "Label smoothing", [&](size_t i) {
            if (padding) return tile_memory_add(2 * scratch.limit(), tile_memory_bytes(24.L * haloWidth * haloWidth));
            return tile_memory_add(2 * scratch.limit(), estimateRasterBytes(blocks_[chunkBegin+i], 20,
                usesRasterResolutionOverride() ? 192 : 0));
        }, [&](size_t i, size_t) {
            auto stream = openSpatialInput();
            auto& in = *stream;
            processTile(chunkBegin + i, in, chunkResults[i]);
            chunkResults[i].data.seal();
        });

        for (size_t bi = chunkBegin; bi < chunkEnd; ++bi) {
            auto& res = chunkResults[bi - chunkBegin];
            const TileInfo& blk = blocks_[bi];
            IndexEntryF outEntry = blk.idx;
            outEntry.st = currentOffset;
            outEntry.n = res.nOut;
            res.data.write(nullptr, fdMain);
            outEntry.ed = currentOffset + res.data.size();
            currentOffset = outEntry.ed;
            if (!write_all(fdIndex, &outEntry, sizeof(outEntry))) {
                close(fdMain);
                close(fdIndex);
                error("%s: Failed writing output index entry", __func__);
            }
            if (res.nCollisionIgnored > 0) {
                warning("%s: Ignored %lu colliding records in tile (%d, %d)",
                    __func__, res.nCollisionIgnored, res.row, res.col);
            }
            if (res.nOutOfRangeIgnored > 0) {
                warning("%s: Ignored %lu out-of-tile records in tile (%d, %d)",
                    __func__, res.nOutOfRangeIgnored, res.row, res.col);
            }
            ++nProcessed;
            if (nProcessed % 10 == 0) {
                notice("%s: Processing tile %lu/%lu", __func__, nProcessed, nTiles);
            }
        }
    }

    close(fdMain);
    close(fdIndex);
    notice("%s: Wrote smoothed output to %s (index: %s)", __func__, outFile.c_str(), outIndex.c_str());
}

void TileOperator::spatialMetricsBasic(const std::string& outPrefix) {
    requireNoFeatureIndex(__func__);
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    if (!regular_labeled_raster_ || coord_dim_ != 2) {
        error("%s only supports raster 2D data with regular tiles", __func__);
    }
    if (K_ <= 0 || K_ > 255) {
        error("%s: K must be in [1, 255], got %d", __func__, K_);
    }
    const int32_t K = K_;
    const uint8_t BG = static_cast<uint8_t>(K);
    auto processTile = [&](const TileInfo& blk,
            std::istream& in, SpatialMetricsAccum& out,
            uint64_t& nOutOfRangeIgnored, uint64_t& nBadLabelIgnored) {
        DenseTile dense;
        loadDenseTile(blk, in, dense, BG, nOutOfRangeIgnored, nBadLabelIgnored);
        const size_t width = dense.geom.W;
        const size_t height = dense.geom.H;
        const size_t nPixels = width * height;
        const auto& labels = dense.lab;

        const size_t groups = std::min<size_t>(std::max(1, threads_),
            std::min(height, nPixels ? 1 + (nPixels - 1) / 65536 : 0));
        const auto processRows = [&](size_t group) {
            SpatialMetricsAccum local(K);
            const size_t begin = height * group / groups;
            const size_t end = height * (group + 1) / groups;
            for (size_t y = begin; y < end; ++y) {
                const size_t row = y * width;
                for (size_t x = 0; x < width; ++x) {
                    const uint8_t label = labels[row+x];
                    if (label < BG) ++local.area[label];
                    if (x + 1 < width) spatialAccumulateEdge(local, label, labels[row+x+1]);
                    if (y + 1 < height) spatialAccumulateEdge(local, label, labels[row+width+x]);
                }
            }
            return local;
        };
        if (groups > 1) {
            std::mutex combine;
            tbb::parallel_for(size_t{0}, groups, [&](size_t group) {
                auto local = processRows(group);
                const std::lock_guard<std::mutex> lock(combine);
                out.add(local);
            });
        } else if (groups == 1) {
            out.add(processRows(0));
        }
        if (analysisBlockWidth_ > 0) {
            const auto key = dense.geom.key;
            for (const auto& direction : {TileKey{0, 1}, TileKey{1, 0}, TileKey{0, -1}, TileKey{-1, 0}}) {
                const auto neighbor = tile_lookup_.find({key.row + direction.row, key.col + direction.col});
                const bool horizontal = direction.col != 0;
                const bool forward = direction.row + direction.col > 0;
                DenseTile other;
                if (neighbor != tile_lookup_.end()) {
                    if (!forward) continue;
                    uint64_t ignoredOutside = 0, ignoredBad = 0;
                    loadDenseTile(blocks_[neighbor->second], in, other, BG, ignoredOutside, ignoredBad);
                }
                for (size_t i = 0; i < (horizontal ? height : width); ++i) {
                    const size_t here = horizontal ? i * width + (forward ? width - 1 : 0)
                        : (forward ? (height - 1) * width : 0) + i;
                    const size_t there = horizontal ? i * width : i;
                    const uint8_t value = other.lab.empty() ? BG : other.lab[there];
                    spatialAccumulateEdge(out, labels[here], value);
                }
            }
        }
    };

    SpatialMetricsAccum total(K);
    uint64_t totalOutOfRangeIgnored = 0;
    uint64_t totalBadLabelIgnored = 0;
    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    std::mutex combine;
    scheduler.run(blocks_.size(), "Spatial metrics", [&](size_t i) {
        return tile_memory_add(estimateRasterBytes(blocks_[i], analysisBlockWidth_ > 0 ? 2 : 1,
            usesRasterResolutionOverride() ? 192 : 0),
            tile_memory_bytes(8.L * K * K * (scheduler.slots() + 1)));
    }, [&](size_t i, size_t) {
        auto stream = openSpatialInput();
        auto& in = *stream;
        SpatialMetricsAccum local(K);
        uint64_t outside = 0, badLabels = 0;
        processTile(blocks_[i], in, local, outside, badLabels);
        const std::lock_guard<std::mutex> lock(combine);
        total.add(local);
        totalOutOfRangeIgnored += outside;
        totalBadLabelIgnored += badLabels;
    });

    std::string outSingle = outPrefix + ".stats.single.tsv";
    FILE* fpSingle = fopen(outSingle.c_str(), "w");
    if (!fpSingle) {
        error("%s: Cannot open output file %s", __func__, outSingle.c_str());
    }
    fprintf(fpSingle, "#k\tarea\tperim\n");
    for (int32_t k = 0; k <= K; ++k) {
        fprintf(fpSingle, "%d\t%llu\t%llu\n",
            k,
            static_cast<unsigned long long>(total.area[k]),
            static_cast<unsigned long long>(total.perim[k]));
    }
    fclose(fpSingle);
    notice("%s: Wrote single-channel metrics to %s", __func__, outSingle.c_str());

    std::string outPairwise = outPrefix + ".stats.pairwise.tsv";
    FILE* fpPairwise = fopen(outPairwise.c_str(), "w");
    if (!fpPairwise) {
        error("%s: Cannot open output file %s", __func__, outPairwise.c_str());
    }
    fprintf(fpPairwise, "#k\tl\tcontact\tfrac0\tfrac1\tfrac2\tdensity\n");
    for (int32_t k = 0; k < K; ++k) {
        double ak = std::max(1., static_cast<double>(total.area[k]));
        double pk = std::max(1., static_cast<double>(total.perim[k]));
        for (int32_t l = k + 1; l <= K; ++l) {
            uint64_t pkl_int = total.shared_ij[total.triIndex(k, l)];
            if (pkl_int == 0) {continue;}
            double al = std::max(1., static_cast<double>(total.area[l]));
            double pl = std::max(1., static_cast<double>(total.perim[l]));
            double pkl = static_cast<double>(pkl_int);
            fprintf(fpPairwise, "%d\t%d\t%llu\t%.2e\t%.2e\t%.2e\t%.2e\n",
                k, l, static_cast<unsigned long long>(pkl_int),
                pkl / (pk + pl - pkl), pkl / pk, pkl / pl, pkl / (ak + al));
        }
    }
    fclose(fpPairwise);
    notice("%s: Wrote pairwise metrics to %s", __func__, outPairwise.c_str());
    if (totalOutOfRangeIgnored > 0) {
        warning("%s: Ignored %llu out-of-tile records",
            __func__, static_cast<unsigned long long>(totalOutOfRangeIgnored));
    }
    if (totalBadLabelIgnored > 0) {
        warning("%s: Ignored %llu records with invalid labels",
            __func__, static_cast<unsigned long long>(totalBadLabelIgnored));
    }
}

void TileOperator::profileShellAndSurface(const std::string& outPrefix,
    const std::vector<int32_t>& radii, int32_t dMax,
    uint32_t minComponentSize, uint32_t minPixPerTilePerLabel) {
    requireNoFeatureIndex(__func__);
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    if (!regular_labeled_raster_ || coord_dim_ != 2) {
        error("%s only supports raster 2D data with regular tiles", __func__);
    }
    if (K_ <= 0 || K_ > 255) {
        error("%s: K must be in [1, 255], got %d", __func__, K_);
    }
    if (dMax < 0) {
        error("%s: dMax must be >= 0", __func__);
    }
    std::vector<int32_t> radiiSorted;
    radiiSorted.reserve(radii.size());
    for (int32_t r : radii) {
        if (r < 0) continue;
        radiiSorted.push_back(r);
    }
    if (radiiSorted.empty()) {
        error("%s: At least one non-negative radius is required", __func__);
    }
    std::sort(radiiSorted.begin(), radiiSorted.end());
    radiiSorted.erase(std::unique(radiiSorted.begin(), radiiSorted.end()), radiiSorted.end());
    const int32_t rMax = radiiSorted.back();
    const int32_t D = std::max(rMax, dMax + 1);
    if (D > 65534) {
        error("%s: Distance cap too large (%d), must be <= 65534", __func__, D);
    }

    const int32_t K = K_;
    const uint8_t BG = static_cast<uint8_t>(K);
    const uint32_t INVALID = std::numeric_limits<uint32_t>::max();

    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    TileOutputScratch scratch(tempDir_, maxRamBytes_, scheduler.slots());
    std::vector<DenseTile> tiles(blocks_.size());
    std::vector<uint64_t> areaTot(static_cast<size_t>(K + 1), 0);
    uint64_t totalOutOfRangeIgnored = 0;
    uint64_t totalBadLabelIgnored = 0;
    std::vector<RasterFrontier<PixelRef>> seedsBoundaryBig(static_cast<size_t>(K));
    if (maxRamBytes_) {
        for (size_t i = 0; i < seedsBoundaryBig.size(); ++i) {
            seedsBoundaryBig[i].setFile(scratch.path(i, 3));
        }
    }
    {
        const bool needTileLabelCount = (minPixPerTilePerLabel > 0);
        std::vector<std::vector<uint32_t>> tileLabelCount;
        if (needTileLabelCount) {
            tileLabelCount.assign(
                blocks_.size(), std::vector<uint32_t>(static_cast<size_t>(K), 0));
        }

        std::mutex reduce;
        scheduler.run(blocks_.size(), "Shell raster load", [&](size_t i) {
            return estimateRasterBytes(blocks_[i], 2, usesRasterResolutionOverride() ? 192 : 0);
        }, [&](size_t i, size_t) {
            auto& tile = tiles[i];
            if (maxRamBytes_) {
                tile.lab.setFile(scratch.path(i, 0));
                tile.boundary.setFile(scratch.path(i, 1));
            }
            auto stream = openSpatialInput();
            auto& in = *stream;
            uint64_t outside = 0, bad = 0;
            loadDenseTile(blocks_[i], in, tile, BG, outside, bad);
            if (tile.lab.size() > UINT32_MAX) error("Shell surface: tile exceeds local indexing limit");
            std::array<uint64_t, 256> area{};
            for (const uint8_t label : tile.lab) ++area[label];
            if (needTileLabelCount) {
                for (size_t k = 0; k < static_cast<size_t>(K); ++k) tileLabelCount[i][k] = area[k];
            }
            tile.lab.discardPages();
            const std::lock_guard<std::mutex> lock(reduce);
            totalOutOfRangeIgnored += outside;
            totalBadLabelIgnored += bad;
            for (size_t k = 0; k <= static_cast<size_t>(K); ++k) areaTot[k] += area[k];
        });

        computeTileBoundaryMasks(tiles);
        std::vector<TileCCL> perTile(tiles.size());
        scheduler.run(tiles.size(), "Shell components", [&](size_t i) {
            return estimateRasterBytes(blocks_[i], 48);
        }, [&](size_t i, size_t) {
            perTile[i] = tileLocalCCL(tiles[i], BG, &tiles[i].boundary, false);
            tiles[i].lab.discardPages();
            tiles[i].boundary.discardPages();
        });

        std::vector<std::vector<uint8_t>> tileCompBig(tiles.size());
        for (size_t i = 0; i < perTile.size(); ++i) {
            auto& t = perTile[i];
            if (t.ncomp == 0) continue;
            const BorderRemapInfo remapInfo = remapTileToBorderComponents(t, INVALID);

            std::vector<uint32_t> bndPixKeep;
            std::vector<uint32_t> bndCidKeep;
            bndPixKeep.reserve(t.bndPix.size());
            bndCidKeep.reserve(t.bndCid.size());
            for (size_t bi = 0; bi < t.bndPix.size(); ++bi) {
                const uint32_t oldCid = t.bndCid[bi];
                if (oldCid >= remapInfo.remap.size()) {
                    error("%s: Boundary cid out of range", __func__);
                }
                const uint32_t pix = t.bndPix[bi];
                const uint8_t lbl = tiles[i].lab[pix];
                if (lbl >= BG) continue;
                if (remapInfo.remap[oldCid] == INVALID) {
                    if (remapInfo.oldCompSize[oldCid] < minComponentSize) continue;
                    if (needTileLabelCount &&
                        tileLabelCount[i][static_cast<size_t>(lbl)] < minPixPerTilePerLabel) {
                        continue;
                    }
                    seedsBoundaryBig[static_cast<size_t>(lbl)].push_back(
                        PixelRef{static_cast<uint32_t>(i), pix});
                } else {
                    bndPixKeep.push_back(pix);
                    bndCidKeep.push_back(remapInfo.remap[oldCid]);
                }
            }
            t.bndPix.swap(bndPixKeep);
            t.bndCid.swap(bndCidKeep);
            tileCompBig[i].assign(static_cast<size_t>(t.ncomp), 0);
        }

        const BorderDSUState dsuState = mergeBorderComponentsWithDSU(perTile, BG, INVALID);
        for (size_t i = 0; i < perTile.size(); ++i) {
            auto& t = perTile[i];
            auto& big = tileCompBig[i];
            if (big.size() != static_cast<size_t>(t.ncomp)) {
                big.assign(static_cast<size_t>(t.ncomp), 0);
            }
            const auto& tileRoot = dsuState.tileRoot[i];
            for (size_t cid = 0; cid < t.ncomp; ++cid) {
                if (cid >= tileRoot.size()) {
                    error("%s: Missing root id for border component", __func__);
                }
                const size_t root = tileRoot[cid];
                big[cid] = (root < dsuState.rootSize.size() && dsuState.rootSize[root] >= minComponentSize) ? 1 : 0;
            }
            for (size_t bi = 0; bi < t.bndPix.size(); ++bi) {
                const uint32_t cid = t.bndCid[bi];
                if (cid >= big.size() || !big[cid]) continue;
                const uint32_t pix = t.bndPix[bi];
                const uint8_t lbl = tiles[i].lab[pix];
                if (lbl >= BG) continue;
                if (needTileLabelCount &&
                    tileLabelCount[i][static_cast<size_t>(lbl)] < minPixPerTilePerLabel) {
                    continue;
                }
                seedsBoundaryBig[static_cast<size_t>(lbl)].push_back(
                    PixelRef{static_cast<uint32_t>(i), pix});
            }
        }
    }

    struct TileNeighbor {
        int32_t left = -1;
        int32_t right = -1;
        int32_t up = -1;
        int32_t down = -1;
    };
    std::vector<TileNeighbor> nbr(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        const TileKey key = tiles[i].geom.key;
        auto it = tile_lookup_.find(TileKey{key.row, key.col - 1});
        if (it != tile_lookup_.end()) nbr[i].left = static_cast<int32_t>(it->second);
        it = tile_lookup_.find(TileKey{key.row, key.col + 1});
        if (it != tile_lookup_.end()) nbr[i].right = static_cast<int32_t>(it->second);
        it = tile_lookup_.find(TileKey{key.row - 1, key.col});
        if (it != tile_lookup_.end()) nbr[i].up = static_cast<int32_t>(it->second);
        it = tile_lookup_.find(TileKey{key.row + 1, key.col});
        if (it != tile_lookup_.end()) nbr[i].down = static_cast<int32_t>(it->second);
    }

    auto seamNeighborIndex = [&](uint32_t tileIdx, int32_t neighborIdx,
        int32_t ngx, int32_t ngy) -> uint32_t {
        if (neighborIdx < 0) {
            return INVALID;
        }
        const DenseTile& nt = tiles[static_cast<size_t>(neighborIdx)];
        if (ngx < nt.geom.pixX0 || ngx >= nt.geom.pixX1 ||
            ngy < nt.geom.pixY0 || ngy >= nt.geom.pixY1) {
            return INVALID;
        }
        const size_t nx = static_cast<size_t>(ngx - nt.geom.pixX0);
        const size_t ny = static_cast<size_t>(ngy - nt.geom.pixY0);
        (void)tileIdx;
        return static_cast<uint32_t>(ny * nt.geom.W + nx);
    };

    std::vector<TileArray<uint8_t>> visited(tiles.size());
    for (size_t i = 0; i < tiles.size(); ++i) {
        if (maxRamBytes_) visited[i].setFile(scratch.path(i, 2));
        visited[i].assign(tiles[i].lab.size(), 0);
    }
    std::array<std::mutex, 256> visitLocks;
    const size_t frontierBatch = maxRamBytes_
        ? std::clamp<uint64_t>(maxRamBytes_ / 256, 256, 16384) : 16384;

    if (analysisBlockWidth_ > 0 && analysisRasterBounds_) {
        const auto& bounds = *analysisRasterBounds_;
        const uint64_t width = static_cast<int64_t>(bounds[2]) - bounds[0];
        const uint64_t height = static_cast<int64_t>(bounds[3]) - bounds[1];
        areaTot[BG] = width * height - std::accumulate(areaTot.begin(), areaTot.begin() + K, uint64_t{0});
    }

    std::string outShell = outPrefix + ".shell.tsv";
    FILE* fpShell = fopen(outShell.c_str(), "w");
    if (!fpShell) {
        error("%s: Cannot open output file %s", __func__, outShell.c_str());
    }
    fprintf(fpShell, "#K_focal\tK2\tr\tn_within\tn_K2_total\n");

    std::string outSurface = outPrefix + ".surface.tsv";
    FILE* fpSurface = fopen(outSurface.c_str(), "w");
    if (!fpSurface) {
        fclose(fpShell);
        error("%s: Cannot open output file %s", __func__, outSurface.c_str());
    }
    fprintf(fpSurface, "#from_K1\tto_K2\td\tcount\n");

    auto shellIndex = [&](int32_t b, int32_t d) -> size_t {
        return static_cast<size_t>(b) * static_cast<size_t>(rMax + 1) + static_cast<size_t>(d);
    };
    auto surfIndex = [&](int32_t b, int32_t d) -> size_t {
        return static_cast<size_t>(b) * static_cast<size_t>(dMax + 1) + static_cast<size_t>(d);
    };

    RasterFrontier<PixelRef> frontiers[2];
    if (maxRamBytes_) {
        frontiers[0].setFile(scratch.path(0, 4));
        frontiers[1].setFile(scratch.path(1, 4));
    }
    for (int32_t A = 0; A < K; ++A) {
        auto* frontier = &frontiers[0];
        auto* next = &frontiers[1];
        frontier->clear();
        next->clear();
        const uint8_t epoch = static_cast<uint8_t>(A + 1);
        seedsBoundaryBig[A].visit(frontierBatch, [&](const PixelRef* batch, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                const auto& seed = batch[i];
                auto& mark = visited[seed.tileIdx][seed.localIdx];
                if (mark != epoch) {
                    mark = epoch;
                    frontier->push_back(seed);
                }
            }
        });
        if (frontier->empty()) continue;

        std::vector<uint64_t> shellCount(static_cast<size_t>(K + 1) * static_cast<size_t>(rMax + 1), 0);
        std::vector<uint64_t> surfHist(static_cast<size_t>(K + 1) * static_cast<size_t>(dMax + 1), 0);
        scheduler.run(1, "Shell frontier", [&](size_t) {
            return tile_memory_bytes(4.L * frontierBatch * sizeof(PixelRef) +
                8.L * (shellCount.size() + surfHist.size()));
        }, [&](size_t, size_t) {
            for (int32_t d = 0; d <= D && !frontier->empty(); ++d) {
                next->clear();
                frontier->visit(frontierBatch, [&](const PixelRef* batch, size_t n) {
                    const size_t groups = std::min(scheduler.slots(), 1 + (n - 1) / 1024);
                    std::mutex reduce;
                    const auto process = [&](size_t group) {
                        std::array<uint64_t, 256> counts{}, surface{};
                        std::vector<PixelRef> candidates;
                        const auto push = [&](uint32_t ti, uint32_t li) {
                            if (tiles[ti].lab[li] == static_cast<uint8_t>(A)) return;
                            const std::lock_guard<std::mutex> lock(visitLocks[(ti + li) % visitLocks.size()]);
                            auto& mark = visited[ti][li];
                            if (mark == epoch) return;
                            mark = epoch;
                            candidates.push_back(PixelRef{ti, li});
                        };
                        for (size_t i = n * group / groups; i < n * (group + 1) / groups; ++i) {
                            const auto& ref = batch[i];
                            const DenseTile& tile = tiles[ref.tileIdx];
                            const size_t li = ref.localIdx;
                            const uint8_t label = tile.lab[li];
                            if (label != A) {
                                ++counts[label];
                                if (tile.boundary[li]) ++surface[label];
                            }
                            if (d == D) continue;
                            const size_t x = li % tile.geom.W;
                            const size_t y = li / tile.geom.W;
                            const auto& neighbors = nbr[ref.tileIdx];
                            const auto seam = [&](int32_t adjacent, int32_t nx, int32_t ny) {
                                const uint32_t ni = seamNeighborIndex(ref.tileIdx, adjacent, nx, ny);
                                if (ni != INVALID) push(static_cast<uint32_t>(adjacent), ni);
                            };
                            if (x > 0) push(ref.tileIdx, li - 1);
                            else seam(neighbors.left, tile.geom.pixX0 - 1, tile.geom.pixY0 + static_cast<int32_t>(y));
                            if (x + 1 < tile.geom.W) push(ref.tileIdx, li + 1);
                            else seam(neighbors.right, tile.geom.pixX1, tile.geom.pixY0 + static_cast<int32_t>(y));
                            if (y > 0) push(ref.tileIdx, li - tile.geom.W);
                            else seam(neighbors.up, tile.geom.pixX0 + static_cast<int32_t>(x), tile.geom.pixY0 - 1);
                            if (y + 1 < tile.geom.H) push(ref.tileIdx, li + tile.geom.W);
                            else seam(neighbors.down, tile.geom.pixX0 + static_cast<int32_t>(x), tile.geom.pixY1);
                        }
                        const std::lock_guard<std::mutex> lock(reduce);
                        next->append(candidates.data(), candidates.size());
                        const int32_t dReport = std::max(0, d - 1);
                        for (int32_t k = 0; k <= K; ++k) {
                            if (d <= rMax) shellCount[shellIndex(k, d)] += counts[k];
                            if (dReport <= dMax) surfHist[surfIndex(k, dReport)] += surface[k];
                        }
                    };
                    if (groups > 1) tbb::parallel_for(size_t{0}, groups, process);
                    else process(0);
                });
                std::swap(frontier, next);
                if (maxRamBytes_ && process_rss_bytes().value_or(0) > maxRamBytes_ / 2) {
                    for (size_t i = 0; i < tiles.size(); ++i) {
                        tiles[i].lab.discardPages();
                        tiles[i].boundary.discardPages();
                        visited[i].discardPages();
                    }
                }
            }
        });

        for (int32_t b = 0; b <= K; ++b) {
            for (int32_t d = 1; d <= rMax; ++d) {
                shellCount[shellIndex(b, d)] += shellCount[shellIndex(b, d - 1)];
            }
        }
        for (int32_t b = 0; b <= K; ++b) {
            if (b == A) continue;
            const uint64_t totalB = areaTot[static_cast<size_t>(b)];
            for (int32_t r : radiiSorted) {
                const uint64_t within = shellCount[shellIndex(b, r)];
                fprintf(fpShell, "%d\t%d\t%d\t%llu\t%llu\n",
                    A, b, r,
                    static_cast<unsigned long long>(within),
                    static_cast<unsigned long long>(totalB));
            }
        }
        for (int32_t b = 0; b <= K; ++b) {
            if (b == A) continue;
            for (int32_t d = 0; d <= dMax; ++d) {
                const uint64_t ct = surfHist[surfIndex(b, d)];
                if (ct == 0) continue;
                fprintf(fpSurface, "%d\t%d\t%d\t%llu\n",
                    b, A, d, static_cast<unsigned long long>(ct));
            }
        }
    }

    fclose(fpShell);
    fclose(fpSurface);
    notice("%s: Wrote shell occupancy to %s", __func__, outShell.c_str());
    notice("%s: Wrote surface distance histogram to %s", __func__, outSurface.c_str());
    if (totalOutOfRangeIgnored > 0) {
        warning("%s: Ignored %llu out-of-tile records",
            __func__, static_cast<unsigned long long>(totalOutOfRangeIgnored));
    }
    if (totalBadLabelIgnored > 0) {
        warning("%s: Ignored %llu records with invalid labels",
            __func__, static_cast<unsigned long long>(totalBadLabelIgnored));
    }
}

#include "factor_raster_pmtiles.hpp"

#include "geometry_utils.hpp"
#include "image_utils.hpp"
#include "tileoperator.hpp"
#include "utils_sys.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <list>
#include <optional>
#include <tuple>
#include <unordered_map>

#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

namespace pm_raster {
namespace {

namespace fs = std::filesystem;

struct PixelSum {
    double r = 0;
    double g = 0;
    double b = 0;
    uint64_t count = 0;

    void add(const PixelSum& other) {
        r += other.r;
        g += other.g;
        b += other.b;
        count += other.count;
    }
};

struct Contribution {
    RasterPixelCoord pixel;
    PixelSum sum;
};

using Tile = Image2D<PixelSum>;

// Evict unfinished tile states to reusable slots when the overlap frontier
// outgrows the resident budget. Only the coordinator accesses this cache.
class TileCache {
public:
    explicit TileCache(fs::path spillPath) : spillPath_(std::move(spillPath)) {}

    Tile& get(const RasterTileKey& key) {
        auto& state = states_[key];
        if (!state.tile.empty()) {
            lru_.splice(lru_.begin(), lru_, state.recent);
            return state.tile;
        }
        if (lru_.size() == residentLimit) evict();
        state.tile = Tile(kRasterTileSize, kRasterTileSize);
        if (state.offset) {
            spill_.seekg(*state.offset);
            if (!spill_.read(reinterpret_cast<char*>(state.tile.data().data()), tileBytes)) {
                error("Cannot read factor raster accumulator spill");
            }
            freeSlots_.push_back(*state.offset);
            state.offset.reset();
        }
        lru_.push_front(key);
        state.recent = lru_.begin();
        return state.tile;
    }

    Tile take(const RasterTileKey& key) {
        if (states_.find(key) == states_.end()) return {};
        Tile tile = std::move(get(key));
        lru_.erase(states_.at(key).recent);
        states_.erase(key);
        return tile;
    }

    std::vector<RasterTileKey> keys(int32_t zoom) const {
        std::vector<RasterTileKey> result;
        for (const auto& item : states_) {
            if (item.first.z == zoom) result.push_back(item.first);
        }
        std::sort(result.begin(), result.end());
        return result;
    }

private:
    static constexpr size_t tileBytes = kRasterTileSize * kRasterTileSize * sizeof(PixelSum);
    // Leave space for the child tile while its parent is being accumulated.
    static constexpr size_t residentLimit = (256ull << 20) / tileBytes - 1;

    struct State {
        Tile tile;
        std::optional<std::streamoff> offset;
        std::list<RasterTileKey>::iterator recent;
    };

    void evict() {
        if (!spill_.is_open()) {
            spill_.open(spillPath_, std::ios::in | std::ios::out | std::ios::binary | std::ios::trunc);
            if (!spill_) error("Cannot open factor raster accumulator spill");
        }
        auto& victim = states_.at(lru_.back());
        if (freeSlots_.empty()) {
            victim.offset = nextSlot_;
            nextSlot_ += tileBytes;
        } else {
            victim.offset = freeSlots_.back();
            freeSlots_.pop_back();
        }
        spill_.seekp(*victim.offset);
        if (!spill_.write(reinterpret_cast<const char*>(victim.tile.data().data()), tileBytes)) {
            error("Cannot write factor raster accumulator spill");
        }
        victim.tile = {};
        lru_.pop_back();
    }

    fs::path spillPath_;
    std::fstream spill_;
    std::streamoff nextSlot_ = 0;
    std::vector<std::streamoff> freeSlots_;
    std::list<RasterTileKey> lru_;
    std::unordered_map<RasterTileKey, State, RasterTileKeyHash> states_;
};

struct InputJob {
    IndexEntryF entry;
    uint32_t x0, x1, y0, y1;
    uint64_t order;
};

template<class Visit>
void visit_destinations(const InputJob& job, int32_t zoom, Visit visit) {
    for (uint32_t y = job.y0; y <= job.y1; ++y) {
        for (uint32_t x = job.x0; x <= job.x1; ++x) {
            visit(RasterTileKey{static_cast<uint8_t>(zoom), x, y});
        }
    }
}

std::vector<InputJob> plan_input_jobs(const LoadedTileIndexData& index, uint64_t bytes,
    const RasterBounds& bounds, int32_t zoom) {
    const auto width = index.header.recordSize;
    if (!(index.header.mode & 1) || width == 0 || bytes % width) return {};
    auto entries = index.entries;
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return std::tie(a.st, a.ed) < std::tie(b.st, b.ed);
    });
    uint64_t end = 0;
    std::vector<InputJob> jobs;
    for (const auto& entry : entries) {
        if (entry.st != end || entry.ed < entry.st || entry.ed > bytes ||
            (entry.ed - entry.st) % width || entry.xmin > entry.xmax || entry.ymin > entry.ymax) {
            return {};
        }
        end = entry.ed;
        if (entry.st == entry.ed) continue;
        const double x0 = std::max<double>(entry.xmin, bounds.xmin);
        const double x1 = std::min<double>(entry.xmax, bounds.xmax);
        const double y0 = std::max<double>(entry.ymin, bounds.ymin);
        const double y1 = std::min<double>(entry.ymax, bounds.ymax);
        if (x0 > x1 || y0 > y1) continue;
        const auto lo = epsg3857_to_raster_pixel(x0, y1, zoom).key;
        const auto hi = epsg3857_to_raster_pixel(x1, y0, zoom).key;
        const auto midX = lo.x + (hi.x - lo.x) / 2;
        const auto midY = lo.y + (hi.y - lo.y) / 2;
        jobs.push_back({entry, lo.x, hi.x, lo.y, hi.y, hilbert_index_2d(midX, midY, zoom)});
    }
    if (end != bytes) return {};
    std::stable_sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) {
        return a.order < b.order;
    });
    return jobs;
}

// Keep small input blocks in memory; large blocks stream through private scratch.
struct InputBatch {
    std::vector<Contribution> rows;
    fs::path path;
};

} // namespace

void write_factor_raster_pmtiles(const std::string& pixelPrefix,
    const std::vector<std::array<double, 3>>& colors, const std::string& outFile,
    const RasterBounds& bounds, int32_t minZoom, int32_t maxZoom, int32_t threads) {
    validate_raster_archive_options(bounds, minZoom, maxZoom, __func__);
    if (colors.empty()) error("Cannot render a factor raster without colors");
    const std::string binary = pixelPrefix + ".bin";
    const std::string indexPath = pixelPrefix + ".index";
    const auto index = loadTileIndexData(indexPath);
    const auto bytes = fs::file_size(binary);
    TileOperator reader(binary, indexPath, "");
    const auto outParent = fs::path(outFile).parent_path();
    ScopedTempDir scratch(outParent.empty() ? fs::path(".") : outParent);
    const auto blobPath = (scratch.path / "tiles.blob").string();
    std::ofstream blob(blobPath, std::ios::binary);
    if (!blob) error("Cannot open factor raster PNG blob %s", blobPath.c_str());

    TileCache cache(scratch.path / "accumulators");
    std::vector<pm_core::StoredTilePayloadRef> tiles;
    uint64_t offset = 0;
    const auto contribution = [&](const PixTopProbs<float>& rec) -> std::optional<Contribution> {
        if (!(rec.x >= bounds.xmin && rec.x <= bounds.xmax &&
              rec.y >= bounds.ymin && rec.y <= bounds.ymax)) return std::nullopt;
        PixelSum sum;
        double weight = 0;
        const size_t n = std::min(rec.ks.size(), rec.ps.size());
        for (size_t i = 0; i < n; ++i) {
            const auto factor = rec.ks[i];
            const auto p = rec.ps[i];
            if (factor < 0 || !std::isfinite(p) || p < 1e-3f) continue;
            const auto& color = colors[static_cast<size_t>(factor) % colors.size()];
            sum.r += color[0] * p;
            sum.g += color[1] * p;
            sum.b += color[2] * p;
            weight += p;
        }
        if (weight < 1e-3) return std::nullopt;
        return Contribution{epsg3857_to_raster_pixel(rec.x, rec.y, maxZoom),
            {sum.r / weight, sum.g / weight, sum.b / weight, 1}};
    };
    const auto add = [&](const Contribution& row) {
        cache.get(row.pixel.key)(row.pixel.py, row.pixel.px).add(row.sum);
    };
    const auto emit = [&](const RasterTileKey& key) {
        auto child = cache.take(key);
        if (child.empty()) return;
        auto* parent = key.z > minZoom ? &cache.get(parent_tile_key(key)) : nullptr;
        const auto xOffset = parent_pixel_offset(key.x);
        const auto yOffset = parent_pixel_offset(key.y);
        Image2D<Rgba8> png(kRasterTileSize, kRasterTileSize, Rgba8{0, 0, 0, 0});
        for (int32_t y = 0; y < kRasterTileSize; ++y) {
            for (int32_t x = 0; x < kRasterTileSize; ++x) {
                auto sum = child(y, x);
                if (!sum.count) continue;
                const auto r = sum.r / sum.count;
                const auto g = sum.g / sum.count;
                const auto b = sum.b / sum.count;
                png(y, x) = {clamp_u8(r), clamp_u8(g), clamp_u8(b), 255};
                if (parent != nullptr) {
                    if (key.z == maxZoom) sum = {r, g, b, 1};
                    (*parent)(yOffset + y / 2, xOffset + x / 2).add(sum);
                }
            }
        }
        append_png_tile_to_blob(blob, blobPath, encode_png_rgba8(png), offset, key, tiles);
    };

    const auto jobs = plan_input_jobs(index, bytes, bounds, maxZoom);
    if (jobs.empty()) {
        reader.openDataStream();
        PixTopProbs<float> record;
        int32_t status;
        while ((status = reader.next(record)) > 0) {
            if (auto row = contribution(record)) add(*row);
        }
        if (status == 0) error("Cannot read factor raster input %s", binary.c_str());
        for (int32_t zoom = maxZoom; zoom >= minZoom; --zoom) {
            for (const auto& key : cache.keys(zoom)) emit(key);
        }
    } else {
        std::unordered_map<RasterTileKey, size_t, RasterTileKeyHash> remaining;
        for (const auto& job : jobs) {
            visit_destinations(job, maxZoom, [&](const auto& key) { ++remaining[key]; });
        }
        auto level = remaining;
        for (int32_t zoom = maxZoom; zoom > minZoom; --zoom) {
            decltype(remaining) parents;
            for (const auto& item : level) ++parents[parent_tile_key(item.first)];
            remaining.insert(parents.begin(), parents.end());
            level = std::move(parents);
        }
        const auto finish = [&](RasterTileKey key) {
            while (--remaining.at(key) == 0) {
                remaining.erase(key);
                emit(key);
                if (key.z == minZoom) break;
                key = parent_tile_key(key);
            }
        };
        const size_t concurrency = static_cast<size_t>(std::max(1, threads));
        tbb::task_arena arena(static_cast<int>(concurrency));
        for (size_t begin = 0; begin < jobs.size(); begin += concurrency) {
            std::vector<InputBatch> batches(std::min(concurrency, jobs.size() - begin));
            arena.execute([&] {
                tbb::parallel_for(size_t{0}, batches.size(), [&](size_t slot) {
                    const auto& job = jobs[begin + slot];
                    auto& batch = batches[slot];
                    std::ifstream input(binary, std::ios::binary);
                    input.seekg(job.entry.st);
                    if (!input) error("Cannot seek factor raster input %s", binary.c_str());
                    PixTopProbs<float> record;
                    std::ofstream spool;
                    constexpr size_t maxRows = (1 << 20) / sizeof(Contribution);
                    for (auto pos = job.entry.st; pos < job.entry.ed; pos += index.header.recordSize) {
                        if (!reader.readBinaryRasterRecord(input, record)) {
                            error("Short indexed read of factor raster input %s", binary.c_str());
                        }
                        const auto row = contribution(record);
                        if (!row) continue;
                        const auto& key = row->pixel.key;
                        if (key.x < job.x0 || key.x > job.x1 || key.y < job.y0 || key.y > job.y1) {
                            error("Factor raster input %s contains pixels outside indexed tile bounds",
                                binary.c_str());
                        }
                        if (!spool.is_open() && batch.rows.size() == maxRows) {
                            batch.path = scratch.path / ("block-" + std::to_string(slot));
                            spool.open(batch.path, std::ios::binary | std::ios::trunc);
                            spool.write(reinterpret_cast<const char*>(batch.rows.data()),
                                batch.rows.size() * sizeof(Contribution));
                            batch.rows.clear();
                        }
                        if (spool.is_open()) {
                            spool.write(reinterpret_cast<const char*>(&*row), sizeof(Contribution));
                            if (!spool) error("Cannot write factor raster input block");
                        } else {
                            if (!batch.path.empty()) error("Cannot open factor raster input block spill");
                            batch.rows.push_back(*row);
                        }
                    }
                    if (spool.is_open()) {
                        spool.close();
                        if (!spool) error("Cannot close factor raster input block");
                    }
                });
            });
            for (size_t slot = 0; slot < batches.size(); ++slot) {
                const auto& batch = batches[slot];
                if (batch.path.empty()) {
                    for (const auto& row : batch.rows) add(row);
                } else {
                    std::ifstream spool(batch.path, std::ios::binary);
                    if (!spool) error("Cannot open factor raster input block");
                    Contribution row;
                    while (read_fixed_record(spool, row)) add(row);
                    spool.close();
                    fs::remove(batch.path);
                }
                visit_destinations(jobs[begin + slot], maxZoom, finish);
            }
        }
    }
    blob.close();
    if (!blob) error("Cannot close factor raster PNG blob %s", blobPath.c_str());
    write_png_raster_pmtiles_archive_from_blob(outFile, blobPath,
        std::move(tiles), bounds, minZoom, maxZoom);
}

}

#include "pmtiles_analysis.hpp"
#include "tileoperator.hpp"

#include <iomanip>

namespace pm_scan {

std::unique_ptr<TileOperator> rasterize(const PointOptions& options, const std::vector<Box>& boxes,
    double resolution, bool pixelInput, bool blockRaster, int64_t margin, int requestedK, int threads, uint64_t budget,
    const std::string& output, const std::filesystem::path& scratch) {
    PointSource source(options, false, !pixelInput, true);
    if (resolution <= 0 && pixelInput) resolution = source.metadata().value("pixel_resolution", 0.0);
    if (!std::isfinite(resolution) || resolution <= 0) {
        error("PMTiles raster analysis requires --raster-pixel-res unless the pixel archive declares its resolution");
    }
    const uint64_t limit = budget ? budget : 512ULL * 1024 * 1024;
    if (options.factorCounts.size() != 1) error("Raster analysis requires one PMTiles model and one --K value");
    struct Pixel {
        double weight = 0;
        std::vector<std::pair<int32_t, double>> mass;
        int32_t first = -1;

        bool add(int32_t id, double value) {
            const auto entry = std::lower_bound(mass.begin(), mass.end(), id,
                [](const auto& item, int32_t factor) { return item.first < factor; });
            if (entry != mass.end() && entry->first == id) {
                entry->second += value;
                return false;
            }
            mass.emplace(entry, id, value);
            return true;
        }
    };
    constexpr int32_t blockWidth = 256;
    using Key = std::pair<int32_t, int32_t>;
    using Block = std::unordered_map<Key, Pixel, PairHash>;
    struct Partial {
        std::map<Key, Block> blocks;
        size_t pixelCount = 0, massEntries = 0;
        uint64_t observations = 0;
        double totalCount = 0;
        std::map<int32_t, double> factorMass;
        std::array<int32_t, 4> bounds{INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
        bool spilled = false;
    };
    Partial result;
    auto& blocks = result.blocks;
    auto& pixelCount = result.pixelCount;
    auto& bounds = result.bounds;
    const auto size = [](const Partial& partial) {
        return partial.pixelCount * (sizeof(Pixel) + 64.L) + partial.massEntries * 48.L;
    };
    struct Entry {
        int32_t row, col, x, y, factor, first;
        double value;
    };
    const auto less = [](const Entry& a, const Entry& b) {
        return std::tie(a.row, a.col, a.x, a.y, a.factor) <
            std::tie(b.row, b.col, b.x, b.y, b.factor);
    };
    using Sorter = FixedRecordSorter<Entry, decltype(less)>;
    std::unique_ptr<Sorter> sorter;
    const auto emit = [](Partial& partial, const auto& append) {
        for (const auto& [key, pixels] : partial.blocks) for (const auto& [xy, pixel] : pixels) {
            append(Entry{key.first, key.second, xy.first, xy.second, -1, pixel.first, pixel.weight});
            for (const auto& [factor, mass] : pixel.mass)
                append(Entry{key.first, key.second, xy.first, xy.second, factor, -1, mass});
        }
        partial.blocks.clear();
        partial.pixelCount = partial.massEntries = 0;
    };
    const auto spill = [&] {
        if (!sorter) sorter = std::make_unique<Sorter>(scratch / "pixel-runs",
            std::min<uint64_t>(262144, limit / (sizeof(Entry) * 16)), less);
        emit(result, [&](const Entry& row) { sorter->append(row); });
    };
    auto block_coordinate = [](int32_t value) {
        return static_cast<int32_t>(std::floor(static_cast<double>(value) / blockWidth));
    };
    source.select(boxes);
    const auto start = std::chrono::steady_clock::now();
    const auto padding = std::max<int64_t>(blockWidth, margin + 1);
    auto coordinate = [&](double pos) {
        const auto value = std::floor(pos / resolution);
        if (value < static_cast<double>(INT32_MIN) + padding || value > static_cast<double>(INT32_MAX) - padding) error("Analysis pixel coordinate out of range");
        return static_cast<int32_t>(value);
    };
    const auto accumulate = [&](Partial& part, const Point& point, const auto& flush, uint64_t threshold) {
        if (!boxes.empty() && std::none_of(boxes.begin(), boxes.end(), [&](const Box& b) {
            return point.x >= b[0] && point.x < b[2] && point.y >= b[1] && point.y < b[3];
        })) return;
        if (point.factors.empty()) return;
        if (point.factors.size() != 1) error("PMTiles raster analysis requires one factor group");
        if (point.factors.front().empty()) return;
        const int32_t x = coordinate(point.x), y = coordinate(point.y);
        part.bounds[0] = std::min<int32_t>(part.bounds[0], x - margin);
        part.bounds[1] = std::min<int32_t>(part.bounds[1], y - margin);
        part.bounds[2] = std::max<int32_t>(part.bounds[2], x + margin + 1);
        part.bounds[3] = std::max<int32_t>(part.bounds[3], y + margin + 1);
        const long double area = (static_cast<long double>(part.bounds[2]) - part.bounds[0]) *
            (static_cast<long double>(part.bounds[3]) - part.bounds[1]);
        if (!blockRaster && area > limit / 64) {
            error("PMTiles raster exceeds memory budget; use a smaller ROI, coarser resolution, or higher --max-ram-gb");
        }
        // Leave headroom for the decoded batch, hash buckets and sort buffers.
        if (size(part) > threshold) flush();
        auto& block = part.blocks[blockRaster ? Key{block_coordinate(y), block_coordinate(x)} : Key{0, 0}];
        auto [it, inserted] = block.try_emplace({x, y});
        part.pixelCount += inserted;
        auto& pixel = it->second;
        const double weight = pixelInput ? 1.0 : point.count;
        pixel.weight += weight;
        ++part.observations;
        part.totalCount += weight;
        for (const auto& value : point.factors.front()) {
            if (value.id >= 65535 || (requestedK > 0 && value.id >= requestedK)) error("Raster factor ID out of range");
            if (pixelInput && pixel.weight == 1 && value.first) pixel.first = value.id;
            part.massEntries += pixel.add(value.id, weight * value.probability);
            part.factorMass[value.id] += weight * value.probability;
        }
    };
    if (threads <= 1) {
        Point point;
        while (source.next(point)) accumulate(result, point, spill, limit / 2);
    } else {
        const auto slots = std::clamp<uint64_t>(limit / (8ULL * 1024 * 1024), 1, threads);
        std::vector<Partial> partials(slots);
        const auto path = [&](size_t j) { return scratch / ("raster-part-" + std::to_string(j)); };
        source.parallel_tiles(slots, budget, [&](size_t j, const PointScan& scan) {
            auto& part = partials[j];
            std::ofstream out;
            const auto flush = [&] {
                if (!part.spilled) out.open(path(j), std::ios::binary);
                part.spilled = true;
                emit(part, [&](const Entry& row) {
                    out.write(reinterpret_cast<const char*>(&row), sizeof(row));
                });
                if (!out) error("Cannot write raster tile partials");
            };
            scan([&](Point&& point) { accumulate(part, point, flush, limit / 4 / slots); });
            if (part.spilled) {
                out.close();
                if (!out) error("Cannot finalize raster tile partials");
            }
        }, [&](size_t j) {
            auto& part = partials[j];
            result.observations += part.observations;
            result.totalCount += part.totalCount;
            for (const auto& [id, mass] : part.factorMass) result.factorMass[id] += mass;
            for (size_t axis = 0; axis < 2; ++axis) {
                bounds[axis] = std::min(bounds[axis], part.bounds[axis]);
                bounds[axis + 2] = std::max(bounds[axis + 2], part.bounds[axis + 2]);
            }
            if (result.observations && !blockRaster && (static_cast<long double>(bounds[2]) - bounds[0]) *
                (static_cast<long double>(bounds[3]) - bounds[1]) > limit / 64)
                error("PMTiles raster exceeds memory budget; use a smaller ROI, coarser resolution, or higher --max-ram-gb");
            if (part.spilled || sorter || size(result) + size(part) > limit / 2) {
                if (!sorter || !blocks.empty()) spill();
                if (part.spilled) {
                    std::ifstream in(path(j), std::ios::binary);
                    if (!in) error("Cannot read raster tile partials");
                    for (Entry row; read_fixed_record(in, row);) sorter->append(row);
                }
                emit(part, [&](const Entry& row) { sorter->append(row); });
            } else {
                result.pixelCount += part.pixelCount;
                result.massEntries += part.massEntries;
                for (auto& [key, pixels] : part.blocks) {
                    auto [it, inserted] = blocks.try_emplace(key, std::move(pixels));
                    if (inserted) continue;
                    auto& block = it->second;
                    block.merge(pixels);
                    for (const auto& [xy, incoming] : pixels) {
                        --pixelCount;
                        result.massEntries -= incoming.mass.size();
                        auto& pixel = block.at(xy);
                        pixel.weight += incoming.weight;
                        for (const auto& [id, mass] : incoming.mass) result.massEntries += pixel.add(id, mass);
                    }
                }
            }
            part = Partial{};
        });
    }
    const auto materialize = std::chrono::steady_clock::now();
    const int k = requestedK;
    if (k <= 0 || k > 65535 || !result.observations) error("No usable factor raster in the PMTiles selection");
    size_t depth = 1;
    struct SparsePixel {
        int32_t row, col, x, y, first;
        uint32_t depth;
        double weight;
    };
    struct ProbabilityMass { int32_t factor; double mass; };
    std::ifstream sparseInput;
    if (sorter) {
        spill();
        const auto sparsePath = scratch / "sparse-raster";
        std::ofstream out(sparsePath, std::ios::binary);
        std::ifstream runs(sorter->finish(), std::ios::binary);
        sorter.reset();
        if (!out || !runs) error("Cannot open PMTiles raster scratch files");
        using Location = std::tuple<int32_t, int32_t, int32_t, int32_t>;
        std::optional<Location> current;
        Pixel pixel;
        const auto flush = [&] {
            const auto [row, col, x, y] = *current;
            const SparsePixel record{row, col, x, y, pixel.first, static_cast<uint32_t>(pixel.mass.size()), pixel.weight};
            out.write(reinterpret_cast<const char*>(&record), sizeof(record));
            for (const auto& [factor, mass] : pixel.mass) {
                const ProbabilityMass entry{factor, mass};
                out.write(reinterpret_cast<const char*>(&entry), sizeof(entry));
            }
            blocks.try_emplace({row, col});
            depth = std::max(depth, pixel.mass.size());
            ++pixelCount;
            pixel = Pixel{};
        };
        for (Entry entry; read_fixed_record(runs, entry); ) {
            const Location location{entry.row, entry.col, entry.x, entry.y};
            if (current && *current != location) flush();
            current = location;
            if (entry.factor < 0) {
                pixel.weight += entry.value;
                pixel.first = entry.first;
            } else {
                pixel.add(entry.factor, entry.value);
            }
        }
        if (current) flush();
        out.close();
        sparseInput.open(sparsePath, std::ios::binary);
        if (!out || !sparseInput) error("Cannot prepare PMTiles sparse raster");
    } else {
        for (const auto& [key, block] : blocks) {
            for (const auto& [xy, pixel] : block) depth = std::max(depth, pixel.mass.size());
        }
    }

    if (blockRaster && margin > 1) {
        std::vector<Key> occupied;
        occupied.reserve(blocks.size());
        for (const auto& entry : blocks) occupied.push_back(entry.first);
        const int32_t neighbors = std::ceil(static_cast<double>(margin) / blockWidth);
        for (const auto& [row, col] : occupied) {
            for (int32_t r = std::max(row - neighbors, block_coordinate(bounds[1]));
                 r <= std::min(row + neighbors, block_coordinate(bounds[3] - 1)); ++r) {
                for (int32_t c = std::max(col - neighbors, block_coordinate(bounds[0]));
                     c <= std::min(col + neighbors, block_coordinate(bounds[2] - 1)); ++c) {
                    blocks.try_emplace({r, c});
                    if (blocks.size() > limit / 2048) error("PMTiles raster halo exceeds memory budget");
                }
            }
        }
    }

    LoadedTileIndexData index;
    auto& header = index.header;
    header.magic = PUNKST_INDEX_MAGIC;
    header.mode = (static_cast<uint32_t>(k) << 16) | 7u;
    header.pixelResolution = static_cast<float>(resolution);
    header.tileSize = 256;
    if (!header.packKvec({static_cast<uint32_t>(depth)})) error("Cannot fit raster factor count");
    header.recordSize = (2 + depth * 2) * sizeof(int32_t);
    const bool onDisk = sparseInput.is_open() || pixelCount > limit / 4 / header.recordSize;
    const auto rasterPath = onDisk ? (scratch / "raster.bin").string() : std::string();
    std::ofstream rasterOutput;
    std::string records;
    if (onDisk) {
        rasterOutput.open(rasterPath, std::ios::binary);
        if (!rasterOutput) error("Cannot open PMTiles raster scratch output");
    } else {
        records.reserve(pixelCount * header.recordSize);
    }
    uint64_t offset = 0;
    auto append = [&](const auto& value) {
        const auto* bytes = reinterpret_cast<const char*>(&value);
        if (onDisk) rasterOutput.write(bytes, sizeof(value));
        else records.append(bytes, sizeof(value));
        offset += sizeof(value);
    };
    auto world_bound = [&](int32_t pixel, bool upper) {
        const auto value = upper ? std::ceil(pixel * resolution) : std::floor(pixel * resolution);
        if (value < INT32_MIN || value > INT32_MAX) error("PMTiles raster bound out of range");
        return static_cast<int32_t>(value);
    };
    header.xmin = world_bound(bounds[0], false);
    header.ymin = world_bound(bounds[1], false);
    header.xmax = world_bound(bounds[2], true);
    header.ymax = world_bound(bounds[3], true);
    SparsePixel sp;
    bool hasSparse = sparseInput.is_open() && read_fixed_record(sparseInput, sp);
    std::vector<std::pair<double, int32_t>> order;
    order.reserve(depth);
    Pixel sparsePixel;
    for (auto& [key, block] : blocks) {
        IndexEntryF entry(key.first, key.second);
        entry.st = offset;
        entry.n = block.size();
        entry.xmin = blockRaster ? world_bound(key.second * blockWidth, false) : header.xmin;
        entry.ymin = blockRaster ? world_bound(key.first * blockWidth, false) : header.ymin;
        entry.xmax = blockRaster ? world_bound((key.second + 1) * blockWidth, true) : header.xmax;
        entry.ymax = blockRaster ? world_bound((key.first + 1) * blockWidth, true) : header.ymax;
        const auto writePixel = [&](const Key& xy, const Pixel& pixel) {
            append(xy.first);
            append(xy.second);
            order.clear();
            for (const auto& [id, mass] : pixel.mass) order.emplace_back(-mass, id);
            std::sort(order.begin(), order.end());
            if (pixelInput && pixel.weight == 1 && pixel.first >= 0) {
                const auto first = std::find_if(order.begin(), order.end(),
                    [&](const auto& val) { return val.second == pixel.first; });
                if (first != order.end()) std::rotate(order.begin(), first, first + 1);
            }
            for (size_t i = 0; i < depth; ++i) {
                const int32_t id = i < order.size() ? order[i].second : -1;
                append(id);
            }
            for (size_t i = 0; i < depth; ++i) {
                const float probability = i < order.size() ? -order[i].first / pixel.weight : 0.0;
                append(probability);
            }
        };
        if (sparseInput.is_open()) {
            while (hasSparse && Key{sp.row, sp.col} == key) {
                sparsePixel.first = sp.first;
                sparsePixel.weight = sp.weight;
                sparsePixel.mass.clear();
                for (uint32_t i = 0; i < sp.depth; ++i) {
                    ProbabilityMass value;
                    if (!read_fixed_record(sparseInput, value)) error("Truncated PMTiles raster scratch input");
                    sparsePixel.mass.emplace_back(value.factor, value.mass);
                }
                writePixel({sp.x, sp.y}, sparsePixel);
                ++entry.n;
                hasSparse = read_fixed_record(sparseInput, sp);
            }
        } else {
            std::vector<const Block::value_type*> sorted;
            sorted.reserve(block.size());
            for (const auto& item : block) sorted.push_back(&item);
            std::sort(sorted.begin(), sorted.end(), [](const auto* a, const auto* b) {
                return a->first < b->first;
            });
            for (const auto* item : sorted) writePixel(item->first, item->second);
            block = Block{};
        }
        entry.ed = offset;
        index.entries.push_back(entry);
    }
    if (onDisk) {
        rasterOutput.close();
        if (!rasterOutput) error("Cannot write PMTiles raster scratch output");
    }
    index.globalBox = Rectangle<float>(header.xmin, header.ymin, header.xmax, header.ymax);
    std::ofstream metadata(output + ".raster_mass.tsv");
    if (!metadata) error("Cannot write PMTiles raster mass report");
    metadata << std::setprecision(15);
    metadata << "factor_id\tposterior_mass\tobservations\ttotal_count\n";
    for (const auto& [id, mass] : result.factorMass) metadata << id << '\t' << mass << '\t'
        << result.observations << '\t' << result.totalCount << '\n';
    auto raster = std::make_unique<TileOperator>(std::move(index), std::move(records), bounds, blockRaster ? blockWidth : 0, threads, rasterPath);
    raster->setMaxRamBytes(limit);
    if (std::getenv("PUNKST_REPORT_PMTILES")) {
        const auto seconds = [](auto elapsed) { return std::chrono::duration<double>(elapsed).count(); };
        notice("PMTiles raster preparation: scan and accumulation %.3fs, materialization %.3fs",
            seconds(materialize - start), seconds(std::chrono::steady_clock::now() - materialize));
    }
    return raster;
}

} // namespace pm_scan

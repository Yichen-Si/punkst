#include "weighted_tiles.hpp"
#include "pmtiles_analysis.hpp"
#include "tile_work.hpp"

#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include <fstream>
#include <iomanip>
#include <set>

namespace weighted_tiles {
namespace {
constexpr uint32_t version = 1;
constexpr uint32_t stride_marker = UINT32_MAX;

template<class T>
void put(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    if (!out) error("Cannot write weighted molecule file");
}

template<class T>
T get(std::istream& in) {
    T value{};
    if (!in.read(reinterpret_cast<char*>(&value), sizeof(value))) error("Truncated weighted molecule file");
    return value;
}

void append_varint(std::string& bytes, uint32_t value) {
    while (value >= 128) {
        bytes.push_back(static_cast<char>((value & 127) | 128));
        value >>= 7;
    }
    bytes.push_back(static_cast<char>(value));
}

uint32_t read_varint(const std::string& bytes, size_t& offset) {
    uint64_t value = 0;
    for (unsigned shift = 0; shift <= 28 && offset < bytes.size(); shift += 7) {
        const auto byte = static_cast<uint8_t>(bytes[offset++]);
        value |= static_cast<uint64_t>(byte & 127) << shift;
        if (!(byte & 128) && value <= UINT32_MAX) return static_cast<uint32_t>(value);
    }
    error("Invalid weighted molecule count varint");
    return 0;
}

uint32_t stride(const std::vector<Model>& models, bool hasZ) {
    uint64_t size = hasZ ? 16 : 12;
    for (const auto& model : models) size += 8ULL * model.width;
    if (size >= stride_marker) error("Weighted molecule record is too large");
    return static_cast<uint32_t>(size);
}

std::string footer(const std::vector<uint32_t>& counts) {
    std::string sparse(1, 1), runs(1, 2);
    uint32_t previous = 0, length = 0, weight = 0;
    for (uint64_t i = 1; i <= counts.size(); ++i) {
        const uint32_t value = counts[i - 1];
        if (value != 1) {
            append_varint(sparse, static_cast<uint32_t>(i) - previous);
            append_varint(sparse, value);
            previous = static_cast<uint32_t>(i);
        }
        if (length && value != weight) {
            append_varint(runs, length);
            append_varint(runs, weight);
            length = 0;
        }
        ++length;
        weight = value;
    }
    if (!previous) return {};
    append_varint(runs, length);
    append_varint(runs, weight);
    return sparse.size() <= runs.size() ? std::move(sparse) : std::move(runs);
}

using Next = std::function<bool(pm_scan::Point&)>;

void write(const std::string& output, int32_t tileSize, const bool& hasZ, std::vector<Model>& models,
    const Next& next) {
    namespace fs = std::filesystem;
    const fs::path bin = output + ".bin", index = output + ".index";
    if (output.empty() || output == "-" || tileSize <= 0) error("Supply a binary output prefix and positive --tile-size");
    if (fs::exists(bin) || fs::exists(index)) error("Weighted binary output already exists");
    ScopedTempDir scratch(bin.has_parent_path() ? bin.parent_path() : fs::path("."));
    struct TileSpool {
        fs::path path;
        IndexEntryF entry;
    };
    std::map<TileKey, TileSpool> tiles;
    std::map<TileKey, std::ofstream> streams;
    std::map<std::string, uint32_t> featureIds;
    std::vector<std::string> features;
    Rectangle<float> bounds;
    bounds.reset();
    pm_scan::Point p;
    while (next(p)) {
        if (p.gene.empty() || p.gene.find('\0') != std::string::npos)
            error("Weighted binary export requires a valid feature name");
        if (!std::isfinite(p.count) || p.count < 1 || p.count > UINT32_MAX || std::floor(p.count) != p.count)
            error("Weighted binary export requires a positive integer molecule count up to UINT32_MAX");
        if (p.factors.size() != models.size()) error("Inconsistent factor models in weighted export");
        const float x = p.x, y = p.y, z = p.z;
        if (!std::isfinite(x) || !std::isfinite(y) || (hasZ && !std::isfinite(z)) ||
            x <= INT32_MIN || y <= INT32_MIN || x >= INT32_MAX || y >= INT32_MAX)
            error("Coordinates outside the weighted binary index range");
        if (features.size() == UINT32_MAX && !featureIds.count(p.gene)) error("Too many weighted molecule features");
        auto [feature, inserted] = featureIds.emplace(p.gene, features.size());
        if (inserted) features.push_back(p.gene);
        TileKey key{static_cast<int32_t>(std::floor(static_cast<double>(y) / tileSize)),
                    static_cast<int32_t>(std::floor(static_cast<double>(x) / tileSize))};
        auto [tileIt, newTile] = tiles.try_emplace(key);
        auto& tile = tileIt->second;
        if (newTile) {
            tile.path = scratch.path / std::to_string(tiles.size());
            tile.entry = IndexEntryF(key.row, key.col);
        }
        auto stream = streams.find(key);
        if (stream == streams.end()) {
            if (streams.size() == 64) {
                streams.begin()->second.close();
                if (!streams.begin()->second) error("Cannot close weighted tile spool");
                streams.erase(streams.begin());
            }
            stream = streams.try_emplace(key, tile.path, std::ios::binary | std::ios::app).first;
        }
        auto& out = stream->second;
        put(out, x); put(out, y);
        if (hasZ) put(out, z);
        put(out, feature->second);
        put(out, static_cast<uint32_t>(p.count));
        for (size_t m = 0; m < models.size(); ++m) {
            put(out, static_cast<uint32_t>(p.factors[m].size()));
            for (const auto& pair : p.factors[m]) {
                if (pair.rank == 0 || pair.id < 0 || pair.id >= models[m].count ||
                    !std::isfinite(static_cast<float>(pair.probability))) error("Invalid weighted factor annotation");
                models[m].width = std::max(models[m].width, pair.rank);
                put(out, pair.rank);
                put(out, pair.id);
                put(out, static_cast<float>(pair.probability));
            }
        }
        if (tile.entry.n == UINT32_MAX) error("Too many weighted records in one index tile");
        ++tile.entry.n;
        tile.entry.extendToInclude(x, y);
        bounds.extendToInclude(x, y);
    }
    for (auto& item : streams) {
        item.second.close();
        if (!item.second) error("Cannot close weighted tile spool");
    }
    if (tiles.empty()) error("No molecule records within the selection");
    for (const auto& model : models)
        if (!model.width) error("No ranked factor annotations for model '%s'", model.name.c_str());

    const fs::path stagedBin = scratch.path / "data", stagedIndex = scratch.path / "index";
    std::ofstream data(stagedBin, std::ios::binary), idx(stagedIndex, std::ios::binary);
    IndexHeader header;
    header.magic = PUNKST_INDEX_MAGIC;
    header.mode = mode_flag | 0x41u | (hasZ ? 0x10u : 0u);
    header.recordSize = stride_marker;
    header.tileSize = tileSize;
    header.xmin = bounds.xmin; header.xmax = bounds.xmax;
    header.ymin = bounds.ymin; header.ymax = bounds.ymax;
    configureFeatureDictionaryHeader(header, features, __func__);
    put(idx, header);
    for (const auto& feature : features) {
        std::string field(header.featureNameSize, '\0');
        field.replace(0, feature.size(), feature);
        idx.write(field.data(), field.size());
    }
    put(idx, version);
    put(idx, stride(models, hasZ));
    put(idx, static_cast<uint32_t>(models.size()));
    for (const auto& model : models) {
        put(idx, static_cast<uint32_t>(model.name.size()));
        idx.write(model.name.data(), model.name.size());
        put(idx, model.count);
        put(idx, model.width);
    }
    put(idx, static_cast<uint64_t>(tiles.size()));

    std::vector<int32_t> ids;
    std::vector<float> probabilities;
    std::vector<uint32_t> weights;
    for (auto& [key, tile] : tiles) {
        tile.entry.st = data.tellp();
        std::ifstream in(tile.path, std::ios::binary);
        weights.clear();
        for (uint32_t j = 0; j < tile.entry.n; ++j) {
            put(data, get<float>(in)); put(data, get<float>(in));
            if (hasZ) put(data, get<float>(in));
            put(data, get<uint32_t>(in));
            const auto weight = get<uint32_t>(in);
            if (weight != 1 || !weights.empty()) {
                if (weights.empty()) weights.resize(j, 1);
                weights.push_back(weight);
            }
            ids.clear(); probabilities.clear();
            for (const auto& model : models) {
                const auto offset = ids.size();
                ids.resize(offset + model.width, -1);
                probabilities.resize(offset + model.width, 0);
                const auto n = get<uint32_t>(in);
                for (uint32_t k = 0; k < n; ++k) {
                    const uint32_t rank = get<uint32_t>(in);
                    ids.at(offset + rank - 1) = get<int32_t>(in);
                    probabilities.at(offset + rank - 1) = get<float>(in);
                }
            }
            data.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(ids[0]));
            data.write(reinterpret_cast<const char*>(probabilities.data()), probabilities.size() * sizeof(probabilities[0]));
        }
        const auto encoded = footer(weights);
        data.write(encoded.data(), encoded.size());
        if (!data) error("Cannot write weighted tile");
        tile.entry.ed = data.tellp();
        const auto& entry = tile.entry;
        put(idx, entry.st); put(idx, entry.ed); put(idx, entry.n);
        put(idx, entry.xmin); put(idx, entry.xmax);
        put(idx, entry.ymin); put(idx, entry.ymax);
        put(idx, entry.row); put(idx, entry.col);
        put(idx, uint32_t{0});
    }
    data.close(); idx.close();
    if (!data || !idx) error("Cannot finalize weighted binary output");
    fs::create_hard_link(stagedBin, bin);
    try {
        fs::create_hard_link(stagedIndex, index);
    } catch (...) {
        fs::remove(bin);
        throw;
    }
}

bool contains(const std::vector<pm_scan::Box>& boxes, double x, double y) {
    return boxes.empty() || std::any_of(boxes.begin(), boxes.end(), [&](const auto& box) {
        return x >= box[0] && x < box[2] && y >= box[1] && y < box[3];
    });
}

Next selection(Reader& input, const std::vector<pm_scan::Box>& boxes,
    const std::string& roi, double zmin, double zmax) {
    const auto frame = pm_scan::tissue_frame(pm_scan::json::object());
    auto regions = roi.empty() ? std::vector<pm_scan::Region>{} : pm_scan::load_regions(roi, frame);
    auto candidates = boxes;
    if (candidates.empty()) for (const auto& region : regions) candidates.push_back(region.bounds);
    input.select(candidates);
    return [&input, boxes, regions = std::move(regions), frame, zmin, zmax](pm_scan::Point& p) {
        while (input.next(p)) {
            if (!contains(boxes, p.x, p.y)) continue;
            if (std::isfinite(zmin) && !(p.z >= zmin && p.z < zmax)) continue;
            if (regions.empty() || std::any_of(regions.begin(), regions.end(), [&](const auto& region) {
                return pm_scan::region_contains(region, p.x, p.y, frame);
            })) return true;
        }
        return false;
    };
}
} // namespace

bool is_index(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream stream(path, std::ios::binary);
    IndexHeader header;
    return stream.read(reinterpret_cast<char*>(&header), sizeof(header)) &&
        header.magic == PUNKST_INDEX_MAGIC && (header.mode & mode_flag);
}

Reader::Reader(const std::string& data, const std::string& index) : data_(data, std::ios::binary) {
    std::ifstream in(index, std::ios::binary);
    const auto header = get<IndexHeader>(in);
    if (header.magic != PUNKST_INDEX_MAGIC || !(header.mode & mode_flag) || header.recordSize != stride_marker ||
        header.tileSize <= 0 || !header.featureCount || !header.featureNameSize)
        error("Invalid weighted molecule index header");
    tileSize = header.tileSize;
    hasZ = (header.mode & 0x10u) != 0;
    const auto indexSize = std::filesystem::file_size(index);
    if (static_cast<uint64_t>(header.featureCount) * header.featureNameSize > indexSize - sizeof(header))
        error("Truncated weighted feature dictionary");
    std::set<std::string> names;
    for (uint32_t j = 0; j < header.featureCount; ++j) {
        std::string name(header.featureNameSize, '\0');
        if (!in.read(name.data(), name.size())) error("Truncated weighted feature dictionary");
        const auto end = name.find('\0');
        if (!end || end == std::string::npos) error("Invalid weighted feature name");
        name.resize(end);
        if (!names.insert(name).second) error("Duplicate weighted feature name");
        features.push_back(std::move(name));
    }
    if (get<uint32_t>(in) != version) error("Unsupported weighted molecule index version");
    stride_ = get<uint32_t>(in);
    const auto modelsCount = get<uint32_t>(in);
    if (!modelsCount || modelsCount > indexSize / 12) error("Invalid weighted molecule model count");
    names.clear();
    for (uint32_t m = 0; m < modelsCount; ++m) {
        const auto length = get<uint32_t>(in);
        if (length > indexSize - static_cast<uint64_t>(in.tellg())) error("Invalid weighted model name length");
        std::string name(length, '\0');
        if (!in.read(name.data(), length)) error("Truncated weighted model metadata");
        const auto count = get<int32_t>(in);
        const auto width = get<uint32_t>(in);
        if (count <= 0 || !width || !names.insert(name).second) error("Invalid weighted model metadata");
        models.push_back({std::move(name), count, width});
    }
    if (stride_ != stride(models, hasZ)) error("Invalid weighted molecule record stride");
    const auto n = get<uint64_t>(in);
    if (!n || n > indexSize / sizeof(IndexEntryF)) error("Invalid weighted tile count");
    const auto dataSize = std::filesystem::file_size(data);
    uint64_t end = 0;
    std::optional<TileKey> previous;
    for (uint64_t j = 0; j < n; ++j) {
        auto tile = get<IndexEntryF>(in);
        const TileKey key{tile.row, tile.col};
        if ((previous && !( *previous < key)) || !tile.hasBounds() || !tile.n || tile.st != end ||
            tile.ed < tile.st || tile.ed > dataSize || uint64_t(tile.n) * stride_ > tile.ed - tile.st)
            error("Invalid weighted tile span");
        previous = key;
        end = tile.ed;
        tiles_.push_back(tile);
    }
    if (end != dataSize || in.peek() != EOF) error("Unexpected data after weighted molecule tiles");
    select({});
}

void Reader::select(const std::vector<pm_scan::Box>& boxes) {
    remaining_.reset();
    selected_.clear();
    for (size_t i = 0; i < tiles_.size(); ++i) {
        const auto& tile = tiles_[i];
        if (boxes.empty() || std::any_of(boxes.begin(), boxes.end(), [&](const auto& b) {
            return tile.xmin <= b[2] && tile.xmax >= b[0] && tile.ymin <= b[3] && tile.ymax >= b[1];
        })) selected_.push_back(i);
    }
    tile_ = 0; row_ = 0;
}

size_t Reader::model(const std::string& name) const {
    if (name.empty() && models.size() == 1) return 0;
    for (size_t m = 0; m < models.size(); ++m)
        if (!name.empty() && (models[m].name == name || (name == "<default>" && models[m].name.empty()))) return m;
    error("Select a stored model with --factor-model");
    return 0;
}

void Reader::open_tile() {
    const auto& tile = tiles_[selected_[tile_]];
    counts_.clear(); count_ = 0; runs_ = false;
    const uint64_t recordEnd = tile.st + uint64_t(tile.n) * stride_;
    if (recordEnd < tile.ed) {
        const uint64_t length = tile.ed - recordEnd;
        if (length > 1 + 10ULL * tile.n || length > SIZE_MAX) error("Invalid weighted count footer size");
        data_.seekg(recordEnd);
        std::string encoded(length, '\0');
        if (!data_.read(encoded.data(), encoded.size()) || encoded.size() <= 1 ||
            (encoded[0] != 1 && encoded[0] != 2)) error("Invalid weighted count footer");
        runs_ = encoded[0] == 2;
        uint32_t row = 0;
        for (size_t pos = 1; pos < encoded.size();) {
            const auto lengthOrDelta = read_varint(encoded, pos);
            const auto weight = read_varint(encoded, pos);
            if (!lengthOrDelta || lengthOrDelta > tile.n - row || weight < (runs_ ? 1u : 2u))
                error("Invalid weighted count footer row or count");
            row += lengthOrDelta;
            counts_.emplace_back(row, weight);
        }
        if (runs_ && row != tile.n) error("Weighted count footer has incomplete row coverage");
    }
    data_.seekg(tile.st);
}

std::vector<Reader::Range> Reader::ranges(uint32_t chunkSize) const {
    if (!chunkSize) error("Weighted molecule range size must be positive");
    std::vector<Range> result;
    for (size_t tile : selected_) {
        for (uint32_t first = 0; first < tiles_[tile].n;) {
            const auto size = std::min(chunkSize, tiles_[tile].n - first);
            result.push_back({tile, first, size});
            first += size;
        }
    }
    return result;
}

uint64_t Reader::range_memory(const Range& range) const {
    const auto& tile = tiles_.at(range.tile);
    const auto footer = tile.ed - tile.st - uint64_t(tile.n) * stride_;
    return footer + 8 * std::min(footer / 2, uint64_t(tile.n));
}

void Reader::seek(const Range& range) {
    if (range.tile >= tiles_.size() || range.first > tiles_[range.tile].n ||
        range.size > tiles_[range.tile].n - range.first) error("Invalid weighted molecule range");
    if (selected_.size() != 1 || selected_[0] != range.tile || !remaining_) {
        selected_.assign(1, range.tile);
        tile_ = 0;
        open_tile();
    }
    tile_ = 0;
    remaining_ = range.size;
    row_ = range.first;
    count_ = std::lower_bound(counts_.begin(), counts_.end(), uint64_t(row_) + 1,
        [](const auto& count, uint64_t row) { return count.first < row; }) - counts_.begin();
    data_.seekg(tiles_[range.tile].st + uint64_t(row_) * stride_);
}

bool Reader::next(pm_scan::Point& p) {
    if (remaining_ && !*remaining_) return false;
    if (tile_ == selected_.size()) return false;
    if (!row_ && !remaining_) open_tile();
    const auto& tile = tiles_[selected_[tile_]];
    p.x = get<float>(data_); p.y = get<float>(data_);
    p.z = hasZ ? get<float>(data_) : 0;
    p.hasZ = hasZ;
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) error("Invalid weighted coordinates");
    const auto feature = get<uint32_t>(data_);
    if (feature >= features.size()) error("Invalid weighted feature ID");
    p.gene = features[feature];
    ++row_;
    while (count_ < counts_.size() && counts_[count_].first < row_) ++count_;
    p.count = count_ < counts_.size() && (runs_ || counts_[count_].first == row_) ? counts_[count_].second : 1;
    p.factors.resize(models.size());
    for (size_t m = 0; m < models.size(); ++m) {
        auto& pairs = p.factors[m];
        pairs.resize(models[m].width);
        for (auto& pair : pairs) pair.id = get<int32_t>(data_);
    }
    for (size_t m = 0; m < models.size(); ++m) {
        auto& pairs = p.factors[m];
        for (size_t r = 0; r < pairs.size(); ++r) {
            auto& pair = pairs[r];
            pair.probability = get<float>(data_);
            pair.first = r == 0; pair.rank = r + 1;
            if (pair.id < -1 || pair.id >= models[m].count || !std::isfinite(pair.probability) ||
                pair.probability < 0 || (pair.id < 0 && pair.probability != 0))
                error("Invalid weighted molecule probability record");
        }
        pairs.erase(std::remove_if(pairs.begin(), pairs.end(), [](const auto& p) { return p.id < 0; }), pairs.end());
    }
    if (remaining_) --*remaining_;
    if (row_ == tile.n) { ++tile_; row_ = 0; }
    return true;
}

void export_pmtiles(pm_scan::PointOptions options, const std::string& output,
    int32_t tileSize, const std::vector<pm_scan::Box>& boxes, double zmin, double zmax) {
    options.binaryExport = true;
    pm_scan::PointSource source(options, true, true, true);
    source.select(boxes);
    std::vector<Model> models;
    std::optional<bool> observedZ;
    bool hasZ = false;
    const auto update_models = [&] {
        const auto& prefixes = source.factors();
        const auto& counts = source.factor_counts();
        if (models.empty() && !prefixes.empty()) {
            for (size_t i = 0; i < prefixes.size(); ++i) models.push_back({prefixes[i], counts[i], 0});
        }
        const auto& widths = source.rank_widths();
        for (auto& model : models) {
            const auto width = widths.find(model.name);
            if (width != widths.end()) model.width = std::max(model.width, width->second);
            const auto metadata = source.metadata().find(pm_vector::PUNKST_FACTOR_MODELS_METADATA_KEY);
            if (metadata != source.metadata().end() && metadata->is_array()) {
                for (const auto& item : *metadata) {
                    if (item.is_object() && pm_scan::normalize_factor_prefix(item.value("prefix", "")) == model.name)
                        model.width = std::max(model.width, item.value("top_k", 0u));
                }
            }
        }
    };
    write(output, tileSize, hasZ, models, [&](pm_scan::Point& p) {
        while (source.next(p)) {
            if (!contains(boxes, p.x, p.y)) continue;
            if (std::isfinite(zmin) && !p.hasZ) error("Z bounds require canonical PMTiles z coordinates");
            if (std::isfinite(zmin) && !(p.z >= zmin && p.z < zmax)) continue;
            if (observedZ && *observedZ != p.hasZ) error("Inconsistent z coordinates in PMTiles binary export");
            if (!observedZ) { observedZ = p.hasZ; hasZ = p.hasZ; }
            if (models.empty()) update_models();
            if (models.empty()) error("No ranked factor model found in PMTiles");
            return true;
        }
        update_models();
        return false;
    });
}

void extract(Reader& input, const std::string& output, const std::vector<pm_scan::Box>& boxes,
    const std::string& roi, double zmin, double zmax) {
    auto models = input.models;
    write(output, input.tileSize, input.hasZ, models, selection(input, boxes, roi, zmin, zmax));
}

void parallel_ranges(Reader& input, const std::string& data, const std::string& index,
    size_t slots, uint64_t budget, const pm_scan::PointWork& work, const pm_scan::PointCommit& commit) {
    const auto ranges = input.ranges();
    TileWorkScheduler scheduler(static_cast<int>(slots), budget);
    std::vector<std::unique_ptr<Reader>> readers(slots);
    bool warnedOversized = false;
    for (size_t start = 0; start < ranges.size(); start += slots) {
        const auto count = std::min(slots, ranges.size() - start);
        scheduler.run(count, "Weighted molecule range scan", [&](size_t j) {
            return input.range_memory(ranges[start + j]);
        }, [&](size_t j, size_t slot) {
            auto& reader = readers[slot];
            if (!reader) reader = std::make_unique<Reader>(data, index);
            reader->seek(ranges[start + j]);
            work(j, [&](const pm_scan::PointVisitor& visit) {
                pm_scan::Point point;
                while (reader->next(point)) visit(std::move(point));
            });
        }, &warnedOversized);
        for (size_t j = 0; j < count; ++j) commit(j);
    }
}

void probability_summary(Reader& input, const std::string& data, const std::string& index,
    const pm_scan::PointRegion& region, const std::string& output, int digits, int threads,
    uint64_t budget, const std::filesystem::path& scratch, bool paired,
    const std::vector<uint32_t>& keepRanks) {
    check_probability_rank_limits(keepRanks, input.models.size());
    if (paired && input.models.size() != 2) error("--prob-dot-paired requires two models");
    const bool empty = region.restricted() && region.candidates().empty();
    if (!empty) input.select(region.candidates());
    std::vector<uint32_t> offsets{0};
    for (const auto& model : input.models) {
        if (uint64_t(offsets.back()) + model.count > UINT32_MAX) error("Too many stored factors");
        offsets.push_back(offsets.back() + model.count);
    }
    TileProbabilitySums sums(offsets, threads, budget, scratch);
    const auto process = [&](Reader& reader, TileProbabilitySums::Partial& partial, pm_scan::Point& point,
                             PairedProbabilityCoverage& coverage) {
        while (reader.next(point)) {
            if (!region.contains(point.x, point.y)) continue;
            if (paired && !coverage.observe(pm_scan::has_paired_top_labels(point), point.count)) continue;
            pm_scan::accumulate_probability(point, partial, keepRanks);
            sums.submit(partial);
        }
    };
    PairedProbabilityCoverage coverage;
    if (!empty && threads <= 1) {
        pm_scan::Point point;
        TileProbabilitySums::Partial partial;
        process(input, partial, point, coverage);
        sums.submit(partial, true);
    } else if (!empty) {
        struct Worker {
            std::unique_ptr<Reader> reader;
            TileProbabilitySums::Partial partial;
            pm_scan::Point point;
            PairedProbabilityCoverage coverage;
        };
        const auto ranges = input.ranges();
        tbb::enumerable_thread_specific<Worker> workers;
        tbb::task_arena arena(threads);
        arena.execute([&] {
            tbb::parallel_for(size_t{0}, ranges.size(), [&](size_t i) {
                auto& worker = workers.local();
                if (!worker.reader) worker.reader = std::make_unique<Reader>(data, index);
                worker.reader->seek(ranges[i]);
                process(*worker.reader, worker.partial, worker.point, worker.coverage);
            });
        });
        for (auto& worker : workers) {
            coverage.merge(worker.coverage);
            sums.submit(worker.partial, true);
        }
    }
    if (paired) coverage.write(sums, output, digits);
    else sums.write(output, digits);
}

void dump(Reader& input, const std::string& output, const std::vector<pm_scan::Box>& boxes,
    const std::string& roi, double zmin, double zmax, int coordDigits, int probDigits) {
    std::ofstream file;
    if (output != "-") file.open(output + ".tsv");
    if (!file) error("Cannot open weighted TSV output");
    std::ostream& out = output == "-" ? std::cout : file;
    out << "#x\ty";
    if (input.hasZ) out << "\tz";
    out << "\tfeature\tcount";
    for (const auto& model : input.models) for (uint32_t rank = 1; rank <= model.width; ++rank) {
        const auto prefix = model.name.empty() ? "" : model.name + "_";
        out << '\t' << prefix << 'K' << rank << '\t' << prefix << 'P' << rank;
    }
    out << '\n';
    auto next = selection(input, boxes, roi, zmin, zmax);
    pm_scan::Point p;
    while (next(p)) {
        out << std::fixed << std::setprecision(coordDigits) << p.x << '\t' << p.y;
        if (input.hasZ) out << '\t' << p.z;
        out << '\t';
        if (p.gene.find_first_of("\t\r\n\"") == std::string::npos) {
            out << p.gene;
        } else {
            out << '"';
            for (const char c : p.gene) {
                if (c == '"') out << '"';
                out << c;
            }
            out << '"';
        }
        out << '\t' << static_cast<uint32_t>(p.count);
        for (size_t m = 0; m < p.factors.size(); ++m) {
            auto pair = p.factors[m].begin();
            for (uint32_t rank = 1; rank <= input.models[m].width; ++rank) {
                if (pair != p.factors[m].end() && pair->rank == rank) {
                    out << '\t' << pair->id << '\t' << std::scientific << std::setprecision(probDigits) << pair->probability;
                    ++pair;
                } else out << "\t-1\t0";
            }
        }
        out << '\n';
    }
    if (!out) error("Cannot write weighted TSV output");
}
}

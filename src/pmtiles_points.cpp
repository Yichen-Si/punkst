#include "pmtiles_points.hpp"

#include "mlt_utils.hpp"
#include "mvt_utils.hpp"
#include "tile_io.hpp"
#include "tile_work.hpp"

#include <cctype>
#include <set>
#include <string_view>

namespace pm_scan {
namespace {

// Tippecanoe's format_commandline uses single quotes and emits an embedded
// apostrophe as a double-quoted fragment between two single-quoted fragments.
std::vector<std::string> tippecanoe_arguments(std::string_view command) {
    std::vector<std::string> args;
    std::string word;
    char quote = '\0';
    bool inWord = false;
    for (char ch : command) {
        if (quote) {
            if (ch == quote) quote = '\0';
            else word.push_back(ch);
        } else if (ch == '\'' || ch == '"') {
            quote = ch;
            inWord = true;
        } else if (std::isspace(static_cast<unsigned char>(ch))) {
            if (inWord) {
                args.push_back(std::move(word));
                word.clear();
                inWord = false;
            }
        } else {
            word.push_back(ch);
            inWord = true;
        }
    }
    if (quote) return {};
    if (inWord) args.push_back(std::move(word));
    return args;
}

bool tippecanoe_no_duplication(std::string_view command) {
    // Use the documented option arities from Tippecanoe 2.55 to skip values
    // such as the title in --name --no-duplication.
    static constexpr std::string_view shortWithValue = "oenANlLszZRDdmxyTYEJjrBKkgSbCcMOtUpa";
    static constexpr std::string_view longWithValue[] = {
        "accumulate-attribute", "additional", "attribute-description", "attribute-type", "attribution",
        "base-zoom", "buffer", "clip-bounding-box", "cluster-distance", "cluster-maxzoom", "description",
        "drop-denser", "drop-rate", "exclude", "extend-zooms-if-still-dropping-maximum", "extra-detail",
        "feature-filter", "feature-filter-file", "full-detail", "gamma", "include", "layer",
        "limit-tile-feature-count", "limit-tile-feature-count-at-maximum-zoom", "low-detail",
        "maximum-tile-bytes", "maximum-tile-features", "maximum-zoom", "minimum-detail", "minimum-zoom",
        "name", "named-layer", "one-tile", "order-by", "order-descending-by", "output",
        "output-to-directory", "postfilter", "prefilter", "preserve-point-density-threshold", "prevent",
        "progress-interval", "projection", "retain-points-multiplier", "set-attribute", "simplification",
        "simplification-at-maximum-zoom", "smallest-maximum-zoom-guess", "temporary-directory",
        "tile-stats-attributes-limit", "tile-stats-sample-values-limit", "tile-stats-values-limit",
        "tiny-polygon-size", "unidecode-data", "use-attribute-for-id",
    };
    const auto args = tippecanoe_arguments(command);
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (arg == "--") break;
        if (arg == "--no-duplication") return true;
        if (arg.size() < 2 || arg[0] != '-') continue;
        if (arg[1] == '-') {
            const auto equal = arg.find('=');
            const auto name = arg.substr(2, equal == arg.npos ? arg.npos : equal - 2);
            if (equal != arg.npos) {
                if (name == "prevent" && arg.substr(equal + 1).find('D') != arg.npos) return true;
            } else if (std::find(std::begin(longWithValue), std::end(longWithValue), name)
                != std::end(longWithValue)) {
                if (++i == args.size()) return false;
                if (name == "prevent" && args[i].find('D') != std::string::npos) return true;
            }
            continue;
        }
        const auto valueOption = arg.find_first_of(shortWithValue, 1);
        if (valueOption == arg.npos) continue;
        auto value = arg.substr(valueOption + 1);
        if (value.empty()) {
            if (++i == args.size()) return false;
            value = args[i];
        }
        if (arg[valueOption] == 'p' && value.find('D') != value.npos) return true;
    }
    return false;
}

const json* property(const json& properties, const std::string& field) {
    const auto it = properties.find(field);
    return it == properties.end() ? nullptr : &*it;
}

const json* property(const json& properties, const std::string& field,
    const char* primary, const char* alternate) {
    if (!field.empty()) return property(properties, field);
    const auto* value = property(properties, primary);
    return value ? value : property(properties, alternate);
}

void collect_regions(const json& value, const Frame& frame, const std::string& field,
    std::vector<Region>& regions) {
    if (value.is_array()) {
        for (const auto& item : value) collect_regions(item, frame, field, regions);
        return;
    }
    if (!value.is_object()) return;
    if (value.contains("features")) {
        collect_regions(value.at("features"), frame, field, regions);
        return;
    }
    Paths64 paths;
    append_roi(value, frame, paths);
    if (paths.empty()) return;
    paths = Clipper2Lib::Union(paths, Clipper2Lib::FillRule::NonZero);
    if (paths.empty()) return;
    std::string id;
    if (value.contains("properties") && value["properties"].is_object()) {
        const auto& props = value["properties"];
        if (props.contains(field)) id = scalar_name(props[field]);
    }
    if (id.empty() && value.contains("id")) id = scalar_name(value["id"]);
    if (id.empty()) id = std::to_string(regions.size() + 1);
    const auto box = bounds_of(paths, frame);
    regions.push_back({std::move(id), std::move(paths), box});
}

} // namespace

void Archive::read_point_ownership() {
    const auto generator = metadata.find("generator");
    if (generator == metadata.end() || !generator->is_string()) return;
    pmpointSingleTile_ = *generator == "pmpoint build-point-pmtiles";
    const auto& writer = generator->get_ref<const std::string&>();
    constexpr std::string_view tippecanoePrefix = "tippecanoe v";
    if (header.tile_type != pmtiles::TILETYPE_MVT ||
        writer.compare(0, tippecanoePrefix.size(), tippecanoePrefix) != 0) return;
    const auto options = metadata.find("generator_options");
    if (options != metadata.end() && options->is_string()) {
        tippecanoeSingleTile_ = tippecanoe_no_duplication(options->get_ref<const std::string&>());
    }
}

void PointOptions::add_options(ParamList& params, bool withZoom) {
    params.add_option("pmtiles", "Point PMTiles input (local, HTTP(S), or public S3)", source)
        .add_option("pmtiles-layer", "Name of the point layer to analyze", layer)
        .add_option("pmtiles-feature-field", "PMTiles feature property (default: gene or feature)", gene)
        .add_option("pmtiles-count-field", "PMTiles count property (default: count or ct)", count)
        .add_option("pmtiles-factor-prefix", "Select the PMTiles factor annotation group(s)", factors)
        .add_option("pmtiles-unit-count", "Assign weight one to every point", unitCount)
        .add_option("pmtiles-roi", "Restrict PMTiles analysis to a polygon ROI file", roi);
    if (withZoom) params.add_option("pmtiles-zoom", "PMTiles input zoom (default: highest)", zoom);
}

Frame tissue_frame(const json& metadata) {
    if (metadata.value("coordinate_mode", "epsg3857") != "epsg3857") {
        error("Spatial analysis requires an EPSG:3857 PMTiles archive");
    }
    const double scale = metadata.value("coord_scale", 1.0);
    if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(world / scale)) error("Invalid PMTiles coord_scale");
    return {false, scale, std::min(1.e8, 1.e7 * scale)};
}

std::vector<Region> load_regions(const std::string& file, const Frame& frame,
    const std::string& idField) {
    std::ifstream in(file);
    if (!in) error("Cannot open ROI %s", file.c_str());
    std::vector<Region> out;
    collect_regions(json::parse(in), frame, idField, out);
    if (out.empty()) error("No valid polygons in %s", file.c_str());
    return out;
}

bool region_contains(const Region& region, double x, double y, const Frame& frame) {
    const auto& b = region.bounds;
    return x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3] &&
        inside(frame.snap(x, y), region.paths);
}

std::vector<Box> intersect_boxes(const std::vector<Box>& a, const std::vector<Box>& b) {
    std::vector<Box> result;
    for (const auto& left : a) for (const auto& right : b) {
        Box box{std::max(left[0], right[0]), std::max(left[1], right[1]),
                std::min(left[2], right[2]), std::min(left[3], right[3])};
        if (box[0] <= box[2] && box[1] <= box[3]) result.push_back(box);
    }
    return result;
}

PointRegion::PointRegion(const std::optional<Box>& rectangle, const std::string& polygonFile)
    : rectangle_(rectangle) {
    if (!polygonFile.empty()) regions_ = load_regions(polygonFile, frame_);
    for (const auto& region : regions_) candidates_.push_back(region.bounds);
    if (rectangle_) {
        if (regions_.empty()) candidates_.push_back(*rectangle_);
        else candidates_ = intersect_boxes({*rectangle_}, candidates_);
    }
}

bool PointRegion::contains(double x, double y) const {
    if (rectangle_) {
        const auto& b = *rectangle_;
        if (!(x >= b[0] && x < b[2] && y >= b[1] && y < b[3])) return false;
    }
    return regions_.empty() || std::any_of(regions_.begin(), regions_.end(), [&](const auto& region) {
        return region_contains(region, x, y, frame_);
    });
}

bool PointRegion::intersects(const IndexEntryF& block) const {
    if (!restricted()) return true;
    if (candidates_.empty()) return false;
    if (block.xmin > block.xmax || block.ymin > block.ymax) return true;
    return std::any_of(candidates_.begin(), candidates_.end(), [&](const auto& b) {
        return b[0] <= block.xmax && b[2] >= block.xmin && b[1] <= block.ymax && b[3] >= block.ymin;
    });
}

RegionIndex::RegionIndex(const std::vector<Region>& regions) : regions_(regions), ids_(regions.size()) {
    for (size_t i = 0; i < ids_.size(); ++i) ids_[i] = i;
    if (!ids_.empty()) build(0, ids_.size());
}

size_t RegionIndex::build(size_t begin, size_t end) {
    Box bounds = regions_[ids_[begin]].bounds;
    for (size_t i = begin + 1; i < end; ++i) {
        const auto& b = regions_[ids_[i]].bounds;
        bounds[0] = std::min(bounds[0], b[0]);
        bounds[1] = std::min(bounds[1], b[1]);
        bounds[2] = std::max(bounds[2], b[2]);
        bounds[3] = std::max(bounds[3], b[3]);
    }
    const auto node = nodes_.size();
    nodes_.push_back({bounds, begin, end});
    if (end - begin > 8) {
        const size_t axis = (bounds[2] - bounds[0] < bounds[3] - bounds[1]) ? 1 : 0;
        const auto middle = begin + (end - begin) / 2;
        std::nth_element(ids_.begin() + begin, ids_.begin() + middle, ids_.begin() + end,
            [&](size_t a, size_t b) {
                const auto& left = regions_[a].bounds;
                const auto& right = regions_[b].bounds;
                return left[axis] + left[axis + 2] < right[axis] + right[axis + 2];
            });
        nodes_[node].left = build(begin, middle);
        nodes_[node].right = build(middle, end);
    }
    return node;
}

void RegionIndex::find(double x, double y, const Frame& frame, std::vector<size_t>& matches) const {
    matches.clear();
    if (!nodes_.empty()) find_in(0, x, y, frame, matches);
}

void RegionIndex::find_in(size_t node, double x, double y, const Frame& frame,
    std::vector<size_t>& matches) const {
    const auto& part = nodes_[node];
    const auto& b = part.bounds;
    if (x < b[0] || x > b[2] || y < b[1] || y > b[3]) return;
    if (part.left) {
        find_in(part.left, x, y, frame, matches);
        find_in(part.right, x, y, frame, matches);
    } else {
        for (size_t i = part.begin; i < part.end; ++i) {
            const auto id = ids_[i];
            if (region_contains(regions_[id], x, y, frame)) matches.push_back(id);
        }
    }
}

std::string scalar_name(const json& value) {
    if (value.is_string()) return value.get<std::string>();
    if (value.is_number_integer()) return value.dump();
    return {};
}

std::optional<double> decode_count(const json& properties, const PointOptions& options, bool required) {
    if (options.unitCount) return 1;
    const auto* value = property(properties, options.count, "count", "ct");
    if (!options.count.empty() && (!value || value->is_null()))
        error("PMTiles point lacks the count property '%s' selected with --pmtiles-count-field", options.count.c_str());
    if (!value) {
        if (required) error("PMTiles point lacks a count property; use --pmtiles-unit-count for unit weights");
        return 1;
    }
    double count;
    if (value->is_number()) count = value->get<double>();
    else if (!value->is_string() || !str2num<double>(value->get_ref<const std::string&>(), count)) return {};
    if (!(count > 0) || !std::isfinite(count)) return {};
    return count;
}

std::vector<FactorPair> decode_factors(const json& properties, const std::string& prefix) {
    const auto base = prefix.empty() ? std::string() : prefix.back() == '_' ? prefix : prefix + "_";
    std::vector<std::pair<uint32_t, FactorPair>> ranked;
    const auto& attrs = properties.get_ref<const json::object_t&>();
    for (const char key : {'K', 'k'}) {
        const auto start = base + key;
        for (auto it = attrs.lower_bound(start); it != attrs.end() &&
            it->first.compare(0, start.size(), start) == 0; ++it) {
            const auto suffix = it->first.substr(start.size());
            uint32_t rank;
            if (!str2uint32(suffix, rank) || rank == 0) continue;
            int32_t id;
            if (it->second.is_number_unsigned()) {
                const auto value = it->second.get<uint64_t>();
                if (value > INT32_MAX) continue;
                id = static_cast<int32_t>(value);
            } else if (it->second.is_number_integer()) {
                const auto value = it->second.get<int64_t>();
                if (value < 0 || value > INT32_MAX) continue;
                id = static_cast<int32_t>(value);
            } else if (!it->second.is_string() ||
                !str2int32(it->second.get_ref<const std::string&>(), id) || id < 0) continue;
            const auto* p = property(properties, base + "P" + suffix);
            if (!p) p = property(properties, base + "p" + suffix);
            double probability = rank == 1 ? 1.0 : 0.0;
            if (p && !p->is_null()) {
                if (p->is_number()) probability = p->get<double>();
                else if (!p->is_string() || !str2num<double>(p->get_ref<const std::string&>(), probability)) continue;
            }
            if (!std::isfinite(probability) || probability < 0.0) continue;
            ranked.emplace_back(rank, FactorPair{id, probability, rank == 1, rank});
        }
    }
    std::vector<FactorPair> out;
    out.reserve(ranked.size());
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    uint32_t lastRank = 0;
    for (const auto& [rank, pair] : ranked) {
        if (rank != lastRank) out.push_back(pair);
        lastRank = rank;
    }
    return out;
}

std::string normalize_factor_prefix(std::string prefix) {
    while (!prefix.empty() && prefix.back() == '_') prefix.pop_back();
    return prefix;
}

std::map<std::string, int32_t> factor_model_sizes(const json& metadata) {
    std::map<std::string, int32_t> sizes;
    const auto count = [](const json& value) -> int32_t {
        if (!value.is_number_integer()) return 0;
        const auto k = value.get<double>();
        return k > 0 && k <= INT32_MAX ? static_cast<int32_t>(k) : 0;
    };
    const auto models = metadata.value(pm_vector::PUNKST_FACTOR_MODELS_METADATA_KEY, json::array());
    for (const auto& model : models) {
        if (!model.is_object() || !model.contains("K")) continue;
        const auto k = count(model["K"]);
        if (k > 0) sizes.emplace(normalize_factor_prefix(model.value("prefix", "")), k);
    }
    if (sizes.empty() && metadata.contains("K")) {
        const auto k = count(metadata["K"]);
        if (k > 0) sizes.emplace("", k);
    }
    return sizes;
}

std::string resolve_factor_prefix(const std::set<std::string>& candidates, const std::string& requested) {
    if (candidates.empty()) return requested;
    if (!requested.empty() && candidates.count(requested)) return requested;
    if (requested.empty() && candidates.size() == 1) return *candidates.begin();
    std::string list;
    for (const auto& prefix : candidates) {
        if (!list.empty()) list += ", ";
        list += prefix.empty() ? "<default>" : prefix;
    }
    if (!requested.empty()) error("Unknown PMTiles factor prefix '%s'; available prefixes: %s",
        requested.c_str(), list.c_str());
    error("Multiple PMTiles factor groups; use --pmtiles-factor-prefix. Available prefixes: %s", list.c_str());
    return {};
}

PointSource::PointSource(const PointOptions& options, bool requireGene, bool requireCount,
    bool requireFactors, bool keepProperties)
    : options_(options), archive_(options.source), frame_(tissue_frame(archive_.metadata)),
      zoom_(options.zoom < 0 ? archive_.header.max_zoom : options.zoom),
      requireGene_(requireGene), requireCount_(requireCount), requireFactors_(requireFactors),
      keepProperties_(keepProperties), layer_(options.layer), factors_(options.factors),
      factorsResolved_(!options.factors.empty()) {
    if (options.unitCount && !options.count.empty())
        error("--pmtiles-count-field and --pmtiles-unit-count are mutually exclusive");
    if (options.zoom > 31 || options.zoom < -1 || !archive_.has_zoom(zoom_)) {
        error("Requested PMTiles zoom is unavailable");
    }
    if (requireFactors_) {
        std::set<std::string> prefixes;
        for (auto& prefix : factors_) {
            prefix = normalize_factor_prefix(prefix);
            if (!prefixes.insert(prefix).second) error("Duplicate PMTiles factor prefix");
        }
        const auto layers = archive_.metadata.value("vector_layers", json::array());
        for (const auto& layer : layers) {
            if ((!layer_.empty() && layer.value("id", "") != layer_) ||
                (layer_.empty() && layers.size() != 1)) continue;
            const auto fields = layer.value("fields", json::object());
            std::set<std::string> declared;
            for (auto it = fields.begin(); it != fields.end(); ++it) {
                auto name = parseFactorTsvColumnName(it.key());
                if (name.ok && name.isK) {
                    declared.insert(normalize_factor_prefix(name.prefix));
                }
            }
            if (declared.empty()) continue;
            if (factors_.empty()) {
                factors_.push_back(resolve_factor_prefix(declared, ""));
                factorsResolved_ = true;
            }
            for (const auto& prefix : factors_) {
                if (!declared.count(prefix)) error("Unknown PMTiles factor prefix '%s'", prefix.c_str());
            }
        }
        const auto models = factor_model_sizes(archive_.metadata);
        const bool singleCount = models.size() == 1 && models.count("") &&
            !archive_.metadata.contains(pm_vector::PUNKST_FACTOR_MODELS_METADATA_KEY);
        if (options_.factors.empty() && !models.empty() && !singleCount) {
            std::set<std::string> names;
            for (const auto& [name, k] : models) names.insert(name);
            const auto model = resolve_factor_prefix(names, factors_.empty() ? "" : factors_.front());
            if (factors_.empty()) factors_.push_back(model);
            factorsResolved_ = true;
        }
        if (options_.binaryExport && options_.factorCounts.empty()) {
            if (singleCount && factors_.size() > 1) error("Supply --K for each selected PMTiles model");
            if (factors_.empty() && singleCount) options_.factorCounts.push_back(models.begin()->second);
            for (const auto& prefix : factors_) {
                const auto model = models.find(prefix);
                if (model == models.end() && !singleCount) error("Supply --K for PMTiles model '%s'", prefix.c_str());
                options_.factorCounts.push_back(singleCount ? models.begin()->second : model->second);
            }
        }
        if (options_.factorCounts.empty() || std::any_of(options_.factorCounts.begin(), options_.factorCounts.end(),
            [](int32_t count) { return count <= 0; })) error("Supply a positive --K for each PMTiles model");
        if (options_.factorCounts.size() != std::max<size_t>(1, factors_.size())) {
            error("--K must provide one count per selected PMTiles factor prefix");
        }
        if (singleCount && options_.factorCounts.size() == 1 && models.begin()->second != options_.factorCounts[0]) {
            error("PMTiles model has a factor count conflicting with --K");
        }
        for (size_t i = 0; i < factors_.size(); ++i) {
            const auto model = models.find(factors_[i]);
            if (model != models.end() && model->second != options_.factorCounts[i]) {
                error("PMTiles model '%s' has a factor count conflicting with --K", factors_[i].c_str());
            }
        }
    }
    if (!options_.roi.empty()) regions_ = load_regions(options_.roi, frame_);
}

void PointSource::select(const std::vector<Box>& boxes, double halo) {
    pointRegion_ = nullptr;
    if (options_.binaryExport) exportBoxes_ = boxes;
    tiles_.clear();
    tile_ = row_ = 0;
    batch_.clear();
    std::vector<Box> query = boxes;
    if (!regions_.empty()) {
        query.clear();
        for (const auto& region : regions_) {
            if (boxes.empty()) query.push_back(region.bounds);
            for (const auto& b : boxes) {
                Box clipped{std::max(b[0], region.bounds[0]), std::max(b[1], region.bounds[1]),
                    std::min(b[2], region.bounds[2]), std::min(b[3], region.bounds[3])};
                if (clipped[0] <= clipped[2] && clipped[1] <= clipped[3]) query.push_back(clipped);
            }
        }
        if (query.empty()) return;
    }
    if (query.empty()) {
        tiles_ = archive_.tiles(zoom_, Archive::world_tiles(zoom_));
    } else {
        std::set<std::pair<uint32_t, uint32_t>> seen;
        for (const auto& box : query) {
            for (const auto& tile : archive_.tiles(zoom_, frame_.tiles(box, zoom_, halo, 0,
                archive_.rounds_home_points_to_edge(zoom_)))) {
                if (seen.emplace(tile.x, tile.y).second) tiles_.push_back(tile);
            }
        }
    }
    Archive::sort_payloads(tiles_);
}

void PointSource::select_region(const PointRegion& region) {
    if (region.restricted() && region.candidates().empty()) {
        tiles_.clear();
        tile_ = row_ = 0;
        batch_.clear();
    } else {
        select(region.candidates());
    }
    pointRegion_ = region.restricted() ? &region : nullptr;
}

bool PointSource::next(Point& point) {
    while (row_ == batch_.size() && tile_ < tiles_.size()) decode_batch();
    if (row_ == batch_.size()) return false;
    point = std::move(batch_[row_++]);
    return true;
}

void PointSource::cache_tiles(size_t bytes) {
    archive_.cache_tiles(bytes / 2);
    cacheLimit_ = bytes / 2;
}

PointSource::~PointSource() {
    if (archive_.profiling()) {
        notice(parallelProfile_ ? "PMTiles parallel decoding and accumulation: %.3fs"
                               : "PMTiles point decoding and selection: %.3fs", decodeSeconds_);
    }
}

void PointSource::decode_tile(const Tile& tile, const std::string& raw, DecodeState& state,
    const PointVisitor& visit, std::map<std::string, uint32_t>* rankWidths) const {
    const bool includeUpperEdge = archive_.rounds_home_points_to_edge(zoom_);
    const auto decoder = archive_.header.tile_type == pmtiles::TILETYPE_MVT
        ? mvt_pmtiles::visit_features : mlt_pmtiles::visit_features;
    const auto includeProperty = [&](const std::string& field) {
        if (options_.binaryExport && field == "z") return true;
        if (keepProperties_) return true;
        if (requireGene_ && (options_.gene.empty() ? field == "gene" || field == "feature" : field == options_.gene)) return true;
        if (options_.count.empty() ? field == "count" || field == "ct" : field == options_.count) return true;
        if (!requireFactors_) return false;
        auto name = parseFactorTsvColumnName(field);
        if (!name.ok) return false;
        const auto prefix = normalize_factor_prefix(name.prefix);
        if (rankWidths) (*rankWidths)[prefix] = std::max((*rankWidths)[prefix], name.idx);
        if (options_.factors.empty()) return true;
        return std::find(state.factors.begin(), state.factors.end(), prefix) != state.factors.end();
    };
    decoder(raw, [&](const std::string& layer, uint32_t extent, pm_vector::VectorFeature&& feature) {
        if (feature.points.empty() || (!options_.layer.empty() && layer != options_.layer)) return;
        const auto* gene = property(feature.properties, options_.gene, "gene", "feature");
        if (requireGene_ && !gene && !options_.binaryExport) return;
        std::optional<Point> decoded;
        for (const auto& location : feature.points) {
            if (!home_point(extent, location, includeUpperEdge)) continue;
            const auto [x, y] = frame_.decode(tile, extent, location);
            if (pointRegion_ && !pointRegion_->contains(x, y)) continue;
            if (!exportBoxes_.empty() && std::none_of(exportBoxes_.begin(), exportBoxes_.end(), [&](const Box& b) {
                return x >= b[0] && x < b[2] && y >= b[1] && y < b[3];
            })) continue;
            if (!regions_.empty() && std::none_of(regions_.begin(), regions_.end(), [&](const Region& region) {
                return region_contains(region, x, y, frame_);
            })) continue;
            if (!decoded) {
                if (state.layer.empty()) state.layer = layer;
                if (layer != state.layer) error("Multiple PMTiles point layers; select one with --pmtiles-layer");
                if (requireFactors_ && options_.factors.empty()) {
                    std::set<std::string> prefixes;
                    for (auto it = feature.properties.begin(); it != feature.properties.end(); ++it) {
                        auto name = parseFactorTsvColumnName(it.key());
                        if (name.ok && name.isK) {
                            prefixes.insert(normalize_factor_prefix(name.prefix));
                        }
                    }
                    if (prefixes.size() > 1 || (!prefixes.empty() && state.factorsResolved && *prefixes.begin() != state.factors.front())) {
                        error("Multiple PMTiles factor groups; use --pmtiles-factor-prefix");
                    }
                    if (!prefixes.empty()) {
                        state.factors.assign(prefixes.begin(), prefixes.end());
                        state.factorsResolved = true;
                    }
                }
                const auto count = decode_count(feature.properties, options_, requireCount_);
                if (options_.binaryExport && (!count || !gene)) error("Binary export requires valid counts and feature names");
                if (!count) return;
                Point& p = decoded.emplace();
                p.count = *count;
                if (options_.binaryExport) {
                    const auto* z = property(feature.properties, "z");
                    if (z) {
                        if (!z->is_number()) error("Binary export requires numeric z coordinates");
                        p.hasZ = true;
                        p.z = z->get<double>();
                    }
                }
                p.tileX = tile.x;
                p.tileY = tile.y;
                if (gene) p.gene = scalar_name(*gene);
                if (requireFactors_) for (size_t i = 0; i < state.factors.size(); ++i) {
                    auto pairs = decode_factors(feature.properties, state.factors[i]);
                    for (const auto& pair : pairs) {
                        if (pair.id >= options_.factorCounts[i]) error("PMTiles factor ID %d exceeds --K %d",
                            pair.id, options_.factorCounts[i]);
                    }
                    p.factors.push_back(std::move(pairs));
                }
                if (keepProperties_) p.properties = std::move(feature.properties);
            }
            decoded->x = x;
            decoded->y = y;
            if (feature.points.size() == 1) visit(std::move(*decoded));
            else visit(Point(*decoded));
        }
    }, includeProperty);
}

void PointSource::parallel_tiles(size_t slots, uint64_t budget, const PointWork& work, const PointCommit& commit) {
    if (!slots || slots > INT32_MAX) error("Invalid PMTiles worker count");
    parallelProfile_ = true;
    double mergeSeconds = 0;
    struct Payload {
        Tile tile;
        std::string raw;
        DecodeState state;
    };
    std::vector<Payload> batch;
    TileWorkScheduler scheduler(static_cast<int>(slots), budget);
    bool warnedOversized = false;
    const size_t target = options_.decodedBatchTarget;
    for (size_t i = 0; i < tiles_.size();) {
        size_t bytes = 0;
        batch.clear();
        const auto full = [&] { return batch.size() >= slots || bytes >= target; };
        while (i < tiles_.size() && !full()) {
            i = archive_.payload_batch(tiles_, i, [&](const Tile& tile, const std::string& raw) {
                batch.push_back({tile, raw, {layer_, factors_, factorsResolved_}});
                bytes += raw.size();
            }, full);
        }
        const auto start = std::chrono::steady_clock::now();
        scheduler.run(batch.size(), "PMTiles point decoding and accumulation", [&](size_t j) {
            return tile_memory_bytes(8.L * batch[j].raw.size());
        }, [&](size_t j, size_t) {
            auto& payload = batch[j];
            work(j, [&](const PointVisitor& visit) {
                decode_tile(payload.tile, payload.raw, payload.state, visit, nullptr);
            });
        }, &warnedOversized);
        decodeSeconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        for (size_t j = 0; j < batch.size(); ++j) {
            const auto& state = batch[j].state;
            if (!state.layer.empty()) {
                if (!layer_.empty() && state.layer != layer_) error("Multiple PMTiles point layers; select one with --pmtiles-layer");
                layer_ = state.layer;
            }
            if (state.factorsResolved) {
                if (factorsResolved_ && state.factors != factors_)
                    error("Multiple PMTiles factor groups; use --pmtiles-factor-prefix");
                factors_ = state.factors;
                factorsResolved_ = true;
            }
        }
        const auto mergeStart = std::chrono::steady_clock::now();
        for (size_t j = 0; j < batch.size(); ++j) commit(j);
        mergeSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - mergeStart).count();
    }
    if (archive_.profiling()) notice("PMTiles partial merge: %.3fs", mergeSeconds);
}

void PointSource::decode_batch() {
    batch_.clear();
    row_ = 0;
    size_t decodedBytes = 0;
    tile_ = archive_.payload_batch(tiles_, tile_, [&](const Tile& tile, const std::string& raw) {
        const auto key = std::make_pair(tile.x, tile.y);
        const auto found = cache_.find(key);
        if (found != cache_.end()) {
            const auto& points = found->second.points;
            batch_.insert(batch_.end(), points.begin(), points.end());
            decodedBytes += found->second.bytes;
            return;
        }
        const auto firstRow = batch_.size();
        const auto start = archive_.profiling() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        DecodeState state{layer_, factors_, factorsResolved_};
        decode_tile(tile, raw, state, [&](Point&& point) { batch_.push_back(std::move(point)); },
            options_.binaryExport ? &rankWidths_ : nullptr);
        layer_ = std::move(state.layer);
        factors_ = std::move(state.factors);
        factorsResolved_ = state.factorsResolved;
        if (archive_.profiling()) decodeSeconds_ += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
        size_t bytes = 128;
        for (size_t i = firstRow; i < batch_.size(); ++i) {
            const auto& point = batch_[i];
            bytes += sizeof(Point) + point.gene.size() + point.properties.size() * 96;
            for (const auto& group : point.factors) bytes += sizeof(group) + group.capacity() * sizeof(FactorPair);
        }
        decodedBytes += bytes;
        if (!cacheLimit_ || bytes > cacheLimit_) return;
        while (cachedBytes_ > cacheLimit_ - bytes) {
            const auto oldest = cache_.find(cacheOrder_.front());
            cachedBytes_ -= oldest->second.bytes;
            cache_.erase(oldest);
            cacheOrder_.pop_front();
        }
        cache_.emplace(key, DecodedTile{bytes, {batch_.begin() + firstRow, batch_.end()}});
        cacheOrder_.push_back(key);
        cachedBytes_ += bytes;
    }, [&] { return decodedBytes >= options_.decodedBatchTarget; });
}

void PointSource::reorder_tiles(const std::vector<size_t>& order) {
    std::vector<Tile> sorted;
    sorted.reserve(order.size());
    for (auto i : order) sorted.push_back(tiles_.at(i));
    tiles_ = std::move(sorted);
}

std::vector<std::pair<Tile, Box>> PointSource::windows() const {
    std::vector<std::pair<Tile, Box>> result;
    result.reserve(tiles_.size());
    for (const auto& tile : tiles_) {
        const auto [xmin, ymax] = frame_.decode(tile, 256, {0, 0});
        const auto [xmax, ymin] = frame_.decode(tile, 256, {256, 256});
        result.emplace_back(tile, Box{xmin, ymin, xmax, ymax});
    }
    return result;
}

Box PointSource::bounds() const {
    auto from_header = [&](int32_t lon, int32_t lat) {
        const Frame lonlat{true, 1, 1};
        const auto [x, y] = lonlat.world_at(lon / 1.e7, lat / 1.e7);
        return frame_.from_world(x, y);
    };
    const auto [xmin, ymin] = from_header(archive_.header.min_lon_e7, archive_.header.min_lat_e7);
    const auto [xmax, ymax] = from_header(archive_.header.max_lon_e7, archive_.header.max_lat_e7);
    return {xmin, ymin, xmax, ymax};
}

} // namespace pm_scan

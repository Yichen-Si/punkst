#include "pmtiles_export.hpp"

#include "clipper2/clipper.h"
#include "mlt_utils.hpp"
#include "mvt_utils.hpp"
#include "pmtiles_utils.hpp"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>
#include <tuple>
#include <system_error>
#include <unistd.h>

namespace pm_export {
namespace {

using nlohmann::json;
using namespace Clipper2Lib;
using Tile = pmtiles::entry_zxy;
using Box = std::array<double, 4>;
using TileBox = std::array<int64_t, 4>;
constexpr double world = 20037508.3428;
constexpr double maxLatitude = 85.0511287798066;
constexpr double pi = 3.14159265358979323846;

bool overlaps(const TileBox& a, const TileBox& b) {
    return a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
}

bool contains(const TileBox& a, const TileBox& b) {
    return a[0] <= b[0] && a[1] <= b[1] && a[2] >= b[2] && a[3] >= b[3];
}

uint64_t zoom_base(unsigned zoom) {
    return zoom == 32 ? UINT64_MAX / 3 : ((uint64_t{1} << (2 * zoom)) - 1) / 3;
}

std::string decompress(std::string data, uint8_t compression) {
    if (compression == pmtiles::COMPRESSION_NONE) return data;
    if (compression == pmtiles::COMPRESSION_GZIP) return pm_core::gzip_decompress(data);
    error("Unsupported PMTiles compression %u", static_cast<unsigned>(compression));
    return {};
}

// Walk the intersection of a directory's Hilbert interval and a tile rectangle.
template<class Visitor>
bool visit_blocks(const TileBox& box, uint64_t first, uint64_t end,
    uint64_t block, uint64_t count, const Visitor& visit) {
    if (block >= end || block + count <= first) return false;
    const auto anchor = pmtiles::tileid_to_zxy(block);
    const auto side = static_cast<int64_t>(std::sqrt(static_cast<double>(count)));
    const int64_t x = (anchor.x / side) * side;
    const int64_t y = (anchor.y / side) * side;
    const TileBox bounds{x, y, x + side - 1, y + side - 1};
    if (!overlaps(bounds, box)) return false;
    if (contains(box, bounds)) {
        return visit(std::max(first, block), std::min(end, block + count));
    }
    for (uint64_t child = block; child < block + count; child += count / 4) {
        if (visit_blocks(box, first, end, child, count / 4, visit)) return true;
    }
    return false;
}

class Archive {
public:
    explicit Archive(const std::string& source) : reader_(flexio::FlexReaderFactory::create_reader(source)) {
        if (!reader_ || !reader_->is_open()) error("Cannot open PMTiles: %s", flexio::last_error().c_str());
        header = pmtiles::deserialize_header(read(0, 127));
        if (header.min_zoom > header.max_zoom || header.max_zoom > 31) error("Invalid PMTiles zoom bounds");
        if (header.tile_type != pmtiles::TILETYPE_MVT && header.tile_type != pmtiles::TILETYPE_MLT) {
            error("Generic export requires vector MVT or MLT PMTiles");
        }
        root_ = directory(header.root_dir_offset, header.root_dir_bytes);
        if (header.json_metadata_bytes) {
            metadata = json::parse(decompress(read(header.json_metadata_offset, header.json_metadata_bytes),
                header.internal_compression));
            if (!metadata.is_object()) error("PMTiles metadata must be a JSON object");
        }
    }

    std::vector<Tile> tiles(uint8_t zoom, const TileBox& box) {
        std::vector<Tile> out;
        collect(root_, zoom, box, &out, 0);
        return out;
    }

    bool has_zoom(uint8_t zoom) {
        return collect(root_, zoom, world_tiles(zoom), nullptr, 0);
    }

    template<class Visitor>
    void payloads(std::vector<Tile>& tiles, const Visitor& visit) {
        std::sort(tiles.begin(), tiles.end(), [](const auto& a, const auto& b) {
            return std::tie(a.offset, a.length, a.x, a.y) < std::tie(b.offset, b.length, b.x, b.y);
        });
        for (size_t i = 0; i < tiles.size();) {
            const auto start = tiles[i].offset;
            auto end = start + tiles[i].length;
            size_t j = i + 1;
            while (j < tiles.size() && tiles[j].offset <= end &&
                tiles[j].offset + tiles[j].length - start <= 8 * 1024 * 1024) {
                end = std::max(end, tiles[j].offset + tiles[j].length);
                ++j;
            }
            const auto batch = read(start, end - start);
            std::string raw;
            for (size_t k = i; k < j; ++k) {
                const auto& tile = tiles[k];
                if (k == i || tile.offset != tiles[k - 1].offset || tile.length != tiles[k - 1].length) {
                    raw = decompress(batch.substr(tile.offset - start, tile.length), header.tile_compression);
                }
                visit(tile, raw);
            }
            i = j;
        }
    }

    static TileBox world_tiles(uint8_t zoom) {
        const int64_t last = (int64_t{1} << zoom) - 1;
        return {0, 0, last, last};
    }

    pmtiles::headerv3 header{};
    json metadata = json::object();

private:
    std::string read(uint64_t offset, uint64_t length) const {
        const auto size = reader_->size_hint();
        if (length > SIZE_MAX || length > UINT64_MAX - offset ||
            (size && offset + length > size)) error("PMTiles range outside archive");
        std::string data;
        if (!reader_->read_at(offset, length, data) || data.size() != length) {
            error("PMTiles range read failed at %llu: %s",
                static_cast<unsigned long long>(offset), flexio::last_error().c_str());
        }
        return data;
    }

    std::vector<pmtiles::entryv3> directory(uint64_t offset, uint64_t length) const {
        return pmtiles::deserialize_directory(decompress(read(offset, length), header.internal_compression));
    }

    bool collect(const std::vector<pmtiles::entryv3>& entries, uint8_t zoom,
        const TileBox& box, std::vector<Tile>* out, unsigned depth) {
        if (depth > 4) error("PMTiles directory nesting exceeds supported depth");
        const auto base = zoom_base(zoom);
        const auto limit = zoom_base(zoom + 1);
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (e.tile_id >= limit) break;
            if (!e.length) error("Empty PMTiles directory entry");
            if (e.run_length) {
                if (e.run_length > UINT64_MAX - e.tile_id) error("Invalid PMTiles tile run");
                const auto end = e.tile_id + e.run_length;
                if (end <= base) continue;
                if (e.offset > header.tile_data_bytes || e.length > header.tile_data_bytes - e.offset ||
                    e.offset > UINT64_MAX - header.tile_data_offset ||
                    e.length > UINT64_MAX - header.tile_data_offset - e.offset) {
                    error("PMTiles tile points outside the tile data section");
                }
                if (visit_blocks(box, std::max(e.tile_id, base), std::min(end, limit),
                    base, limit - base, [&](uint64_t first, uint64_t last) {
                        if (!out) return true;
                        for (auto id = first; id < last; ++id) {
                            const auto tile = pmtiles::tileid_to_zxy(id);
                            out->emplace_back(zoom, tile.x, tile.y, header.tile_data_offset + e.offset, e.length);
                        }
                        return false;
                    })) return true;
                continue;
            }
            const auto end = i + 1 < entries.size() ? entries[i + 1].tile_id : limit;
            if (end <= base || !visit_blocks(box, std::max(e.tile_id, base),
                std::min(end, limit), base, limit - base, [](uint64_t, uint64_t) { return true; })) continue;
            if (e.offset > header.leaf_dirs_bytes || e.length > header.leaf_dirs_bytes - e.offset ||
                e.offset > UINT64_MAX - header.leaf_dirs_offset) error("Invalid PMTiles leaf directory range");
            const auto key = std::make_pair(e.offset, e.length);
            auto it = leaves_.find(key);
            if (it == leaves_.end()) {
                it = leaves_.emplace(key, directory(header.leaf_dirs_offset + e.offset, e.length)).first;
            }
            if (collect(it->second, zoom, box, out, depth + 1)) return true;
        }
        return false;
    }

    std::unique_ptr<flexio::FlexReader> reader_;
    std::vector<pmtiles::entryv3> root_;
    std::map<std::pair<uint64_t, uint32_t>, std::vector<pmtiles::entryv3>> leaves_;
};

struct Frame {
    bool lonlat;
    double coordScale;
    double precision;

    std::pair<double, double> from_world(double x, double y) const {
        if (!lonlat) return {x / coordScale, y / coordScale};
        double lon, lat;
        pm_core::epsg3857_to_wgs84(x, y, lon, lat);
        return {lon, lat};
    }

    std::pair<double, double> world_at(double x, double y) const {
        if (!lonlat) return {x * coordScale, y * coordScale};
        return {x * world / 180.0, 6378137.0 * std::asinh(std::tan(
            std::clamp(y, -maxLatitude, maxLatitude) * pi / 180.0))};
    }

    Point64 snap(double x, double y) const {
        constexpr double limit = 1.e15;
        if (!std::isfinite(x) || !std::isfinite(y) ||
            std::abs(x * precision) > limit || std::abs(y * precision) > limit) {
            error("Coordinate outside supported polygon precision range");
        }
        return {std::llround(x * precision), std::llround(y * precision)};
    }

    std::pair<double, double> decode(const Tile& tile, uint32_t extent, const pm_vector::LocalPoint& point) const {
        double x, y;
        pm_core::tilecoord_to_epsg3857(tile.x, tile.y, point.first * (256.0 / extent),
            point.second * (256.0 / extent), tile.z, x, y);
        return from_world(x, y);
    }

    TileBox tiles(const Box& box, uint8_t zoom, double distance, double minimumTiles) const {
        const auto [left, bottom] = world_at(box[0], box[1]);
        const auto [right, top] = world_at(box[2], box[3]);
        const double width = std::ldexp(2 * world, -zoom);
        const auto limit = Archive::world_tiles(zoom)[2];
        auto index = [&](double value) {
            return static_cast<int64_t>(std::clamp(std::floor(value), 0.0, static_cast<double>(limit)));
        };
        double west = minimumTiles, east = minimumTiles, north = minimumTiles, south = minimumTiles;
        if (!std::isnan(distance) && distance > 0) {
            const auto [l, b] = world_at(box[0] - distance, box[1] - distance);
            const auto [r, t] = world_at(box[2] + distance, box[3] + distance);
            west = std::max(west, std::ceil((left - l) / width));
            east = std::max(east, std::ceil((r - right) / width));
            north = std::max(north, std::ceil((t - top) / width));
            south = std::max(south, std::ceil((bottom - b) / width));
        }
        return {index((left + world) / width - west), index((world - top) / width - north),
            index((right + world) / width + east), index((world - bottom) / width + south)};
    }
};

Box bounds_of(const Paths64& paths, const Frame& frame) {
    const auto bounds = GetBounds(paths);
    return {bounds.left / frame.precision, bounds.top / frame.precision,
        bounds.right / frame.precision, bounds.bottom / frame.precision};
}

void orient(Path64& ring, bool outer) {
    if (IsPositive(ring) != outer) std::reverse(ring.begin(), ring.end());
}

void append_roi(const json& value, const Frame& frame, Paths64& out) {
    if (value.is_array()) {
        for (const auto& entry : value) append_roi(entry, frame, out);
        return;
    }
    if (!value.is_object()) return;
    const auto type = value.value("type", "");
    if (type == "Polygon" || type == "MultiPolygon") {
        const auto& coordinates = value.at("coordinates");
        auto polygon = [&](const json& rings) {
            if (!rings.is_array() || rings.empty()) error("ROI polygon has no exterior ring");
            for (size_t i = 0; i < rings.size(); ++i) {
                const auto& ring = rings[i];
                if (!ring.is_array() || ring.size() < 4 || ring.front() != ring.back()) {
                    error("ROI rings must be closed with at least four positions");
                }
                Path64 path;
                for (const auto& point : ring) {
                    path.push_back(frame.snap(point.at(0).get<double>(), point.at(1).get<double>()));
                }
                path.pop_back();
                if (Area(path) == 0) error("ROI ring has zero area");
                orient(path, i == 0);
                out.push_back(std::move(path));
            }
        };
        if (type == "Polygon") polygon(coordinates);
        else for (const auto& rings : coordinates) polygon(rings);
        return;
    }
    if (value.contains("geometry")) append_roi(value["geometry"], frame, out);
    if (value.contains("features")) append_roi(value["features"], frame, out);
}

bool inside(const Point64& point, const Paths64& mask) {
    int winding = 0;
    for (const auto& ring : mask) {
        const auto state = PointInPolygon(point, ring);
        if (state == PointInPolygonResult::IsOn) return true;
        if (state == PointInPolygonResult::IsInside) winding += IsPositive(ring) ? 1 : -1;
    }
    return winding != 0;
}

class TempFile {
public:
    explicit TempFile(const std::string& path) {
        std::string pattern = path + ".tmp.XXXXXX";
        const int fd = mkstemp(pattern.data());
        if (fd < 0) error("Cannot create output temporary file for %s", path.c_str());
        close(fd);
        path_ = std::move(pattern);
        out.open(path_, std::ios::binary);
        if (!out) {
            std::filesystem::remove(path_);
            error("Cannot open output temporary file");
        }
        out.exceptions(std::ios::badbit | std::ios::failbit);
    }

    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }

    std::ifstream replay() {
        out.close();
        std::ifstream in(path_, std::ios::binary);
        if (!in) error("Cannot read temporary point rows");
        return in;
    }

    void publish(const std::string& target) {
        out.close();
        std::filesystem::rename(path_, target);
    }

    std::ofstream out;
private:
    std::string path_;
};

void tsv_field(std::ostream& out, const std::string& value) {
    if (value.find_first_of("\t\n\r\"") == std::string::npos) {
        out << value;
        return;
    }
    out << '"';
    for (const auto character : value) {
        if (character == '"') out << '"';
        out << character;
    }
    out << '"';
}

void tsv_value(std::ostream& out, const json& value, const std::string& missing, char escape) {
    if (value.is_null()) {
        tsv_field(out, missing);
        return;
    }
    std::string text = value.is_string() ? value.get_ref<const std::string&>() : value.dump();
    if (text == missing || (!text.empty() && text.front() == escape)) text.insert(text.begin(), escape);
    tsv_field(out, text);
}

class PointOutput {
public:
    PointOutput(const std::string& prefix, const std::string& missing)
        : prefix_(prefix), missing_(missing),
          escape_(missing.compare(0, 2, "\\\\") == 0 ? '~' : '\\'),
          spool_(prefix + ".points-spool") {}

    void add(double x, double y, const Tile& tile, const std::string& layer,
        const pm_vector::VectorFeature& feature) {
        for (auto it = feature.properties.begin(); it != feature.properties.end(); ++it) fields_.insert(it.key());
        spool_.out << json::array({x, y, tile.z, layer, tile.x, tile.y,
            feature.id ? json(*feature.id) : json(), feature.properties}).dump() << '\n';
        ++count;
    }

    void finish() {
        auto in = spool_.replay();
        const auto path = prefix_ + ".points.tsv";
        TempFile output(path);
        output.out << "x\ty\tzoom\tlayer\ttile_x\ttile_y\tfeature_id";
        std::set<std::string> used{"x", "y", "zoom", "layer", "tile_x", "tile_y", "feature_id"};
        for (const auto& name : fields_) {
            std::string label = name;
            while (used.count(label) || (label != name && fields_.count(label))) label = "property." + label;
            used.insert(label);
            output.out << '\t';
            tsv_field(output.out, label);
        }
        output.out << '\n';
        std::string line;
        while (std::getline(in, line)) {
            const auto row = json::parse(line);
            for (size_t i = 0; i < 7; ++i) {
                if (i) output.out << '\t';
                tsv_value(output.out, row[i], missing_, escape_);
            }
            for (const auto& field : fields_) {
                output.out << '\t';
                const auto value = row[7].find(field);
                if (value == row[7].end()) tsv_field(output.out, missing_);
                else tsv_value(output.out, *value, missing_, escape_);
            }
            output.out << '\n';
        }
        if (!in.eof()) error("Failed reading temporary point rows");
        output.publish(path);
    }

    size_t count = 0;
private:
    std::string prefix_;
    std::string missing_;
    char escape_;
    TempFile spool_;
    std::set<std::string> fields_;
};

struct Piece {
    Paths64 paths;
    json properties;
    json nativeId;
    uint32_t x, y;
    size_t ordinal;
};

struct Group {
    json identity;
    std::vector<Piece> pieces;
    bool matched = false;
};

class PolygonOutput {
public:
    PolygonOutput(const std::string& prefix, const std::string& format, const Frame& frame)
        : format_(format), frame_(frame), path_(prefix + ".polygons." + format), file_(path_) {
        if (format_ == "json") file_.out << '[';
        if (format_ == "geojson") file_.out << "{\"type\":\"FeatureCollection\",\"features\":[";
    }

    void add(const std::string& layer, uint8_t zoom, const json& identity, const json& properties,
        const std::vector<Piece>& pieces, const Paths64& mask, bool hasRoi, const Options& options) {
        Paths64 paths;
        json tiles = json::array();
        json id;
        for (const auto& piece : pieces) {
            paths.insert(paths.end(), piece.paths.begin(), piece.paths.end());
            tiles.push_back({{"x", piece.x}, {"y", piece.y}, {"feature_index", piece.ordinal},
                {"feature_id", piece.nativeId}});
            if (id.is_null()) id = piece.nativeId;
        }
        if (pieces.size() > 1) paths = Union(paths, FillRule::NonZero);
        std::string status;
        if (hasRoi) {
            auto intersection = Intersect(paths, mask, FillRule::NonZero);
            if (intersection.empty()) return;
            if (options.roiStatus) {
                status = Difference(paths, mask, FillRule::NonZero).empty() ? "inside" : "partial";
            }
            if (options.clipToRoi) paths = std::move(intersection);
        }

        PolyTree64 tree;
        BooleanOp(ClipType::Union, FillRule::NonZero, paths, {}, tree);
        json polygons = json::array();
        append_polygons(tree, polygons);
        if (polygons.empty()) return;
        const bool single = polygons.size() == 1;
        json record = {{"type", "Feature"}, {"geometry", {
            {"type", single ? "Polygon" : "MultiPolygon"},
            {"coordinates", single ? std::move(polygons[0]) : std::move(polygons)}}},
            {"properties", properties}, {"layer", layer}, {"zoom", zoom},
            {"stable_id", identity}, {"tiles", std::move(tiles)}};
        if (!id.is_null()) record["id"] = id;
        if (!status.empty()) record["roi_status"] = status;
        if (format_ != "jsonl" && count != 0) file_.out << ',';
        file_.out << record.dump() << '\n';
        ++count;
        if (identity.is_null()) {
            ++withoutStableId;
            if (withoutStableId == 1 && !options.keepTileRecords) {
                warning("Export contains polygon records without stable IDs; preserving their tile records");
            }
        }
    }

    void finish() {
        if (format_ == "json") file_.out << "]\n";
        if (format_ == "geojson") file_.out << "]}\n";
        file_.publish(path_);
    }

    size_t count = 0;
    size_t withoutStableId = 0;
private:
    json ring(const Path64& path) const {
        json result = json::array();
        for (const auto& point : path) {
            double x = point.x / frame_.precision;
            double y = point.y / frame_.precision;
            if (format_ == "geojson" && !frame_.lonlat) {
                const auto worldPoint = frame_.world_at(x, y);
                pm_core::epsg3857_to_wgs84(worldPoint.first, worldPoint.second, x, y);
            }
            result.push_back({x, y});
        }
        if (!result.empty()) result.push_back(result.front());
        return result;
    }

    void append_polygons(const PolyPath64& root, json& polygons) const {
        for (size_t i = 0; i < root.Count(); ++i) {
            const auto& outer = *root.Child(i);
            json polygon = json::array({ring(outer.Polygon())});
            for (size_t j = 0; j < outer.Count(); ++j) {
                polygon.push_back(ring(outer.Child(j)->Polygon()));
            }
            polygons.push_back(std::move(polygon));
            for (size_t j = 0; j < outer.Count(); ++j) append_polygons(*outer.Child(j), polygons);
        }
    }

    std::string format_;
    const Frame& frame_;
    std::string path_;
    TempFile file_;
};

json polygon_identity(const pm_vector::VectorFeature& feature, const Options& options,
    const json& canonical) {
    auto has_id = [&](const std::string& name) {
        const auto it = feature.properties.find(name);
        return it != feature.properties.end() &&
            (it->is_number_integer() || (it->is_string() && !it->get_ref<const std::string&>().empty()));
    };
    if (!options.idProperty.empty()) {
        if (has_id(options.idProperty)) return {{"fields", {options.idProperty}},
            {"values", {feature.properties[options.idProperty]}}};
        return nullptr;
    }
    if (canonical.is_array() && !canonical.empty()) {
        json values = json::array();
        for (const auto& name : canonical) {
            if (!name.is_string() || !has_id(name.get<std::string>())) break;
            values.push_back(feature.properties[name.get<std::string>()]);
        }
        if (values.size() == canonical.size()) return {{"fields", canonical}, {"values", values}};
    }
    if (feature.id) return {{"feature_id", *feature.id}};
    for (const char* name : {"cell_id", "barcode"}) {
        if (has_id(name)) return {{"fields", {name}}, {"values", {feature.properties[name]}}};
    }
    return nullptr;
}

double known_polygon_margin(const json& metadata, uint8_t zoom) {
    const auto hint = metadata.value("polygon_pyramid_hint", json::object());
    const auto source = metadata.value("polygon_source", json::object());
    if (!hint.is_object() || !source.is_object()) return 0;
    const auto mode = hint.value("boundary_mode", "");
    if (mode == "buffer_clip_duplicate") {
        const auto buffer = hint.value("buffer_screen_px", 0.0);
        return std::ceil(buffer / 256.0);
    }
    if (mode == "single_tile_no_duplication" && source.value("geometry_backend", "") == "hexgrid") {
        const auto parameters = source.value("parameters", json::object());
        return std::ceil(parameters.value("hex_grid_dist_scaled", 0.0) /
            (std::sqrt(3.0) * std::ldexp(2 * world, -zoom)));
    }
    return 0;
}

} // namespace

void run(const std::string& source, const std::string& prefix, const Options& options) {
    if (prefix.empty() || prefix == "-") error("Generic export requires a concrete output prefix");
    const bool points = options.geometry == "points" || options.geometry == "both";
    const bool polygons = options.geometry == "polygons" || options.geometry == "both";
    if (!points && !polygons) error("--geometry must be points, polygons or both");
    if (options.polygonFormat != "jsonl" && options.polygonFormat != "json" &&
        options.polygonFormat != "geojson") error("--polygon-format must be jsonl, json or geojson");
    if (options.coordinates != "tissue" && options.coordinates != "lonlat") {
        error("--coordinates must be tissue or lonlat");
    }
    if (!std::isnan(options.polygonMargin) &&
        (!std::isfinite(options.polygonMargin) || options.polygonMargin < 0)) {
        error("--polygon-margin must be a finite nonnegative coordinate distance");
    }
    const bool hasRoi = options.hasBounds || !options.regionFile.empty();
    if (!hasRoi && (options.clipToRoi || options.roiStatus)) {
        error("--clip-to-roi and --roi-status require an ROI");
    }
    Archive archive(source);
    const double scale = archive.metadata.value("coord_scale", 1.0);
    if (!std::isfinite(scale) || scale <= 0 || !std::isfinite(world / scale)) error("Invalid PMTiles coord_scale");
    const bool lonlat = options.coordinates == "lonlat";
    const Frame frame{lonlat, scale, lonlat ? 1.e10 : std::min(1.e8, 1.e7 * scale)};

    Paths64 mask;
    if (!options.regionFile.empty()) {
        std::ifstream region(options.regionFile);
        if (!region) error("Cannot open ROI %s", options.regionFile.c_str());
        append_roi(json::parse(region), frame, mask);
        if (mask.empty()) error("ROI contains no polygon geometry");
        mask = Union(mask, FillRule::NonZero);
    }
    if (options.hasBounds) {
        const auto& b = options.bounds;
        if (!(b[0] < b[2] && b[1] < b[3])) error("Invalid ROI bounds");
        Paths64 rectangle{{frame.snap(b[0], b[1]), frame.snap(b[2], b[1]),
            frame.snap(b[2], b[3]), frame.snap(b[0], b[3])}};
        mask = options.regionFile.empty() ? std::move(rectangle) : Intersect(mask, rectangle, FillRule::NonZero);
    }
    const auto bounds = mask.empty() ? Box{} : bounds_of(mask, frame);

    const int minZoom = options.zoom >= 0 ? options.zoom :
        (options.zoomMin >= 0 ? options.zoomMin : archive.header.max_zoom);
    const int maxZoom = options.zoomMax >= 0 ? options.zoomMax : minZoom;
    if (minZoom < archive.header.min_zoom || maxZoom > archive.header.max_zoom || minZoom > maxZoom) {
        error("Requested zooms are outside archive range [%u, %u]", archive.header.min_zoom, archive.header.max_zoom);
    }

    std::unique_ptr<PointOutput> pointOut;
    std::unique_ptr<PolygonOutput> polygonOut;
    if (points) pointOut = std::make_unique<PointOutput>(prefix, options.missingValue);
    if (polygons) polygonOut = std::make_unique<PolygonOutput>(prefix, options.polygonFormat, frame);

    const auto sourceHint = archive.metadata.value("polygon_source", json::object());
    const auto pyramidHint = archive.metadata.value("polygon_pyramid_hint", json::object());
    const auto canonical = sourceHint.is_object() && sourceHint.contains("canonical_id_fields")
        ? sourceHint["canonical_id_fields"]
        : (pyramidHint.is_object() ? pyramidHint.value("canonical_id_fields", json::array()) : json::array());

    for (int z = minZoom; z <= maxZoom; ++z) {
        const auto zoom = static_cast<uint8_t>(z);
        if (!archive.has_zoom(zoom)) error("PMTiles has no tiles at zoom %d", z);
        if (hasRoi && mask.empty()) continue;
        const bool nearby = hasRoi && !options.fullZoomScan;
        const auto initial = nearby ? frame.tiles(bounds, zoom, options.polygonMargin,
            std::max(std::isnan(options.polygonMargin) ? 1.0 : 0.0,
                polygons ? known_polygon_margin(archive.metadata, zoom) : 0.0))
            : Archive::world_tiles(zoom);

        std::map<std::pair<std::string, std::string>, Group> groups;
        std::set<std::string> conflicts;
        std::set<TileBox> searched{initial}, pending;
        std::set<std::pair<uint32_t, uint32_t>> seen;
        auto follow = [&](const Piece& piece) {
            if (!nearby) return;
            const auto box = frame.tiles(bounds_of(piece.paths, frame), zoom, 0, 1);
            if (!contains(initial, box) && searched.insert(box).second) pending.insert(box);
        };

        auto scan = [&](std::vector<Tile> tiles) {
            tiles.erase(std::remove_if(tiles.begin(), tiles.end(), [&](const auto& tile) {
                return nearby && !seen.emplace(tile.x, tile.y).second;
            }), tiles.end());
            archive.payloads(tiles, [&](const Tile& tile, const std::string& data) {
                const auto decoder = archive.header.tile_type == pmtiles::TILETYPE_MVT
                    ? mvt_pmtiles::visit_features : mlt_pmtiles::visit_features;
                decoder(data, [&](const std::string& layer, uint32_t extent, pm_vector::VectorFeature&& feature) {
                    if (!options.layers.empty() && std::find(options.layers.begin(), options.layers.end(),
                        layer) == options.layers.end()) return;
                    if (points) {
                        for (const auto& point : feature.points) {
                            const auto [x, y] = frame.decode(tile, extent, point);
                            if (!hasRoi || inside(frame.snap(x, y), mask)) pointOut->add(x, y, tile, layer, feature);
                        }
                    }
                    if (!polygons || feature.polygons.empty()) return;
                    const auto identity = polygon_identity(feature, options, canonical);
                    Piece piece{{}, std::move(feature.properties), feature.id ? json(*feature.id) : json(),
                        tile.x, tile.y, feature.ordinal};
                    for (const auto& polygon : feature.polygons) {
                        for (size_t r = 0; r < polygon.size(); ++r) {
                            Path64 path;
                            for (const auto& point : polygon[r]) {
                                const auto [x, y] = frame.decode(tile, extent, point);
                                path.push_back(frame.snap(x, y));
                            }
                            if (Area(path) == 0) {
                                if (r == 0) break;
                                continue;
                            }
                            orient(path, r == 0);
                            piece.paths.push_back(std::move(path));
                        }
                    }
                    if (piece.paths.empty()) return;
                    if (options.keepTileRecords || identity.is_null()) {
                        std::vector<Piece> records;
                        records.push_back(std::move(piece));
                        polygonOut->add(layer, zoom, identity, records[0].properties, records, mask, hasRoi, options);
                        return;
                    }
                    const auto key = std::make_pair(layer, identity.dump());
                    auto& group = groups.try_emplace(key, Group{identity, {}, false}).first->second;
                    if (group.matched) follow(piece);
                    group.pieces.push_back(std::move(piece));
                    if (nearby && !group.matched &&
                        !Intersect(group.pieces.back().paths, mask, FillRule::NonZero).empty()) {
                        group.matched = true;
                        for (const auto& known : group.pieces) follow(known);
                    }
                });
            });
        };

        scan(archive.tiles(zoom, initial));
        while (!pending.empty()) {
            std::vector<Tile> next;
            auto batch = std::move(pending);
            pending.clear();
            for (const auto& box : batch) {
                auto matches = archive.tiles(zoom, box);
                next.insert(next.end(), matches.begin(), matches.end());
            }
            scan(std::move(next));
        }
        for (const auto& [key, group] : groups) {
            if (nearby && !group.matched) continue;
            json properties = json::object();
            bool conflict = false;
            for (const auto& piece : group.pieces) {
                for (auto it = piece.properties.begin(); it != piece.properties.end(); ++it) {
                    if (it->is_null()) continue;
                    const auto existing = properties.find(it.key());
                    if (existing == properties.end()) properties[it.key()] = *it;
                    else if (*existing != *it) conflict = true;
                }
            }
            if (conflict) {
                if (conflicts.insert(key.first).second) {
                    warning("Conflicting polygon attributes in layer %s at z%d; preserving those tile records",
                        key.first.c_str(), z);
                }
                for (const auto& piece : group.pieces) {
                    polygonOut->add(key.first, zoom, group.identity, piece.properties, {piece}, mask, hasRoi, options);
                }
            } else {
                polygonOut->add(key.first, zoom, group.identity, properties, group.pieces, mask, hasRoi, options);
            }
        }
    }
    if (pointOut) pointOut->finish();
    if (polygonOut) polygonOut->finish();
    notice("Exported %zu points and %zu polygons", pointOut ? pointOut->count : 0, polygonOut ? polygonOut->count : 0);
    if (polygonOut && !options.keepTileRecords) {
        notice("Exported polygon records with stable IDs: %zu, without stable IDs: %zu",
            polygonOut->count - polygonOut->withoutStableId, polygonOut->withoutStableId);
    }
}

} // namespace pm_export

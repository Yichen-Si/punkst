#include "pmtiles_export.hpp"

#include "clipper2/clipper.h"
#include "mlt_utils.hpp"
#include "mvt_utils.hpp"
#include "pmtiles_roi.hpp"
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
using namespace pm_scan;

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

json polygon_center(const Paths64& paths, const Frame& frame) {
    long double area = 0, x = 0, y = 0;
    const auto origin = paths.front().front();
    for (const auto& path : paths) {
        for (size_t i = 0; i < path.size(); ++i) {
            const auto& a = path[i];
            const auto& b = path[(i + 1) % path.size()];
            const long double ax = a.x - origin.x, ay = a.y - origin.y;
            const long double bx = b.x - origin.x, by = b.y - origin.y;
            const long double wedge = ax * by - ay * bx;
            area += wedge;
            x += (ax + bx) * wedge;
            y += (ay + by) * wedge;
        }
    }
    if (area == 0) error("Cannot center a zero-area polygon");
    return {static_cast<double>((origin.x + x / (3 * area)) / frame.precision),
        static_cast<double>((origin.y + y / (3 * area)) / frame.precision)};
}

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
        if (options.canonicalHexagons) record["center"] = polygon_center(paths, frame_);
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
    if (options.canonicalHexagons && (options.geometry != "polygons" || options.keepTileRecords ||
        options.clipToRoi || options.polygonFormat != "jsonl" || options.coordinates != "tissue")) {
        error("--canonical-hexagons requires --geometry polygons and complete tissue-coordinate JSONL polygons");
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

    const auto canonical = polygon_id_fields(archive.metadata);

    for (int z = minZoom; z <= maxZoom; ++z) {
        const auto zoom = static_cast<uint8_t>(z);
        if (!archive.has_zoom(zoom)) error("PMTiles has no tiles at zoom %d", z);
        if (hasRoi && mask.empty()) continue;
        const bool nearby = hasRoi && !options.fullZoomScan && !options.canonicalHexagons;
        const auto initial = nearby ? frame.tiles(bounds, zoom, options.polygonMargin,
            std::max(polygons && std::isnan(options.polygonMargin) ? 1.0 : 0.0,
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
                    const auto identity = polygon_identity(feature, options.idProperty, canonical);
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
                    if (options.canonicalHexagons && identity.is_null()) error("Hexagon has no stable ID");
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
                }, {});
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
                if (options.canonicalHexagons) error("Conflicting hexagon properties for ID %s", key.second.c_str());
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

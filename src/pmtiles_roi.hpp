#pragma once

#include "pmtiles_scan.hpp"

namespace pm_scan {

inline json polygon_id_fields(const json& metadata) {
    const auto sourceHint = metadata.value("polygon_source", json::object());
    const auto pyramidHint = metadata.value("polygon_pyramid_hint", json::object());
    return sourceHint.is_object() && sourceHint.contains("canonical_id_fields")
        ? sourceHint["canonical_id_fields"]
        : (pyramidHint.is_object() ? pyramidHint.value("canonical_id_fields", json::array()) : json::array());
}

inline double known_polygon_margin(const json& metadata, uint8_t zoom) {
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

inline json polygon_identity(const pm_vector::VectorFeature& feature, const std::string& idProperty,
    const json& canonical) {
    auto has_id = [&](const std::string& name) {
        const auto it = feature.properties.find(name);
        return it != feature.properties.end() &&
            (it->is_number_integer() || (it->is_string() && !it->get_ref<const std::string&>().empty()));
    };
    if (!idProperty.empty()) {
        if (has_id(idProperty)) return {{"fields", {idProperty}},
            {"values", {feature.properties[idProperty]}}};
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

using Clipper2Lib::Paths64;
using Clipper2Lib::Path64;
using Clipper2Lib::PointInPolygonResult;

inline Box bounds_of(const Paths64& paths, const Frame& frame) {
    const auto bounds = GetBounds(paths);
    return {bounds.left / frame.precision, bounds.top / frame.precision,
        bounds.right / frame.precision, bounds.bottom / frame.precision};
}

inline void orient(Path64& ring, bool outer) {
    if (IsPositive(ring) != outer) std::reverse(ring.begin(), ring.end());
}

inline void append_roi(const json& value, const Frame& frame, Paths64& out) {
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

inline bool inside(const Point64& point, const Paths64& mask) {
    int winding = 0;
    for (const auto& ring : mask) {
        const auto state = PointInPolygon(point, ring);
        if (state == PointInPolygonResult::IsOn) return true;
        if (state == PointInPolygonResult::IsInside) winding += IsPositive(ring) ? 1 : -1;
    }
    return winding != 0;
}

} // namespace pm_scan

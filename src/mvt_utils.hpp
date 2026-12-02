#pragma once

#include "vector_tile_utils.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace mvt_pmtiles {

using pm_vector::DecodedPointTile;
using pm_vector::DecodedPolygonTile;
using pm_vector::FeatureTableSchema;
using pm_vector::GlobalStringDictionary;
using pm_vector::PointTileData;
using pm_vector::PolygonTileData;

std::string encode_point_tile(const FeatureTableSchema& schema,
    const PointTileData& tile,
    const GlobalStringDictionary* stringDictionary);
std::string encode_point_tile_prefix(const FeatureTableSchema& schema,
    const PointTileData& tile,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary);
std::string encode_point_tile_subset(const FeatureTableSchema& schema,
    const PointTileData& tile,
    const std::vector<uint32_t>& order,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary);

std::string encode_polygon_tile(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    const GlobalStringDictionary* stringDictionary);
std::string encode_polygon_tile_prefix(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary);
std::string encode_polygon_tile_subset(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    const std::vector<uint32_t>& order,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary);

void visit_features(const std::string& rawTile, const pm_vector::FeatureVisitor& visitor,
    const std::function<bool(const std::string&)>& includeProperty = {});

DecodedPointTile decode_point_tile(const std::string& rawTile, bool normalizeMixedProperties = false);
DecodedPointTile decode_point_tile_select(
    const std::string& rawTile,
    const std::vector<std::string>& includeColumns,
    const std::function<bool(const std::string&)>& includeProperty = {});
DecodedPolygonTile decode_polygon_tile(const std::string& rawTile, bool normalizeMixedProperties = false);
uint64_t count_features(const std::string& rawTile);

} // namespace mvt_pmtiles

#include "pmtiles_pyramid.hpp"

#include "hexgrid.h"
#include "mlt_utils.hpp"
#include "mvt_utils.hpp"
#include "pmtiles_utils.hpp"
#include "simple_polygon_pmtiles.hpp"
#include "tile_work.hpp"
#include "utils.h"
#include "clipper2/clipper.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <unistd.h>

#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>

namespace pmtiles_pyramid {

namespace {

using Clipper2Lib::Area;
using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;
using Clipper2Lib::Union;

template <typename To, typename From>
To bit_cast_compat(const From& from) {
    static_assert(sizeof(To) == sizeof(From), "bit_cast_compat requires same-size types");
    static_assert(std::is_trivially_copyable<To>::value, "destination must be trivially copyable");
    static_assert(std::is_trivially_copyable<From>::value, "source must be trivially copyable");
    To to;
    std::memcpy(&to, &from, sizeof(To));
    return to;
}

char infer_simple_polygon_delimiter(const std::string& line) {
    if (line.find('\t') != std::string::npos) {
        return '\t';
    }
    if (line.find(',') != std::string::npos) {
        return ',';
    }
    error("%s: could not infer polygon-table delimiter from header line", __func__);
    return '\t';
}

double compute_simple_polygon_area_abs(const std::vector<std::pair<int64_t, int64_t>>& ring) {
    if (ring.size() < 3) {
        return 0.0;
    }
    const size_t n = (ring.size() >= 2 && ring.front() == ring.back()) ? ring.size() - 1 : ring.size();
    if (n < 3) {
        return 0.0;
    }
    double twiceArea = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1u == n) ? 0u : (i + 1u);
        twiceArea += static_cast<double>(ring[i].first) * static_cast<double>(ring[j].second) -
            static_cast<double>(ring[i].second) * static_cast<double>(ring[j].first);
    }
    return std::abs(twiceArea) * 0.5;
}

double compute_path64_area_abs(const Path64& path) {
    return std::abs(Area(path));
}

int64_t median_int64(std::vector<int64_t> values) {
    if (values.empty()) {
        return 0;
    }
    const size_t mid = values.size() / 2u;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    if ((values.size() & 1u) == 1u) {
        return values[mid];
    }
    const int64_t upper = values[mid];
    std::nth_element(values.begin(), values.begin() + (mid - 1u), values.begin() + mid);
    return static_cast<int64_t>((static_cast<long double>(values[mid - 1u]) +
        static_cast<long double>(upper)) * 0.5L);
}

} // namespace

SimplePolygonTableIndex::SimplePolygonTableIndex(const std::string& path,
    const SimplePolygonTableReadOptions& options,
    uint8_t sourceZoom,
    uint32_t extent,
    double coordScale,
    bool useAssignedU32Ids) {
    TextLineReader reader(path);
    std::string line;
    if (options.icolId < 0 || options.icolX < 0 || options.icolY < 0) {
        error("%s: --icol-id, --icol-x, and --icol-y must be non-negative", __func__);
    }
    if (!(coordScale > 0.0)) {
        error("%s: polygon source coordScale must be positive", __func__);
    }

    struct VertexRow {
        int64_t order = 0;
        double x = 0.0;
        double y = 0.0;
    };

    std::unordered_map<std::string, std::vector<VertexRow>> staged;
    uint32_t nextAssignedId = 0;
    uint64_t lineNo = 0;
    bool sawData = false;
    bool firstDataRowHandled = false;
    while (reader.getline(line)) {
        ++lineNo;
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const char delimiter = (options.delimiter != '\0') ?
            options.delimiter : infer_simple_polygon_delimiter(line);
        const std::string delims(1, delimiter);
        std::vector<std::string> fields;
        split(fields, delims, line, UINT_MAX, true, false, false, false);
        const int32_t maxRequired = std::max({options.icolId, options.icolX, options.icolY, options.icolOrder});
        if (static_cast<int32_t>(fields.size()) <= maxRequired) {
            if (!firstDataRowHandled) {
                error("%s: source polygon file row %" PRIu64 " has fewer than %d required columns",
                    __func__, lineNo, maxRequired + 1);
            }
            error("%s: invalid source polygon row %" PRIu64 ": expected at least %d columns, found %zu",
                __func__, lineNo, maxRequired + 1, fields.size());
        }
        VertexRow row;
        const bool xOk = str2double(fields[options.icolX], row.x);
        const bool yOk = str2double(fields[options.icolY], row.y);
        if (!firstDataRowHandled) {
            firstDataRowHandled = true;
            if (!xOk || !yOk) {
                continue;
            }
        } else if (!xOk || !yOk) {
            error("%s: invalid x/y token in source polygon row %" PRIu64,
                __func__, lineNo);
        }
        sawData = true;
        std::string polygonId = fields[options.icolId];
        if (polygonId.empty()) {
            error("%s: empty polygon ID in polygon table row %" PRIu64, __func__, lineNo);
        }
        std::string stagedKey = polygonId;
        if (useAssignedU32Ids) {
            auto [idIt, inserted] = assignedIdsBySourceId_.emplace(polygonId, nextAssignedId);
            if (inserted) {
                ++nextAssignedId;
            }
            stagedKey = std::to_string(idIt->second);
        }
        auto& rows = staged[stagedKey];
        if (options.icolOrder >= 0) {
            if (!str2int64(fields[options.icolOrder], row.order)) {
                error("%s: failed parsing polygon vertex order at row %" PRIu64,
                    __func__, lineNo);
            }
        } else {
            row.order = static_cast<int64_t>(rows.size());
        }
        rows.push_back(row);
    }
    if (!sawData) {
        error("%s: polygon vertex table %s contains no usable data rows", __func__, path.c_str());
    }

    for (auto& kv : staged) {
        auto& vertices = kv.second;
        std::sort(vertices.begin(), vertices.end(),
            [](const VertexRow& lhs, const VertexRow& rhs) {
                return lhs.order < rhs.order;
            });
        SimplePolygonRecord record;
        record.polygonId = kv.first;
        record.globalRing.reserve(vertices.size());
        for (size_t i = 0; i < vertices.size(); ++i) {
            if (i > 0 && vertices[i].order == vertices[i - 1].order) {
                error("%s: duplicate vertex order %" PRId64 " for polygon %s",
                    __func__, vertices[i].order, kv.first.c_str());
            }
            const double scaledX = vertices[i].x * coordScale;
            const double scaledY = vertices[i].y * coordScale;
            int64_t tileX = 0;
            int64_t tileY = 0;
            double localX = 0.0;
            double localY = 0.0;
            pm_core::epsg3857_to_tilecoord(scaledX, scaledY, sourceZoom,
                tileX, tileY, localX, localY);
            const int64_t globalX = tileX * static_cast<int64_t>(extent) +
                static_cast<int64_t>(std::llround(localX * static_cast<double>(extent) / 256.0));
            const int64_t globalY = tileY * static_cast<int64_t>(extent) +
                static_cast<int64_t>(std::llround(localY * static_cast<double>(extent) / 256.0));
            record.globalRing.emplace_back(globalX, globalY);
        }
        record.area = compute_simple_polygon_area_abs(record.globalRing);
        polygons_.emplace(record.polygonId, std::move(record));
    }
}

void SimplePolygonTableIndex::add_fragment(const std::string& polygonId,
    const std::vector<std::pair<int64_t, int64_t>>& globalRing) {
    if (polygonId.empty() || globalRing.size() < 3) {
        return;
    }
    pendingFragments_[polygonId].push_back(globalRing);
}

void SimplePolygonTableIndex::finalize_repairs() {
    polygons_.clear();
    issues_.clear();
    polygons_.reserve(pendingFragments_.size());
    for (auto& kv : pendingFragments_) {
        Paths64 subject;
        subject.reserve(kv.second.size());
        for (const auto& ring : kv.second) {
            if (ring.size() < 3) {
                continue;
            }
            Path64 path;
            path.reserve(ring.size());
            for (const auto& pt : ring) {
                path.push_back(Point64(pt.first, pt.second));
            }
            if (path.size() >= 3 && std::llround(std::abs(Area(path))) != 0) {
                subject.push_back(std::move(path));
            }
        }
        if (subject.empty()) {
            issues_[kv.first] = SimplePolygonIssueReason::Degenerate;
            continue;
        }
        const Paths64 united = Union(subject, Clipper2Lib::FillRule::NonZero);
        if (united.empty()) {
            issues_[kv.first] = SimplePolygonIssueReason::Degenerate;
            continue;
        }
        SimplePolygonIssueReason issue = SimplePolygonIssueReason::None;
        size_t bestIndex = 0;
        double bestArea = -1.0;
        if (united.size() != 1u) {
            issue = SimplePolygonIssueReason::Multipolygon;
        }
        for (size_t i = 0; i < united.size(); ++i) {
            const double area = compute_path64_area_abs(united[i]);
            if (area > bestArea) {
                bestArea = area;
                bestIndex = i;
            }
        }
        const Path64& path = united[bestIndex];
        if (path.size() < 3) {
            issues_[kv.first] = (issue == SimplePolygonIssueReason::Multipolygon) ?
                SimplePolygonIssueReason::Multipolygon :
                SimplePolygonIssueReason::Degenerate;
            continue;
        }
        SimplePolygonRecord record;
        record.polygonId = kv.first;
        record.globalRing.reserve(path.size());
        for (const auto& pt : path) {
            record.globalRing.emplace_back(pt.x, pt.y);
        }
        record.area = compute_simple_polygon_area_abs(record.globalRing);
        if (record.area <= 0.0) {
            issues_[kv.first] = (issue == SimplePolygonIssueReason::Multipolygon) ?
                SimplePolygonIssueReason::Multipolygon :
                SimplePolygonIssueReason::Degenerate;
            continue;
        }
        polygons_.emplace(record.polygonId, std::move(record));
        if (issue != SimplePolygonIssueReason::None) {
            issues_[kv.first] = issue;
        }
    }
    pendingFragments_.clear();
}

const SimplePolygonRecord* SimplePolygonTableIndex::find(const std::string& polygonId) const {
    const auto it = polygons_.find(polygonId);
    if (it == polygons_.end()) {
        return nullptr;
    }
    return &it->second;
}

SimplePolygonIssueReason SimplePolygonTableIndex::issue_reason(const std::string& polygonId) const {
    const auto it = issues_.find(polygonId);
    if (it == issues_.end()) {
        return SimplePolygonIssueReason::None;
    }
    return it->second;
}

namespace {

constexpr double kSqrt3 = 1.73205080756887729353;
constexpr double kPi = 3.14159265358979323846;
constexpr uint64_t kFnvOffsetBasis = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

struct ParentBuildInput {
    uint8_t z = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint64_t tileId = 0;
    std::vector<const pm_core::StoredTilePayloadRef*> children;
};

struct PointParentTileCandidate {
    uint8_t z = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint64_t tileId = 0;
    pm_vector::PointTileData data;
    std::vector<uint64_t> priorities;
    uint32_t rawFeatureCount = 0;
};

struct PolygonParentTileCandidate {
    uint8_t z = 0;
    uint32_t x = 0;
    uint32_t y = 0;
    uint64_t tileId = 0;
    pm_vector::PolygonTileData data;
    std::vector<uint64_t> priorities;
    uint32_t rawFeatureCount = 0;
    size_t estimatedBytes = 0;
    uint32_t droppedDegenerate = 0;
    uint32_t repairedMultipolygon = 0;
};

struct EncodedParentTile {
    pm_core::EncodedTilePayload payload;
    std::vector<uint64_t> priorities;
};

struct ResolvedCanonicalField {
    size_t columnIndex = 0;
    pm_vector::ScalarType type = pm_vector::ScalarType::INT_32;
    std::string name;
};

enum class PolygonGeometryBackendKind {
    Hexgrid,
    PolygonTable,
};

struct PolygonSourceDescriptor {
    PolygonGeometryBackendKind backend = PolygonGeometryBackendKind::Hexgrid;
    std::string backendName;
    std::string hexOrientation;
    double hexGridDistScaled = 0.0;
    PolygonPriorityMode priorityMode = PolygonPriorityMode::Random;
    uint8_t sourceZoom = 0;
    uint32_t sourceExtent = 0;
    bool useFeatureId = false;
    std::vector<ResolvedCanonicalField> canonicalFields;
    size_t hexQColumn = std::numeric_limits<size_t>::max();
    size_t hexRColumn = std::numeric_limits<size_t>::max();
    size_t polygonIdColumn = std::numeric_limits<size_t>::max();
    std::shared_ptr<SimplePolygonTableIndex> polygonTable;
    simple_polygon_pmtiles::SingleZoomPolygonWriterOptions writerOptions;
};

int32_t resolve_thread_count(int32_t requested) {
    if (requested > 0) {
        return requested;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int32_t>(hw) : 4;
}

bool schemas_equal(const pm_vector::FeatureTableSchema& lhs,
    const pm_vector::FeatureTableSchema& rhs) {
    if (lhs.layerName != rhs.layerName ||
        lhs.extent != rhs.extent ||
        lhs.hasIdColumn != rhs.hasIdColumn ||
        lhs.idIsUint64 != rhs.idIsUint64 ||
        lhs.columns.size() != rhs.columns.size()) {
        return false;
    }
    for (size_t i = 0; i < lhs.columns.size(); ++i) {
        const auto& lc = lhs.columns[i];
        const auto& rc = rhs.columns[i];
        if (lc.name != rc.name || lc.type != rc.type || lc.nullable != rc.nullable) {
            return false;
        }
    }
    return true;
}

void validate_schema_equal(const pm_vector::FeatureTableSchema& expected,
    const pm_vector::FeatureTableSchema& observed,
    const char* context) {
    if (!schemas_equal(expected, observed)) {
        error("%s: inconsistent MLT schema encountered while %s", __func__, context);
    }
}

bool is_numeric_scalar_type(pm_vector::ScalarType type) {
    return type == pm_vector::ScalarType::INT_32 || type == pm_vector::ScalarType::FLOAT;
}

bool property_column_has_present_values(const pm_vector::PropertyColumn& column) {
    if (column.present.empty()) {
        return true;
    }
    return std::any_of(column.present.begin(), column.present.end(), [](bool v) { return v; });
}

pm_vector::PropertyColumn make_null_property_column(pm_vector::ScalarType type, size_t rowCount) {
    pm_vector::PropertyColumn out(type, true);
    out.present.assign(rowCount, false);
    switch (type) {
    case pm_vector::ScalarType::BOOLEAN:
        out.boolValues.assign(rowCount, false);
        break;
    case pm_vector::ScalarType::INT_32:
        out.intValues.assign(rowCount, 0);
        break;
    case pm_vector::ScalarType::FLOAT:
        out.floatValues.assign(rowCount, 0.0f);
        break;
    case pm_vector::ScalarType::STRING:
        out.stringValues.assign(rowCount, std::string());
        break;
    default:
        error("%s: unsupported scalar column type %d", __func__, static_cast<int>(type));
    }
    return out;
}

pm_vector::PropertyColumn coerce_property_column(pm_vector::PropertyColumn&& src,
    pm_vector::ScalarType srcType,
    const pm_vector::ColumnSchema& targetCol,
    size_t rowCount) {
    if (srcType == targetCol.type) {
        src.type = targetCol.type;
        src.nullable = targetCol.nullable;
        return std::move(src);
    }
    if (!property_column_has_present_values(src)) {
        pm_vector::PropertyColumn out = make_null_property_column(targetCol.type, rowCount);
        out.nullable = targetCol.nullable;
        return out;
    }

    pm_vector::PropertyColumn out(targetCol.type, targetCol.nullable);
    out.present = src.present;
    if (out.present.empty()) {
        out.present.assign(rowCount, true);
    }

    if (srcType == pm_vector::ScalarType::INT_32 &&
        targetCol.type == pm_vector::ScalarType::FLOAT) {
        out.floatValues.reserve(rowCount);
        for (size_t i = 0; i < rowCount; ++i) {
            out.floatValues.push_back(static_cast<float>(src.intValues[i]));
        }
        return out;
    }

    if (srcType == pm_vector::ScalarType::STRING &&
        targetCol.type == pm_vector::ScalarType::FLOAT) {
        out.floatValues.reserve(rowCount);
        for (size_t i = 0; i < rowCount; ++i) {
            if (!out.present[i]) {
                out.floatValues.push_back(0.0f);
                continue;
            }
            float value = 0.0f;
            if (!str2float(src.stringValues[i], value)) {
                error("%s: cannot coerce MVT column %s string value '%s' to FLOAT",
                    __func__, targetCol.name.c_str(), src.stringValues[i].c_str());
            }
            out.floatValues.push_back(value);
        }
        return out;
    }

    if (srcType == pm_vector::ScalarType::STRING &&
        targetCol.type == pm_vector::ScalarType::INT_32) {
        out.intValues.reserve(rowCount);
        for (size_t i = 0; i < rowCount; ++i) {
            if (!out.present[i]) {
                out.intValues.push_back(0);
                continue;
            }
            int32_t value = 0;
            if (!str2int32(src.stringValues[i], value)) {
                error("%s: cannot coerce MVT column %s string value '%s' to INT_32",
                    __func__, targetCol.name.c_str(), src.stringValues[i].c_str());
            }
            out.intValues.push_back(value);
        }
        return out;
    }

    if (targetCol.type == pm_vector::ScalarType::STRING) {
        out.stringValues.reserve(rowCount);
        for (size_t i = 0; i < rowCount; ++i) {
            if (!out.present[i]) {
                out.stringValues.emplace_back();
                continue;
            }
            switch (srcType) {
            case pm_vector::ScalarType::STRING:
                out.stringValues.push_back(src.stringValues[i]);
                break;
            case pm_vector::ScalarType::INT_32:
                out.stringValues.push_back(std::to_string(src.intValues[i]));
                break;
            case pm_vector::ScalarType::FLOAT:
                out.stringValues.push_back(std::to_string(src.floatValues[i]));
                break;
            case pm_vector::ScalarType::BOOLEAN:
                out.stringValues.push_back(src.boolValues[i] ? "true" : "false");
                break;
            default:
                error("%s: unsupported scalar column type %d",
                    __func__, static_cast<int>(srcType));
            }
        }
        return out;
    }

    error("%s: MVT column %s has type inconsistent with PMTiles metadata",
        __func__, targetCol.name.c_str());
    return out;
}

void apply_mvt_metadata_schema(pm_vector::FeatureTableSchema& schema,
    const nlohmann::json& metadata) {
    pm_vector::FeatureTableSchema exactSchema;
    if (pm_vector::parse_exact_schema_json(metadata, schema.layerName, exactSchema, nullptr)) {
        schema = std::move(exactSchema);
        return;
    }
    if (!metadata.is_object() || !metadata.contains("vector_layers") ||
        !metadata["vector_layers"].is_array()) {
        return;
    }
    const nlohmann::json* fields = nullptr;
    for (const auto& layer : metadata["vector_layers"]) {
        if (!layer.is_object() || !layer.contains("fields") || !layer["fields"].is_object()) {
            continue;
        }
        const std::string layerId = layer.value("id", std::string());
        if (fields == nullptr || layerId == schema.layerName) {
            fields = &layer["fields"];
            if (layerId == schema.layerName) {
                break;
            }
        }
    }
    if (fields == nullptr) {
        return;
    }
    for (auto& col : schema.columns) {
        auto it = fields->find(col.name);
        if (it == fields->end() || !it->is_string()) {
            continue;
        }
        const std::string type = it->get<std::string>();
        if (type == "String") {
            col.type = pm_vector::ScalarType::STRING;
        } else if (type == "Boolean") {
            col.type = pm_vector::ScalarType::BOOLEAN;
        } else if (type == "Number") {
            if (!is_numeric_scalar_type(col.type)) {
                col.type = pm_vector::ScalarType::FLOAT;
            }
        }
    }
}

template<class DecodedTile>
void align_mvt_tile_to_schema(DecodedTile& decoded,
    const pm_vector::FeatureTableSchema& schema) {
    const size_t rowCount = decoded.tile.size();
    std::vector<pm_vector::PropertyColumn> columns;
    columns.reserve(schema.columns.size());
    for (const auto& targetCol : schema.columns) {
        size_t srcIdx = decoded.schema.columns.size();
        for (size_t i = 0; i < decoded.schema.columns.size(); ++i) {
            if (decoded.schema.columns[i].name == targetCol.name) {
                srcIdx = i;
                break;
            }
        }
        if (srcIdx == decoded.schema.columns.size()) {
            pm_vector::PropertyColumn col = make_null_property_column(targetCol.type, rowCount);
            col.nullable = targetCol.nullable;
            columns.push_back(std::move(col));
            continue;
        }
        columns.push_back(coerce_property_column(std::move(decoded.tile.columns[srcIdx]),
            decoded.schema.columns[srcIdx].type, targetCol, rowCount));
    }
    decoded.schema = schema;
    decoded.tile.columns = std::move(columns);
}

void align_mvt_point_tile_to_schema(pm_vector::DecodedPointTile& decoded,
    const pm_vector::FeatureTableSchema& schema) {
    align_mvt_tile_to_schema(decoded, schema);
}

void align_mvt_polygon_tile_to_schema(pm_vector::DecodedPolygonTile& decoded,
    const pm_vector::FeatureTableSchema& schema) {
    align_mvt_tile_to_schema(decoded, schema);
}

std::string read_compressed_tile_blob(flexio::FlexReader& reader,
    const pmtiles::entry_zxy& entry) {
    std::string compressed(static_cast<size_t>(entry.length), '\0');
    if (!reader.read_at(entry.offset, compressed.size(), compressed)) {
        error("%s: failed to read PMTiles tile z=%u x=%u y=%u: %s", __func__,
            static_cast<unsigned>(entry.z), entry.x, entry.y, flexio::last_error().c_str());
    }
    return compressed;
}

std::string read_stored_tile_blob(int fd, const pm_core::StoredTilePayloadRef& tile) {
    std::string compressed(static_cast<size_t>(tile.dataLength), '\0');
    size_t offset = 0;
    while (offset < compressed.size()) {
        const ssize_t nread = pread(fd, compressed.data() + offset,
            compressed.size() - offset, static_cast<off_t>(tile.dataOffset + offset));
        if (nread <= 0) {
            error("%s: failed to read temporary tile blob at offset %" PRIu64,
                __func__, tile.dataOffset + offset);
        }
        offset += static_cast<size_t>(nread);
    }
    return compressed;
}

uint64_t append_blob_to_store(int fd, std::atomic<uint64_t>& storeSize,
    const std::string& blob) {
    const uint64_t offset = storeSize.fetch_add(blob.size());
    size_t written = 0;
    while (written < blob.size()) {
        const ssize_t nwritten = pwrite(fd, blob.data() + written,
            blob.size() - written, static_cast<off_t>(offset + written));
        if (nwritten <= 0) {
            error("%s: failed to append temporary tile blob", __func__);
        }
        written += static_cast<size_t>(nwritten);
    }
    return offset;
}

std::vector<uint64_t> read_priority_store(int fd, const pm_core::StoredTilePayloadRef& tile) {
    std::vector<uint64_t> priorities(tile.priorityCount, 0);
    size_t offset = 0;
    const size_t nBytes = priorities.size() * sizeof(uint64_t);
    char* data = reinterpret_cast<char*>(priorities.data());
    while (offset < nBytes) {
        const ssize_t nread = pread(fd, data + offset, nBytes - offset,
            static_cast<off_t>(tile.priorityOffset + offset));
        if (nread <= 0) {
            error("%s: failed to read temporary priority blob at offset %" PRIu64,
                __func__, tile.priorityOffset + offset);
        }
        offset += static_cast<size_t>(nread);
    }
    return priorities;
}

uint64_t append_priorities_to_store(int fd, std::atomic<uint64_t>& storeSize,
    const std::vector<uint64_t>& priorities) {
    const size_t nBytes = priorities.size() * sizeof(uint64_t);
    const uint64_t offset = storeSize.fetch_add(nBytes);
    size_t written = 0;
    const char* data = reinterpret_cast<const char*>(priorities.data());
    while (written < nBytes) {
        const ssize_t nwritten = pwrite(fd, data + written, nBytes - written,
            static_cast<off_t>(offset + written));
        if (nwritten <= 0) {
            error("%s: failed to append temporary priority blob", __func__);
        }
        written += static_cast<size_t>(nwritten);
    }
    return offset;
}

pm_vector::PointTileData make_empty_point_tile_data(
    const pm_vector::FeatureTableSchema& schema, size_t capacity = 0) {
    pm_vector::PointTileData out;
    out.localX.reserve(capacity);
    out.localY.reserve(capacity);
    if (schema.hasIdColumn) out.featureIds.reserve(capacity);
    out.columns.reserve(schema.columns.size());
    for (const auto& columnSchema : schema.columns) {
        auto& column = out.columns.emplace_back(columnSchema.type, columnSchema.nullable);
        if (column.nullable) column.present.reserve(capacity);
        switch (column.type) {
        case pm_vector::ScalarType::BOOLEAN: column.boolValues.reserve(capacity); break;
        case pm_vector::ScalarType::INT_32: column.intValues.reserve(capacity); break;
        case pm_vector::ScalarType::FLOAT: column.floatValues.reserve(capacity); break;
        case pm_vector::ScalarType::STRING: column.stringValues.reserve(capacity); break;
        default: break;
        }
    }
    return out;
}

pm_vector::PolygonTileData make_empty_polygon_tile_data(
    const pm_vector::FeatureTableSchema& schema) {
    pm_vector::PolygonTileData out;
    out.ringOffsets.push_back(0u);
    out.columns.reserve(schema.columns.size());
    for (const auto& columnSchema : schema.columns) {
        out.columns.emplace_back(columnSchema.type, columnSchema.nullable);
    }
    return out;
}

bool column_value_present(const pm_vector::PropertyColumn& column, size_t row) {
    if (column.present.empty()) {
        return true;
    }
    return column.present[row];
}

size_t varint_size(uint64_t value) {
    size_t size = 1;
    while (value >= 0x80u) {
        value >>= 7u;
        ++size;
    }
    return size;
}

size_t estimate_bool_rle_payload_bytes(size_t valueCount) {
    if (valueCount == 0) {
        return 0;
    }
    const size_t packedBytes = (valueCount + 7u) / 8u;
    const size_t chunkCount = (packedBytes + 127u) / 128u;
    return packedBytes + chunkCount;
}

size_t estimate_stream_bytes(uint64_t numValues, size_t payloadBytes) {
    return 2u + varint_size(numValues) + varint_size(payloadBytes) + payloadBytes;
}

size_t estimate_id_column_bytes(const std::vector<uint64_t>& featureIds,
    const std::vector<uint32_t>* order,
    size_t rowCount) {
    size_t payloadBytes = 0;
    for (size_t i = 0; i < rowCount; ++i) {
        const uint32_t row = order == nullptr ? static_cast<uint32_t>(i) : (*order)[i];
        payloadBytes += varint_size(featureIds[row]);
    }
    return estimate_stream_bytes(rowCount, payloadBytes);
}

struct PropertySize {
    size_t nonNullCount = 0;
    size_t payloadBytes = 0;
    size_t valueBytes = 0;
};

std::vector<PropertySize> summarize_properties(const pm_vector::FeatureTableSchema& schema,
    const std::vector<pm_vector::PropertyColumn>& columns,
    const std::vector<uint32_t>* order,
    size_t rowCount, bool honorSchemaNullability = false) {
    auto row_at = [&](size_t i) -> uint32_t {
        return order == nullptr ? static_cast<uint32_t>(i) : (*order)[i];
    };

    std::vector<PropertySize> sizes(schema.columns.size());
    for (size_t colIdx = 0; colIdx < schema.columns.size(); ++colIdx) {
        const auto& columnSchema = schema.columns[colIdx];
        const auto& column = columns[colIdx];
        auto& [nonNullCount, payloadBytes, valueBytes] = sizes[colIdx];
        for (size_t i = 0; i < rowCount; ++i) {
            const uint32_t row = row_at(i);
            const bool present = (honorSchemaNullability && !columnSchema.nullable) ||
                column_value_present(column, row);
            if (!present) {
                continue;
            }
            ++nonNullCount;
            switch (columnSchema.type) {
            case pm_vector::ScalarType::BOOLEAN:
                break;
            case pm_vector::ScalarType::INT_32:
                payloadBytes += varint_size(pm_vector::encode_zigzag32(column.intValues[row]));
                break;
            case pm_vector::ScalarType::FLOAT:
                payloadBytes += sizeof(uint32_t);
                break;
            case pm_vector::ScalarType::STRING:
                valueBytes += column.stringValues[row].size();
                payloadBytes += varint_size(column.stringValues[row].size());
                break;
            default:
                error("%s: unsupported scalar column type %d", __func__,
                    static_cast<int>(columnSchema.type));
            }
        }
    }
    return sizes;
}

size_t estimate_property_columns_bytes(const pm_vector::FeatureTableSchema& schema,
    const std::vector<PropertySize>& sizes, size_t rowCount) {
    size_t layerBytes = 0;
    for (size_t colIdx = 0; colIdx < schema.columns.size(); ++colIdx) {
        const auto& columnSchema = schema.columns[colIdx];
        const auto& [nonNullCount, payloadBytes, valueBytes] = sizes[colIdx];
        if (columnSchema.type == pm_vector::ScalarType::STRING) {
            layerBytes += varint_size(columnSchema.nullable ? 3u : 2u);
            if (columnSchema.nullable) {
                layerBytes += estimate_stream_bytes(rowCount, estimate_bool_rle_payload_bytes(rowCount));
            }
            layerBytes += estimate_stream_bytes(nonNullCount, payloadBytes);
            layerBytes += estimate_stream_bytes(0u, valueBytes);
            continue;
        }

        if (columnSchema.nullable) {
            layerBytes += estimate_stream_bytes(rowCount, estimate_bool_rle_payload_bytes(rowCount));
        }
        if (columnSchema.type == pm_vector::ScalarType::BOOLEAN) {
            layerBytes += estimate_stream_bytes(nonNullCount, estimate_bool_rle_payload_bytes(nonNullCount));
        } else {
            layerBytes += estimate_stream_bytes(nonNullCount, payloadBytes);
        }
    }

    return layerBytes;
}

size_t estimate_point_tile_bytes(const pm_vector::FeatureTableSchema& schema,
    size_t rowCount, size_t vertexPayload, size_t idPayload,
    const std::vector<PropertySize>& properties) {
    if (rowCount == 0) return 0;

    size_t layerBytes = 0;
    layerBytes += varint_size(schema.layerName.size()) + schema.layerName.size();
    layerBytes += varint_size(schema.extent);
    layerBytes += varint_size(1u + schema.columns.size() + (schema.hasIdColumn ? 1u : 0u));
    layerBytes += varint_size(4u);
    if (schema.hasIdColumn) {
        layerBytes += 1u;
    }
    for (const auto& columnSchema : schema.columns) {
        switch (columnSchema.type) {
        case pm_vector::ScalarType::BOOLEAN:
        case pm_vector::ScalarType::INT_32:
        case pm_vector::ScalarType::FLOAT:
        case pm_vector::ScalarType::STRING:
            break;
        default:
            error("%s: unsupported scalar column type %d", __func__,
                static_cast<int>(columnSchema.type));
        }
        layerBytes += 1u;
        layerBytes += varint_size(columnSchema.name.size()) + columnSchema.name.size();
    }

    layerBytes += varint_size(2u);
    layerBytes += estimate_stream_bytes(rowCount, rowCount);
    layerBytes += estimate_stream_bytes(rowCount * 2u, vertexPayload);
    if (schema.hasIdColumn) {
        layerBytes += estimate_stream_bytes(rowCount, idPayload);
    }
    layerBytes += estimate_property_columns_bytes(schema, properties, rowCount);
    return varint_size(1u + layerBytes) + 1u + layerBytes;
}

size_t point_id_payload(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PointTileData& tile, size_t rowCount) {
    size_t bytes = 0;
    if (schema.hasIdColumn) {
        if (tile.featureIds.size() < rowCount) error("Point pyramid: missing feature IDs");
        for (size_t i = 0; i < rowCount; ++i) bytes += varint_size(tile.featureIds[i]);
    }
    return bytes;
}

size_t estimate_point_tile_bytes_prefix(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PointTileData& tile, size_t rowCount) {
    size_t vertexPayload = 0;
    int32_t prevX = 0;
    int32_t prevY = 0;
    for (size_t i = 0; i < rowCount; ++i) {
        const int32_t x = tile.localX[i];
        const int32_t y = tile.localY[i];
        vertexPayload += varint_size(pm_vector::encode_zigzag32(x - prevX));
        vertexPayload += varint_size(pm_vector::encode_zigzag32(y - prevY));
        prevX = x;
        prevY = y;
    }
    return estimate_point_tile_bytes(schema, rowCount, vertexPayload,
        point_id_payload(schema, tile, rowCount), summarize_properties(schema, tile.columns, nullptr, rowCount));
}

size_t estimate_polygon_tile_bytes_impl(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    const std::vector<uint32_t>* order,
    size_t rowCount) {
    if (rowCount == 0) {
        return 0;
    }
    auto row_at = [&](size_t i) -> uint32_t {
        return order == nullptr ? static_cast<uint32_t>(i) : (*order)[i];
    };

    size_t layerBytes = 0;
    layerBytes += varint_size(schema.layerName.size()) + schema.layerName.size();
    layerBytes += varint_size(schema.extent);
    layerBytes += varint_size(1u + schema.columns.size() + (schema.hasIdColumn ? 1u : 0u));
    layerBytes += varint_size(4u);
    if (schema.hasIdColumn) {
        layerBytes += 1u;
    }
    for (const auto& columnSchema : schema.columns) {
        switch (columnSchema.type) {
        case pm_vector::ScalarType::BOOLEAN:
        case pm_vector::ScalarType::INT_32:
        case pm_vector::ScalarType::FLOAT:
        case pm_vector::ScalarType::STRING:
            break;
        default:
            error("%s: unsupported scalar column type %d", __func__,
                static_cast<int>(columnSchema.type));
        }
        layerBytes += 1u;
        layerBytes += varint_size(columnSchema.name.size()) + columnSchema.name.size();
    }

    layerBytes += varint_size(4u);
    layerBytes += estimate_stream_bytes(rowCount, rowCount);

    size_t partPayload = 0;
    size_t ringPayload = 0;
    size_t vertexPayload = 0;
    size_t totalVertices = 0;
    int32_t prevX = 0;
    int32_t prevY = 0;
    for (size_t i = 0; i < rowCount; ++i) {
        const uint32_t row = row_at(i);
        const uint32_t beg = tile.ringOffsets[row];
        const uint32_t end = tile.ringOffsets[row + 1u];
        partPayload += varint_size(1u);
        ringPayload += varint_size(end - beg);
        totalVertices += static_cast<size_t>(end - beg);
        for (uint32_t v = beg; v < end; ++v) {
            const int32_t x = tile.localX[v];
            const int32_t y = tile.localY[v];
            vertexPayload += varint_size(pm_vector::encode_zigzag32(x - prevX));
            vertexPayload += varint_size(pm_vector::encode_zigzag32(y - prevY));
            prevX = x;
            prevY = y;
        }
    }
    layerBytes += estimate_stream_bytes(rowCount, partPayload);
    layerBytes += estimate_stream_bytes(rowCount, ringPayload);
    layerBytes += estimate_stream_bytes(totalVertices * 2u, vertexPayload);
    if (schema.hasIdColumn) {
        layerBytes += estimate_id_column_bytes(tile.featureIds, order, rowCount);
    }
    layerBytes += estimate_property_columns_bytes(schema, summarize_properties(schema, tile.columns, order, rowCount), rowCount);
    return varint_size(1u + layerBytes) + 1u + layerBytes;
}

size_t estimate_polygon_tile_bytes_full(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile) {
    return estimate_polygon_tile_bytes_impl(schema, tile, nullptr, tile.size());
}

size_t estimate_polygon_tile_bytes_prefix(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile, size_t rowCount) {
    return estimate_polygon_tile_bytes_impl(schema, tile, nullptr, rowCount);
}

std::vector<uint64_t> build_seed_row_priorities(uint32_t nRows, uint64_t seed) {
    std::vector<uint64_t> priorities(nRows, 0);
    std::mt19937_64 rng(seed);
    for (uint32_t i = 0; i < nRows; ++i) {
        priorities[i] = rng();
    }
    return priorities;
}

uint32_t shrink_target_count(uint32_t current, size_t budget, size_t observed) {
    if (current <= 1u || observed == 0u) {
        return current;
    }
    const double ratio = static_cast<double>(budget) / static_cast<double>(observed);
    uint32_t next = static_cast<uint32_t>(std::floor(static_cast<double>(current) * ratio * 0.95));
    if (next >= current) {
        next = current - 1u;
    }
    return std::max<uint32_t>(1u, next);
}

nlohmann::json build_pyramid_metadata(nlohmann::json metadata,
    const std::string& outPmtiles,
    uint8_t minZoom,
    uint8_t maxZoom,
    const std::string& generator) {
    if (!metadata.is_object()) {
        metadata = nlohmann::json::object();
    }
    metadata["name"] = basename(outPmtiles, true);
    metadata["generator"] = generator;
    metadata["zoom"] = static_cast<int32_t>(maxZoom);
    if (metadata.contains("vector_layers") && metadata["vector_layers"].is_array()) {
        for (auto& layer : metadata["vector_layers"]) {
            if (!layer.is_object()) {
                continue;
            }
            layer["minzoom"] = static_cast<int32_t>(minZoom);
            layer["maxzoom"] = static_cast<int32_t>(maxZoom);
        }
    }
    if (metadata.contains("tilestats") &&
        metadata["tilestats"].contains("layers") &&
        metadata["tilestats"]["layers"].is_array()) {
        for (auto& layer : metadata["tilestats"]["layers"]) {
            if (!layer.is_object()) {
                continue;
            }
            layer["minzoom"] = static_cast<int32_t>(minZoom);
            layer["maxzoom"] = static_cast<int32_t>(maxZoom);
        }
    }
    return metadata;
}

uint64_t read_local_varint(const uint8_t*& ptr, const uint8_t* end, const char* funcName) {
    uint64_t value = 0;
    uint32_t shift = 0;
    while (ptr < end) {
        const uint8_t byte = *ptr++;
        value |= static_cast<uint64_t>(byte & 0x7fu) << shift;
        if ((byte & 0x80u) == 0) {
            return value;
        }
        shift += 7u;
        if (shift >= 64u) {
            error("%s: varint is too long", funcName);
        }
    }
    error("%s: truncated varint", funcName);
    return 0;
}

std::vector<std::string> split_mvt_top_level_layers(const std::string& rawTile) {
    std::vector<std::string> out;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const uint8_t* end = ptr + rawTile.size();
    while (ptr < end) {
        const uint8_t* fieldStart = ptr;
        const uint64_t key = read_local_varint(ptr, end, __func__);
        const uint64_t field = key >> 3u;
        const uint64_t wire = key & 0x7u;
        if (wire != 2u) {
            error("%s: expected length-delimited MVT top-level field", __func__);
        }
        const uint64_t len = read_local_varint(ptr, end, __func__);
        if (len > static_cast<uint64_t>(end - ptr)) {
            error("%s: truncated MVT top-level field", __func__);
        }
        ptr += static_cast<size_t>(len);
        if (field == 3u) {
            out.emplace_back(reinterpret_cast<const char*>(fieldStart),
                static_cast<size_t>(ptr - fieldStart));
        }
    }
    return out;
}

std::vector<std::string> split_mlt_top_level_layers(const std::string& rawTile) {
    std::vector<std::string> out;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const uint8_t* end = ptr + rawTile.size();
    while (ptr < end) {
        const uint8_t* layerStart = ptr;
        const uint64_t len = read_local_varint(ptr, end, __func__);
        if (len == 0 || len > static_cast<uint64_t>(end - ptr)) {
            error("%s: malformed MLT top-level layer", __func__);
        }
        ptr += static_cast<size_t>(len);
        out.emplace_back(reinterpret_cast<const char*>(layerStart),
            static_cast<size_t>(ptr - layerStart));
    }
    return out;
}

std::vector<std::string> split_vector_top_level_layers(const std::string& rawTile, bool useMvt) {
    return useMvt ? split_mvt_top_level_layers(rawTile) : split_mlt_top_level_layers(rawTile);
}

bool decodes_as_point_layer(const std::string& rawLayer, bool useMvt) {
    try {
        const pm_vector::DecodedPointTile decoded = useMvt
            ? mvt_pmtiles::decode_point_tile(rawLayer)
            : mlt_pmtiles::decode_point_tile(rawLayer);
        return decoded.tile.size() > 0 || !decoded.schema.layerName.empty();
    } catch (const std::exception&) {
        return false;
    }
}

bool decodes_as_polygon_layer(const std::string& rawLayer, bool useMvt) {
    try {
        const pm_vector::DecodedPolygonTile decoded = useMvt
            ? mvt_pmtiles::decode_polygon_tile(rawLayer)
            : mlt_pmtiles::decode_polygon_tile(rawLayer);
        return decoded.tile.size() > 0 || !decoded.schema.layerName.empty();
    } catch (const std::exception&) {
        return false;
    }
}

struct SplitMixedSingleLevelResult {
    std::string pointFile;
    std::string polygonFile;
};

std::string make_temp_pmtiles_path(const std::string& outPmtiles, const std::string& label) {
    return outPmtiles + "." + label + "." + std::to_string(getpid()) + ".pmtiles";
}

pm_core::ArchiveOptions archive_options_like(const pm_core::LoadedPmtilesArchive& archive,
    nlohmann::json metadata,
    uint8_t minZoom,
    uint8_t maxZoom) {
    pm_core::ArchiveOptions options;
    options.tileType = archive.header.tile_type;
    options.tileCompression = archive.header.tile_compression;
    options.minZoom = minZoom;
    options.maxZoom = maxZoom;
    options.centerZoom = static_cast<uint8_t>(
        std::clamp<int32_t>(archive.header.center_zoom, minZoom, maxZoom));
    options.clustered = true;
    options.hasGeographicBounds = true;
    options.minLonE7 = archive.header.min_lon_e7;
    options.minLatE7 = archive.header.min_lat_e7;
    options.maxLonE7 = archive.header.max_lon_e7;
    options.maxLatE7 = archive.header.max_lat_e7;
    options.centerLonE7 = archive.header.center_lon_e7;
    options.centerLatE7 = archive.header.center_lat_e7;
    options.metadata = std::move(metadata);
    return options;
}

SplitMixedSingleLevelResult split_mixed_single_level_archive(const std::string& inPmtiles,
    const std::string& outPmtiles) {
    const pm_core::LoadedPmtilesArchive archive = pm_core::load_pmtiles_archive(inPmtiles);
    const bool useMvt = archive.header.tile_type == pmtiles::TILETYPE_MVT;
    if (archive.header.tile_type != pmtiles::TILETYPE_MLT && !useMvt) {
        error("%s: expected MLT or MVT PMTiles input, got tile_type=%u", __func__,
            static_cast<unsigned>(archive.header.tile_type));
    }
    if (archive.header.tile_compression != pmtiles::COMPRESSION_GZIP) {
        error("%s: only gzip-compressed PMTiles tiles are currently supported", __func__);
    }
    if (archive.entries.empty()) {
        error("%s: mixed PMTiles input has no tile entries", __func__);
    }
    const uint8_t sourceZoom = archive.entries.front().z;
    for (const auto& entry : archive.entries) {
        if (entry.z != sourceZoom) {
            error("%s: --mixed --in currently expects a single-level PMTiles input", __func__);
        }
    }

    std::vector<pm_core::EncodedTilePayload> pointTiles;
    std::vector<pm_core::EncodedTilePayload> polygonTiles;
    for (const auto& entry : archive.entries) {
        const std::string raw = pm_core::read_pmtiles_tile_payload(
            *archive.reader, archive.header, entry);
        std::string pointLayer;
        std::string polygonLayer;
        for (const std::string& layer : split_vector_top_level_layers(raw, useMvt)) {
            const bool isPoint = decodes_as_point_layer(layer, useMvt);
            const bool isPolygon = decodes_as_polygon_layer(layer, useMvt);
            if (isPoint == isPolygon) {
                error("%s: cannot classify mixed PMTiles layer at z=%u x=%u y=%u",
                    __func__, static_cast<unsigned>(entry.z), entry.x, entry.y);
            }
            if (isPoint) {
                if (!pointLayer.empty()) {
                    error("%s: multiple point layers found in mixed PMTiles tile z=%u x=%u y=%u",
                        __func__, static_cast<unsigned>(entry.z), entry.x, entry.y);
                }
                pointLayer = layer;
            } else {
                if (!polygonLayer.empty()) {
                    error("%s: multiple polygon layers found in mixed PMTiles tile z=%u x=%u y=%u",
                        __func__, static_cast<unsigned>(entry.z), entry.x, entry.y);
                }
                polygonLayer = layer;
            }
        }
        auto makePayload = [&](const std::string& layer) {
            pm_core::EncodedTilePayload payload;
            payload.z = entry.z;
            payload.x = entry.x;
            payload.y = entry.y;
            payload.tileId = pmtiles::zxy_to_tileid(entry.z, entry.x, entry.y);
            payload.compressedData = pm_core::gzip_compress(layer);
            return payload;
        };
        if (!pointLayer.empty()) {
            pointTiles.push_back(makePayload(pointLayer));
        }
        if (!polygonLayer.empty()) {
            polygonTiles.push_back(makePayload(polygonLayer));
        }
    }
    if (pointTiles.empty() || polygonTiles.empty()) {
        error("%s: mixed input must contain at least one point layer and one polygon layer", __func__);
    }

    SplitMixedSingleLevelResult out;
    out.pointFile = make_temp_pmtiles_path(outPmtiles, "point-source");
    out.polygonFile = make_temp_pmtiles_path(outPmtiles, "polygon-source");
    pm_core::write_pmtiles_archive(out.pointFile, std::move(pointTiles),
        archive_options_like(archive, archive.metadata, sourceZoom, sourceZoom));
    pm_core::write_pmtiles_archive(out.polygonFile, std::move(polygonTiles),
        archive_options_like(archive, archive.metadata, sourceZoom, sourceZoom));
    return out;
}

void append_json_array_unique_by_key(nlohmann::json& dst, const nlohmann::json& src,
    const std::string& key) {
    if (!src.is_array()) {
        return;
    }
    if (!dst.is_array()) {
        dst = nlohmann::json::array();
    }
    std::unordered_set<std::string> seen;
    for (const auto& item : dst) {
        if (item.is_object() && item.contains(key) && item[key].is_string()) {
            seen.insert(item[key].get<std::string>());
        }
    }
    for (const auto& item : src) {
        if (!item.is_object() || !item.contains(key) || !item[key].is_string()) {
            dst.push_back(item);
            continue;
        }
        if (seen.insert(item[key].get<std::string>()).second) {
            dst.push_back(item);
        }
    }
}

void append_schema_metadata_unique_by_layer(nlohmann::json& metadata,
    const nlohmann::json& schemaMetadata) {
    if (schemaMetadata.is_null()) {
        return;
    }
    nlohmann::json& dst = metadata[pm_vector::PUNKST_VECTOR_SCHEMA_METADATA_KEY];
    if (!dst.is_array()) {
        if (dst.is_object()) {
            nlohmann::json existing = dst;
            dst = nlohmann::json::array({existing});
        } else {
            dst = nlohmann::json::array();
        }
    }
    std::unordered_set<std::string> seen;
    for (const auto& item : dst) {
        if (item.is_object() && item.contains("layer") && item["layer"].is_string()) {
            seen.insert(item["layer"].get<std::string>());
        }
    }
    auto append_one = [&](const nlohmann::json& item) {
        if (!item.is_object() || !item.contains("layer") || !item["layer"].is_string()) {
            dst.push_back(item);
            return;
        }
        if (seen.insert(item["layer"].get<std::string>()).second) {
            dst.push_back(item);
        }
    };
    if (schemaMetadata.is_array()) {
        for (const auto& item : schemaMetadata) {
            append_one(item);
        }
    } else {
        append_one(schemaMetadata);
    }
}

void merge_mixed_metadata(nlohmann::json& metadata, const nlohmann::json& polygonMetadata) {
    if (!metadata.is_object()) {
        metadata = nlohmann::json::object();
    }
    if (polygonMetadata.contains("vector_layers")) {
        append_json_array_unique_by_key(metadata["vector_layers"],
            polygonMetadata["vector_layers"], "id");
    }
    if (polygonMetadata.contains("tilestats") &&
        polygonMetadata["tilestats"].contains("layers")) {
        append_json_array_unique_by_key(metadata["tilestats"]["layers"],
            polygonMetadata["tilestats"]["layers"], "layer");
        if (metadata["tilestats"].is_object() && metadata["tilestats"]["layers"].is_array()) {
            metadata["tilestats"]["layerCount"] = metadata["tilestats"]["layers"].size();
        }
    }
    if (polygonMetadata.contains(pm_vector::PUNKST_VECTOR_SCHEMA_METADATA_KEY)) {
        append_schema_metadata_unique_by_layer(metadata,
            polygonMetadata[pm_vector::PUNKST_VECTOR_SCHEMA_METADATA_KEY]);
    }
    for (const char* key : {"polygon_source", "polygon_pyramid_hint",
             "tile_buffer_rule", "tile_buffer_screen_px"}) {
        if (polygonMetadata.contains(key)) {
            metadata[key] = polygonMetadata[key];
        }
    }
}

void validate_mixed_archive_pair(const pm_core::LoadedPmtilesArchive& pointArchive,
    const pm_core::LoadedPmtilesArchive& polygonArchive,
    const char* fn) {
    if (pointArchive.header.tile_type != polygonArchive.header.tile_type) {
        error("%s: point and polygon PMTiles inputs must use the same tile type", fn);
    }
    if (pointArchive.header.tile_compression != pmtiles::COMPRESSION_GZIP ||
        polygonArchive.header.tile_compression != pmtiles::COMPRESSION_GZIP) {
        error("%s: only gzip-compressed PMTiles tiles are currently supported", fn);
    }
    if (pointArchive.header.tile_type != pmtiles::TILETYPE_MLT &&
        pointArchive.header.tile_type != pmtiles::TILETYPE_MVT) {
        error("%s: expected MLT or MVT PMTiles inputs", fn);
    }
    if (pointArchive.header.max_zoom != polygonArchive.header.max_zoom) {
        error("%s: point and polygon PMTiles inputs must have the same max zoom", fn);
    }
    if (pointArchive.header.min_zoom != polygonArchive.header.min_zoom) {
        error("%s: point and polygon PMTiles inputs must have the same min zoom", fn);
    }
}

void merge_point_polygon_pyramid_archives(const std::string& pointPmtiles,
    const std::string& polygonPmtiles,
    const std::string& outPmtiles) {
    const pm_core::LoadedPmtilesArchive pointArchive =
        pm_core::load_pmtiles_archive(pointPmtiles);
    const pm_core::LoadedPmtilesArchive polygonArchive =
        pm_core::load_pmtiles_archive(polygonPmtiles);
    validate_mixed_archive_pair(pointArchive, polygonArchive, __func__);

    std::map<uint64_t, pm_core::EncodedTilePayload> outTiles;
    auto appendArchive = [&](const pm_core::LoadedPmtilesArchive& archive, bool polygonLayer) {
        for (const auto& entry : archive.entries) {
            const uint64_t tileId = pmtiles::zxy_to_tileid(entry.z, entry.x, entry.y);
            auto& tile = outTiles[tileId];
            if (tile.compressedData.empty()) {
                tile.tileId = tileId;
                tile.z = entry.z;
                tile.x = entry.x;
                tile.y = entry.y;
            }
            const std::string raw = pm_core::read_pmtiles_tile_payload(
                *archive.reader, archive.header, entry);
            std::string combined = tile.compressedData.empty()
                ? std::string()
                : pm_core::gzip_decompress(tile.compressedData);
            if (polygonLayer) {
                combined.append(raw);
            } else {
                combined = raw + combined;
            }
            tile.compressedData = pm_core::gzip_compress(combined);
        }
    };
    appendArchive(pointArchive, false);
    appendArchive(polygonArchive, true);

    std::vector<pm_core::EncodedTilePayload> encoded;
    encoded.reserve(outTiles.size());
    for (auto& kv : outTiles) {
        encoded.push_back(std::move(kv.second));
    }

    nlohmann::json metadata = pointArchive.metadata;
    merge_mixed_metadata(metadata, polygonArchive.metadata);
    metadata = build_pyramid_metadata(metadata, outPmtiles,
        pointArchive.header.min_zoom, pointArchive.header.max_zoom,
        "punkst build-pyramid --mixed");

    pm_core::ArchiveOptions options = archive_options_like(pointArchive, std::move(metadata),
        pointArchive.header.min_zoom, pointArchive.header.max_zoom);
    options.minLonE7 = std::min(pointArchive.header.min_lon_e7, polygonArchive.header.min_lon_e7);
    options.minLatE7 = std::min(pointArchive.header.min_lat_e7, polygonArchive.header.min_lat_e7);
    options.maxLonE7 = std::max(pointArchive.header.max_lon_e7, polygonArchive.header.max_lon_e7);
    options.maxLatE7 = std::max(pointArchive.header.max_lat_e7, polygonArchive.header.max_lat_e7);
    pm_core::write_pmtiles_archive(outPmtiles, std::move(encoded), options);
}

std::vector<ParentBuildInput> enumerate_parent_tiles(
    const std::vector<pm_core::StoredTilePayloadRef>& currentLevel) {
    std::vector<ParentBuildInput> parents;
    parents.reserve(currentLevel.size());
    std::unordered_map<uint64_t, size_t> parentIndex;
    parentIndex.reserve(currentLevel.size());

    for (const auto& child : currentLevel) {
        if (child.z == 0) {
            continue;
        }
        const uint8_t pz = static_cast<uint8_t>(child.z - 1u);
        const uint32_t px = child.x / 2u;
        const uint32_t py = child.y / 2u;
        const uint64_t tileId = pmtiles::zxy_to_tileid(pz, px, py);
        auto [it, inserted] = parentIndex.emplace(tileId, parents.size());
        if (inserted) {
            ParentBuildInput parent;
            parent.z = pz;
            parent.x = px;
            parent.y = py;
            parent.tileId = tileId;
            parents.push_back(std::move(parent));
            it->second = parents.size() - 1u;
        }
        parents[it->second].children.push_back(&child);
    }
    return parents;
}

void parallel_for_tiles(size_t n, int32_t threads,
    const std::function<void(size_t)>& fn) {
    if (n == 0) {
        return;
    }
    if (threads > 1 && n > 1) {
        tbb::global_control limit(tbb::global_control::max_allowed_parallelism,
            static_cast<size_t>(threads));
        tbb::parallel_for(tbb::blocked_range<size_t>(0, n),
            [&](const tbb::blocked_range<size_t>& range) {
                for (size_t i = range.begin(); i != range.end(); ++i) {
                    fn(i);
                }
            });
    } else {
        for (size_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
}

struct PointOrder {
    uint64_t priority;
    int32_t x;
    int32_t y;
};

struct PointSummary {
    std::vector<PropertySize> properties;
    size_t idBytes = 0;
    std::vector<PointOrder> order;
};

struct PointParentSize {
    uint32_t rows = 0;
    size_t bytes = 0;
};

// Child sequences are in sampling order. Keep the same tie break as the
// original parent merge, including the order in which children were found.
template<class Visit>
void visit_parent_points(const ParentBuildInput& parent, uint32_t extent,
    const std::vector<PointSummary>& children, size_t limit, Visit visit) {
    struct Item {
        uint64_t priority;
        size_t child;
        size_t row;
        bool operator>(const Item& rhs) const {
            return std::tie(priority, child, row) > std::tie(rhs.priority, rhs.child, rhs.row);
        }
    };
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    for (size_t i = 0; i < children.size(); ++i) {
        if (!children[i].order.empty()) heap.push({children[i].order.front().priority, i, 0});
    }
    for (size_t count = 0; count < limit && !heap.empty(); ++count) {
        const Item item = heap.top();
        heap.pop();
        const auto& child = *parent.children[item.child];
        const auto& order = children[item.child].order;
        const auto& point = order[item.row];
        const int32_t x = pm_vector::remap_child_local_to_parent_local(point.x, child.x % 2u, extent);
        const int32_t y = pm_vector::remap_child_local_to_parent_local(point.y, child.y % 2u, extent);
        visit(item.child, item.row, point.priority, x, y);
        const size_t next = item.row + 1;
        if (next < order.size()) heap.push({order[next].priority, item.child, next});
    }
}

PointParentSize estimate_point_parent(const ParentBuildInput& parent,
    const pm_vector::FeatureTableSchema& schema, const std::vector<PointSummary>& children) {
    uint64_t rows = 0;
    size_t idBytes = 0;
    std::vector<PropertySize> properties(schema.columns.size());
    for (const auto& child : children) {
        rows += child.order.size();
        idBytes += child.idBytes;
        for (size_t i = 0; i < properties.size(); ++i) {
            properties[i].nonNullCount += child.properties[i].nonNullCount;
            properties[i].payloadBytes += child.properties[i].payloadBytes;
            properties[i].valueBytes += child.properties[i].valueBytes;
        }
    }
    if (rows > UINT32_MAX) error("Point pyramid: too many rows in parent tile %" PRIu64, parent.tileId);

    size_t vertexBytes = 0;
    int32_t prevX = 0, prevY = 0;
    visit_parent_points(parent, schema.extent, children, rows,
        [&](size_t, size_t, uint64_t, int32_t x, int32_t y) {
            vertexBytes += varint_size(pm_vector::encode_zigzag32(x - prevX));
            vertexBytes += varint_size(pm_vector::encode_zigzag32(y - prevY));
            prevX = x;
            prevY = y;
        });
    return {static_cast<uint32_t>(rows),
        estimate_point_tile_bytes(schema, rows, vertexBytes, idBytes, properties)};
}

PointParentTileCandidate make_point_candidate(const ParentBuildInput& parent,
    const pm_vector::FeatureTableSchema& schema, const std::vector<PointSummary>& children,
    const std::vector<pm_vector::PointTileData>& prefixes, uint32_t rows, uint32_t limit) {
    PointParentTileCandidate candidate;
    candidate.z = parent.z;
    candidate.x = parent.x;
    candidate.y = parent.y;
    candidate.tileId = parent.tileId;
    candidate.rawFeatureCount = rows;
    candidate.data = make_empty_point_tile_data(schema, limit);
    candidate.priorities.reserve(limit);
    visit_parent_points(parent, schema.extent, children, limit,
        [&](size_t child, size_t row, uint64_t priority, int32_t x, int32_t y) {
            pm_vector::append_point_row(schema, prefixes[child], row, x, y, candidate.data);
            candidate.priorities.push_back(priority);
        });
    return candidate;
}

uint32_t point_target_count(uint32_t rows, const BuildOptions& options, double levelRatio) {
    const auto scaled = static_cast<uint32_t>(std::floor(levelRatio * static_cast<double>(rows)));
    return std::min(rows, std::clamp<uint32_t>(scaled, 1, options.maxTileFeatures));
}

double point_level_ratio(const PointParentSize& maxSize, const BuildOptions& options) {
    const double ratioFeatures = maxSize.rows > static_cast<uint32_t>(options.maxTileFeatures)
        ? static_cast<double>(options.maxTileFeatures) / maxSize.rows : 1.0;
    const double estimatedBudget = static_cast<double>(options.maxTileBytes) * options.scaleFactorCompression;
    const double ratioBytes = estimatedBudget > 0.0 && maxSize.bytes > estimatedBudget
        ? estimatedBudget / static_cast<double>(maxSize.bytes) : 1.0;
    return std::min(ratioFeatures, ratioBytes);
}

std::optional<pm_core::EncodedTilePayload> encode_point_parent_candidate(
    const PointParentTileCandidate& candidate,
    const pm_vector::FeatureTableSchema& schema,
    const BuildOptions& options,
    double levelRatio,
    bool useMvt) {
    if (candidate.rawFeatureCount == 0) {
        return std::nullopt;
    }

    uint32_t targetCount = point_target_count(candidate.rawFeatureCount, options, levelRatio);
    if (candidate.data.size() < targetCount || candidate.priorities.size() < targetCount) {
        error("Point pyramid: missing sampled rows for tile %" PRIu64, candidate.tileId);
    }
    if (!candidate.data.featureIds.empty() && candidate.data.featureIds.size() != candidate.data.size()) {
        error("Point pyramid: inconsistent feature IDs in parent tile %" PRIu64, candidate.tileId);
    }

    const size_t estimatedBudget = static_cast<size_t>(
        std::floor(static_cast<double>(options.maxTileBytes) * options.scaleFactorCompression));

    while (targetCount > 0) {
        const size_t estimatedBytes = estimate_point_tile_bytes_prefix(
            schema, candidate.data, targetCount);
        if (targetCount > 1u && estimatedBytes > estimatedBudget) {
            targetCount = shrink_target_count(targetCount, estimatedBudget, estimatedBytes);
            continue;
        }

        const std::string raw = useMvt
            ? mvt_pmtiles::encode_point_tile_prefix(schema, candidate.data, targetCount, nullptr)
            : mlt_pmtiles::encode_point_tile_prefix(schema, candidate.data, targetCount, nullptr);
        std::string compressed = pm_core::gzip_compress(raw);
        if (compressed.size() <= static_cast<size_t>(options.maxTileBytes) || targetCount == 1u) {
            if (compressed.size() > static_cast<size_t>(options.maxTileBytes) && targetCount == 1u) {
                warning("%s: tile z=%u x=%u y=%u still exceeds --max-tile-bytes with one row (%zu bytes)",
                    __func__, static_cast<unsigned>(candidate.z), candidate.x, candidate.y, compressed.size());
            }
            return pm_core::EncodedTilePayload{candidate.tileId, candidate.z, candidate.x, candidate.y,
                targetCount, std::move(compressed)};
        }
        targetCount = shrink_target_count(targetCount,
            static_cast<size_t>(options.maxTileBytes), compressed.size());
    }

    return std::nullopt;
}

uint64_t fnv1a_append(uint64_t state, const void* data, size_t nBytes) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nBytes; ++i) {
        state ^= static_cast<uint64_t>(bytes[i]);
        state *= kFnvPrime;
    }
    return state;
}

uint64_t hash_priority_key(const std::string& key) {
    return fnv1a_append(kFnvOffsetBasis, key.data(), key.size());
}

double compute_ring_area_abs(const std::vector<std::pair<double, double>>& ring) {
    if (ring.size() < 3) {
        return 0.0;
    }
    const size_t n = (ring.size() >= 2 && ring.front() == ring.back()) ? ring.size() - 1 : ring.size();
    if (n < 3) {
        return 0.0;
    }
    double twiceArea = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const size_t j = (i + 1u == n) ? 0u : (i + 1u);
        twiceArea += ring[i].first * ring[j].second - ring[i].second * ring[j].first;
    }
    return std::abs(twiceArea) * 0.5;
}

uint64_t make_random_priority(const std::string& canonicalKey) {
    return hash_priority_key(canonicalKey);
}

uint64_t make_area_priority(const std::string& canonicalKey, double area) {
    if (!(area > 0.0) || !std::isfinite(area)) {
        return make_random_priority(canonicalKey);
    }
    const uint64_t areaBits = bit_cast_compat<uint64_t>(area);
    const uint64_t major = (~areaBits) & 0xffffffffffff0000ull;
    return major | (hash_priority_key(canonicalKey) & 0xffffull);
}

PolygonGeometryBackendKind parse_polygon_geometry_backend_kind(const std::string& name) {
    if (name == "hexgrid") {
        return PolygonGeometryBackendKind::Hexgrid;
    }
    if (name == "polygon_table") {
        return PolygonGeometryBackendKind::PolygonTable;
    }
    error("%s: unsupported polygon geometry backend %s", __func__, name.c_str());
    return PolygonGeometryBackendKind::Hexgrid;
}

simple_polygon_pmtiles::PolygonBoundaryMode parse_polygon_boundary_mode(
    const std::string& name) {
    if (name.empty() || name == "buffer_clip_duplicate") {
        return simple_polygon_pmtiles::PolygonBoundaryMode::BufferClipDuplicate;
    }
    if (name == "no_clipping_duplicate") {
        return simple_polygon_pmtiles::PolygonBoundaryMode::NoClippingDuplicate;
    }
    if (name == "single_tile_no_duplication") {
        return simple_polygon_pmtiles::PolygonBoundaryMode::SingleTileNoDuplication;
    }
    error("%s: unsupported polygon boundary mode %s", __func__, name.c_str());
    return simple_polygon_pmtiles::PolygonBoundaryMode::BufferClipDuplicate;
}

size_t find_schema_column_by_name(const pm_vector::FeatureTableSchema& schema,
    const std::string& name) {
    for (size_t i = 0; i < schema.columns.size(); ++i) {
        if (schema.columns[i].name == name) {
            return i;
        }
    }
    return schema.columns.size();
}

std::string canonical_key_for_polygon_row(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row,
    const PolygonSourceDescriptor& descriptor) {
    if (descriptor.useFeatureId) {
        if (row >= tile.featureIds.size()) {
            error("%s: polygon feature ID missing for row %zu", __func__, row);
        }
        const uint64_t featureId = tile.featureIds[row];
        std::string key;
        key.reserve(1u + sizeof(featureId));
        key.push_back('\x02');
        key.append(reinterpret_cast<const char*>(&featureId), sizeof(featureId));
        return key;
    }
    std::string key;
    key.reserve(descriptor.canonicalFields.size() * 16u);
    for (const auto& field : descriptor.canonicalFields) {
        const auto& column = tile.columns[field.columnIndex];
        const bool present = column_value_present(column, row);
        key.push_back(static_cast<char>(field.type));
        key.push_back(present ? '\x01' : '\x00');
        key.push_back('\x1f');
        key.append(field.name);
        key.push_back('\x1e');
        if (!present) {
            key.push_back('\x00');
            continue;
        }
        switch (field.type) {
        case pm_vector::ScalarType::INT_32: {
            const int32_t value = column.intValues[row];
            key.append(reinterpret_cast<const char*>(&value), sizeof(value));
            break;
        }
        case pm_vector::ScalarType::FLOAT: {
            const uint32_t bits = bit_cast_compat<uint32_t>(column.floatValues[row]);
            key.append(reinterpret_cast<const char*>(&bits), sizeof(bits));
            break;
        }
        case pm_vector::ScalarType::STRING: {
            const auto& value = column.stringValues[row];
            const uint32_t len = static_cast<uint32_t>(value.size());
            key.append(reinterpret_cast<const char*>(&len), sizeof(len));
            key.append(value);
            break;
        }
        default:
            error("%s: unsupported canonical field type for polygon pyramid", __func__);
        }
        key.push_back('\x1d');
    }
    return key;
}

int32_t require_polygon_row_int(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row,
    size_t columnIndex) {
    if (columnIndex >= schema.columns.size()) {
        error("%s: polygon canonical column index out of range", __func__);
    }
    if (schema.columns[columnIndex].type != pm_vector::ScalarType::INT_32) {
        error("%s: polygon canonical column %s must be INT_32", __func__,
            schema.columns[columnIndex].name.c_str());
    }
    const auto& column = tile.columns[columnIndex];
    if (!column_value_present(column, row)) {
        error("%s: polygon canonical column %s is unexpectedly null", __func__,
            schema.columns[columnIndex].name.c_str());
    }
    return column.intValues[row];
}

std::string require_polygon_row_string(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row,
    size_t columnIndex) {
    if (columnIndex >= schema.columns.size()) {
        error("%s: polygon canonical column index out of range", __func__);
    }
    if (schema.columns[columnIndex].type != pm_vector::ScalarType::STRING) {
        error("%s: polygon canonical column %s must be STRING", __func__,
            schema.columns[columnIndex].name.c_str());
    }
    const auto& column = tile.columns[columnIndex];
    if (!column_value_present(column, row)) {
        error("%s: polygon canonical column %s is unexpectedly null", __func__,
            schema.columns[columnIndex].name.c_str());
    }
    return column.stringValues[row];
}

uint64_t require_polygon_row_feature_id(const pm_vector::PolygonTileData& tile,
    size_t row) {
    if (row >= tile.featureIds.size()) {
        error("%s: polygon feature ID missing for row %zu", __func__, row);
    }
    return tile.featureIds[row];
}

std::string polygon_source_lookup_id(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row,
    const PolygonSourceDescriptor& descriptor) {
    if (descriptor.useFeatureId) {
        return std::to_string(require_polygon_row_feature_id(tile, row));
    }
    return require_polygon_row_string(schema, tile, row, descriptor.polygonIdColumn);
}

std::vector<std::pair<double, double>> extract_polygon_row_world_ring(
    const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row,
    uint8_t z,
    uint32_t x,
    uint32_t y) {
    if (row + 1u >= tile.ringOffsets.size()) {
        error("%s: polygon row %zu is out of range for ringOffsets", __func__, row);
    }
    const uint32_t beg = tile.ringOffsets[row];
    const uint32_t end = tile.ringOffsets[row + 1u];
    if (end < beg || end > tile.localX.size() || end > tile.localY.size()) {
        error("%s: invalid ring offset range [%u, %u)", __func__, beg, end);
    }
    double tileMinX = 0.0;
    double tileMaxY = 0.0;
    double tileMaxX = 0.0;
    double tileMinY = 0.0;
    pm_core::tilecoord_to_epsg3857(x, y, 0.0, 0.0, z, tileMinX, tileMaxY);
    pm_core::tilecoord_to_epsg3857(x, y, 256.0, 256.0, z, tileMaxX, tileMinY);
    const double tileWidth = tileMaxX - tileMinX;
    const double tileHeight = tileMaxY - tileMinY;
    std::vector<std::pair<double, double>> ring;
    ring.reserve(end - beg);
    for (uint32_t i = beg; i < end; ++i) {
        const double worldX = tileMinX +
            (static_cast<double>(tile.localX[i]) / static_cast<double>(schema.extent)) * tileWidth;
        const double worldY = tileMaxY -
            (static_cast<double>(tile.localY[i]) / static_cast<double>(schema.extent)) * tileHeight;
        ring.emplace_back(worldX, worldY);
    }
    return ring;
}

simple_polygon_pmtiles::PolygonFeatureProperties extract_polygon_properties(
    const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row) {
    simple_polygon_pmtiles::PolygonFeatureProperties props;
    for (size_t colIdx = 0; colIdx < schema.columns.size(); ++colIdx) {
        const auto& colSchema = schema.columns[colIdx];
        const auto& col = tile.columns[colIdx];
        const bool present = column_value_present(col, row);
        switch (colSchema.type) {
        case pm_vector::ScalarType::INT_32:
            props.intValues.push_back(present ? std::optional<int32_t>(col.intValues[row]) : std::nullopt);
            break;
        case pm_vector::ScalarType::FLOAT:
            props.floatValues.push_back(present ? std::optional<float>(col.floatValues[row]) : std::nullopt);
            break;
        case pm_vector::ScalarType::STRING:
            props.stringValues.push_back(present ? std::optional<std::string>(col.stringValues[row]) : std::nullopt);
            break;
        default:
            error("%s: unsupported polygon property type %d", __func__,
                static_cast<int>(colSchema.type));
        }
    }
    return props;
}

std::vector<std::pair<double, double>> build_pointy_hex_ring(double centerX,
    double centerY,
    double hexGridDistScaled) {
    const double edge = hexGridDistScaled / kSqrt3;
    std::vector<std::pair<double, double>> out;
    out.reserve(6);
    for (int i = 0; i < 6; ++i) {
        const double angle = (30.0 + 60.0 * static_cast<double>(i)) * kPi / 180.0;
        out.emplace_back(centerX + edge * std::cos(angle),
            centerY + edge * std::sin(angle));
    }
    return out;
}

std::pair<uint32_t, uint32_t> assign_tile_from_world_center(double centerX, double centerY,
    uint8_t zoom) {
    int64_t tileX = 0;
    int64_t tileY = 0;
    double localX = 0.0;
    double localY = 0.0;
    pm_core::epsg3857_to_tilecoord(centerX, centerY, zoom, tileX, tileY, localX, localY);
    const int64_t maxTileIndex = static_cast<int64_t>((uint64_t{1} << zoom) - 1u);
    tileX = std::clamp(tileX, int64_t{0}, maxTileIndex);
    tileY = std::clamp(tileY, int64_t{0}, maxTileIndex);
    return {
        static_cast<uint32_t>(tileX),
        static_cast<uint32_t>(tileY),
    };
}

std::pair<uint32_t, uint32_t> assign_tile_from_global_ring(
    const std::vector<std::pair<int64_t, int64_t>>& globalRing,
    uint8_t sourceZoom,
    uint32_t sourceExtent,
    uint8_t targetZoom) {
    if (globalRing.empty()) {
        return {0u, 0u};
    }
    if (sourceZoom < targetZoom) {
        error("%s: source zoom must be >= target zoom for global polygon assignment", __func__);
    }
    std::vector<int64_t> xs;
    std::vector<int64_t> ys;
    xs.reserve(globalRing.size());
    ys.reserve(globalRing.size());
    for (const auto& pt : globalRing) {
        xs.push_back(pt.first);
        ys.push_back(pt.second);
    }
    const int64_t centerX = median_int64(std::move(xs));
    const int64_t centerY = median_int64(std::move(ys));
    const uint64_t scale = uint64_t{1} << static_cast<uint32_t>(sourceZoom - targetZoom);
    const int64_t tileSpan = static_cast<int64_t>(sourceExtent) * static_cast<int64_t>(scale);
    const int64_t maxTileIndex = static_cast<int64_t>((uint64_t{1} << targetZoom) - 1u);
    const int64_t tileX = std::clamp(centerX / tileSpan, int64_t{0}, maxTileIndex);
    const int64_t tileY = std::clamp(centerY / tileSpan, int64_t{0}, maxTileIndex);
    return {
        static_cast<uint32_t>(tileX),
        static_cast<uint32_t>(tileY),
    };
}

std::vector<std::pair<double, double>> reconstruct_polygon_ring(
    const PolygonSourceDescriptor& descriptor,
    const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PolygonTileData& tile,
    size_t row) {
    switch (descriptor.backend) {
    case PolygonGeometryBackendKind::Hexgrid: {
        if (descriptor.hexOrientation != "pointy") {
            error("%s: unsupported hex orientation %s", __func__,
                descriptor.hexOrientation.c_str());
        }
        const int32_t hexQ = require_polygon_row_int(schema, tile, row, descriptor.hexQColumn);
        const int32_t hexR = require_polygon_row_int(schema, tile, row, descriptor.hexRColumn);
        HexGrid scaledGrid(descriptor.hexGridDistScaled / kSqrt3, true);
        double centerX = 0.0;
        double centerY = 0.0;
        scaledGrid.axial_to_cart(centerX, centerY, hexQ, hexR);
        return build_pointy_hex_ring(centerX, centerY, descriptor.hexGridDistScaled);
    }
    case PolygonGeometryBackendKind::PolygonTable: {
        if (!descriptor.polygonTable) {
            error("%s: polygon_table backend requires a loaded polygon table", __func__);
        }
        const std::string polygonId = polygon_source_lookup_id(
            schema, tile, row, descriptor);
        const SimplePolygonRecord* record = descriptor.polygonTable->find(polygonId);
        if (record == nullptr) {
            error("%s: polygon ID %s was not found in the source geometry table",
                __func__, polygonId.c_str());
        }
        std::vector<std::pair<double, double>> ring;
        ring.reserve(record->globalRing.size());
        const double worldPerGlobal =
            40075016.68557849 /
            (static_cast<double>(uint64_t{1} << descriptor.sourceZoom) * static_cast<double>(descriptor.sourceExtent));
        for (const auto& pt : record->globalRing) {
            const double worldX = static_cast<double>(pt.first) * worldPerGlobal - 20037508.342789244;
            const double worldY = 20037508.342789244 - static_cast<double>(pt.second) * worldPerGlobal;
            ring.emplace_back(worldX, worldY);
        }
        return ring;
    }
    }
    error("%s: unsupported polygon geometry backend", __func__);
    return {};
}

PolygonSourceDescriptor resolve_polygon_source_descriptor(
    const nlohmann::json& metadata,
    const pm_vector::FeatureTableSchema& schema,
    const BuildOptions& options) {
    if (!metadata.is_object()) {
        error("%s: polygon PMTiles metadata must be a JSON object", __func__);
    }
    if (!metadata.contains("polygon_source") || !metadata["polygon_source"].is_object()) {
        error("%s: polygon PMTiles metadata is missing polygon_source", __func__);
    }
    if (!metadata.contains("polygon_pyramid_hint") || !metadata["polygon_pyramid_hint"].is_object()) {
        error("%s: polygon PMTiles metadata is missing polygon_pyramid_hint", __func__);
    }
    const auto& source = metadata["polygon_source"];
    const auto& hint = metadata["polygon_pyramid_hint"];

    PolygonSourceDescriptor out;
    out.backendName = source.value("geometry_backend",
        source.value("family", std::string()));
    if (out.backendName.empty()) {
        error("%s: polygon_source.geometry_backend (or family) is required", __func__);
    }
    out.backend = parse_polygon_geometry_backend_kind(out.backendName);
    out.priorityMode = options.polygonPriorityMode;
    out.writerOptions.extent = schema.extent;
    out.writerOptions.tileBufferPixels = !std::isnan(options.tileBufferPixels) ?
        options.tileBufferPixels : hint.value("buffer_screen_px", 5.0);
    out.writerOptions.clipScale = 1024;
    out.writerOptions.coordScale = metadata.value("coord_scale", 1.0);
    out.writerOptions.boundaryMode = parse_polygon_boundary_mode(
        hint.value("boundary_mode", source.value("boundary_mode", std::string())));
    if (options.polygonNoClipping) {
        out.writerOptions.boundaryMode =
            simple_polygon_pmtiles::PolygonBoundaryMode::NoClippingDuplicate;
    }
    if (options.polygonNoDuplication) {
        out.writerOptions.boundaryMode =
            simple_polygon_pmtiles::PolygonBoundaryMode::SingleTileNoDuplication;
    }
    std::vector<std::string> canonicalFieldNames;
    if (hint.contains("canonical_id_fields") && hint["canonical_id_fields"].is_array()) {
        for (const auto& item : hint["canonical_id_fields"]) {
            if (!item.is_string()) {
                error("%s: canonical_id_fields entries must be strings", __func__);
            }
            canonicalFieldNames.push_back(item.get<std::string>());
        }
    }
    if (!options.polygonIdColumn.empty()) {
        canonicalFieldNames.clear();
        canonicalFieldNames.push_back(options.polygonIdColumn);
        out.useFeatureId = false;
    } else if (schema.hasIdColumn) {
        canonicalFieldNames.clear();
        out.useFeatureId = true;
    }
    if (canonicalFieldNames.empty() && !out.useFeatureId &&
        out.backend == PolygonGeometryBackendKind::PolygonTable) {
        error("%s: polygon_table backend requires an MLT feature ID column by default; "
            "use --polygon-id-col to override with a property column", __func__);
    }
    if (canonicalFieldNames.empty() && !out.useFeatureId) {
        error("%s: polygon pyramid inputs require either an MLT feature ID column or --polygon-id-col",
            __func__);
    }
    for (const auto& name : canonicalFieldNames) {
        bool found = false;
        for (size_t colIdx = 0; colIdx < schema.columns.size(); ++colIdx) {
            if (schema.columns[colIdx].name == name) {
                out.canonicalFields.push_back(ResolvedCanonicalField{
                    colIdx, schema.columns[colIdx].type, name
                });
                found = true;
                break;
            }
        }
        if (!found) {
            error("%s: canonical polygon ID field %s was not found in the tile schema",
                __func__, name.c_str());
        }
    }

    if (out.backend == PolygonGeometryBackendKind::Hexgrid) {
        if (!source.contains("parameters") || !source["parameters"].is_object()) {
            error("%s: polygon_source.parameters is required for hexgrid polygon pyramids", __func__);
        }
        const auto& params = source["parameters"];
        out.hexGridDistScaled = params.value("hex_grid_dist_scaled", -1.0);
        if (!(out.hexGridDistScaled > 0.0)) {
            error("%s: polygon_source.parameters.hex_grid_dist_scaled must be positive", __func__);
        }
        out.hexOrientation = params.value("hex_orientation", std::string("pointy"));
        out.hexQColumn = find_schema_column_by_name(schema, "hex_q");
        out.hexRColumn = find_schema_column_by_name(schema, "hex_r");
        if (out.hexQColumn == std::numeric_limits<size_t>::max() ||
            out.hexRColumn == std::numeric_limits<size_t>::max()) {
            error("%s: hexgrid polygon pyramids require schema columns hex_q and hex_r", __func__);
        }
    } else if (out.backend == PolygonGeometryBackendKind::PolygonTable) {
        if (!out.useFeatureId &&
            (out.canonicalFields.size() != 1u ||
             out.canonicalFields.front().type != pm_vector::ScalarType::STRING)) {
            error("%s: polygon_table backend requires exactly one STRING canonical ID field",
                __func__);
        }
        if (!out.useFeatureId) {
            out.polygonIdColumn = out.canonicalFields.front().columnIndex;
        }
    } else {
        error("%s: polygon pyramid builder currently supports only known polygon geometry backends", __func__);
    }

    return out;
}

std::vector<uint64_t> build_polygon_seed_priorities(
    const pm_vector::DecodedPolygonTile& decoded,
    const PolygonSourceDescriptor& descriptor) {
    std::vector<uint64_t> priorities(decoded.tile.size(), 0);
    for (size_t row = 0; row < decoded.tile.size(); ++row) {
        const std::string key = canonical_key_for_polygon_row(
            decoded.schema, decoded.tile, row, descriptor);
        if (descriptor.priorityMode == PolygonPriorityMode::Area) {
            double area = 0.0;
            if (descriptor.backend == PolygonGeometryBackendKind::PolygonTable) {
                const std::string polygonId = polygon_source_lookup_id(
                    decoded.schema, decoded.tile, row, descriptor);
                const SimplePolygonRecord* record = descriptor.polygonTable ?
                    descriptor.polygonTable->find(polygonId) : nullptr;
                if (record != nullptr) {
                    area = record->area;
                } else {
                    priorities[row] = make_random_priority(key);
                    continue;
                }
            } else {
                const auto ring = reconstruct_polygon_ring(descriptor, decoded.schema, decoded.tile, row);
                area = compute_ring_area_abs(ring);
            }
            priorities[row] = make_area_priority(key, area);
        } else {
            priorities[row] = make_random_priority(key);
        }
    }
    return priorities;
}

std::vector<std::pair<int64_t, int64_t>> extract_polygon_row_global_ring(
    const pm_vector::DecodedPolygonTile& decoded,
    size_t row,
    uint8_t z,
    uint32_t x,
    uint32_t y) {
    if (row + 1u >= decoded.tile.ringOffsets.size()) {
        error("%s: polygon row %zu is out of range for ringOffsets", __func__, row);
    }
    const uint32_t beg = decoded.tile.ringOffsets[row];
    const uint32_t end = decoded.tile.ringOffsets[row + 1u];
    std::vector<std::pair<int64_t, int64_t>> ring;
    ring.reserve(end - beg);
    const int64_t tileOffsetX = static_cast<int64_t>(x) * static_cast<int64_t>(decoded.schema.extent);
    const int64_t tileOffsetY = static_cast<int64_t>(y) * static_cast<int64_t>(decoded.schema.extent);
    for (uint32_t i = beg; i < end; ++i) {
        ring.emplace_back(tileOffsetX + static_cast<int64_t>(decoded.tile.localX[i]),
            tileOffsetY + static_cast<int64_t>(decoded.tile.localY[i]));
    }
    return ring;
}

PolygonParentTileCandidate build_polygon_parent_candidate(const ParentBuildInput& input,
    const pm_vector::FeatureTableSchema& schema,
    const PolygonSourceDescriptor& descriptor,
    int blobFd,
    int priorityFd,
    bool useMvt) {
    PolygonParentTileCandidate candidate;
    candidate.z = input.z;
    candidate.x = input.x;
    candidate.y = input.y;
    candidate.tileId = input.tileId;
    candidate.data = make_empty_polygon_tile_data(schema);

    struct ChildSequence {
        pm_vector::DecodedPolygonTile decoded;
        std::vector<uint64_t> priorities;
        std::vector<uint32_t> order;
        bool useIdentityOrder = false;
        size_t totalRows = 0;
    };
    std::vector<ChildSequence> children;
    children.reserve(input.children.size());
    size_t totalRows = 0;
    for (const auto* child : input.children) {
        const std::string compressed = read_stored_tile_blob(blobFd, *child);
        const std::string raw = pm_core::gzip_decompress(compressed);
        ChildSequence childSeq;
        childSeq.decoded = useMvt ? mvt_pmtiles::decode_polygon_tile(raw) : mlt_pmtiles::decode_polygon_tile(raw);
        if (useMvt) {
            align_mvt_polygon_tile_to_schema(childSeq.decoded, schema);
        }
        validate_schema_equal(schema, childSeq.decoded.schema, "building polygon pyramid parent tiles");
        childSeq.priorities = read_priority_store(priorityFd, *child);
        childSeq.totalRows = childSeq.decoded.tile.size();
        if (childSeq.priorities.size() != childSeq.totalRows) {
            error("%s: priority count mismatch for polygon child tile z=%u x=%u y=%u",
                __func__, static_cast<unsigned>(child->z), child->x, child->y);
        }
        if (child->prioritiesSorted) {
            childSeq.useIdentityOrder = true;
        } else {
            childSeq.order.resize(childSeq.totalRows);
            std::iota(childSeq.order.begin(), childSeq.order.end(), 0u);
            std::sort(childSeq.order.begin(), childSeq.order.end(),
                [&](uint32_t lhs, uint32_t rhs) {
                    return childSeq.priorities[lhs] < childSeq.priorities[rhs];
                });
        }
        totalRows += childSeq.totalRows;
        children.push_back(std::move(childSeq));
    }

    struct HeapItem {
        uint64_t priority = 0;
        size_t childIndex = 0;
        size_t position = 0;
    };
    struct HeapGreater {
        bool operator()(const HeapItem& lhs, const HeapItem& rhs) const {
            if (lhs.priority != rhs.priority) {
                return lhs.priority > rhs.priority;
            }
            if (lhs.childIndex != rhs.childIndex) {
                return lhs.childIndex > rhs.childIndex;
            }
            return lhs.position > rhs.position;
        }
    };
    auto child_row_at = [&](const ChildSequence& childSeq, size_t pos) -> uint32_t {
        return childSeq.useIdentityOrder ? static_cast<uint32_t>(pos) : childSeq.order[pos];
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, HeapGreater> heap;
    for (size_t i = 0; i < children.size(); ++i) {
        if (children[i].totalRows == 0) {
            continue;
        }
        const uint32_t row = child_row_at(children[i], 0);
        heap.push(HeapItem{children[i].priorities[row], i, 0});
    }

    std::unordered_set<std::string> seen;
    seen.reserve(totalRows);
    while (!heap.empty()) {
        const HeapItem item = heap.top();
        heap.pop();
        const ChildSequence& childSeq = children[item.childIndex];
        const uint32_t row = child_row_at(childSeq, item.position);
        const std::string key = canonical_key_for_polygon_row(
            childSeq.decoded.schema, childSeq.decoded.tile, row, descriptor);
        if (seen.insert(key).second) {
            const auto props = extract_polygon_properties(childSeq.decoded.schema,
                childSeq.decoded.tile, row);
            auto writerOptions = descriptor.writerOptions;
            writerOptions.zoom = input.z;
            size_t appended = 0;
            const uint64_t featureId = childSeq.decoded.tile.featureIds.empty() ? 0u :
                childSeq.decoded.tile.featureIds[row];
            bool skippedForSourceIssue = false;
            if (descriptor.backend == PolygonGeometryBackendKind::PolygonTable) {
                const std::string polygonId = polygon_source_lookup_id(
                    childSeq.decoded.schema, childSeq.decoded.tile, row, descriptor);
                const SimplePolygonIssueReason issue = descriptor.polygonTable ?
                    descriptor.polygonTable->issue_reason(polygonId) :
                    SimplePolygonIssueReason::None;
                if (issue == SimplePolygonIssueReason::Multipolygon) {
                    ++candidate.repairedMultipolygon;
                }
                const SimplePolygonRecord* record = descriptor.polygonTable ?
                    descriptor.polygonTable->find(polygonId) : nullptr;
                if (record == nullptr) {
                    ++candidate.droppedDegenerate;
                    skippedForSourceIssue = true;
                }
                if (!skippedForSourceIssue) {
                    if (writerOptions.boundaryMode ==
                        simple_polygon_pmtiles::PolygonBoundaryMode::SingleTileNoDuplication) {
                        const auto [assignedTileX, assignedTileY] = assign_tile_from_global_ring(
                            record->globalRing, descriptor.sourceZoom, descriptor.sourceExtent, input.z);
                        if (assignedTileX != input.x || assignedTileY != input.y) {
                            skippedForSourceIssue = true;
                        }
                    }
                }
                if (!skippedForSourceIssue) {
                    appended = simple_polygon_pmtiles::append_simple_polygon_global_feature_to_tile(
                        candidate.data, schema, record->globalRing, featureId, props, input.x, input.y,
                        descriptor.sourceZoom, writerOptions);
                }
            } else {
                if (writerOptions.boundaryMode ==
                    simple_polygon_pmtiles::PolygonBoundaryMode::SingleTileNoDuplication) {
                    const int32_t hexQ = require_polygon_row_int(
                        childSeq.decoded.schema, childSeq.decoded.tile, row, descriptor.hexQColumn);
                    const int32_t hexR = require_polygon_row_int(
                        childSeq.decoded.schema, childSeq.decoded.tile, row, descriptor.hexRColumn);
                    HexGrid scaledGrid(descriptor.hexGridDistScaled / kSqrt3, true);
                    double centerX = 0.0;
                    double centerY = 0.0;
                    scaledGrid.axial_to_cart(centerX, centerY, hexQ, hexR);
                    const auto [assignedTileX, assignedTileY] =
                        assign_tile_from_world_center(centerX, centerY, input.z);
                    if (assignedTileX != input.x || assignedTileY != input.y) {
                        skippedForSourceIssue = true;
                    }
                }
                auto ring = reconstruct_polygon_ring(descriptor, childSeq.decoded.schema,
                    childSeq.decoded.tile, row);
                if (!skippedForSourceIssue) {
                appended = simple_polygon_pmtiles::append_simple_polygon_feature_to_tile(
                    candidate.data, schema, ring, featureId, props, input.x, input.y, writerOptions);
                }
            }
            if (!skippedForSourceIssue && appended == 0) {
                ++candidate.droppedDegenerate;
            }
            for (size_t i = 0; i < appended; ++i) {
                candidate.priorities.push_back(item.priority);
            }
        }
        const size_t nextPos = item.position + 1u;
        if (nextPos < childSeq.totalRows) {
            const uint32_t nextRow = child_row_at(childSeq, nextPos);
            heap.push(HeapItem{childSeq.priorities[nextRow], item.childIndex, nextPos});
        }
    }

    candidate.rawFeatureCount = static_cast<uint32_t>(candidate.data.size());
    if (candidate.rawFeatureCount > 0) {
        candidate.estimatedBytes = estimate_polygon_tile_bytes_full(schema, candidate.data);
    }
    return candidate;
}

std::optional<EncodedParentTile> encode_polygon_parent_candidate(
    const PolygonParentTileCandidate& candidate,
    const pm_vector::FeatureTableSchema& schema,
    const BuildOptions& options,
    double levelRatio,
    bool useMvt) {
    if (candidate.rawFeatureCount == 0) {
        return std::nullopt;
    }

    uint32_t targetCount = static_cast<uint32_t>(
        std::floor(levelRatio * static_cast<double>(candidate.rawFeatureCount)));
    targetCount = std::min<uint32_t>(targetCount, static_cast<uint32_t>(options.maxTileFeatures));
    if (targetCount == 0) {
        targetCount = 1;
    }
    targetCount = std::min<uint32_t>(targetCount, candidate.rawFeatureCount);

    const size_t estimatedBudget = static_cast<size_t>(
        std::floor(static_cast<double>(options.maxTileBytes) * options.scaleFactorCompression));

    while (targetCount > 0) {
        const size_t estimatedBytes = estimate_polygon_tile_bytes_prefix(
            schema, candidate.data, targetCount);
        if (targetCount > 1u && estimatedBytes > estimatedBudget) {
            targetCount = shrink_target_count(targetCount, estimatedBudget, estimatedBytes);
            continue;
        }

        const std::string raw = useMvt
            ? mvt_pmtiles::encode_polygon_tile_prefix(schema, candidate.data, targetCount, nullptr)
            : mlt_pmtiles::encode_polygon_tile_prefix(schema, candidate.data, targetCount, nullptr);
        std::string compressed = pm_core::gzip_compress(raw);
        if (compressed.size() <= static_cast<size_t>(options.maxTileBytes) || targetCount == 1u) {
            if (compressed.size() > static_cast<size_t>(options.maxTileBytes) && targetCount == 1u) {
                warning("%s: polygon tile z=%u x=%u y=%u still exceeds --max-tile-bytes with one feature (%zu bytes)",
                    __func__, static_cast<unsigned>(candidate.z), candidate.x, candidate.y, compressed.size());
            }
            EncodedParentTile encoded;
            encoded.payload.z = candidate.z;
            encoded.payload.x = candidate.x;
            encoded.payload.y = candidate.y;
            encoded.payload.tileId = candidate.tileId;
            encoded.payload.featureCount = targetCount;
            encoded.payload.compressedData = std::move(compressed);
            encoded.priorities.assign(candidate.priorities.begin(),
                candidate.priorities.begin() + targetCount);
            return encoded;
        }
        targetCount = shrink_target_count(targetCount,
            static_cast<size_t>(options.maxTileBytes), compressed.size());
    }

    return std::nullopt;
}

void validate_common_pyramid_inputs(const std::string& inPmtiles,
    const std::string& outPmtiles,
    const BuildOptions& options,
    const char* fn) {
    if (outPmtiles.empty() || outPmtiles == "-") {
        error("%s: build pyramid requires a concrete output PMTiles path", fn);
    }
    if (options.maxTileBytes <= 0) {
        error("%s: maxTileBytes must be positive", fn);
    }
    if (options.maxTileFeatures <= 0) {
        error("%s: maxTileFeatures must be positive", fn);
    }
    if (options.scaleFactorCompression <= 0.0) {
        error("%s: scaleFactorCompression must be positive", fn);
    }
    if (inPmtiles == outPmtiles) {
        error("%s: input and output PMTiles paths must differ", fn);
    }
}

struct TempStores {
    std::string blobFile;
    int blobFd = -1;
    std::atomic<uint64_t> blobSize{0};
    std::string priorityFile;
    int priorityFd = -1;
    std::atomic<uint64_t> prioritySize{0};

    TempStores() = default;
    TempStores(const TempStores&) = delete;
    TempStores& operator=(const TempStores&) = delete;
    TempStores(TempStores&& other) noexcept
        : blobFile(std::move(other.blobFile)),
          blobFd(other.blobFd),
          blobSize(other.blobSize.load()),
          priorityFile(std::move(other.priorityFile)),
          priorityFd(other.priorityFd),
          prioritySize(other.prioritySize.load()) {
        other.blobFd = -1;
        other.priorityFd = -1;
        other.blobSize.store(0);
        other.prioritySize.store(0);
    }
    TempStores& operator=(TempStores&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        if (blobFd >= 0) {
            close(blobFd);
        }
        if (priorityFd >= 0) {
            close(priorityFd);
        }
        blobFile = std::move(other.blobFile);
        blobFd = other.blobFd;
        blobSize.store(other.blobSize.load());
        priorityFile = std::move(other.priorityFile);
        priorityFd = other.priorityFd;
        prioritySize.store(other.prioritySize.load());
        other.blobFd = -1;
        other.priorityFd = -1;
        other.blobSize.store(0);
        other.prioritySize.store(0);
        return *this;
    }

    ~TempStores() {
        if (blobFd >= 0) {
            close(blobFd);
        }
        if (priorityFd >= 0) {
            close(priorityFd);
        }
    }
};

TempStores open_temp_stores(const std::string& outPmtiles) {
    TempStores stores;
    stores.blobFile = outPmtiles + ".tiledata." + std::to_string(getpid()) + ".tmp";
    stores.blobFd = open(stores.blobFile.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (stores.blobFd < 0) {
        error("%s: cannot create temporary tile blob file %s", __func__, stores.blobFile.c_str());
    }
    stores.priorityFile = outPmtiles + ".priority." + std::to_string(getpid()) + ".tmp";
    stores.priorityFd = open(stores.priorityFile.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (stores.priorityFd < 0) {
        error("%s: cannot create temporary priority file %s", __func__, stores.priorityFile.c_str());
    }
    return stores;
}

pm_core::ArchiveOptions pyramid_archive_options(const pm_core::LoadedPmtilesArchive& archive,
    const std::string& outPmtiles, uint8_t minZoom, uint8_t maxZoom,
    const std::string& generator) {
    pm_core::ArchiveOptions archiveOptions;
    archiveOptions.tileType = archive.header.tile_type;
    archiveOptions.minZoom = minZoom;
    archiveOptions.maxZoom = maxZoom;
    archiveOptions.centerZoom = static_cast<uint8_t>(
        std::clamp<int32_t>(archive.header.center_zoom, static_cast<int32_t>(minZoom),
            static_cast<int32_t>(maxZoom)));
    archiveOptions.clustered = true;
    archiveOptions.hasGeographicBounds = true;
    archiveOptions.minLonE7 = archive.header.min_lon_e7;
    archiveOptions.minLatE7 = archive.header.min_lat_e7;
    archiveOptions.maxLonE7 = archive.header.max_lon_e7;
    archiveOptions.maxLatE7 = archive.header.max_lat_e7;
    archiveOptions.centerLonE7 = archive.header.center_lon_e7;
    archiveOptions.centerLatE7 = archive.header.center_lat_e7;
    archiveOptions.metadata = build_pyramid_metadata(
        archive.metadata, outPmtiles, minZoom, maxZoom, generator);

    return archiveOptions;
}

void finalize_pyramid_archive(const pm_core::LoadedPmtilesArchive& archive,
    const std::string& outPmtiles, uint8_t minZoom, uint8_t maxZoom,
    const std::string& generator, TempStores& stores,
    std::vector<pm_core::StoredTilePayloadRef> allTileRefs, bool quiet) {
    const auto archiveOptions = pyramid_archive_options(archive, outPmtiles, minZoom, maxZoom, generator);
    if (!quiet) {
        notice("%s: writing %zu total tiles to %s",
            __func__, allTileRefs.size(), outPmtiles.c_str());
    }
    close(stores.blobFd);
    stores.blobFd = -1;
    close(stores.priorityFd);
    stores.priorityFd = -1;
    pm_core::write_pmtiles_archive_from_blob_file(
        outPmtiles, stores.blobFile, std::move(allTileRefs), archiveOptions);
    unlink(stores.blobFile.c_str());
    unlink(stores.priorityFile.c_str());
}

class PointPyramidFile {
public:
    explicit PointPyramidFile(std::filesystem::path path, bool scratch = true)
        : path_(std::move(path)), fd_(::open(path_.c_str(), O_CLOEXEC |
            (scratch ? O_RDWR | O_CREAT | O_EXCL : O_RDONLY), 0600)) {
        if (fd_ < 0) error("Point pyramid: cannot open %s: %s", path_.c_str(), std::strerror(errno));
    }

    PointPyramidFile(const PointPyramidFile&) = delete;
    PointPyramidFile& operator=(const PointPyramidFile&) = delete;
    ~PointPyramidFile() { if (fd_ >= 0) ::close(fd_); }

    uint64_t append(const std::string& bytes) {
        const uint64_t offset = size_.fetch_add(bytes.size(), std::memory_order_relaxed);
        for (size_t n = 0; n < bytes.size();) {
            const ssize_t count = ::pwrite(fd_, bytes.data() + n, bytes.size() - n, offset + n);
            if (count < 0 && errno == EINTR) continue;
            if (count <= 0) {
                error("Point pyramid: cannot write %s at byte %" PRIu64 ": %s",
                    path_.c_str(), offset + n, count < 0 ? std::strerror(errno) : "short write");
            }
            n += count;
        }
        return offset;
    }

    void read(uint64_t offset, size_t bytes, std::string& buffer) const {
        buffer.resize(bytes);
        if (bytes == 0) return;
        errno = 0;
        if (!read_exact_at(fd_, offset, buffer.data(), bytes)) {
            error("Point pyramid: cannot read %s at byte %" PRIu64 ": %s",
                path_.c_str(), offset, errno ? std::strerror(errno) : "short read");
        }
    }

    void close() {
        if (fd_ >= 0 && ::close(std::exchange(fd_, -1)) != 0) {
            error("Point pyramid: cannot close %s: %s", path_.c_str(), std::strerror(errno));
        }
    }

    uint64_t size() const { return size_.load(std::memory_order_relaxed); }

private:
    std::filesystem::path path_;
    int fd_;
    std::atomic<uint64_t> size_{0};
};

class PointPyramidSource {
public:
    PointPyramidSource(const std::string& path, flexio::FlexReader& reader)
        : path_(path), reader_(reader) {
        if (dynamic_cast<flexio::FlexFileReader*>(&reader)) {
            file_ = std::make_unique<PointPyramidFile>(path, false);
        }
    }

    void read(uint64_t offset, size_t size, std::string& data) const {
        if (file_) {
            file_->read(offset, size, data);
        } else if (!reader_.read_at(offset, size, data)) {
            error("Point pyramid: cannot read %s at byte %" PRIu64 ": %s",
                path_.c_str(), offset, flexio::last_error().c_str());
        }
    }

private:
    const std::string& path_;
    flexio::FlexReader& reader_;
    std::unique_ptr<PointPyramidFile> file_;
};

template<class T>
void append_point_array(std::string& data, const T* values, size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (count) data.append(reinterpret_cast<const char*>(values), count * sizeof(T));
}

class PointScratchReader {
public:
    explicit PointScratchReader(std::string_view bytes) : bytes_(bytes) {}

    std::string_view take(size_t count) {
        if (count > bytes_.size()) error("Point pyramid: truncated scratch record");
        const auto out = bytes_.substr(0, count);
        bytes_.remove_prefix(count);
        return out;
    }

    template<class T>
    void read(T* values, size_t count) {
        const auto bytes = take(count * sizeof(T));
        if (!bytes.empty()) std::memcpy(values, bytes.data(), bytes.size());
    }

    template<class T>
    void read(std::vector<T>& values, size_t count) {
        values.resize(count);
        read(values.data(), count);
    }

    void finish() const {
        if (!bytes_.empty()) error("Point pyramid: unexpected bytes in scratch record");
    }

private:
    std::string_view bytes_;
};

uint64_t store_point_summary(PointPyramidFile& file, const pm_vector::FeatureTableSchema& schema,
    const PointParentTileCandidate& candidate, size_t rows) {
    const auto properties = summarize_properties(schema, candidate.data.columns, nullptr, rows, true);
    const auto ids = point_id_payload(schema, candidate.data, rows);
    std::string data;
    data.reserve(sizeof(ids) + properties.size() * sizeof(PropertySize) + rows * sizeof(PointOrder));
    append_point_array(data, &ids, 1);
    append_point_array(data, properties.data(), properties.size());
    for (size_t i = 0; i < rows; ++i) {
        const PointOrder point{candidate.priorities[i], candidate.data.localX[i], candidate.data.localY[i]};
        append_point_array(data, &point, 1);
    }
    return file.append(data);
}

PointSummary read_point_summary(const PointPyramidFile& file, size_t columns,
    const pm_core::StoredTilePayloadRef& tile) {
    std::string bytes;
    file.read(tile.priorityOffset, sizeof(size_t) + columns * sizeof(PropertySize) +
        static_cast<size_t>(tile.featureCount) * sizeof(PointOrder), bytes);
    PointScratchReader reader(bytes);
    PointSummary summary;
    reader.read(&summary.idBytes, 1);
    reader.read(summary.properties, columns);
    reader.read(summary.order, tile.featureCount);
    return summary;
}

std::string serialize_point_prefix(const PointParentTileCandidate& candidate,
    const pm_vector::FeatureTableSchema& schema) {
    std::string data;
    const auto& tile = candidate.data;
    const size_t rows = tile.size();
    const size_t idCount = tile.featureIds.size();
    append_point_array(data, tile.localX.data(), rows);
    append_point_array(data, tile.localY.data(), rows);
    // Third-party MVT may contain IDs without declaring them in the metadata.
    append_point_array(data, &idCount, 1);
    append_point_array(data, tile.featureIds.data(), idCount);
    append_point_array(data, candidate.priorities.data(), rows);
    for (size_t i = 0; i < schema.columns.size(); ++i) {
        const auto& col = tile.columns[i];
        if (schema.columns[i].nullable) {
            for (bool present : col.present) data.push_back(present);
        }
        switch (col.type) {
        case pm_vector::ScalarType::BOOLEAN:
            for (bool value : col.boolValues) data.push_back(value);
            break;
        case pm_vector::ScalarType::INT_32:
            append_point_array(data, col.intValues.data(), rows);
            break;
        case pm_vector::ScalarType::FLOAT:
            append_point_array(data, col.floatValues.data(), rows);
            break;
        case pm_vector::ScalarType::STRING:
            for (const auto& value : col.stringValues) {
                const size_t size = value.size();
                append_point_array(data, &size, 1);
                data.append(value);
            }
            break;
        default:
            error("Point pyramid: unsupported scratch column type");
        }
    }
    return data;
}

void deserialize_point_prefix(const std::string& bytes, size_t rows,
    const pm_vector::FeatureTableSchema& schema, PointParentTileCandidate& candidate) {
    PointScratchReader reader(bytes);
    auto& tile = candidate.data;
    tile = make_empty_point_tile_data(schema);
    reader.read(tile.localX, rows);
    reader.read(tile.localY, rows);
    size_t idCount;
    reader.read(&idCount, 1);
    if (idCount > rows) error("Point pyramid: invalid scratch feature ID count");
    reader.read(tile.featureIds, idCount);
    reader.read(candidate.priorities, rows);
    const auto read_bits = [&](std::vector<bool>& bits) {
        bits.reserve(rows);
        for (char byte : reader.take(rows)) bits.push_back(byte != 0);
    };
    for (auto& col : tile.columns) {
        if (col.nullable) read_bits(col.present);
        switch (col.type) {
        case pm_vector::ScalarType::BOOLEAN:
            read_bits(col.boolValues);
            break;
        case pm_vector::ScalarType::INT_32:
            reader.read(col.intValues, rows);
            break;
        case pm_vector::ScalarType::FLOAT:
            reader.read(col.floatValues, rows);
            break;
        case pm_vector::ScalarType::STRING:
            col.stringValues.reserve(rows);
            for (size_t i = 0; i < rows; ++i) {
                size_t size;
                reader.read(&size, 1);
                col.stringValues.emplace_back(reader.take(size));
            }
            break;
        default:
            error("Point pyramid: unsupported scratch column type");
        }
    }
    reader.finish();
}

pm_vector::DecodedPointTile decode_pyramid_point(const std::string& compressed, bool useMvt) {
    const std::string raw = pm_core::gzip_decompress(compressed);
    return useMvt ? mvt_pmtiles::decode_point_tile(raw) : mlt_pmtiles::decode_point_tile(raw);
}

void prepare_point_child(pm_vector::DecodedPointTile& decoded,
    const pm_vector::FeatureTableSchema& schema, bool useMvt) {
    if (useMvt) align_mvt_point_tile_to_schema(decoded, schema);
    validate_schema_equal(schema, decoded.schema, "building point pyramid parent tiles");
    const auto& tile = decoded.tile;
    if (tile.size() > UINT32_MAX || tile.localY.size() != tile.size() ||
        ((schema.hasIdColumn || !tile.featureIds.empty()) && tile.featureIds.size() != tile.size())) {
        error("Point pyramid: invalid child tile dimensions or inconsistent feature IDs");
    }
}

pm_vector::PointTileData copy_point_prefix(const pm_vector::FeatureTableSchema& schema,
    const pm_vector::PointTileData& tile, size_t count, const uint32_t* order = nullptr) {
    auto out = make_empty_point_tile_data(schema, count);
    for (size_t i = 0; i < count; ++i) {
        const size_t row = order ? order[i] : i;
        pm_vector::append_point_row(schema, tile, row, tile.localX[row], tile.localY[row], out);
    }
    return out;
}

class PointPyramidProgress {
public:
    PointPyramidProgress(std::string phase, size_t total, bool quiet)
        : phase_(std::move(phase)), total_(total), started_(std::chrono::steady_clock::now()) {
        if (quiet) return;
        notice("Point pyramid %s: starting %zu tiles", phase_.c_str(), total_);
        thread_ = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex_);
            while (!changed_.wait_for(lock, std::chrono::seconds(30), [&] { return stopped_; })) {
                report("progress");
            }
        });
    }

    ~PointPyramidProgress() { stop(); }

    void complete_tile() { completed_.fetch_add(1, std::memory_order_relaxed); }

    void finish() {
        if (!thread_.joinable()) return;
        stop();
        report("complete");
    }

private:
    void report(const char* status) const {
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
        notice("Point pyramid %s: %s, %zu/%zu tiles, %.1f s elapsed",
            phase_.c_str(), status, completed_.load(std::memory_order_relaxed), total_, elapsed);
    }

    void stop() {
        if (!thread_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        changed_.notify_one();
        thread_.join();
    }

    std::string phase_;
    size_t total_;
    std::chrono::steady_clock::time_point started_;
    std::atomic<size_t> completed_{0};
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopped_ = false;
    std::thread thread_;
};

} // namespace

void build_point_pmtiles_pyramid(const std::string& inPmtiles,
    const std::string& outPmtiles,
    const BuildOptions& options) {
    validate_common_pyramid_inputs(inPmtiles, outPmtiles, options, __func__);
    const pm_core::LoadedPmtilesArchive archive =
        pm_core::load_pmtiles_archive(inPmtiles);
    const bool useMvt = archive.header.tile_type == pmtiles::TILETYPE_MVT;
    if (archive.header.tile_type != pmtiles::TILETYPE_MLT && !useMvt) {
        error("%s: expected MLT or MVT PMTiles input, got tile_type=%u", __func__,
            static_cast<unsigned>(archive.header.tile_type));
    }
    if (archive.header.tile_compression != pmtiles::COMPRESSION_GZIP) {
        error("%s: only gzip-compressed PMTiles tiles are currently supported", __func__);
    }

    const uint8_t maxZoom = archive.header.max_zoom;
    const uint8_t minZoom = static_cast<uint8_t>(
        std::clamp(options.minZoom, 0, static_cast<int32_t>(maxZoom)));
    const int32_t threads = resolve_thread_count(options.threads);
    uint8_t existingMinZoom = maxZoom;
    for (const auto& entry : archive.entries) {
        existingMinZoom = std::min(existingMinZoom, entry.z);
    }
    if (existingMinZoom <= minZoom) {
        if (!options.quiet) {
            warning("%s: input already contains zoom levels down to z%u, which is <= requested min zoom z%u; nothing to do",
                __func__, static_cast<unsigned>(existingMinZoom), static_cast<unsigned>(minZoom));
        }
        return;
    }
    const auto outParent = std::filesystem::path(outPmtiles).parent_path();
    const auto outputBase = outParent.empty() ? std::filesystem::path(".") : outParent;
    ScopedTempDir scratch(options.pointTempDir.empty() ? outputBase
        : std::filesystem::path(options.pointTempDir));
    if (!options.quiet) {
        notice("%s: building point PMTiles pyramid from existing z%u down to z%u with %d thread(s)",
            __func__, static_cast<unsigned>(existingMinZoom), static_cast<unsigned>(minZoom), threads);
        notice("Created point pyramid scratch directory: %s", scratch.path.c_str());
    }

    PointPyramidSource source(inPmtiles, *archive.reader);
    PointPyramidFile generated(scratch.path / "point-payloads");
    TileWorkScheduler scheduler(threads, options.pointMaxRamBytes);
    pm_vector::FeatureTableSchema schema;
    std::vector<pm_core::StoredTilePayloadRef> currentLevel, allTileRefs;
    currentLevel.reserve(archive.entries.size());
    allTileRefs.reserve(archive.entries.size());
    for (const auto& entry : archive.entries) {
        pm_core::StoredTilePayloadRef tile;
        tile.z = entry.z;
        tile.x = entry.x;
        tile.y = entry.y;
        tile.tileId = pmtiles::zxy_to_tileid(entry.z, entry.x, entry.y);
        tile.dataLength = entry.length;
        tile.dataOffset = entry.offset;
        if (entry.z == existingMinZoom) currentLevel.push_back(tile);
        allTileRefs.push_back(tile);
    }
    if (currentLevel.empty()) {
        error("%s: PMTiles archive %s has no tiles at existing min zoom %u",
            __func__, inPmtiles.c_str(), static_cast<unsigned>(existingMinZoom));
    }

    // Read only the gzip trailer to get a size hint for admission. ISIZE is
    // modulo 2^32 and is used as a hint, with compressed length as a floor.
    std::vector<uint64_t> seedSizeHints;
    if (options.pointMaxRamBytes) {
        seedSizeHints.resize(currentLevel.size());
        PointPyramidProgress hints("read tile size hints", currentLevel.size(), options.quiet);
        scheduler.run(currentLevel.size(), "Point pyramid size hints", [](size_t) { return 0; },
            [&](size_t i, size_t) {
                const auto& tile = currentLevel[i];
                uint64_t hint = tile.dataLength;
                if (tile.dataLength >= 18) {
                    std::string bytes;
                    source.read(tile.dataOffset + tile.dataLength - 4, 4, bytes);
                    const auto* b = reinterpret_cast<const unsigned char*>(bytes.data());
                    const uint64_t raw = uint64_t{b[0]} | uint64_t{b[1]} << 8 |
                        uint64_t{b[2]} << 16 | uint64_t{b[3]} << 24;
                    hint = std::max(hint, raw);
                }
                seedSizeHints[i] = hint;
                hints.complete_tile();
            });
        hints.finish();
    }

    std::unique_ptr<PointPyramidFile> childSummaries;
    for (int z = static_cast<int>(existingMinZoom) - 1; z >= minZoom; --z) {
        const bool seedLevel = z + 1 == existingMinZoom;
        const auto parents = enumerate_parent_tiles(currentLevel);
        if (parents.empty()) break;

        const std::string zoomPhase = "z" + std::to_string(z);
        PointPyramidProgress collect(zoomPhase + " collect", parents.size(), options.quiet);
        std::optional<pm_vector::DecodedPointTile> firstSeed;
        if (seedLevel) {
            const auto& first = currentLevel.front();
            std::string bytes;
            source.read(first.dataOffset, first.dataLength, bytes);
            firstSeed.emplace(decode_pyramid_point(bytes, useMvt));
            schema = firstSeed->schema;
            if (useMvt) apply_mvt_metadata_schema(schema, archive.metadata);
        }
        size_t rowBytes = 32;
        for (const auto& column : schema.columns) {
            rowBytes += column.type == pm_vector::ScalarType::STRING ? sizeof(std::string) + 32 : 8;
        }

        struct ParentStage {
            PointParentSize size;
            uint32_t prefixRows = 0;
            uint64_t offset = 0;
            size_t bytes = 0;
        };
        std::vector<ParentStage> stages(parents.size());
        const auto prefixPath = scratch.path / "point-prefixes";
        std::unique_ptr<PointPyramidFile> seedPrefixes;
        if (seedLevel) seedPrefixes = std::make_unique<PointPyramidFile>(prefixPath);

        const auto estimate_decode = [&](const ParentBuildInput& parent, uint32_t prefixRows) {
            long double maxDecode = 0, compact = 0;
            for (const auto* child : parent.children) {
                if (seedLevel) {
                    const long double raw = seedSizeHints[child - currentLevel.data()];
                    maxDecode = std::max(maxDecode, 8.L * raw + child->dataLength);
                    compact += 3.L * raw;
                } else {
                    maxDecode = std::max(maxDecode, std::max(8.L * child->dataLength,
                        child->featureCount * (4.L * rowBytes + 128)));
                    compact += 2.L * sizeof(PointOrder) * child->featureCount;
                }
            }
            return tile_memory_bytes((16 << 20) + maxDecode + compact + 6.L * prefixRows * rowBytes);
        };

        const auto load_summaries = [&](const ParentBuildInput& parent) {
            std::vector<PointSummary> summaries;
            summaries.reserve(parent.children.size());
            for (const auto* child : parent.children) {
                summaries.push_back(read_point_summary(*childSummaries, schema.columns.size(), *child));
            }
            return summaries;
        };

        scheduler.run(parents.size(), "Point pyramid collect", [&](size_t i) {
            const auto& parent = parents[i];
            if (seedLevel) return estimate_decode(parent, options.maxTileFeatures);
            uint64_t rows = 0;
            for (const auto* child : parent.children) rows += child->featureCount;
            return tile_memory_bytes((1 << 20) + 2.L * rows * sizeof(PointOrder));
        }, [&](size_t i, size_t) {
            const auto& parent = parents[i];
            auto& stage = stages[i];
            if (seedLevel) {
                std::vector<PointSummary> summaries;
                std::vector<pm_vector::PointTileData> prefixes;
                summaries.reserve(parent.children.size());
                prefixes.reserve(parent.children.size());
                for (const auto* child : parent.children) {
                    pm_vector::DecodedPointTile decoded;
                    if (child == &currentLevel.front()) {
                        decoded = std::move(*firstSeed);
                        firstSeed.reset();
                    } else {
                        std::string bytes;
                        source.read(child->dataOffset, child->dataLength, bytes);
                        decoded = decode_pyramid_point(bytes, useMvt);
                    }
                    prepare_point_child(decoded, schema, useMvt);
                    const auto& tile = decoded.tile;
                    const size_t rows = tile.size();
                    const auto priorities = build_seed_row_priorities(static_cast<uint32_t>(rows), child->tileId);
                    std::vector<uint32_t> order(rows);
                    std::iota(order.begin(), order.end(), 0u);
                    std::sort(order.begin(), order.end(),
                        [&](uint32_t a, uint32_t b) { return priorities[a] < priorities[b]; });

                    auto& summary = summaries.emplace_back();
                    summary.properties = summarize_properties(schema, tile.columns, nullptr, rows, true);
                    summary.idBytes = point_id_payload(schema, tile, rows);
                    summary.order.reserve(rows);
                    for (uint32_t row : order) {
                        summary.order.push_back({priorities[row], tile.localX[row], tile.localY[row]});
                    }
                    prefixes.push_back(copy_point_prefix(schema, tile,
                        std::min<size_t>(rows, options.maxTileFeatures), order.data()));
                }
                stage.size = estimate_point_parent(parent, schema, summaries);
                if (stage.size.rows) {
                    // The eventual zoom-wide ratio can only reduce this parent's local ratio.
                    stage.prefixRows = point_target_count(stage.size.rows, options, point_level_ratio(stage.size, options));
                    const auto candidate = make_point_candidate(parent, schema, summaries, prefixes,
                        stage.size.rows, stage.prefixRows);
                    const auto bytes = serialize_point_prefix(candidate, schema);
                    stage.bytes = bytes.size();
                    stage.offset = seedPrefixes->append(bytes);
                }
            } else {
                stage.size = estimate_point_parent(parent, schema, load_summaries(parent));
            }
            collect.complete_tile();
        });
        collect.finish();

        PointParentSize maxSize{};
        for (const auto& stage : stages) {
            maxSize.rows = std::max(maxSize.rows, stage.size.rows);
            maxSize.bytes = std::max(maxSize.bytes, stage.size.bytes);
        }
        const double levelRatio = point_level_ratio(maxSize, options);
        if (!options.quiet) {
            notice("%s: z%d parent pass: %zu tiles, max_raw=%u, max_estimated=%zu, level_ratio=%.6f",
                __func__, z, parents.size(), maxSize.rows, maxSize.bytes, levelRatio);
            if (seedPrefixes) {
                notice("Point pyramid z%d staged %.3f GB of sampled prefixes", z, seedPrefixes->size() / 1e9);
            }
        }

        const auto nextSummaryPath = scratch.path / ("point-summary." + std::to_string(z));
        std::unique_ptr<PointPyramidFile> nextSummaries;
        if (z > minZoom) nextSummaries = std::make_unique<PointPyramidFile>(nextSummaryPath);
        std::vector<std::optional<pm_core::StoredTilePayloadRef>> nextLevel(parents.size());
        PointPyramidProgress encode(zoomPhase + " encode", parents.size(), options.quiet);
        scheduler.run(parents.size(), "Point pyramid encode", [&](size_t i) {
            if (seedLevel) return tile_memory_bytes((16 << 20) + 4.L * stages[i].bytes);
            const auto target = point_target_count(stages[i].size.rows, options, levelRatio);
            return estimate_decode(parents[i], target);
        }, [&](size_t i, size_t) {
            const auto& parent = parents[i];
            const auto& stage = stages[i];
            if (stage.size.rows) {
                PointParentTileCandidate candidate;
                if (seedLevel) {
                    candidate.z = parent.z;
                    candidate.x = parent.x;
                    candidate.y = parent.y;
                    candidate.tileId = parent.tileId;
                    candidate.rawFeatureCount = stage.size.rows;
                    std::string bytes;
                    seedPrefixes->read(stage.offset, stage.bytes, bytes);
                    deserialize_point_prefix(bytes, stage.prefixRows, schema, candidate);
                } else {
                    const auto summaries = load_summaries(parent);
                    const uint32_t target = point_target_count(stage.size.rows, options, levelRatio);
                    std::vector<size_t> selected(parent.children.size(), 0);
                    visit_parent_points(parent, schema.extent, summaries, target,
                        [&](size_t child, size_t, uint64_t, int32_t, int32_t) { ++selected[child]; });
                    std::vector<pm_vector::PointTileData> prefixes(parent.children.size());
                    for (size_t child = 0; child < parent.children.size(); ++child) {
                        if (!selected[child]) continue;
                        const auto& ref = *parent.children[child];
                        std::string bytes;
                        generated.read(ref.dataOffset, ref.dataLength, bytes);
                        auto decoded = decode_pyramid_point(bytes, useMvt);
                        prepare_point_child(decoded, schema, useMvt);
                        if (decoded.tile.size() != ref.featureCount) {
                            error("Point pyramid: generated tile row count mismatch for %" PRIu64, ref.tileId);
                        }
                        prefixes[child] = copy_point_prefix(schema, decoded.tile, selected[child]);
                    }
                    candidate = make_point_candidate(parent, schema, summaries, prefixes, stage.size.rows, target);
                }

                const auto encoded = encode_point_parent_candidate(candidate, schema, options, levelRatio, useMvt);
                if (encoded) {
                    const auto& payload = *encoded;
                    if (payload.compressedData.size() > UINT32_MAX) {
                        error("Point pyramid: tile exceeds PMTiles payload size limit");
                    }
                    pm_core::StoredTilePayloadRef stored;
                    stored.tileId = payload.tileId;
                    stored.z = payload.z;
                    stored.x = payload.x;
                    stored.y = payload.y;
                    stored.featureCount = payload.featureCount;
                    stored.dataLength = static_cast<uint32_t>(payload.compressedData.size());
                    stored.dataOffset = generated.append(payload.compressedData);
                    if (nextSummaries) {
                        stored.priorityOffset = store_point_summary(*nextSummaries, schema, candidate, stored.featureCount);
                    }
                    nextLevel[i] = stored;
                }
            }
            encode.complete_tile();
        });
        encode.finish();
        if (seedPrefixes) {
            seedPrefixes->close();
            std::filesystem::remove(prefixPath);
            seedSizeHints.clear();
        }
        if (childSummaries) {
            childSummaries->close();
            std::filesystem::remove(scratch.path / ("point-summary." + std::to_string(z + 1)));
        }
        childSummaries = std::move(nextSummaries);

        currentLevel.clear();
        uint64_t retained = 0;
        for (const auto& tile : nextLevel) {
            if (!tile) continue;
            currentLevel.push_back(*tile);
            allTileRefs.push_back(*tile);
            retained += tile->featureCount;
        }
        if (!options.quiet) {
            notice("%s: z%d wrote %zu tiles with %llu retained features",
                __func__, z, currentLevel.size(), static_cast<unsigned long long>(retained));
        }
    }

    const auto archiveOptions = pyramid_archive_options(archive, outPmtiles, minZoom, maxZoom,
        "punkst build-pyramid --point");
    ScopedTempDir publish(outputBase);
    const auto stagedOutput = publish.path / "point-pyramid.pmtiles";
    PointPyramidProgress write("write archive", allTileRefs.size(), options.quiet);
    pm_core::write_pmtiles_archive_from_reader(stagedOutput.string(), std::move(allTileRefs), archiveOptions,
        [&](const pm_core::StoredTilePayloadRef& tile, uint64_t offset, size_t bytes, std::string& buffer) {
            if (tile.z >= existingMinZoom) source.read(tile.dataOffset + offset, bytes, buffer);
            else generated.read(tile.dataOffset + offset, bytes, buffer);
            if (offset + bytes == tile.dataLength) write.complete_tile();
        });
    generated.close();
    std::filesystem::rename(stagedOutput, outPmtiles);
    write.finish();
}

void build_polygon_pmtiles_pyramid(const std::string& inPmtiles,
    const std::string& outPmtiles,
    const BuildOptions& options) {
    validate_common_pyramid_inputs(inPmtiles, outPmtiles, options, __func__);
    const pm_core::LoadedPmtilesArchive archive =
        pm_core::load_pmtiles_archive(inPmtiles);
    const bool useMvt = archive.header.tile_type == pmtiles::TILETYPE_MVT;
    if (archive.header.tile_type != pmtiles::TILETYPE_MLT && !useMvt) {
        error("%s: expected MLT or MVT PMTiles input, got tile_type=%u", __func__,
            static_cast<unsigned>(archive.header.tile_type));
    }
    if (archive.header.tile_compression != pmtiles::COMPRESSION_GZIP) {
        error("%s: only gzip-compressed PMTiles tiles are currently supported", __func__);
    }

    const uint8_t maxZoom = archive.header.max_zoom;
    const uint8_t minZoom = static_cast<uint8_t>(
        std::clamp(options.minZoom, 0, static_cast<int32_t>(maxZoom)));
    const int32_t threads = resolve_thread_count(options.threads);
    uint8_t existingMinZoom = maxZoom;
    for (const auto& entry : archive.entries) {
        existingMinZoom = std::min(existingMinZoom, entry.z);
    }
    if (existingMinZoom <= minZoom) {
        if (!options.quiet) {
            warning("%s: input already contains zoom levels down to z%u, which is <= requested min zoom z%u; nothing to do",
                __func__, static_cast<unsigned>(existingMinZoom), static_cast<unsigned>(minZoom));
        }
        return;
    }
    TempStores stores = open_temp_stores(outPmtiles);
    if (!options.quiet && minZoom != options.minZoom) {
        notice("%s: clamped requested min zoom %d to %u",
            __func__, options.minZoom, static_cast<unsigned>(minZoom));
    }

    if (!options.quiet) {
        notice("%s: building polygon PMTiles pyramid from existing z%u down to z%u with %d thread(s)",
            __func__, static_cast<unsigned>(existingMinZoom), static_cast<unsigned>(minZoom), threads);
    }

    pm_vector::FeatureTableSchema schema;
    PolygonSourceDescriptor sourceDescriptor;
    bool haveSchema = false;
    std::vector<pm_core::StoredTilePayloadRef> currentLevel;
    currentLevel.reserve(archive.entries.size());
    std::vector<pm_core::StoredTilePayloadRef> allTileRefs;
    allTileRefs.reserve(archive.entries.size() * 2u);

    for (const auto& entry : archive.entries) {
        pm_core::StoredTilePayloadRef tile;
        tile.z = entry.z;
        tile.x = entry.x;
        tile.y = entry.y;
        tile.tileId = pmtiles::zxy_to_tileid(entry.z, entry.x, entry.y);
        const std::string compressed = read_compressed_tile_blob(*archive.reader, entry);
        tile.dataLength = static_cast<uint32_t>(compressed.size());
        tile.dataOffset = append_blob_to_store(stores.blobFd, stores.blobSize, compressed);
        if (entry.z == existingMinZoom || entry.z == maxZoom) {
            const std::string raw = pm_core::gzip_decompress(compressed);
            pm_vector::DecodedPolygonTile decoded = useMvt
                ? mvt_pmtiles::decode_polygon_tile(raw)
                : mlt_pmtiles::decode_polygon_tile(raw);
            if (!haveSchema) {
                schema = decoded.schema;
                if (useMvt) {
                    apply_mvt_metadata_schema(schema, archive.metadata);
                    align_mvt_polygon_tile_to_schema(decoded, schema);
                }
                sourceDescriptor = resolve_polygon_source_descriptor(archive.metadata, schema, options);
                sourceDescriptor.sourceZoom = maxZoom;
                sourceDescriptor.sourceExtent = schema.extent;
                if (sourceDescriptor.backend == PolygonGeometryBackendKind::PolygonTable) {
                    if (!options.polygonSourcePath.empty()) {
                        SimplePolygonTableReadOptions readOptions;
                        readOptions.icolId = options.polygonSourceIcolId;
                        readOptions.icolX = options.polygonSourceIcolX;
                        readOptions.icolY = options.polygonSourceIcolY;
                        readOptions.icolOrder = options.polygonSourceIcolOrder;
                        const double polygonSourceCoordScale =
                            std::isnan(options.polygonSourceCoordScale)
                                ? sourceDescriptor.writerOptions.coordScale
                                : options.polygonSourceCoordScale;
                        sourceDescriptor.polygonTable = std::make_shared<SimplePolygonTableIndex>(
                            options.polygonSourcePath, readOptions, sourceDescriptor.sourceZoom,
                            sourceDescriptor.sourceExtent, polygonSourceCoordScale,
                            sourceDescriptor.useFeatureId);
                    } else {
                        sourceDescriptor.polygonTable = std::make_shared<SimplePolygonTableIndex>();
                    }
                }
                haveSchema = true;
            } else {
                if (useMvt) {
                    align_mvt_polygon_tile_to_schema(decoded, schema);
                }
                validate_schema_equal(schema, decoded.schema, "seeding polygon pyramid from existing min zoom");
            }
            if (sourceDescriptor.backend == PolygonGeometryBackendKind::PolygonTable &&
                sourceDescriptor.polygonTable &&
                options.polygonSourcePath.empty() &&
                entry.z == maxZoom) {
                for (size_t row = 0; row < decoded.tile.size(); ++row) {
                    const std::string polygonId = polygon_source_lookup_id(
                        decoded.schema, decoded.tile, row, sourceDescriptor);
                    sourceDescriptor.polygonTable->add_fragment(polygonId,
                        extract_polygon_row_global_ring(decoded, row, entry.z, entry.x, entry.y));
                }
            }
            if (entry.z == existingMinZoom) {
                tile.featureCount = static_cast<uint32_t>(decoded.tile.size());
                currentLevel.push_back(tile);
            }
        }
        allTileRefs.push_back(std::move(tile));
    }
    if (sourceDescriptor.backend == PolygonGeometryBackendKind::PolygonTable &&
        sourceDescriptor.polygonTable && options.polygonSourcePath.empty()) {
        sourceDescriptor.polygonTable->finalize_repairs();
    }
    if (!haveSchema || currentLevel.empty()) {
        error("%s: PMTiles archive %s has no tiles at existing min zoom %u",
            __func__, inPmtiles.c_str(), static_cast<unsigned>(existingMinZoom));
    }
    if (sourceDescriptor.backend == PolygonGeometryBackendKind::PolygonTable &&
        (!sourceDescriptor.polygonTable || sourceDescriptor.polygonTable->size() == 0)) {
        error("%s: no source polygons could be recovered for polygon_table backend", __func__);
    }
    for (auto& tile : currentLevel) {
        const std::string compressed = read_stored_tile_blob(stores.blobFd, tile);
        const std::string raw = pm_core::gzip_decompress(compressed);
        pm_vector::DecodedPolygonTile decoded = useMvt
            ? mvt_pmtiles::decode_polygon_tile(raw)
            : mlt_pmtiles::decode_polygon_tile(raw);
        if (useMvt) {
            align_mvt_polygon_tile_to_schema(decoded, schema);
        }
        validate_schema_equal(schema, decoded.schema, "seeding polygon priorities from existing min zoom");
        const std::vector<uint64_t> priorities =
            build_polygon_seed_priorities(decoded, sourceDescriptor);
        tile.priorityCount = static_cast<uint32_t>(priorities.size());
        tile.priorityOffset = append_priorities_to_store(
            stores.priorityFd, stores.prioritySize, priorities);
        tile.prioritiesSorted = false;
    }

    for (int32_t z = static_cast<int32_t>(existingMinZoom) - 1;
        z >= static_cast<int32_t>(minZoom); --z) {
        const std::vector<ParentBuildInput> parents = enumerate_parent_tiles(currentLevel);
        if (parents.empty()) {
            if (!options.quiet) {
                notice("%s: no parent tiles found at z%d; stopping early", __func__, z);
            }
            break;
        }

        std::vector<PolygonParentTileCandidate> candidates(parents.size());
        parallel_for_tiles(parents.size(), threads, [&](size_t i) {
            candidates[i] = build_polygon_parent_candidate(
                parents[i], schema, sourceDescriptor, stores.blobFd, stores.priorityFd, useMvt);
        });

        uint32_t maxRawFeatures = 0;
        size_t maxEstimatedBytes = 0;
        uint64_t droppedDegenerate = 0;
        uint64_t repairedMultipolygon = 0;
        for (const auto& candidate : candidates) {
            maxRawFeatures = std::max(maxRawFeatures, candidate.rawFeatureCount);
            maxEstimatedBytes = std::max(maxEstimatedBytes, candidate.estimatedBytes);
            droppedDegenerate += candidate.droppedDegenerate;
            repairedMultipolygon += candidate.repairedMultipolygon;
        }

        double ratioFeatures = 1.0;
        if (maxRawFeatures > static_cast<uint32_t>(options.maxTileFeatures)) {
            ratioFeatures = static_cast<double>(options.maxTileFeatures) /
                static_cast<double>(maxRawFeatures);
        }
        double ratioBytes = 1.0;
        const double estimatedBudget =
            static_cast<double>(options.maxTileBytes) * options.scaleFactorCompression;
        if (maxEstimatedBytes > static_cast<size_t>(estimatedBudget) && estimatedBudget > 0.0) {
            ratioBytes = estimatedBudget / static_cast<double>(maxEstimatedBytes);
        }
        const double levelRatio = std::min(ratioFeatures, ratioBytes);

        if (!options.quiet) {
            notice("%s: z%d polygon parent pass: %zu tiles, max_raw=%u, max_estimated=%zu, level_ratio=%.6f",
                __func__, z, candidates.size(), maxRawFeatures, maxEstimatedBytes, levelRatio);
        }

        std::vector<std::optional<pm_core::StoredTilePayloadRef>> nextLevel(candidates.size());
        parallel_for_tiles(candidates.size(), threads, [&](size_t i) {
            std::optional<EncodedParentTile> encoded =
                encode_polygon_parent_candidate(candidates[i], schema, options, levelRatio, useMvt);
            if (!encoded.has_value()) {
                return;
            }
            pm_core::StoredTilePayloadRef stored;
            stored.tileId = encoded->payload.tileId;
            stored.z = encoded->payload.z;
            stored.x = encoded->payload.x;
            stored.y = encoded->payload.y;
            stored.featureCount = encoded->payload.featureCount;
            stored.dataLength = static_cast<uint32_t>(encoded->payload.compressedData.size());
            stored.dataOffset = append_blob_to_store(
                stores.blobFd, stores.blobSize, encoded->payload.compressedData);
            stored.priorityCount = static_cast<uint32_t>(encoded->priorities.size());
            stored.priorityOffset = append_priorities_to_store(
                stores.priorityFd, stores.prioritySize, encoded->priorities);
            stored.prioritiesSorted = true;
            nextLevel[i] = stored;
        });

        currentLevel.clear();
        for (auto& maybeTile : nextLevel) {
            if (!maybeTile.has_value()) {
                continue;
            }
            currentLevel.push_back(*maybeTile);
            allTileRefs.push_back(std::move(*maybeTile));
        }

        uint64_t levelFeatureCount = 0;
        for (const auto& tile : currentLevel) {
            levelFeatureCount += tile.featureCount;
        }
        if (!options.quiet) {
            notice("%s: z%d wrote %zu polygon tiles with %llu retained features",
                __func__, z, currentLevel.size(),
                static_cast<unsigned long long>(levelFeatureCount));
        }
        if (droppedDegenerate > 0 || repairedMultipolygon > 0) {
            warning("%s: z%d encountered problematic polygons (dropped_degenerate=%llu, repaired_multipolygon=%llu)",
                __func__, z,
                static_cast<unsigned long long>(droppedDegenerate),
                static_cast<unsigned long long>(repairedMultipolygon));
        }
    }

    finalize_pyramid_archive(archive, outPmtiles, minZoom, maxZoom,
        "punkst build-pyramid --polygon", stores, std::move(allTileRefs), options.quiet);
}

void build_mixed_pmtiles_pyramid(const std::string& pointPmtiles,
    const std::string& polygonPmtiles,
    const std::string& outPmtiles,
    const BuildOptions& options) {
    validate_common_pyramid_inputs(pointPmtiles, outPmtiles, options, __func__);
    if (polygonPmtiles.empty()) {
        error("%s: polygon PMTiles input is required for mixed pyramid building", __func__);
    }
    if (pointPmtiles == polygonPmtiles) {
        error("%s: use the single-input --mixed --in form for a two-layer source archive", __func__);
    }
    if (polygonPmtiles == outPmtiles) {
        error("%s: polygon input and output PMTiles paths must differ", __func__);
    }

    const pm_core::LoadedPmtilesArchive pointArchive =
        pm_core::load_pmtiles_archive(pointPmtiles);
    const pm_core::LoadedPmtilesArchive polygonArchive =
        pm_core::load_pmtiles_archive(polygonPmtiles);
    validate_mixed_archive_pair(pointArchive, polygonArchive, __func__);

    const std::string pointPyramid = make_temp_pmtiles_path(outPmtiles, "point-pyramid");
    const std::string polygonPyramid = make_temp_pmtiles_path(outPmtiles, "polygon-pyramid");
    try {
        build_point_pmtiles_pyramid(pointPmtiles, pointPyramid, options);
        build_polygon_pmtiles_pyramid(polygonPmtiles, polygonPyramid, options);
        merge_point_polygon_pyramid_archives(pointPyramid, polygonPyramid, outPmtiles);
        std::filesystem::remove(pointPyramid);
        std::filesystem::remove(polygonPyramid);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(pointPyramid, ec);
        std::filesystem::remove(polygonPyramid, ec);
        throw;
    }
}

void build_mixed_pmtiles_pyramid(const std::string& inPmtiles,
    const std::string& outPmtiles,
    const BuildOptions& options) {
    validate_common_pyramid_inputs(inPmtiles, outPmtiles, options, __func__);
    SplitMixedSingleLevelResult split = split_mixed_single_level_archive(inPmtiles, outPmtiles);
    const std::string pointPyramid = make_temp_pmtiles_path(outPmtiles, "point-pyramid");
    const std::string polygonPyramid = make_temp_pmtiles_path(outPmtiles, "polygon-pyramid");
    try {
        build_point_pmtiles_pyramid(split.pointFile, pointPyramid, options);
        build_polygon_pmtiles_pyramid(split.polygonFile, polygonPyramid, options);
        merge_point_polygon_pyramid_archives(pointPyramid, polygonPyramid, outPmtiles);
        std::filesystem::remove(split.pointFile);
        std::filesystem::remove(split.polygonFile);
        std::filesystem::remove(pointPyramid);
        std::filesystem::remove(polygonPyramid);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(split.pointFile, ec);
        std::filesystem::remove(split.polygonFile, ec);
        std::filesystem::remove(pointPyramid, ec);
        std::filesystem::remove(polygonPyramid, ec);
        throw;
    }
}

} // namespace pmtiles_pyramid

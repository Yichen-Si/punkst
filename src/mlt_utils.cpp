#include "mlt_utils.hpp"

#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mlt/metadata/type_map.hpp>
#include <unordered_set>
#include <zlib.h>

namespace mlt_pmtiles {

namespace {

constexpr uint8_t kGeometryColumnTypeCode = 4;
constexpr uint8_t kGeometryTypePoint = static_cast<uint8_t>(mlt::metadata::tileset::GeometryType::POINT);
constexpr uint8_t kGeometryTypePolygon = static_cast<uint8_t>(mlt::metadata::tileset::GeometryType::POLYGON);
constexpr uint8_t kLengthStreamGeometries = 1;
constexpr uint8_t kLengthStreamParts = 2;
constexpr uint8_t kLengthStreamRings = 3;
constexpr uint8_t kVertexDictionaryType = 3;
constexpr uint8_t kEncodingVarint = 0x02;
constexpr uint8_t kEncodingComponentwiseDeltaVarint = 0x42;

using SpecColumn = mlt::metadata::tileset::Column;
using SpecColumnScope = mlt::metadata::tileset::ColumnScope;
using SpecScalarColumn = mlt::metadata::tileset::ScalarColumn;
using SpecTypeMap = mlt::metadata::type_map::Tag0x01;

// pack uint64 to protobuf-style varint encoding
inline void append_varint(std::string& out, uint64_t value) {
    do {
        uint8_t byte = static_cast<uint8_t>(value & 0x7F);
        value >>= 7;
        if (value > 0) {
            byte |= 0x80;
        }
        out.push_back(static_cast<char>(byte));
    } while (value > 0);
}

inline std::string encode_varint_bytes(uint64_t value) {
    std::string out;
    append_varint(out, value);
    return out;
}

inline int32_t decode_zigzag32(uint64_t value) {
    return static_cast<int32_t>((value >> 1u) ^ (~(value & 1u) + 1u));
}

uint64_t read_varint(const uint8_t*& ptr, const uint8_t* end, const char* funcName) {
    uint64_t value = 0;
    int shift = 0;
    while (ptr < end) {
        const uint8_t byte = *ptr++;
        value |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
        if ((byte & 0x80u) == 0u) {
            return value;
        }
        shift += 7;
        if (shift >= 64) {
            error("%s: malformed varint", funcName);
        }
    }
    error("%s: truncated varint", funcName);
    return 0;
}

const uint8_t* checked_advance(const uint8_t* ptr, const uint8_t* end, uint64_t bytes, const char* funcName) {
    if (bytes > static_cast<uint64_t>(end - ptr)) {
        error("%s: truncated MLT payload", funcName);
    }
    return ptr + static_cast<size_t>(bytes);
}

inline void validate_column_lengths(const PropertyColumn& column, size_t rowCount, const char* funcName) {
    if (!column.present.empty() && column.present.size() != rowCount) {
        error("%s: PRESENT stream length mismatch", funcName);
    }
    switch (column.type) {
    case ScalarType::BOOLEAN:
        if (column.boolValues.size() != rowCount) {
            error("%s: BOOLEAN column length mismatch", funcName);
        }
        break;
    case ScalarType::INT_32:
        if (column.intValues.size() != rowCount) {
            error("%s: INT column length mismatch", funcName);
        }
        break;
    case ScalarType::FLOAT:
        if (column.floatValues.size() != rowCount) {
            error("%s: FLOAT column length mismatch", funcName);
        }
        break;
    case ScalarType::STRING:
        if (!column.stringCodes.empty() && !column.stringValues.empty()) {
            error("%s: STRING column cannot mix dictionary codes with plain strings", funcName);
        }
        if (!column.stringCodes.empty()) {
            if (column.stringCodes.size() != rowCount) {
                error("%s: STRING column length mismatch", funcName);
            }
        } else if (!column.stringValues.empty()) {
            if (column.stringValues.size() != rowCount) {
                error("%s: STRING column length mismatch", funcName);
            }
        } else {
            error("%s: STRING column length mismatch", funcName);
        }
        break;
    default:
        error("%s: unsupported scalar column type %d", funcName, static_cast<int>(column.type));
    }
}

inline void validate_feature_ids(const std::vector<uint64_t>& featureIds, size_t rowCount, const char* funcName) {
    if (!featureIds.empty() && featureIds.size() != rowCount) {
        error("%s: feature ID column length mismatch", funcName);
    }
}

SpecColumn make_spec_column(const ColumnSchema& columnSchema) {
    return SpecColumn{
        .name = columnSchema.name,
        .nullable = columnSchema.nullable,
        .columnScope = SpecColumnScope::FEATURE,
        .type = SpecScalarColumn{.type = columnSchema.type},
    };
}

uint32_t encode_id_column_type(bool isUint64) {
    // The current official decoder interprets ID type codes as:
    //   0 -> non-null u32
    //   1 -> nullable u32
    //   2 -> non-null u64
    //   3 -> nullable u64
    // We only emit non-null IDs here, so use 0/2 directly rather than
    // relying on encodeColumnType() for LogicalScalarType::ID.
    return isUint64 ? 2u : 0u;
}

uint32_t encode_column_type(const ColumnSchema& columnSchema) {
    const SpecColumn specColumn = make_spec_column(columnSchema);
    const auto typeCode = SpecTypeMap::encodeColumnType(
        specColumn.getScalarType().getPhysicalType(),
        std::nullopt,
        std::nullopt,
        std::nullopt,
        specColumn.nullable,
        false,
        specColumn.getScalarType().hasLongID);
    if (!typeCode.has_value()) {
        error("%s: failed to encode MLT type code", __func__);
    }
    return *typeCode;
}

ColumnSchema decode_column_type(uint32_t typeCode) {
    for (ScalarType candidate : {
            ScalarType::BOOLEAN,
            ScalarType::INT_32,
            ScalarType::FLOAT,
            ScalarType::STRING}) {
        for (bool nullable : {false, true}) {
            ColumnSchema schema;
            schema.type = candidate;
            schema.nullable = nullable;
            if (encode_column_type(schema) == typeCode) {
                return schema;
            }
        }
    }
    error("%s: unsupported MLT type code %u", __func__, typeCode);
    return ColumnSchema{};
}

uint32_t row_at(const std::vector<uint32_t>* order, size_t i) {
    return order == nullptr ? static_cast<uint32_t>(i) : (*order)[i];
}

std::vector<bool> resolve_present_bitmap_subset(const PropertyColumn& column, bool nullable,
    const std::vector<uint32_t>* order, size_t rowCount) {
    if (!nullable) {
        return {};
    }
    std::vector<bool> present;
    present.reserve(rowCount);
    if (column.present.empty()) {
        present.assign(rowCount, true);
        return present;
    }
    for (size_t i = 0; i < rowCount; ++i) {
        present.push_back(column.present[row_at(order, i)]);
    }
    return present;
}

bool column_value_present(const PropertyColumn& column, size_t row) {
    if (column.present.empty()) {
        return true;
    }
    return column.present[row];
}

void append_row_value(const ColumnSchema& schema,
    const PropertyColumn& src, size_t row,
    PropertyColumn& dst) {
    if (schema.nullable || !dst.present.empty()) {
        dst.present.push_back(column_value_present(src, row));
    }
    switch (schema.type) {
    case ScalarType::BOOLEAN:
        dst.boolValues.push_back(src.boolValues[row]);
        break;
    case ScalarType::INT_32:
        dst.intValues.push_back(src.intValues[row]);
        break;
    case ScalarType::FLOAT:
        dst.floatValues.push_back(src.floatValues[row]);
        break;
    case ScalarType::STRING:
        if (!src.stringCodes.empty()) {
            error("%s: unexpected dictionary-coded string column in decoded tile", __func__);
        }
        dst.stringValues.push_back(src.stringValues[row]);
        break;
    default:
        error("%s: unsupported scalar column type %d", __func__,
            static_cast<int>(schema.type));
    }
}

void append_stream(std::string& layer, uint8_t streamTag, uint8_t encodingTag,
    uint64_t numValues, const std::string& data) {
    layer.push_back(static_cast<char>(streamTag));
    layer.push_back(static_cast<char>(encodingTag));
    append_varint(layer, numValues);
    append_varint(layer, data.size());
    layer.append(data);
}

void decode_vertex_stream(std::vector<int32_t>& localX,
    std::vector<int32_t>& localY,
    const uint8_t* streamData,
    uint64_t byteLen,
    size_t vertexCount,
    uint8_t encodingTag,
    const char* funcName) {
    const uint8_t logical1 = (encodingTag >> 5u) & 0x07u;
    const uint8_t logical2 = (encodingTag >> 2u) & 0x07u;
    const uint8_t physical = encodingTag & 0x03u;
    if (logical2 != 0u) {
        error("%s: unsupported secondary logical technique %u for vertex stream",
            funcName, static_cast<unsigned>(logical2));
    }
    if (physical != kEncodingVarint) {
        error("%s: unsupported physical technique %u for vertex stream",
            funcName, static_cast<unsigned>(physical));
    }

    localX.reserve(vertexCount);
    localY.reserve(vertexCount);
    const uint8_t* valuePtr = streamData;
    const uint8_t* valueEnd = streamData + byteLen;
    if (logical1 != 2u) {
        error("%s: vertex stream must use COMPONENTWISE_DELTA, found logical technique %u",
            funcName, static_cast<unsigned>(logical1));
    }
    int64_t prevX = 0;
    int64_t prevY = 0;
    for (size_t row = 0; row < vertexCount; ++row) {
        const int32_t dx = decode_zigzag32(read_varint(valuePtr, valueEnd, funcName));
        const int32_t dy = decode_zigzag32(read_varint(valuePtr, valueEnd, funcName));
        prevX += dx;
        prevY += dy;
        if (prevX < INT32_MIN || prevX > INT32_MAX || prevY < INT32_MIN || prevY > INT32_MAX) {
            error("%s: MLT vertex out of range", funcName);
        }
        localX.push_back(prevX);
        localY.push_back(prevY);
    }
    if (valuePtr != valueEnd) {
        error("%s: vertex stream length mismatch", funcName);
    }
}

void append_present_stream(std::string& layer, const std::vector<bool>& present, size_t rowCount) {
    const std::string rle = encode_bool_rle(present);
    append_stream(layer, 0x00, 0x02, rowCount, rle);
}

void append_id_stream(std::string& layer, const std::vector<uint64_t>& featureIds,
    size_t rowCount, const std::vector<uint32_t>* order) {
    std::string idData;
    for (size_t row = 0; row < rowCount; ++row) {
        append_varint(idData, featureIds[row_at(order, row)]);
    }
    append_stream(layer, 0x10, 0x02, rowCount, idData);
}

void append_length_stream(std::string& layer, uint8_t logicalType,
    uint64_t numValues, const std::string& data) {
    append_stream(layer, static_cast<uint8_t>(0x30u | logicalType), 0x02, numValues, data);
}

void encode_boolean_column(std::string& layer, const PropertyColumn& column,
    const std::vector<bool>& present, bool nullable, size_t rowCount,
    const std::vector<uint32_t>* order) {
    std::vector<bool> boolValues;
    boolValues.reserve(nullable ? rowCount : column.boolValues.size());
    for (size_t row = 0; row < rowCount; ++row) {
        if (nullable && !present[row]) {
            continue;
        }
        boolValues.push_back(column.boolValues[row_at(order, row)]);
    }
    if (nullable) {
        append_present_stream(layer, present, rowCount);
    }
    const std::string rle = encode_bool_rle(boolValues);
    append_stream(layer, 0x10, 0x02, boolValues.size(), rle);
}

void encode_int32_column(std::string& layer, const PropertyColumn& column,
    const std::vector<bool>& present, bool nullable, size_t rowCount,
    const std::vector<uint32_t>* order) {
    std::string intData;
    size_t nonNullCount = 0;
    for (size_t row = 0; row < rowCount; ++row) {
        if (nullable && !present[row]) {
            continue;
        }
        ++nonNullCount;
        append_varint(intData, encode_zigzag32(column.intValues[row_at(order, row)]));
    }
    if (nullable) {
        append_present_stream(layer, present, rowCount);
    }
    append_stream(layer, 0x10, 0x02, nonNullCount, intData);
}

void encode_float_column(std::string& layer, const PropertyColumn& column,
    const std::vector<bool>& present, bool nullable, size_t rowCount,
    const std::vector<uint32_t>* order) {
    std::string floatData;
    size_t nonNullCount = 0;
    for (size_t row = 0; row < rowCount; ++row) {
        if (nullable && !present[row]) {
            continue;
        }
        ++nonNullCount;
        uint32_t bits = 0;
        static_assert(sizeof(float) == sizeof(uint32_t));
        const uint32_t srcRow = row_at(order, row);
        std::memcpy(&bits, &column.floatValues[srcRow], sizeof(bits));
        floatData.push_back(static_cast<char>(bits & 0xFFu));
        floatData.push_back(static_cast<char>((bits >> 8u) & 0xFFu));
        floatData.push_back(static_cast<char>((bits >> 16u) & 0xFFu));
        floatData.push_back(static_cast<char>((bits >> 24u) & 0xFFu));
    }
    if (nullable) {
        append_present_stream(layer, present, rowCount);
    }
    append_stream(layer, 0x10, 0x00, nonNullCount, floatData);
}

void encode_string_column(std::string& layer, const PropertyColumn& column,
    const std::vector<bool>& present, bool nullable, size_t rowCount,
    const std::vector<uint32_t>* order,
    const GlobalStringDictionary* stringDictionary) {
    const bool useDictionary = !column.stringCodes.empty();
    if (useDictionary && stringDictionary == nullptr) {
        error("%s: string dictionary is required for dictionary-coded STRING columns", __func__);
    }
    std::string lengths;
    std::string bytes;
    size_t nonNullCount = 0;
    const std::vector<bool> effectivePresent = nullable
        ? present
        : std::vector<bool>(rowCount, true);
    for (size_t row = 0; row < rowCount; ++row) {
        if (!effectivePresent[row]) {
            continue;
        }
        ++nonNullCount;
        const uint32_t srcRow = row_at(order, row);
        const std::string& value = useDictionary
            ? stringDictionary->lookup(column.stringCodes[srcRow])
            : column.stringValues[srcRow];
        append_varint(lengths, value.size());
        bytes.append(value);
    }
    append_varint(layer, 3);
    append_present_stream(layer, effectivePresent, rowCount);
    append_stream(layer, 0x30, 0x02, nonNullCount, lengths);
    append_stream(layer, 0x10, 0x00, 0, bytes);
}

void decode_boolean_column(PropertyColumn& column, const uint8_t*& ptr, const uint8_t* end, size_t rowCount) {
    std::vector<bool> present(rowCount, true);
    const size_t expectedStreams = column.nullable ? 2 : 1;
    for (size_t streamIdx = 0; streamIdx < expectedStreams; ++streamIdx) {
        if (ptr + 2 > end) {
            error("%s: truncated BOOLEAN stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        ptr++;
        const uint64_t numValues = read_varint(ptr, end, __func__);
        const uint64_t byteLen = read_varint(ptr, end, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, end, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        if (physicalType == 0) {
            present = decode_bool_rle(streamData, static_cast<size_t>(byteLen), rowCount);
            column.present = present;
        } else if (physicalType == 1) {
            const std::vector<bool> values = decode_bool_rle(streamData, static_cast<size_t>(byteLen),
                static_cast<size_t>(numValues));
            column.boolValues.assign(rowCount, false);
            size_t valueIdx = 0;
            for (size_t row = 0; row < rowCount; ++row) {
                if (!present[row]) {
                    continue;
                }
                if (valueIdx >= values.size()) {
                    error("%s: BOOLEAN value stream underflow", __func__);
                }
                column.boolValues[row] = values[valueIdx++];
            }
            if (valueIdx != values.size()) {
                error("%s: BOOLEAN value stream overflow", __func__);
            }
        } else {
            error("%s: unsupported BOOLEAN physical stream %u", __func__, physicalType);
        }
    }
    if (column.boolValues.size() != rowCount) {
        error("%s: BOOLEAN row count mismatch", __func__);
    }
}

void decode_int32_column(PropertyColumn& column, const uint8_t*& ptr, const uint8_t* end, size_t rowCount) {
    std::vector<bool> present(rowCount, true);
    const size_t expectedStreams = column.nullable ? 2 : 1;
    for (size_t streamIdx = 0; streamIdx < expectedStreams; ++streamIdx) {
        if (ptr + 2 > end) {
            error("%s: truncated INT stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        ptr++;
        const uint64_t numValues = read_varint(ptr, end, __func__);
        const uint64_t byteLen = read_varint(ptr, end, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, end, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        if (physicalType == 0) {
            present = decode_bool_rle(streamData, static_cast<size_t>(byteLen), rowCount);
            column.present = present;
        } else if (physicalType == 1) {
            column.intValues.assign(rowCount, 0);
            const uint8_t* valuePtr = streamData;
            const uint8_t* valueEnd = streamData + byteLen;
            size_t row = 0;
            for (uint64_t valueIdx = 0; valueIdx < numValues; ++valueIdx) {
                while (row < rowCount && !present[row]) {
                    ++row;
                }
                if (row >= rowCount) {
                    error("%s: INT value stream overflow", __func__);
                }
                column.intValues[row++] = decode_zigzag32(read_varint(valuePtr, valueEnd, __func__));
            }
            while (row < rowCount && !present[row]) {
                ++row;
            }
            if (row != rowCount || valuePtr != valueEnd) {
                error("%s: INT stream length mismatch", __func__);
            }
        } else {
            error("%s: unsupported INT physical stream %u", __func__, physicalType);
        }
    }
    if (column.intValues.size() != rowCount) {
        error("%s: INT row count mismatch", __func__);
    }
}

void decode_id_column(std::vector<uint64_t>& featureIds, const uint8_t*& ptr, const uint8_t* end, size_t rowCount) {
    if (ptr + 2 > end) {
        error("%s: truncated ID stream header", __func__);
    }
    const uint8_t h0 = *ptr++;
    ptr++;
    const uint64_t numValues = read_varint(ptr, end, __func__);
    const uint64_t byteLen = read_varint(ptr, end, __func__);
    const uint8_t* streamData = ptr;
    ptr = checked_advance(ptr, end, byteLen, __func__);
    const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
    if (physicalType != 1u) {
        error("%s: unsupported ID physical stream %u", __func__, physicalType);
    }
    if (numValues != rowCount) {
        error("%s: ID row count mismatch", __func__);
    }
    featureIds.clear();
    featureIds.reserve(rowCount);
    const uint8_t* valuePtr = streamData;
    const uint8_t* valueEnd = streamData + byteLen;
    for (size_t row = 0; row < rowCount; ++row) {
        featureIds.push_back(read_varint(valuePtr, valueEnd, __func__));
    }
    if (valuePtr != valueEnd) {
        error("%s: ID stream length mismatch", __func__);
    }
}

void decode_float_column(PropertyColumn& column, const uint8_t*& ptr, const uint8_t* end, size_t rowCount) {
    std::vector<bool> present(rowCount, true);
    const size_t expectedStreams = column.nullable ? 2 : 1;
    for (size_t streamIdx = 0; streamIdx < expectedStreams; ++streamIdx) {
        if (ptr + 2 > end) {
            error("%s: truncated FLOAT stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        ptr++;
        const uint64_t numValues = read_varint(ptr, end, __func__);
        const uint64_t byteLen = read_varint(ptr, end, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, end, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        if (physicalType == 0) {
            present = decode_bool_rle(streamData, static_cast<size_t>(byteLen), rowCount);
            column.present = present;
        } else if (physicalType == 1) {
            if (byteLen != numValues * sizeof(uint32_t)) {
                error("%s: FLOAT byte length mismatch", __func__);
            }
            column.floatValues.assign(rowCount, 0.0f);
            const uint8_t* valuePtr = streamData;
            size_t row = 0;
            for (uint64_t valueIdx = 0; valueIdx < numValues; ++valueIdx) {
                while (row < rowCount && !present[row]) {
                    ++row;
                }
                if (row >= rowCount) {
                    error("%s: FLOAT value stream overflow", __func__);
                }
                uint32_t bits = 0;
                std::memcpy(&bits, valuePtr, sizeof(bits));
                valuePtr += sizeof(bits);
                float value = 0.0f;
                std::memcpy(&value, &bits, sizeof(value));
                column.floatValues[row++] = value;
            }
            while (row < rowCount && !present[row]) {
                ++row;
            }
            if (row != rowCount || valuePtr != streamData + byteLen) {
                error("%s: FLOAT stream length mismatch", __func__);
            }
        } else {
            error("%s: unsupported FLOAT physical stream %u", __func__, physicalType);
        }
    }
    if (column.floatValues.size() != rowCount) {
        error("%s: FLOAT row count mismatch", __func__);
    }
}

void decode_string_column(PropertyColumn& column, const uint8_t*& ptr, const uint8_t* end, size_t rowCount) {
    std::vector<bool> present(rowCount, true);
    const uint64_t numStreams = read_varint(ptr, end, __func__);
    std::vector<uint64_t> lengths;
    const uint8_t* stringBytes = nullptr;
    size_t stringByteLen = 0;
    for (uint64_t streamIdx = 0; streamIdx < numStreams; ++streamIdx) {
        if (ptr + 2 > end) {
            error("%s: truncated STRING stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        ptr++;
        const uint64_t numValues = read_varint(ptr, end, __func__);
        const uint64_t byteLen = read_varint(ptr, end, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, end, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        if (physicalType == 0) {
            present = decode_bool_rle(streamData, static_cast<size_t>(byteLen), rowCount);
            column.present = present;
        } else if (physicalType == 3) {
            lengths.clear();
            lengths.reserve(static_cast<size_t>(numValues));
            const uint8_t* valuePtr = streamData;
            const uint8_t* valueEnd = streamData + byteLen;
            for (uint64_t valueIdx = 0; valueIdx < numValues; ++valueIdx) {
                lengths.push_back(read_varint(valuePtr, valueEnd, __func__));
            }
            if (valuePtr != valueEnd) {
                error("%s: STRING length stream mismatch", __func__);
            }
        } else if (physicalType == 1) {
            stringBytes = streamData;
            stringByteLen = static_cast<size_t>(byteLen);
        } else {
            error("%s: unsupported STRING physical stream %u", __func__, physicalType);
        }
    }
    column.stringValues.assign(rowCount, std::string());
    const uint8_t* dataPtr = stringBytes;
    const uint8_t* dataEnd = stringBytes + stringByteLen;
    size_t row = 0;
    for (size_t valueIdx = 0; valueIdx < lengths.size(); ++valueIdx) {
        while (row < rowCount && !present[row]) {
            ++row;
        }
        if (row >= rowCount) {
            error("%s: STRING value stream overflow", __func__);
        }
        const uint64_t len = lengths[valueIdx];
        if (dataPtr == nullptr || len > static_cast<uint64_t>(dataEnd - dataPtr)) {
            error("%s: truncated STRING data", __func__);
        }
        column.stringValues[row++] = std::string(reinterpret_cast<const char*>(dataPtr), static_cast<size_t>(len));
        dataPtr += static_cast<size_t>(len);
    }
    while (row < rowCount && !present[row]) {
        ++row;
    }
    if (row != rowCount || dataPtr != dataEnd) {
        error("%s: STRING stream length mismatch", __func__);
    }
}

void skip_property_column(const uint8_t*& ptr, const uint8_t* end,
    const ColumnSchema& schema, const char* funcName) {
    // Strings encode their stream count. Fixed-width columns encode only
    // the value stream and, for nullable columns, the presence stream.
    const uint64_t numStreams = schema.type == ScalarType::STRING
        ? read_varint(ptr, end, funcName) : 1 + schema.nullable;
    for (uint64_t streamIdx = 0; streamIdx < numStreams; ++streamIdx) {
        if (ptr + 2 > end) {
            error("%s: truncated property stream header", funcName);
        }
        ptr += 2;
        (void)read_varint(ptr, end, funcName);
        const uint64_t byteLen = read_varint(ptr, end, funcName);
        ptr = checked_advance(ptr, end, byteLen, funcName);
    }
}

void validate_polygon_tile_geometry(const PolygonTileData& tile, size_t totalRowCount, const char* funcName) {
    if (tile.ringOffsets.empty()) {
        if (!tile.localX.empty() || !tile.localY.empty()) {
            error("%s: polygon geometry has vertices but no ring offsets", funcName);
        }
        if (totalRowCount != 0) {
            error("%s: polygon geometry has empty ringOffsets for non-empty tile", funcName);
        }
        return;
    }
    if (tile.ringOffsets.size() != totalRowCount + 1u) {
        error("%s: polygon ringOffsets size mismatch", funcName);
    }
    if (tile.localY.size() != tile.localX.size()) {
        error("%s: polygon vertex column length mismatch", funcName);
    }
    if (tile.ringOffsets.front() != 0u) {
        error("%s: polygon ringOffsets must start at 0", funcName);
    }
    if (tile.ringOffsets.back() != tile.localX.size()) {
        error("%s: polygon ringOffsets end mismatch", funcName);
    }
    for (size_t row = 0; row < totalRowCount; ++row) {
        const uint32_t beg = tile.ringOffsets[row];
        const uint32_t end = tile.ringOffsets[row + 1u];
        if (beg > end || end > tile.localX.size()) {
            error("%s: polygon ring offset range is invalid", funcName);
        }
        if (end - beg < 3u) {
            error("%s: polygon rings must have at least 3 vertices", funcName);
        }
    }
}

} // namespace

std::string encode_bool_rle(const std::vector<bool>& present) {
    const size_t n = present.size();
    const size_t numBytes = (n + 7u) / 8u;
    std::vector<uint8_t> packed(numBytes, 0);
    for (size_t i = 0; i < n; ++i) {
        if (present[i]) {
            packed[i / 8u] |= static_cast<uint8_t>(1u << (i % 8u));
        }
    }

    std::string out;
    size_t offset = 0;
    while (offset < numBytes) {
        const size_t chunk = std::min<size_t>(128, numBytes - offset);
        out.push_back(static_cast<char>(static_cast<uint8_t>(256 - chunk)));
        for (size_t i = 0; i < chunk; ++i) {
            out.push_back(static_cast<char>(packed[offset + i]));
        }
        offset += chunk;
    }
    return out;
}

std::vector<bool> decode_bool_rle(const uint8_t* data, size_t len, size_t count) {
    std::vector<bool> result;
    result.reserve(count);
    size_t offset = 0;
    while (offset < len && result.size() < count) {
        const uint8_t header = data[offset++];
        if (header >= 128) {
            const size_t runLen = 256u - header;
            for (size_t i = 0; i < runLen && offset < len && result.size() < count; ++i, ++offset) {
                const uint8_t byte = data[offset];
                for (int bit = 0; bit < 8 && result.size() < count; ++bit) {
                    result.push_back(((byte >> bit) & 1u) != 0u);
                }
            }
        } else {
            const size_t runLen = header + 3u;
            if (offset >= len) {
                error("%s: malformed repeated RLE block", __func__);
            }
            const uint8_t byte = data[offset++];
            for (size_t i = 0; i < runLen && result.size() < count; ++i) {
                for (int bit = 0; bit < 8 && result.size() < count; ++bit) {
                    result.push_back(((byte >> bit) & 1u) != 0u);
                }
            }
        }
    }
    if (result.size() < count) {
        result.resize(count, true);
    }
    return result;
}

std::string encode_point_tile_impl(const FeatureTableSchema& schema,
    const PointTileData& tile,
    size_t rowCount,
    const std::vector<uint32_t>* order,
    const GlobalStringDictionary* stringDictionary) {
    const size_t totalRowCount = tile.size();
    if (schema.hasIdColumn && tile.featureIds.empty()) {
        error("%s: schema requires feature IDs but tile has none", __func__);
    }
    if (tile.localY.size() != totalRowCount) {
        error("%s: geometry column length mismatch", __func__);
    }
    validate_feature_ids(tile.featureIds, totalRowCount, __func__);
    if (schema.columns.size() != tile.columns.size()) {
        error("%s: schema/column count mismatch", __func__);
    }
    for (size_t i = 0; i < tile.columns.size(); ++i) {
        validate_column_lengths(tile.columns[i], totalRowCount, __func__);
    }
    if (order != nullptr && rowCount > order->size()) {
        error("%s: subset rowCount %zu exceeds order size %zu", __func__,
            rowCount, order->size());
    }
    for (size_t i = 0; i < rowCount; ++i) {
        const uint32_t row = row_at(order, i);
        if (row >= totalRowCount) {
            error("%s: subset row index %u is out of range for row count %zu", __func__,
                row, totalRowCount);
        }
    }

    std::string layer;
    append_varint(layer, schema.layerName.size());
    layer.append(schema.layerName);
    append_varint(layer, schema.extent);
    append_varint(layer, 1 + schema.columns.size() + (schema.hasIdColumn ? 1u : 0u));
    append_varint(layer, kGeometryColumnTypeCode); // geometry column
    if (schema.hasIdColumn) {
        append_varint(layer, encode_id_column_type(schema.idIsUint64));
    }
    for (size_t i = 0; i < schema.columns.size(); ++i) {
        const auto& columnSchema = schema.columns[i];
        append_varint(layer, encode_column_type(columnSchema));
        append_varint(layer, columnSchema.name.size());
        layer.append(columnSchema.name);
    }

    append_varint(layer, 2); // geometry stream count
    layer.push_back(0x10);
    layer.push_back(kEncodingVarint);
    append_varint(layer, rowCount);
    append_varint(layer, rowCount);
    for (size_t i = 0; i < rowCount; ++i) {
        layer.push_back(static_cast<char>(kGeometryTypePoint));
    }

    std::string vertexData;
    int32_t prevX = 0;
    int32_t prevY = 0;
    for (size_t i = 0; i < rowCount; ++i) {
        const uint32_t row = row_at(order, i);
        const int32_t x = tile.localX[row];
        const int32_t y = tile.localY[row];
        append_varint(vertexData, encode_zigzag32(x - prevX));
        append_varint(vertexData, encode_zigzag32(y - prevY));
        prevX = x;
        prevY = y;
    }
    layer.push_back(static_cast<char>(0x10u | kVertexDictionaryType));
    layer.push_back(kEncodingComponentwiseDeltaVarint);
    append_varint(layer, rowCount * 2);
    append_varint(layer, vertexData.size());
    layer.append(vertexData);

    if (schema.hasIdColumn) {
        append_id_stream(layer, tile.featureIds, rowCount, order);
    }

    for (size_t colIdx = 0; colIdx < schema.columns.size(); ++colIdx) {
        const auto& columnSchema = schema.columns[colIdx];
        const auto& column = tile.columns[colIdx];
        const bool nullable = columnSchema.nullable;
        const std::vector<bool> present =
            resolve_present_bitmap_subset(column, nullable, order, rowCount);

        switch (columnSchema.type) {
        case ScalarType::BOOLEAN:
            encode_boolean_column(layer, column, present, nullable, rowCount, order);
            break;
        case ScalarType::INT_32:
            encode_int32_column(layer, column, present, nullable, rowCount, order);
            break;
        case ScalarType::FLOAT:
            encode_float_column(layer, column, present, nullable, rowCount, order);
            break;
        case ScalarType::STRING:
            encode_string_column(layer, column, present, nullable, rowCount, order,
                stringDictionary);
            break;
        default:
            error("%s: unsupported scalar column type %d",
                __func__, static_cast<int>(columnSchema.type));
        }
    }

    std::string out;
    append_varint(out, 1 + layer.size());
    out.push_back(1);
    out.append(layer);
    return out;
}

std::string encode_polygon_tile_impl(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    size_t rowCount,
    const std::vector<uint32_t>* order,
    const GlobalStringDictionary* stringDictionary) {
    const size_t totalRowCount = tile.size();
    if (schema.hasIdColumn && tile.featureIds.empty()) {
        error("%s: schema requires feature IDs but tile has none", __func__);
    }
    validate_polygon_tile_geometry(tile, totalRowCount, __func__);
    validate_feature_ids(tile.featureIds, totalRowCount, __func__);
    if (schema.columns.size() != tile.columns.size()) {
        error("%s: schema/column count mismatch", __func__);
    }
    for (size_t i = 0; i < tile.columns.size(); ++i) {
        validate_column_lengths(tile.columns[i], totalRowCount, __func__);
    }
    if (order != nullptr && rowCount > order->size()) {
        error("%s: subset rowCount %zu exceeds order size %zu", __func__,
            rowCount, order->size());
    }

    size_t totalVertices = 0;
    std::string partData;
    std::string ringData;
    for (size_t i = 0; i < rowCount; ++i) {
        const uint32_t row = row_at(order, i);
        if (row >= totalRowCount) {
            error("%s: subset row index %u is out of range for row count %zu", __func__,
                row, totalRowCount);
        }
        const uint32_t beg = tile.ringOffsets[row];
        const uint32_t end = tile.ringOffsets[row + 1u];
        const uint32_t ringVertices = end - beg;
        if (ringVertices < 3u) {
            error("%s: polygon ring has fewer than 3 vertices", __func__);
        }
        totalVertices += static_cast<size_t>(ringVertices);
        append_varint(partData, 1u); // one outer ring per feature
        append_varint(ringData, ringVertices);
    }

    std::string layer;
    append_varint(layer, schema.layerName.size());
    layer.append(schema.layerName);
    append_varint(layer, schema.extent);
    append_varint(layer, 1 + schema.columns.size() + (schema.hasIdColumn ? 1u : 0u));
    append_varint(layer, kGeometryColumnTypeCode); // geometry column
    if (schema.hasIdColumn) {
        append_varint(layer, encode_id_column_type(schema.idIsUint64));
    }
    for (size_t i = 0; i < schema.columns.size(); ++i) {
        const auto& columnSchema = schema.columns[i];
        append_varint(layer, encode_column_type(columnSchema));
        append_varint(layer, columnSchema.name.size());
        layer.append(columnSchema.name);
    }

    append_varint(layer, 4); // GeometryType, NumParts, NumRings, VertexBuffer

    layer.push_back(0x10);
    layer.push_back(0x02);
    append_varint(layer, rowCount);
    append_varint(layer, rowCount);
    for (size_t i = 0; i < rowCount; ++i) {
        layer.push_back(static_cast<char>(kGeometryTypePolygon));
    }

    append_length_stream(layer, kLengthStreamParts, rowCount, partData);
    append_length_stream(layer, kLengthStreamRings, rowCount, ringData);

    std::string vertexData;
    int32_t prevX = 0;
    int32_t prevY = 0;
    for (size_t i = 0; i < rowCount; ++i) {
        const uint32_t row = row_at(order, i);
        const uint32_t beg = tile.ringOffsets[row];
        const uint32_t end = tile.ringOffsets[row + 1u];
        for (uint32_t v = beg; v < end; ++v) {
            const int32_t x = tile.localX[v];
            const int32_t y = tile.localY[v];
            append_varint(vertexData, encode_zigzag32(x - prevX));
            append_varint(vertexData, encode_zigzag32(y - prevY));
            prevX = x;
            prevY = y;
        }
    }
    layer.push_back(static_cast<char>(0x10u | kVertexDictionaryType));
    layer.push_back(kEncodingComponentwiseDeltaVarint);
    append_varint(layer, totalVertices * 2u);
    append_varint(layer, vertexData.size());
    layer.append(vertexData);

    if (schema.hasIdColumn) {
        append_id_stream(layer, tile.featureIds, rowCount, order);
    }

    for (size_t colIdx = 0; colIdx < schema.columns.size(); ++colIdx) {
        const auto& columnSchema = schema.columns[colIdx];
        const auto& column = tile.columns[colIdx];
        const bool nullable = columnSchema.nullable;
        const std::vector<bool> present =
            resolve_present_bitmap_subset(column, nullable, order, rowCount);

        switch (columnSchema.type) {
        case ScalarType::BOOLEAN:
            encode_boolean_column(layer, column, present, nullable, rowCount, order);
            break;
        case ScalarType::INT_32:
            encode_int32_column(layer, column, present, nullable, rowCount, order);
            break;
        case ScalarType::FLOAT:
            encode_float_column(layer, column, present, nullable, rowCount, order);
            break;
        case ScalarType::STRING:
            encode_string_column(layer, column, present, nullable, rowCount, order,
                stringDictionary);
            break;
        default:
            error("%s: unsupported scalar column type %d",
                __func__, static_cast<int>(columnSchema.type));
        }
    }

    std::string out;
    append_varint(out, 1 + layer.size());
    out.push_back(1);
    out.append(layer);
    return out;
}

std::string encode_point_tile(const FeatureTableSchema& schema,
    const PointTileData& tile,
    const GlobalStringDictionary* stringDictionary) {
    return encode_point_tile_impl(schema, tile, tile.size(), nullptr, stringDictionary);
}

std::string encode_point_tile_prefix(const FeatureTableSchema& schema,
    const PointTileData& tile,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary) {
    return encode_point_tile_impl(schema, tile, rowCount, nullptr, stringDictionary);
}

std::string encode_point_tile_subset(const FeatureTableSchema& schema,
    const PointTileData& tile,
    const std::vector<uint32_t>& order,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary) {
    return encode_point_tile_impl(schema, tile, rowCount, &order, stringDictionary);
}

std::string encode_polygon_tile(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    const GlobalStringDictionary* stringDictionary) {
    return encode_polygon_tile_impl(schema, tile, tile.size(), nullptr, stringDictionary);
}

std::string encode_polygon_tile_prefix(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary) {
    return encode_polygon_tile_impl(schema, tile, rowCount, nullptr, stringDictionary);
}

std::string encode_polygon_tile_subset(const FeatureTableSchema& schema,
    const PolygonTileData& tile,
    const std::vector<uint32_t>& order,
    size_t rowCount,
    const GlobalStringDictionary* stringDictionary) {
    return encode_polygon_tile_impl(schema, tile, rowCount, &order, stringDictionary);
}

std::string rewrite_point_tile_layer_name(const std::string& rawTile,
    const std::string& newLayerName) {
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const uint8_t* end = ptr + rawTile.size();
    if (ptr == end) {
        error("%s: empty MLT tile payload", __func__);
    }

    const uint8_t* outerLenPtr = ptr;
    const uint64_t outerLen = read_varint(ptr, end, __func__);
    (void)outerLen;
    const uint8_t* afterOuterLen = ptr;
    if (ptr >= end) {
        error("%s: truncated MLT tile payload", __func__);
    }
    if (*ptr++ != 1) {
        error("%s: expected single-layer tag 1", __func__);
    }

    const uint8_t* layerStart = ptr;
    const uint64_t oldNameLen = read_varint(ptr, end, __func__);
    if (oldNameLen > static_cast<uint64_t>(end - ptr)) {
        error("%s: truncated MLT layer name", __func__);
    }
    ptr += static_cast<size_t>(oldNameLen);
    const uint8_t* rest = ptr;

    std::string layer;
    layer.reserve(rawTile.size() + newLayerName.size());
    layer.append(encode_varint_bytes(newLayerName.size()));
    layer.append(newLayerName);
    layer.append(reinterpret_cast<const char*>(rest),
        static_cast<size_t>(end - rest));

    std::string out;
    out.reserve(rawTile.size() + newLayerName.size());
    out.append(reinterpret_cast<const char*>(outerLenPtr),
        static_cast<size_t>(afterOuterLen - outerLenPtr));
    out.clear();
    out.append(encode_varint_bytes(1 + layer.size()));
    out.push_back(1);
    out.append(layer);
    if (reinterpret_cast<const char*>(layerStart) != rawTile.data() +
            static_cast<std::ptrdiff_t>(afterOuterLen - outerLenPtr + 1)) {
        // The current encoder emits a single point layer starting immediately
        // after the outer tag; reject other layouts instead of guessing.
        error("%s: unexpected MLT layer layout", __func__);
    }
    return out;
}

void visit_features(const std::string& rawTile, const pm_vector::FeatureVisitor& visitor,
    const std::function<bool(const std::string&)>& includeProperty) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const auto* end = ptr + rawTile.size();
    while (ptr < end) {
        const auto length = read_varint(ptr, end, __func__);
        const auto* limit = checked_advance(ptr, end, length, __func__);
        if (ptr == limit || *ptr++ != 1) error("Unsupported MLT layer tag");
        auto read_string = [&]() {
            const auto size = read_varint(ptr, limit, __func__);
            const auto* start = ptr;
            ptr = checked_advance(ptr, limit, size, __func__);
            return std::string(reinterpret_cast<const char*>(start), size);
        };
        const auto name = read_string();
        const auto extent = read_varint(ptr, limit, __func__);
        const auto columnCount = read_varint(ptr, limit, __func__);
        if (extent == 0 || extent > UINT32_MAX || columnCount == 0 ||
            read_varint(ptr, limit, __func__) != kGeometryColumnTypeCode) {
            error("Invalid MLT layer extent or geometry column");
        }
        std::vector<std::pair<uint64_t, std::string>> columns;
        for (uint64_t i = 1; i < columnCount; ++i) {
            const auto code = read_varint(ptr, limit, __func__);
            if (code == 4 || code > 29 || (code >= 5 && code < 10)) {
                error("Unsupported MLT property column type %llu", static_cast<unsigned long long>(code));
            }
            columns.emplace_back(code, code < 4 ? std::string() : read_string());
        }

        std::vector<uint64_t> types, geometries, parts, rings, offsets;
        std::vector<int32_t> xs, ys;
        const auto streamCount = read_varint(ptr, limit, __func__);
        for (uint64_t i = 0; i < streamCount; ++i) {
            if (limit - ptr < 2) error("Truncated MLT geometry stream header");
            const auto type = *ptr++;
            const auto encoding = *ptr++;
            const auto count = read_varint(ptr, limit, __func__);
            const auto bytes = read_varint(ptr, limit, __func__);
            const auto* data = ptr;
            ptr = checked_advance(ptr, limit, bytes, __func__);
            if (type == 0x13) {
                if (count % 2 || count > bytes) error("Invalid MLT vertex stream count");
                decode_vertex_stream(xs, ys, data, bytes, count / 2, encoding, __func__);
                continue;
            }
            std::vector<uint64_t>* values = nullptr;
            switch (type) {
            case 0x10: values = &types; break;
            case 0x31: values = &geometries; break;
            case 0x32: values = &parts; break;
            case 0x33: values = &rings; break;
            case 0x22: values = &offsets; break;
            default: error("Unsupported MLT geometry stream 0x%02x", type);
            }
            if (encoding != kEncodingVarint || count > bytes || !values->empty()) {
                error("Unsupported or invalid MLT geometry stream encoding");
            }
            values->reserve(count);
            for (uint64_t j = 0; j < count; ++j) values->push_back(read_varint(data, ptr, __func__));
            if (data != ptr) error("MLT geometry stream length mismatch");
        }

        std::vector<pm_vector::VectorFeature> features(types.size());
        auto read_presence = [&]() {
            if (limit - ptr < 2 || *ptr != 0) error("Invalid MLT presence stream");
            ptr += 2;
            const auto count = read_varint(ptr, limit, __func__);
            const auto bytes = read_varint(ptr, limit, __func__);
            if (count != features.size()) error("Invalid MLT presence count");
            const auto* data = ptr;
            ptr = checked_advance(ptr, limit, bytes, __func__);
            return decode_bool_rle(data, bytes, count);
        };
        for (const auto& [code, field] : columns) {
            if (code < 4) {
                std::vector<uint64_t> ids;
                if (code % 2) {
                    const auto present = read_presence();
                    decode_id_column(ids, ptr, limit, std::count(present.begin(), present.end(), true));
                    size_t id = 0;
                    for (size_t i = 0; i < features.size(); ++i) {
                        if (present[i]) features[i].id = ids[id++];
                    }
                } else {
                    decode_id_column(ids, ptr, limit, features.size());
                    for (size_t i = 0; i < ids.size(); ++i) features[i].id = ids[i];
                }
                continue;
            }
            const bool include = !includeProperty || includeProperty(field);
            if (code == 10 || code == 11 || code == 24 || code == 25 || code >= 28) {
                const auto schema = decode_column_type(code);
                if (!include) {
                    skip_property_column(ptr, limit, schema, __func__);
                    continue;
                }
                PropertyColumn column(schema.type, schema.nullable);
                if (schema.type == ScalarType::BOOLEAN) decode_boolean_column(column, ptr, limit, features.size());
                if (schema.type == ScalarType::FLOAT) decode_float_column(column, ptr, limit, features.size());
                if (schema.type == ScalarType::STRING) decode_string_column(column, ptr, limit, features.size());
                for (size_t i = 0; i < features.size(); ++i) {
                    if (!column.present.empty() && !column.present[i]) continue;
                    auto& value = features[i].properties[field];
                    if (schema.type == ScalarType::BOOLEAN) value = static_cast<bool>(column.boolValues[i]);
                    if (schema.type == ScalarType::FLOAT) value = column.floatValues[i];
                    if (schema.type == ScalarType::STRING) value = std::move(column.stringValues[i]);
                }
                continue;
            }
            const auto present = code % 2 ? read_presence() : std::vector<bool>{};
            if (limit - ptr < 2 || *ptr++ != 0x10) error("Invalid MLT scalar data stream");
            const auto encoding = *ptr++;
            const auto count = read_varint(ptr, limit, __func__);
            const auto bytes = read_varint(ptr, limit, __func__);
            const auto* data = ptr;
            ptr = checked_advance(ptr, limit, bytes, __func__);
            const auto type = code & ~uint64_t{1};
            if ((type != 26 && encoding != kEncodingVarint) ||
                (type == 26 && (count > bytes / 8 || bytes != count * 8))) {
                error("Unsupported MLT scalar stream encoding");
            }
            if (!include) continue;
            size_t read = 0;
            for (size_t i = 0; i < features.size(); ++i) {
                if (!present.empty() && !present[i]) continue;
                if (read++ >= count) error("MLT property count mismatch");
                auto& value = features[i].properties[field];
                if (type == 26) {
                    uint64_t bits = 0;
                    for (int b = 0; b < 8; ++b) bits |= uint64_t(*data++) << (8 * b);
                    double number;
                    std::memcpy(&number, &bits, sizeof(number));
                    value = number;
                } else {
                    const auto number = read_varint(data, ptr, __func__);
                    if (type == 12 || type == 16 || type == 20) {
                        value = static_cast<int64_t>((number >> 1) ^ (uint64_t{0} - (number & 1)));
                    } else {
                        value = number;
                    }
                }
            }
            if (read != count || data != ptr) error("MLT property length mismatch");
        }
        if (ptr != limit) error("Unexpected trailing MLT layer data");

        size_t g = 0, p = 0, r = 0, v = 0;
        auto next = [](const auto& values, size_t& index) {
            if (index == values.size()) error("Incomplete MLT geometry topology");
            return values[index++];
        };
        auto take_vertices = [&](uint64_t count, pm_vector::LocalRing* out) {
            const size_t available = offsets.empty() ? xs.size() : offsets.size();
            if (count > available - v) error("MLT geometry vertex count mismatch");
            for (uint64_t i = 0; i < count; ++i) {
                const auto index = offsets.empty() ? v : offsets[v];
                ++v;
                if (index >= xs.size()) error("Invalid MLT vertex offset");
                if (out) out->emplace_back(xs[index], ys[index]);
            }
        };
        for (size_t i = 0; i < features.size(); ++i) {
            auto& feature = features[i];
            feature.ordinal = i;
            const auto type = types[i];
            const auto count = type >= 3 ? next(geometries, g) : 1;
            if (type == 0 || type == 3) {
                take_vertices(count, &feature.points);
            } else if (type == 2 || type == 5) {
                for (uint64_t j = 0; j < count; ++j) {
                    const auto ringCount = next(parts, p);
                    auto& polygon = feature.polygons.emplace_back();
                    for (uint64_t k = 0; k < ringCount; ++k) {
                        const auto vertices = next(rings, r);
                        if (vertices < 3) error("Invalid MLT polygon ring");
                        take_vertices(vertices, &polygon.emplace_back());
                    }
                }
            } else if (type == 1 || type == 4) {
                for (uint64_t j = 0; j < count; ++j) {
                    take_vertices(rings.empty() ? next(parts, p) : next(rings, r), nullptr);
                }
            } else {
                error("Unsupported MLT geometry type");
            }
            if (!feature.points.empty() || !feature.polygons.empty()) {
                visitor(name, static_cast<uint32_t>(extent), std::move(feature));
            }
        }
        if (g != geometries.size() || p != parts.size() || r != rings.size() ||
            v != (offsets.empty() ? xs.size() : offsets.size())) {
            error("Unexpected trailing MLT geometry data");
        }
    }
}

DecodedPointTile decode_point_tile(const std::string& rawTile) {
    DecodedPointTile out;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const uint8_t* end = ptr + rawTile.size();
    if (ptr == end) {
        return out;
    }

    const uint64_t layerLen = read_varint(ptr, end, __func__);
    if (layerLen == 0 || ptr >= end) {
        error("%s: malformed tile layer header", __func__);
    }
    if (layerLen > static_cast<uint64_t>(end - ptr)) {
        error("%s: truncated tile layer", __func__);
    }
    const uint8_t* layerEnd = ptr + static_cast<size_t>(layerLen);
    const uint8_t tag = *ptr++;
    if (tag != 1) {
        error("%s: expected point layer tag 1, found %u", __func__, static_cast<unsigned>(tag));
    }

    const uint64_t layerNameLen = read_varint(ptr, layerEnd, __func__);
    if (layerNameLen > static_cast<uint64_t>(layerEnd - ptr)) {
        error("%s: truncated layer name", __func__);
    }
    out.schema.layerName.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(layerNameLen));
    ptr += static_cast<size_t>(layerNameLen);
    out.schema.extent = static_cast<uint32_t>(read_varint(ptr, layerEnd, __func__));
    const uint64_t numColumns = read_varint(ptr, layerEnd, __func__);
    if (numColumns == 0) {
        error("%s: MLT layer has no geometry column", __func__);
    }

    const uint64_t geomTypeCode = read_varint(ptr, layerEnd, __func__);
    if (geomTypeCode != kGeometryColumnTypeCode) {
        error("%s: unsupported geometry column type %llu", __func__,
            static_cast<unsigned long long>(geomTypeCode));
    }

    out.schema.columns.reserve(static_cast<size_t>(numColumns - 1));
    out.tile.columns.reserve(static_cast<size_t>(numColumns - 1));
    for (uint64_t col = 1; col < numColumns; ++col) {
        const uint32_t typeCode = static_cast<uint32_t>(read_varint(ptr, layerEnd, __func__));
        const auto decodedColumn = SpecTypeMap::decodeColumnType(typeCode);
        if (!decodedColumn.has_value()) {
            error("%s: unsupported MLT type code %u", __func__, typeCode);
        }
        if (decodedColumn->isID()) {
            if (out.schema.hasIdColumn) {
                error("%s: duplicate ID column", __func__);
            }
            out.schema.hasIdColumn = true;
            out.schema.idIsUint64 = decodedColumn->getScalarType().hasLongID;
            continue;
        }
        ColumnSchema schema = decode_column_type(typeCode);
        const uint64_t colNameLen = read_varint(ptr, layerEnd, __func__);
        if (colNameLen > static_cast<uint64_t>(layerEnd - ptr)) {
            error("%s: truncated column name", __func__);
        }
        schema.name.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(colNameLen));
        ptr += static_cast<size_t>(colNameLen);
        out.schema.columns.push_back(schema);
        out.tile.columns.emplace_back(schema.type, schema.nullable);
    }

    const uint64_t geomNumStreams = read_varint(ptr, layerEnd, __func__);
    size_t rowCount = 0;
    for (uint64_t streamIdx = 0; streamIdx < geomNumStreams; ++streamIdx) {
        if (ptr + 2 > layerEnd) {
            error("%s: truncated geometry stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        const uint8_t h1 = *ptr++;
        const uint64_t numValues = read_varint(ptr, layerEnd, __func__);
        const uint64_t byteLen = read_varint(ptr, layerEnd, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, layerEnd, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        const uint8_t dictionaryType = h0 & 0x0Fu;
        if (physicalType == 1 && dictionaryType == 0) {
            rowCount = static_cast<size_t>(numValues);
        } else if (physicalType == 1 && dictionaryType == 3) {
            if ((numValues % 2u) != 0u) {
                error("%s: vertex stream length must be even", __func__);
            }
            rowCount = static_cast<size_t>(numValues / 2u);
            decode_vertex_stream(out.tile.localX, out.tile.localY, streamData, byteLen, rowCount, h1, __func__);
        }
    }
    if (out.tile.localX.size() != rowCount || out.tile.localY.size() != rowCount) {
        error("%s: geometry row count mismatch", __func__);
    }

    if (out.schema.hasIdColumn) {
        decode_id_column(out.tile.featureIds, ptr, layerEnd, rowCount);
    }

    for (size_t colIdx = 0; colIdx < out.schema.columns.size(); ++colIdx) {
        auto& column = out.tile.columns[colIdx];
        switch (out.schema.columns[colIdx].type) {
        case ScalarType::BOOLEAN:
            decode_boolean_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::INT_32:
            decode_int32_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::FLOAT:
            decode_float_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::STRING:
            decode_string_column(column, ptr, layerEnd, rowCount);
            break;
        default:
            error("%s: unsupported scalar column type %d", __func__,
                static_cast<int>(out.schema.columns[colIdx].type));
        }
    }

    if (ptr != layerEnd || layerEnd != end) {
        error("%s: unexpected trailing MLT data", __func__);
    }
    return out;
}

DecodedPointTile decode_point_tile_select(
    const std::string& rawTile,
    const std::vector<std::string>& includeColumns,
    const std::function<bool(const std::string&)>& includeProperty) {
    const std::unordered_set<std::string> include(includeColumns.begin(), includeColumns.end());
    DecodedPointTile out;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const uint8_t* end = ptr + rawTile.size();
    if (ptr == end) {
        return out;
    }

    const uint64_t layerLen = read_varint(ptr, end, __func__);
    if (layerLen == 0 || ptr >= end) {
        error("%s: malformed tile layer header", __func__);
    }
    if (layerLen > static_cast<uint64_t>(end - ptr)) {
        error("%s: truncated tile layer", __func__);
    }
    const uint8_t* layerEnd = ptr + static_cast<size_t>(layerLen);
    const uint8_t tag = *ptr++;
    if (tag != 1) {
        error("%s: expected point layer tag 1, found %u", __func__, static_cast<unsigned>(tag));
    }

    const uint64_t layerNameLen = read_varint(ptr, layerEnd, __func__);
    if (layerNameLen > static_cast<uint64_t>(layerEnd - ptr)) {
        error("%s: truncated layer name", __func__);
    }
    out.schema.layerName.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(layerNameLen));
    ptr += static_cast<size_t>(layerNameLen);
    out.schema.extent = static_cast<uint32_t>(read_varint(ptr, layerEnd, __func__));
    const uint64_t numColumns = read_varint(ptr, layerEnd, __func__);
    if (numColumns == 0) {
        error("%s: MLT layer has no geometry column", __func__);
    }

    const uint64_t geomTypeCode = read_varint(ptr, layerEnd, __func__);
    if (geomTypeCode != kGeometryColumnTypeCode) {
        error("%s: unsupported geometry column type %llu", __func__,
            static_cast<unsigned long long>(geomTypeCode));
    }

    struct SourceColumn {
        ColumnSchema schema;
        size_t selectedIndex = static_cast<size_t>(-1);
    };
    std::vector<SourceColumn> sourceColumns;
    sourceColumns.reserve(static_cast<size_t>(numColumns - 1));
    for (uint64_t col = 1; col < numColumns; ++col) {
        const uint32_t typeCode = static_cast<uint32_t>(read_varint(ptr, layerEnd, __func__));
        const auto decodedColumn = SpecTypeMap::decodeColumnType(typeCode);
        if (!decodedColumn.has_value()) {
            error("%s: unsupported MLT type code %u", __func__, typeCode);
        }
        if (decodedColumn->isID()) {
            if (out.schema.hasIdColumn) {
                error("%s: duplicate ID column", __func__);
            }
            out.schema.hasIdColumn = true;
            out.schema.idIsUint64 = decodedColumn->getScalarType().hasLongID;
            continue;
        }
        SourceColumn src;
        src.schema = decode_column_type(typeCode);
        const uint64_t colNameLen = read_varint(ptr, layerEnd, __func__);
        if (colNameLen > static_cast<uint64_t>(layerEnd - ptr)) {
            error("%s: truncated column name", __func__);
        }
        src.schema.name.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(colNameLen));
        ptr += static_cast<size_t>(colNameLen);
        if (include.count(src.schema.name) != 0 || (includeProperty && includeProperty(src.schema.name))) {
            src.selectedIndex = out.schema.columns.size();
            out.schema.columns.push_back(src.schema);
            out.tile.columns.emplace_back(src.schema.type, src.schema.nullable);
        }
        sourceColumns.push_back(std::move(src));
    }

    const uint64_t geomNumStreams = read_varint(ptr, layerEnd, __func__);
    size_t rowCount = 0;
    for (uint64_t streamIdx = 0; streamIdx < geomNumStreams; ++streamIdx) {
        if (ptr + 2 > layerEnd) {
            error("%s: truncated geometry stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        const uint8_t h1 = *ptr++;
        const uint64_t numValues = read_varint(ptr, layerEnd, __func__);
        const uint64_t byteLen = read_varint(ptr, layerEnd, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, layerEnd, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        const uint8_t dictionaryType = h0 & 0x0Fu;
        if (physicalType == 1 && dictionaryType == 0) {
            rowCount = static_cast<size_t>(numValues);
        } else if (physicalType == 1 && dictionaryType == 3) {
            if ((numValues % 2u) != 0u) {
                error("%s: vertex stream length must be even", __func__);
            }
            rowCount = static_cast<size_t>(numValues / 2u);
            decode_vertex_stream(out.tile.localX, out.tile.localY, streamData, byteLen, rowCount, h1, __func__);
        }
    }
    if (out.tile.localX.size() != rowCount || out.tile.localY.size() != rowCount) {
        error("%s: geometry row count mismatch", __func__);
    }

    if (out.schema.hasIdColumn) {
        decode_id_column(out.tile.featureIds, ptr, layerEnd, rowCount);
    }

    for (const auto& src : sourceColumns) {
        if (src.selectedIndex == static_cast<size_t>(-1)) {
            skip_property_column(ptr, layerEnd, src.schema, __func__);
            continue;
        }
        auto& column = out.tile.columns[src.selectedIndex];
        switch (src.schema.type) {
        case ScalarType::BOOLEAN:
            decode_boolean_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::INT_32:
            decode_int32_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::FLOAT:
            decode_float_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::STRING:
            decode_string_column(column, ptr, layerEnd, rowCount);
            break;
        default:
            error("%s: unsupported scalar column type %d", __func__,
                static_cast<int>(src.schema.type));
        }
    }

    if (ptr != layerEnd || layerEnd != end) {
        error("%s: unexpected trailing MLT data", __func__);
    }
    return out;
}

DecodedPolygonTile decode_polygon_tile(const std::string& rawTile) {
    DecodedPolygonTile out;
    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(rawTile.data());
    const uint8_t* end = ptr + rawTile.size();
    if (ptr == end) {
        return out;
    }

    const uint64_t layerLen = read_varint(ptr, end, __func__);
    if (layerLen == 0 || ptr >= end) {
        error("%s: malformed tile layer header", __func__);
    }
    if (layerLen > static_cast<uint64_t>(end - ptr)) {
        error("%s: truncated tile layer", __func__);
    }
    const uint8_t* layerEnd = ptr + static_cast<size_t>(layerLen);
    const uint8_t tag = *ptr++;
    if (tag != 1) {
        error("%s: expected polygon layer tag 1, found %u", __func__, static_cast<unsigned>(tag));
    }

    const uint64_t layerNameLen = read_varint(ptr, layerEnd, __func__);
    if (layerNameLen > static_cast<uint64_t>(layerEnd - ptr)) {
        error("%s: truncated layer name", __func__);
    }
    out.schema.layerName.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(layerNameLen));
    ptr += static_cast<size_t>(layerNameLen);
    out.schema.extent = static_cast<uint32_t>(read_varint(ptr, layerEnd, __func__));
    const uint64_t numColumns = read_varint(ptr, layerEnd, __func__);
    if (numColumns == 0) {
        error("%s: MLT layer has no geometry column", __func__);
    }

    const uint64_t geomTypeCode = read_varint(ptr, layerEnd, __func__);
    if (geomTypeCode != kGeometryColumnTypeCode) {
        error("%s: unsupported geometry column type %llu", __func__,
            static_cast<unsigned long long>(geomTypeCode));
    }

    out.schema.columns.reserve(static_cast<size_t>(numColumns - 1));
    out.tile.columns.reserve(static_cast<size_t>(numColumns - 1));
    for (uint64_t col = 1; col < numColumns; ++col) {
        const uint32_t typeCode = static_cast<uint32_t>(read_varint(ptr, layerEnd, __func__));
        const auto decodedColumn = SpecTypeMap::decodeColumnType(typeCode);
        if (!decodedColumn.has_value()) {
            error("%s: unsupported MLT type code %u", __func__, typeCode);
        }
        if (decodedColumn->isID()) {
            if (out.schema.hasIdColumn) {
                error("%s: duplicate ID column", __func__);
            }
            out.schema.hasIdColumn = true;
            out.schema.idIsUint64 = decodedColumn->getScalarType().hasLongID;
            continue;
        }
        ColumnSchema schema = decode_column_type(typeCode);
        const uint64_t colNameLen = read_varint(ptr, layerEnd, __func__);
        if (colNameLen > static_cast<uint64_t>(layerEnd - ptr)) {
            error("%s: truncated column name", __func__);
        }
        schema.name.assign(reinterpret_cast<const char*>(ptr), static_cast<size_t>(colNameLen));
        ptr += static_cast<size_t>(colNameLen);
        out.schema.columns.push_back(schema);
        out.tile.columns.emplace_back(schema.type, schema.nullable);
    }

    const uint64_t geomNumStreams = read_varint(ptr, layerEnd, __func__);
    size_t rowCount = 0;
    std::vector<uint32_t> partCounts;
    std::vector<uint32_t> ringVertexCounts;
    size_t totalVertices = 0;
    bool sawGeometryType = false;
    bool sawParts = false;
    bool sawRings = false;
    bool sawVertices = false;
    for (uint64_t streamIdx = 0; streamIdx < geomNumStreams; ++streamIdx) {
        if (ptr + 2 > layerEnd) {
            error("%s: truncated geometry stream header", __func__);
        }
        const uint8_t h0 = *ptr++;
        const uint8_t h1 = *ptr++;
        const uint64_t numValues = read_varint(ptr, layerEnd, __func__);
        const uint64_t byteLen = read_varint(ptr, layerEnd, __func__);
        const uint8_t* streamData = ptr;
        ptr = checked_advance(ptr, layerEnd, byteLen, __func__);
        const uint8_t physicalType = (h0 >> 4u) & 0x0Fu;
        const uint8_t logicalType = h0 & 0x0Fu;

        if (physicalType == 1 && logicalType == 0) {
            const uint8_t* valuePtr = streamData;
            const uint8_t* valueEnd = streamData + byteLen;
            rowCount = static_cast<size_t>(numValues);
            for (size_t row = 0; row < rowCount; ++row) {
                const uint64_t geom = read_varint(valuePtr, valueEnd, __func__);
                if (geom != kGeometryTypePolygon) {
                    error("%s: only simple polygons are supported, found geometry type %llu",
                        __func__, static_cast<unsigned long long>(geom));
                }
            }
            if (valuePtr != valueEnd) {
                error("%s: polygon geometry type stream length mismatch", __func__);
            }
            sawGeometryType = true;
        } else if (physicalType == 3 && logicalType == kLengthStreamParts) {
            const uint8_t* valuePtr = streamData;
            const uint8_t* valueEnd = streamData + byteLen;
            partCounts.clear();
            partCounts.reserve(static_cast<size_t>(numValues));
            for (uint64_t i = 0; i < numValues; ++i) {
                partCounts.push_back(static_cast<uint32_t>(read_varint(valuePtr, valueEnd, __func__)));
            }
            if (valuePtr != valueEnd) {
                error("%s: polygon NumParts stream length mismatch", __func__);
            }
            sawParts = true;
        } else if (physicalType == 3 && logicalType == kLengthStreamRings) {
            const uint8_t* valuePtr = streamData;
            const uint8_t* valueEnd = streamData + byteLen;
            ringVertexCounts.clear();
            ringVertexCounts.reserve(static_cast<size_t>(numValues));
            for (uint64_t i = 0; i < numValues; ++i) {
                const uint32_t n = static_cast<uint32_t>(read_varint(valuePtr, valueEnd, __func__));
                if (n < 3u) {
                    error("%s: polygon ring has fewer than 3 vertices", __func__);
                }
                ringVertexCounts.push_back(n);
                totalVertices += static_cast<size_t>(n);
            }
            if (valuePtr != valueEnd) {
                error("%s: polygon NumRings stream length mismatch", __func__);
            }
            sawRings = true;
        } else if (physicalType == 1 && logicalType == kVertexDictionaryType) {
            if ((numValues % 2u) != 0u) {
                error("%s: polygon vertex stream length must be even", __func__);
            }
            const size_t vertexCount = static_cast<size_t>(numValues / 2u);
            decode_vertex_stream(out.tile.localX, out.tile.localY, streamData, byteLen, vertexCount, h1, __func__);
            sawVertices = true;
        }
    }

    if (!sawGeometryType || !sawParts || !sawRings || !sawVertices) {
        error("%s: incomplete polygon geometry streams", __func__);
    }
    if (partCounts.size() != rowCount) {
        error("%s: polygon NumParts row count mismatch", __func__);
    }
    for (uint32_t nParts : partCounts) {
        if (nParts != 1u) {
            error("%s: only one outer ring per polygon is supported", __func__);
        }
    }
    if (ringVertexCounts.size() != rowCount) {
        error("%s: polygon NumRings row count mismatch", __func__);
    }
    if (out.tile.localX.size() != totalVertices || out.tile.localY.size() != totalVertices) {
        error("%s: polygon vertex count mismatch", __func__);
    }
    out.tile.ringOffsets.assign(rowCount + 1u, 0u);
    size_t offset = 0;
    for (size_t row = 0; row < rowCount; ++row) {
        out.tile.ringOffsets[row] = static_cast<uint32_t>(offset);
        offset += static_cast<size_t>(ringVertexCounts[row]);
    }
    out.tile.ringOffsets[rowCount] = static_cast<uint32_t>(offset);

    if (out.schema.hasIdColumn) {
        decode_id_column(out.tile.featureIds, ptr, layerEnd, rowCount);
    }

    for (size_t colIdx = 0; colIdx < out.schema.columns.size(); ++colIdx) {
        auto& column = out.tile.columns[colIdx];
        switch (out.schema.columns[colIdx].type) {
        case ScalarType::BOOLEAN:
            decode_boolean_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::INT_32:
            decode_int32_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::FLOAT:
            decode_float_column(column, ptr, layerEnd, rowCount);
            break;
        case ScalarType::STRING:
            decode_string_column(column, ptr, layerEnd, rowCount);
            break;
        default:
            error("%s: unsupported scalar column type %d", __func__,
                static_cast<int>(out.schema.columns[colIdx].type));
        }
    }

    validate_polygon_tile_geometry(out.tile, rowCount, __func__);
    if (ptr != layerEnd || layerEnd != end) {
        error("%s: unexpected trailing MLT data", __func__);
    }
    return out;
}

} // namespace mlt_pmtiles

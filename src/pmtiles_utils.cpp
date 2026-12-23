#include "pmtiles_utils.hpp"

#include "geometry_utils.hpp"
#include "PMTiles/pmtiles.hpp"
#include "utils.h"
#include "utils_sys.hpp"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <tuple>
#include <zlib.h>

namespace {

using pm_raster::kRasterTileSize;

std::string maybe_decompress_pmtiles_blob(const std::string& data, uint8_t compression) {
    switch (compression) {
    case pmtiles::COMPRESSION_NONE:
        return data;
    case pmtiles::COMPRESSION_GZIP:
        return pm_core::gzip_decompress(data);
    default:
        error("%s: unsupported PMTiles compression mode %u", __func__, static_cast<unsigned>(compression));
        return std::string();
    }
}

const char* geometry_type_name(pm_vector::VectorGeometryType geometryType) {
    switch (geometryType) {
    case pm_vector::VectorGeometryType::Point:
        return "Point";
    case pm_vector::VectorGeometryType::Polygon:
        return "Polygon";
    default:
        error("%s: unsupported vector geometry type", __func__);
        return "";
    }
}

int32_t lonlat_e7(double value) {
    return static_cast<int32_t>(std::llround(value * 10000000.0));
}

uint32_t clamp_tile_coord(int64_t value, int32_t z) {
    const int64_t limit = (int64_t{1} << z) - 1;
    return static_cast<uint32_t>(std::clamp(value, int64_t{0}, limit));
}

Rgba8 sample_nearest(const Image2D<Rgba8>& src, double x, double y, const pm_raster::RasterBounds& bounds) {
    const double sx = (x - bounds.xmin) / (bounds.xmax - bounds.xmin) * static_cast<double>(src.width() - 1);
    const double sy = (y - bounds.ymin) / (bounds.ymax - bounds.ymin) * static_cast<double>(src.height() - 1);
    int32_t ix = static_cast<int32_t>(std::llround(sx));
    int32_t iy = static_cast<int32_t>(std::llround(sy));
    ix = std::max(0, std::min(src.width() - 1, ix));
    iy = std::max(0, std::min(src.height() - 1, iy));
    return src(iy, ix);
}

} // namespace

std::string pm_core::gzip_compress(const std::string& data, int level) {
    z_stream zs;
    std::memset(&zs, 0, sizeof(zs));
    if (deflateInit2(&zs, level, Z_DEFLATED, 15 | 16, 8, Z_DEFAULT_STRATEGY) != Z_OK) {
        error("%s: deflateInit2 failed", __func__);
    }
    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(data.data()));
    zs.avail_in = static_cast<uInt>(data.size());

    int ret = Z_OK;
    char outbuffer[32768];
    std::string out;
    do {
        zs.next_out = reinterpret_cast<Bytef*>(outbuffer);
        zs.avail_out = sizeof(outbuffer);
        ret = deflate(&zs, Z_FINISH);
        if (ret != Z_OK && ret != Z_STREAM_END) {
            deflateEnd(&zs);
            error("%s: deflate failed", __func__);
        }
        if (out.size() < zs.total_out) {
            out.append(outbuffer, zs.total_out - out.size());
        }
    } while (ret == Z_OK);

    deflateEnd(&zs);
    return out;
}

std::string pm_core::gzip_decompress(std::string_view data) {
    z_stream zs;
    std::memset(&zs, 0, sizeof(zs));
    zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(data.data()));
    zs.avail_in = static_cast<uInt>(data.size());
    if (inflateInit2(&zs, 15 | 32) != Z_OK) {
        error("%s: inflateInit2 failed", __func__);
    }

    int ret = Z_OK;
    char outbuffer[32768];
    std::string out;
    while (ret != Z_STREAM_END) {
        zs.next_out = reinterpret_cast<Bytef*>(outbuffer);
        zs.avail_out = sizeof(outbuffer);
        ret = inflate(&zs, Z_NO_FLUSH);
        if (ret != Z_OK && ret != Z_STREAM_END) {
            inflateEnd(&zs);
            error("%s: inflate failed", __func__);
        }
        out.append(outbuffer, sizeof(outbuffer) - zs.avail_out);
    }

    inflateEnd(&zs);
    return out;
}

void pm_core::epsg3857_to_wgs84(double x, double y, double& lon, double& lat) {
    constexpr double kEpsg3857Radius = 6378137.0;
    lon = (x / kEpsg3857Radius) * (180.0 / M_PI);
    lat = (2.0 * std::atan(std::exp(y / kEpsg3857Radius)) - M_PI / 2.0) * (180.0 / M_PI);
}

double pm_core::epsg3857_scale_factor(uint8_t zoom) {
    constexpr double kEpsg3857Bound = 20037508.3428;
    return 2.0 * kEpsg3857Bound / static_cast<double>(uint64_t{1} << (zoom + 12));
}

void pm_core::epsg3857_to_tilecoord(double x, double y, uint8_t zoom,
    int64_t& tileX, int64_t& tileY, double& localX, double& localY) {
    if (!std::isfinite(x)) x = 40000000.0;
    if (!std::isfinite(y)) y = 40000000.0;

    constexpr double kEpsg3857Bound = 20037508.3428;
    constexpr double tileSize = 256.0;
    const uint64_t numTiles = uint64_t{1} << zoom;
    tileX = static_cast<int64_t>((x + kEpsg3857Bound) / (2.0 * kEpsg3857Bound / static_cast<double>(numTiles)));
    tileY = static_cast<int64_t>((kEpsg3857Bound - y) / (2.0 * kEpsg3857Bound / static_cast<double>(numTiles)));

    const double tileOriginX = static_cast<double>(tileX) * (2.0 * kEpsg3857Bound / static_cast<double>(numTiles)) - kEpsg3857Bound;
    const double tileOriginY = kEpsg3857Bound - static_cast<double>(tileY) * (2.0 * kEpsg3857Bound / static_cast<double>(numTiles));
    localX = (x - tileOriginX) / (2.0 * kEpsg3857Bound / (static_cast<double>(numTiles) * tileSize));
    localY = (tileOriginY - y) / (2.0 * kEpsg3857Bound / (static_cast<double>(numTiles) * tileSize));
}

void pm_core::tilecoord_to_epsg3857(int64_t tileX, int64_t tileY,
    double localX, double localY, uint8_t zoom,
    double& x, double& y) {
    constexpr double kEpsg3857Bound = 20037508.3428;
    constexpr double tileSize = 256.0;
    const uint64_t numTiles = uint64_t{1} << zoom;
    const double tileOriginX = static_cast<double>(tileX) * (2.0 * kEpsg3857Bound / static_cast<double>(numTiles)) - kEpsg3857Bound;
    const double tileOriginY = kEpsg3857Bound - static_cast<double>(tileY) * (2.0 * kEpsg3857Bound / static_cast<double>(numTiles));
    x = tileOriginX + localX * (2.0 * kEpsg3857Bound / (static_cast<double>(numTiles) * tileSize));
    y = tileOriginY - localY * (2.0 * kEpsg3857Bound / (static_cast<double>(numTiles) * tileSize));
}

size_t pm_raster::RasterTileKeyHash::operator()(const RasterTileKey& key) const {
    uint64_t v = static_cast<uint64_t>(key.z);
    v = (v << 32u) ^ static_cast<uint64_t>(key.x);
    v = (v << 32u) ^ static_cast<uint64_t>(key.y);
    v ^= v >> 33u;
    v *= 0xff51afd7ed558ccdULL;
    v ^= v >> 33u;
    return static_cast<size_t>(v);
}

void pm_raster::validate_raster_archive_options(const RasterBounds& bounds,
    int32_t minZoom,
    int32_t maxZoom,
    const char* context) {
    if (!bounds.valid()) {
        error("%s: invalid raster bounds", context);
    }
    if (minZoom < 0 || maxZoom < minZoom || maxZoom > 30) {
        error("%s: invalid zoom range %d..%d", context, minZoom, maxZoom);
    }
}

pm_raster::RasterPixelCoord pm_raster::epsg3857_to_raster_pixel(double x, double y, int32_t zoom) {
    int64_t tx = 0;
    int64_t ty = 0;
    double localX = 0.0;
    double localY = 0.0;
    pm_core::epsg3857_to_tilecoord(x, y, static_cast<uint8_t>(zoom), tx, ty, localX, localY);
    RasterPixelCoord out;
    out.key.z = static_cast<uint8_t>(zoom);
    out.key.x = clamp_tile_coord(tx, zoom);
    out.key.y = clamp_tile_coord(ty, zoom);
    out.px = std::clamp(static_cast<int32_t>(std::floor(localX)), 0, kRasterTileSize - 1);
    out.py = std::clamp(static_cast<int32_t>(std::floor(localY)), 0, kRasterTileSize - 1);
    return out;
}

void pm_raster::append_png_tile_to_blob(std::ofstream& blob,
    const std::string& tempBlobFile,
    const std::string& encoded,
    uint64_t& dataOffset,
    const RasterTileKey& key,
    std::vector<pm_core::StoredTilePayloadRef>& tiles) {
    blob.write(encoded.data(), static_cast<std::streamsize>(encoded.size()));
    if (!blob.good()) {
        error("%s: failed writing temporary PMTiles blob %s", __func__, tempBlobFile.c_str());
    }
    pm_core::StoredTilePayloadRef ref;
    ref.z = key.z;
    ref.x = key.x;
    ref.y = key.y;
    ref.featureCount = 1;
    ref.tileId = pmtiles::zxy_to_tileid(ref.z, ref.x, ref.y);
    ref.dataOffset = dataOffset;
    ref.dataLength = static_cast<uint32_t>(encoded.size());
    dataOffset += encoded.size();
    tiles.push_back(ref);
}

void pm_raster::write_png_raster_pmtiles_archive_from_blob(const std::string& outFile,
    const std::string& tempBlobFile,
    std::vector<pm_core::StoredTilePayloadRef> tiles,
    const RasterBounds& bounds,
    int32_t minZoom,
    int32_t maxZoom) {
    validate_raster_archive_options(bounds, minZoom, maxZoom, __func__);
    if (tiles.empty()) {
        error("%s: no raster tiles generated for %s", __func__, outFile.c_str());
    }

    minZoom = maxZoom;
    maxZoom = 0;
    for (const auto& tile : tiles) {
        minZoom = std::min(minZoom, static_cast<int32_t>(tile.z));
        maxZoom = std::max(maxZoom, static_cast<int32_t>(tile.z));
    }

    double minLon = 0.0, minLat = 0.0, maxLon = 0.0, maxLat = 0.0;
    pm_core::epsg3857_to_wgs84(bounds.xmin, bounds.ymin, minLon, minLat);
    pm_core::epsg3857_to_wgs84(bounds.xmax, bounds.ymax, maxLon, maxLat);
    nlohmann::json metadata = {
        {"version", "1.1"},
        {"name", std::filesystem::path(outFile).filename().string()},
        {"description", std::filesystem::path(outFile).filename().string()},
        {"format", "png"},
        {"type", "overlay"},
        {"minzoom", minZoom},
        {"maxzoom", maxZoom}
    };

    pm_core::ArchiveOptions options;
    options.tileType = pmtiles::TILETYPE_PNG;
    options.tileCompression = pmtiles::COMPRESSION_NONE;
    options.minZoom = static_cast<uint8_t>(minZoom);
    options.maxZoom = static_cast<uint8_t>(maxZoom);
    options.centerZoom = static_cast<uint8_t>(minZoom);
    options.hasGeographicBounds = true;
    options.minLonE7 = lonlat_e7(minLon);
    options.minLatE7 = lonlat_e7(minLat);
    options.maxLonE7 = lonlat_e7(maxLon);
    options.maxLatE7 = lonlat_e7(maxLat);
    options.centerLonE7 = lonlat_e7((minLon + maxLon) * 0.5);
    options.centerLatE7 = lonlat_e7((minLat + maxLat) * 0.5);
    options.metadata = std::move(metadata);
    const std::filesystem::path target(outFile);
    const auto parent = target.has_parent_path() ? target.parent_path() : std::filesystem::path(".");
    ScopedTempDir publish(parent);
    const auto staged = publish.path / target.filename();
    pm_core::write_pmtiles_archive_from_blob_file(staged.string(), tempBlobFile, std::move(tiles), options);
    std::filesystem::rename(staged, target);
}

namespace {

bool reduce_rgba_quadrant(Image2D<Rgba8>& parent, const Image2D<Rgba8>& child,
    const pm_raster::RasterTileKey& childKey, pm_raster::ParentAlpha alpha) {
    const auto xOffset = pm_raster::parent_pixel_offset(childKey.x);
    const auto yOffset = pm_raster::parent_pixel_offset(childKey.y);
    bool visible = false;
    for (int32_t y = 0; y < kRasterTileSize; y += 2) {
        for (int32_t x = 0; x < kRasterTileSize; x += 2) {
            uint32_t sumA = 0, sumR = 0, sumG = 0, sumB = 0;
            uint8_t maxA = 0;
            for (int32_t dy = 0; dy < 2; ++dy) {
                for (int32_t dx = 0; dx < 2; ++dx) {
                    const auto& p = child(y + dy, x + dx);
                    sumA += p.a;
                    sumR += p.r * p.a;
                    sumG += p.g * p.a;
                    sumB += p.b * p.a;
                    maxA = std::max(maxA, p.a);
                }
            }
            if (sumA == 0) continue;
            const uint8_t outAlpha = alpha == pm_raster::ParentAlpha::Maximum ? maxA
                : static_cast<uint8_t>((sumA + 2) / 4);
            parent(yOffset + y / 2, xOffset + x / 2) = Rgba8{
                static_cast<uint8_t>((sumR + sumA / 2) / sumA),
                static_cast<uint8_t>((sumG + sumA / 2) / sumA),
                static_cast<uint8_t>((sumB + sumA / 2) / sumA), outAlpha};
            visible |= outAlpha != 0;
        }
    }
    return visible;
}

struct TileRectangle {
    uint32_t x0, y0, x1, y1;
};

template<class Visit>
void visit_hilbert_tiles(const pm_raster::RasterTileKey& key, uint8_t zoom,
    const TileRectangle& rect, const Visit& visit) {
    const auto shift = zoom - key.z;
    if (key.x < (rect.x0 >> shift) || key.x > (rect.x1 >> shift) ||
        key.y < (rect.y0 >> shift) || key.y > (rect.y1 >> shift)) {
        return;
    }
    if (key.z == zoom) {
        visit(key);
        return;
    }
    const auto z = static_cast<uint8_t>(key.z + 1);
    const auto x = key.x * 2;
    const auto y = key.y * 2;
    using Key = pm_raster::RasterTileKey;
    std::array<Key, 4> children{{{z, x, y}, {z, x + 1, y}, {z, x, y + 1}, {z, x + 1, y + 1}}};
    std::array<std::pair<uint64_t, size_t>, 4> order;
    for (size_t i = 0; i < children.size(); ++i) {
        order[i] = {hilbert_index_2d(children[i].x, children[i].y, z), i};
    }
    std::sort(order.begin(), order.end());
    for (const auto& item : order) visit_hilbert_tiles(children[item.second], zoom, rect, visit);
}

} // namespace

pm_raster::RgbaPyramidWriter::RgbaPyramidWriter(int32_t minZoom, int32_t maxZoom, ParentAlpha alpha,
    std::ofstream& blob, std::string blobPath, std::vector<pm_core::StoredTilePayloadRef>& tiles)
    : minZoom_(minZoom), maxZoom_(maxZoom), alpha_(alpha), blob_(blob), blobPath_(std::move(blobPath)),
      tiles_(tiles), parents_(maxZoom - minZoom) {}

void pm_raster::RgbaPyramidWriter::append(const RasterTileKey& key, const Image2D<Rgba8>& tile) {
    append_encoded(key, tile, encode_png_rgba8(tile));
}

void pm_raster::RgbaPyramidWriter::append_encoded(const RasterTileKey& key,
    const Image2D<Rgba8>& tile, const std::string& png) {
    if (key.z != maxZoom_) error("Unexpected finest RGBA pyramid zoom %u", key.z);
    const auto order = hilbert_index_2d(key.x, key.y, key.z);
    if (lastOrder_ && order <= *lastOrder_) error("RGBA pyramid input must be in Hilbert order");
    lastOrder_ = order;
    emit(key, tile, png);
}

void pm_raster::RgbaPyramidWriter::emit(const RasterTileKey& key, const Image2D<Rgba8>& tile,
    const std::string& png) {
    append_png_tile_to_blob(blob_, blobPath_, png, dataOffset_, key, tiles_);
    if (key.z == minZoom_) return;

    // Every ancestor's finest descendants are contiguous in Hilbert order.
    const auto parentKey = parent_tile_key(key);
    auto& parent = parents_[parentKey.z - minZoom_];
    if (!(parent.key == parentKey)) {
        flush(parent);
        parent.key = parentKey;
        constexpr Rgba8 transparent{0, 0, 0, 0};
        if (parent.pixels.empty()) {
            parent.pixels = Image2D<Rgba8>(kRasterTileSize, kRasterTileSize, transparent);
        } else {
            std::fill(parent.pixels.data().begin(), parent.pixels.data().end(), transparent);
        }
    }
    parent.visible |= reduce_rgba_quadrant(parent.pixels, tile, key, alpha_);
}

void pm_raster::RgbaPyramidWriter::flush(Parent& parent) {
    if (parent.visible) emit(*parent.key, parent.pixels, encode_png_rgba8(parent.pixels));
    parent.key.reset();
    parent.visible = false;
}

void pm_raster::RgbaPyramidWriter::finish() {
    for (auto it = parents_.rbegin(); it != parents_.rend(); ++it) flush(*it);
    parents_.clear();
}

pm_core::LoadedPmtilesArchive pm_core::load_pmtiles_archive(const std::string& inFile) {
    auto reader = flexio::FlexReaderFactory::create_reader(inFile);
    if (reader == nullptr || !reader->is_open()) {
        error("%s: cannot open PMTiles source %s: %s", __func__, inFile.c_str(),
            flexio::last_error().c_str());
    }

    std::string headerBytes(127, '\0');
    if (!reader->read_at(0, headerBytes.size(), headerBytes)) {
        error("%s: failed to read PMTiles header from %s: %s", __func__, inFile.c_str(),
            flexio::last_error().c_str());
    }

    LoadedPmtilesArchive out;
    out.reader = std::move(reader);
    out.header = pmtiles::deserialize_header(headerBytes);
    std::string directoryBytes(static_cast<size_t>(out.header.tile_data_offset), '\0');
    if (!out.reader->read_at(0, directoryBytes.size(), directoryBytes)) {
        error("%s: failed to read PMTiles directory bytes from %s: %s", __func__, inFile.c_str(),
            flexio::last_error().c_str());
    }

    const auto decompressFn = [](const std::string& data, uint8_t compression) {
        return maybe_decompress_pmtiles_blob(data, compression);
    };
    out.entries = pmtiles::entries_tms(decompressFn, directoryBytes.c_str());
    const std::string compressedMetadata = directoryBytes.substr(
        static_cast<size_t>(out.header.json_metadata_offset),
        static_cast<size_t>(out.header.json_metadata_bytes));
    out.metadata = nlohmann::json::parse(
        maybe_decompress_pmtiles_blob(compressedMetadata, out.header.internal_compression));
    return out;
}

std::string pm_core::read_pmtiles_tile_payload(flexio::FlexReader& reader,
    const pmtiles::headerv3& header,
    const pmtiles::entry_zxy& entry) {
    std::string compressed(static_cast<size_t>(entry.length), '\0');
    if (!reader.read_at(entry.offset, compressed.size(), compressed)) {
        error("%s: failed to read PMTiles tile z=%u x=%u y=%u: %s", __func__,
            static_cast<unsigned>(entry.z), entry.x, entry.y, flexio::last_error().c_str());
    }
    return maybe_decompress_pmtiles_blob(compressed, header.tile_compression);
}

void pm_core::write_pmtiles_archive(const std::string& outFile,
    std::vector<EncodedTilePayload> tiles,
    const ArchiveOptions& options) {
    std::sort(tiles.begin(), tiles.end(), [](const EncodedTilePayload& lhs, const EncodedTilePayload& rhs) {
        return lhs.tileId < rhs.tileId;
    });

    std::vector<pmtiles::entryv3> entries;
    entries.reserve(tiles.size());
    uint64_t currentTileOffset = 0;
    for (const auto& tile : tiles) {
        entries.emplace_back(tile.tileId, currentTileOffset,
            static_cast<uint32_t>(tile.compressedData.size()), 1);
        currentTileOffset += tile.compressedData.size();
    }

    const auto compressFn = [](const std::string& data, uint8_t /*compression*/) {
        return gzip_compress(data);
    };
    std::string rootBytes;
    std::string leavesBytes;
    int numLeaves = 0;
    std::tie(rootBytes, leavesBytes, numLeaves) =
        pmtiles::make_root_leaves(compressFn, pmtiles::COMPRESSION_GZIP, entries);
    (void)numLeaves;

    const std::string metadataJson = options.metadata.dump();
    const std::string compressedMetadata = gzip_compress(metadataJson);

    pmtiles::headerv3 header{};
    header.root_dir_offset = 127;
    header.root_dir_bytes = rootBytes.size();
    header.json_metadata_offset = header.root_dir_offset + header.root_dir_bytes;
    header.json_metadata_bytes = compressedMetadata.size();
    header.leaf_dirs_offset = header.json_metadata_offset + header.json_metadata_bytes;
    header.leaf_dirs_bytes = leavesBytes.size();
    header.tile_data_offset = header.leaf_dirs_offset + header.leaf_dirs_bytes;
    header.tile_data_bytes = currentTileOffset;
    header.addressed_tiles_count = entries.size();
    header.tile_entries_count = entries.size();
    header.tile_contents_count = entries.size();
    header.clustered = options.clustered;
    header.internal_compression = pmtiles::COMPRESSION_GZIP;
    header.tile_compression = options.tileCompression;
    header.tile_type = options.tileType;
    header.min_zoom = options.minZoom;
    header.max_zoom = options.maxZoom;
    header.center_zoom = options.centerZoom;
    if (options.hasGeographicBounds) {
        header.min_lon_e7 = options.minLonE7;
        header.min_lat_e7 = options.minLatE7;
        header.max_lon_e7 = options.maxLonE7;
        header.max_lat_e7 = options.maxLatE7;
        header.center_lon_e7 = options.centerLonE7;
        header.center_lat_e7 = options.centerLatE7;
    } else {
        // Generic tiled coordinate spaces still need a non-zero PMTiles bbox
        // for validators and clients that require one.
        header.min_lon_e7 = -1800000000;
        header.min_lat_e7 = -850000000;
        header.max_lon_e7 = 1800000000;
        header.max_lat_e7 = 850000000;
        header.center_lon_e7 = 0;
        header.center_lat_e7 = 0;
    }

    std::ofstream out(outFile, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        error("%s: cannot open output PMTiles file %s", __func__, outFile.c_str());
    }
    const std::string headerBytes = header.serialize();
    out.write(headerBytes.data(), static_cast<std::streamsize>(headerBytes.size()));
    out.write(rootBytes.data(), static_cast<std::streamsize>(rootBytes.size()));
    out.write(compressedMetadata.data(), static_cast<std::streamsize>(compressedMetadata.size()));
    if (!leavesBytes.empty()) {
        out.write(leavesBytes.data(), static_cast<std::streamsize>(leavesBytes.size()));
    }
    for (const auto& tile : tiles) {
        out.write(tile.compressedData.data(), static_cast<std::streamsize>(tile.compressedData.size()));
    }
    if (!out.good()) {
        error("%s: write failure while writing %s", __func__, outFile.c_str());
    }
    out.close();
}

void pm_core::write_pmtiles_archive_from_blob_file(const std::string& outFile,
    const std::string& blobFile,
    std::vector<StoredTilePayloadRef> tiles,
    const ArchiveOptions& options) {
    const RandomAccessFile blob(blobFile);
    write_pmtiles_archive_from_reader(outFile, std::move(tiles), options,
        [&](const StoredTilePayloadRef& tile, uint64_t offset, size_t bytes, std::string& buffer) {
            buffer.resize(bytes);
            blob.read_into(tile.dataOffset + offset, buffer.data(), bytes);
        });
}

void pm_core::write_pmtiles_archive_from_reader(const std::string& outFile,
    std::vector<StoredTilePayloadRef> tiles, const ArchiveOptions& options,
    const TilePayloadRead& read) {
    std::sort(tiles.begin(), tiles.end(), [](const StoredTilePayloadRef& lhs, const StoredTilePayloadRef& rhs) {
        return lhs.tileId < rhs.tileId;
    });

    std::vector<pmtiles::entryv3> entries;
    entries.reserve(tiles.size());
    uint64_t currentTileOffset = 0;
    for (const auto& tile : tiles) {
        entries.emplace_back(tile.tileId, currentTileOffset, tile.dataLength, 1);
        currentTileOffset += tile.dataLength;
    }

    const auto compressFn = [](const std::string& data, uint8_t /*compression*/) {
        return gzip_compress(data);
    };
    std::string rootBytes;
    std::string leavesBytes;
    int numLeaves = 0;
    std::tie(rootBytes, leavesBytes, numLeaves) =
        pmtiles::make_root_leaves(compressFn, pmtiles::COMPRESSION_GZIP, entries);
    (void)numLeaves;

    const std::string metadataJson = options.metadata.dump();
    const std::string compressedMetadata = gzip_compress(metadataJson);

    pmtiles::headerv3 header{};
    header.root_dir_offset = 127;
    header.root_dir_bytes = rootBytes.size();
    header.json_metadata_offset = header.root_dir_offset + header.root_dir_bytes;
    header.json_metadata_bytes = compressedMetadata.size();
    header.leaf_dirs_offset = header.json_metadata_offset + header.json_metadata_bytes;
    header.leaf_dirs_bytes = leavesBytes.size();
    header.tile_data_offset = header.leaf_dirs_offset + header.leaf_dirs_bytes;
    header.tile_data_bytes = currentTileOffset;
    header.addressed_tiles_count = entries.size();
    header.tile_entries_count = entries.size();
    header.tile_contents_count = entries.size();
    header.clustered = options.clustered;
    header.internal_compression = pmtiles::COMPRESSION_GZIP;
    header.tile_compression = options.tileCompression;
    header.tile_type = options.tileType;
    header.min_zoom = options.minZoom;
    header.max_zoom = options.maxZoom;
    header.center_zoom = options.centerZoom;
    if (options.hasGeographicBounds) {
        header.min_lon_e7 = options.minLonE7;
        header.min_lat_e7 = options.minLatE7;
        header.max_lon_e7 = options.maxLonE7;
        header.max_lat_e7 = options.maxLatE7;
        header.center_lon_e7 = options.centerLonE7;
        header.center_lat_e7 = options.centerLatE7;
    } else {
        header.min_lon_e7 = -1800000000;
        header.min_lat_e7 = -850000000;
        header.max_lon_e7 = 1800000000;
        header.max_lat_e7 = 850000000;
        header.center_lon_e7 = 0;
        header.center_lat_e7 = 0;
    }

    std::ofstream out(outFile, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        error("Cannot open output PMTiles file %s: %s", outFile.c_str(), std::strerror(errno));
    }

    const auto write = [&](const std::string& data) {
        errno = 0;
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
        if (!out) {
            error("Cannot write PMTiles file %s: %s", outFile.c_str(),
                errno ? std::strerror(errno) : "stream write failed");
        }
    };
    const std::string headerBytes = header.serialize();
    write(headerBytes);
    write(rootBytes);
    write(compressedMetadata);
    if (!leavesBytes.empty()) {
        write(leavesBytes);
    }

    std::string buffer;
    constexpr size_t chunkBytes = 8 << 20;
    for (const auto& tile : tiles) {
        for (uint64_t offset = 0; offset < tile.dataLength;) {
            const size_t chunk = std::min<uint64_t>(tile.dataLength - offset, chunkBytes);
            read(tile, offset, chunk, buffer);
            if (buffer.size() != chunk) error("Short read for PMTiles tile %" PRIu64, tile.tileId);
            write(buffer);
            offset += chunk;
        }
    }

    errno = 0;
    out.flush();
    if (!out) {
        error("Cannot flush PMTiles file %s: %s", outFile.c_str(),
            errno ? std::strerror(errno) : "stream flush failed");
    }
    errno = 0;
    out.close();
    if (!out) {
        error("Cannot close PMTiles file %s: %s", outFile.c_str(),
            errno ? std::strerror(errno) : "stream close failed");
    }
}

nlohmann::json pm_vector::build_schema_fields_json(const FeatureTableSchema& schema) {
    nlohmann::json fields = nlohmann::json::object();
    for (const auto& col : schema.columns) {
        switch (col.type) {
        case ScalarType::STRING:
            fields[col.name] = "String";
            break;
        case ScalarType::BOOLEAN:
            fields[col.name] = "Boolean";
            break;
        default:
            fields[col.name] = "Number";
            break;
        }
    }
    return fields;
}

nlohmann::json pm_vector::build_exact_schema_json(const FeatureTableSchema& schema,
    VectorGeometryType geometryType) {
    auto scalar_type_name = [](ScalarType type) {
        switch (type) {
        case ScalarType::STRING:
            return "string";
        case ScalarType::BOOLEAN:
            return "boolean";
        case ScalarType::INT_32:
            return "int32";
        case ScalarType::FLOAT:
            return "float";
        default:
            error("%s: unsupported scalar column type %d", __func__, static_cast<int>(type));
            return "";
        }
    };

    nlohmann::json columns = nlohmann::json::array();
    for (const auto& col : schema.columns) {
        columns.push_back({
            {"name", col.name},
            {"type", scalar_type_name(col.type)},
            {"nullable", col.nullable},
        });
    }

    return {
        {"version", 1},
        {"layer", schema.layerName},
        {"geometry", geometry_type_name(geometryType)},
        {"extent", schema.extent},
        {"has_id_column", schema.hasIdColumn},
        {"id_is_uint64", schema.idIsUint64},
        {"columns", columns},
    };
}

bool pm_vector::parse_exact_schema_json(const nlohmann::json& metadata,
    const std::string& layerName,
    FeatureTableSchema& schema,
    VectorGeometryType* geometryType) {
    auto parse_scalar_type = [](const std::string& name, ScalarType& out) {
        if (name == "string") {
            out = ScalarType::STRING;
            return true;
        }
        if (name == "boolean") {
            out = ScalarType::BOOLEAN;
            return true;
        }
        if (name == "int32") {
            out = ScalarType::INT_32;
            return true;
        }
        if (name == "float") {
            out = ScalarType::FLOAT;
            return true;
        }
        return false;
    };
    auto parse_geometry_type = [](const std::string& name, VectorGeometryType& out) {
        if (name == "Point") {
            out = VectorGeometryType::Point;
            return true;
        }
        if (name == "Polygon") {
            out = VectorGeometryType::Polygon;
            return true;
        }
        return false;
    };

    if (!metadata.is_object() || !metadata.contains(PUNKST_VECTOR_SCHEMA_METADATA_KEY)) {
        return false;
    }
    const nlohmann::json& root = metadata[PUNKST_VECTOR_SCHEMA_METADATA_KEY];
    const nlohmann::json* item = nullptr;
    if (root.is_object()) {
        item = &root;
    } else if (root.is_array()) {
        for (const auto& candidate : root) {
            if (!candidate.is_object()) {
                continue;
            }
            if (layerName.empty() || candidate.value("layer", std::string()) == layerName) {
                item = &candidate;
                break;
            }
        }
    }
    if (item == nullptr || !item->is_object()) {
        return false;
    }
    if (!layerName.empty() && item->value("layer", std::string()) != layerName) {
        return false;
    }
    if (!item->contains("columns") || !(*item)["columns"].is_array()) {
        return false;
    }

    FeatureTableSchema parsed;
    parsed.layerName = item->value("layer", layerName);
    parsed.extent = item->value("extent", 4096u);
    parsed.hasIdColumn = item->value("has_id_column", false);
    parsed.idIsUint64 = item->value("id_is_uint64", false);
    parsed.columns.reserve((*item)["columns"].size());
    for (const auto& colJson : (*item)["columns"]) {
        if (!colJson.is_object() || !colJson.contains("name") || !colJson["name"].is_string() ||
            !colJson.contains("type") || !colJson["type"].is_string()) {
            return false;
        }
        ScalarType type = ScalarType::STRING;
        if (!parse_scalar_type(colJson["type"].get<std::string>(), type)) {
            return false;
        }
        parsed.columns.push_back({
            colJson["name"].get<std::string>(),
            type,
            colJson.value("nullable", false),
        });
    }

    if (geometryType != nullptr && item->contains("geometry") && (*item)["geometry"].is_string()) {
        VectorGeometryType parsedGeometry = VectorGeometryType::Point;
        if (parse_geometry_type((*item)["geometry"].get<std::string>(), parsedGeometry)) {
            *geometryType = parsedGeometry;
        }
    }
    schema = std::move(parsed);
    return true;
}

template<class Payload>
static pm_core::ArchiveOptions make_vector_archive_options(
    const std::vector<Payload>& tiles, const pm_vector::SingleLayerVectorPmtilesOptions& options) {
    using namespace pm_vector;
    nlohmann::json metadata;
    metadata["name"] = options.schema.layerName;
    metadata["type"] = "overlay";
    metadata["version"] = "2";
    metadata["format"] = "pbf";
    const bool isMvt = options.tileType == pmtiles::TILETYPE_MVT;
    metadata["description"] = options.description.empty()
        ? ("Generated PMTiles by punkst for " + std::string(isMvt ? "MVT " : "MLT ") +
            std::string(to_lower(geometry_type_name(options.geometryType))))
        : options.description;
    metadata["generator"] = options.generator;
    if (options.coordScale > 0) {
        metadata["coord_scale"] = options.coordScale;
    }
    metadata["feature_dictionary_size"] = options.featureDictionarySize;
    metadata["coordinate_mode"] = "epsg3857";
    metadata["zoom"] = options.outputZoom;

    const nlohmann::json fields = build_schema_fields_json(options.schema);
    nlohmann::json vectorLayer;
    vectorLayer["id"] = options.schema.layerName;
    vectorLayer["fields"] = fields;
    vectorLayer["minzoom"] = options.outputZoom;
    vectorLayer["maxzoom"] = options.outputZoom;
    metadata["vector_layers"] = nlohmann::json::array({vectorLayer});
    metadata[PUNKST_VECTOR_SCHEMA_METADATA_KEY] =
        build_exact_schema_json(options.schema, options.geometryType);

    nlohmann::json tilestatsLayer;
    tilestatsLayer["layer"] = options.schema.layerName;
    tilestatsLayer["count"] = options.totalRecordCount;
    tilestatsLayer["geometry"] = geometry_type_name(options.geometryType);
    tilestatsLayer["attributeCount"] = fields.size();
    nlohmann::json attributes = nlohmann::json::array();
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        nlohmann::json attr;
        attr["attribute"] = it.key();
        attr["type"] = (it.value() == "String") ? "string" : "number";
        attributes.push_back(attr);
    }
    tilestatsLayer["attributes"] = attributes;
    nlohmann::json tilestats;
    tilestats["layerCount"] = 1;
    tilestats["layers"] = nlohmann::json::array({tilestatsLayer});
    metadata["tilestats"] = tilestats;

    if (options.extraMetadata.is_object()) {
        for (auto it = options.extraMetadata.begin(); it != options.extraMetadata.end(); ++it) {
            metadata[it.key()] = it.value();
        }
    }

    pm_core::ArchiveOptions archiveOptions;
    archiveOptions.tileType = options.tileType;
    archiveOptions.minZoom = options.outputZoom;
    archiveOptions.maxZoom = options.outputZoom;
    archiveOptions.centerZoom = options.outputZoom;
    archiveOptions.clustered = true;
    archiveOptions.metadata = metadata;

    if (std::isfinite(options.geoMinX) && std::isfinite(options.geoMinY) &&
        std::isfinite(options.geoMaxX) && std::isfinite(options.geoMaxY)) {
        double minLon = 0.0;
        double minLat = 0.0;
        double maxLon = 0.0;
        double maxLat = 0.0;
        pm_core::epsg3857_to_wgs84(options.geoMinX, options.geoMinY, minLon, minLat);
        pm_core::epsg3857_to_wgs84(options.geoMaxX, options.geoMaxY, maxLon, maxLat);
        archiveOptions.hasGeographicBounds = true;
        archiveOptions.minLonE7 = static_cast<int32_t>(minLon * 10000000.0);
        archiveOptions.minLatE7 = static_cast<int32_t>(minLat * 10000000.0);
        archiveOptions.maxLonE7 = static_cast<int32_t>(maxLon * 10000000.0);
        archiveOptions.maxLatE7 = static_cast<int32_t>(maxLat * 10000000.0);
        if (!tiles.empty()) {
            const auto centerIt = std::max_element(tiles.begin(), tiles.end(),
                [](const Payload& lhs, const Payload& rhs) {
                    return lhs.featureCount < rhs.featureCount;
                });
            double centerX = 0.0;
            double centerY = 0.0;
            pm_core::tilecoord_to_epsg3857(centerIt->x, centerIt->y, 128.0, 128.0,
                centerIt->z, centerX, centerY);
            double centerLon = 0.0;
            double centerLat = 0.0;
            pm_core::epsg3857_to_wgs84(centerX, centerY, centerLon, centerLat);
            archiveOptions.centerLonE7 = static_cast<int32_t>(centerLon * 10000000.0);
            archiveOptions.centerLatE7 = static_cast<int32_t>(centerLat * 10000000.0);
        }
    } else {
        archiveOptions.hasGeographicBounds = true;
        archiveOptions.minLonE7 = -1800000000;
        archiveOptions.minLatE7 = -850000000;
        archiveOptions.maxLonE7 = 1800000000;
        archiveOptions.maxLatE7 = 850000000;
        archiveOptions.centerLonE7 = 0;
        archiveOptions.centerLatE7 = 0;
    }

    return archiveOptions;
}

void pm_vector::write_single_layer_vector_pmtiles_archive(const std::string& outFile,
    std::vector<pm_core::EncodedTilePayload> encodedTiles, const SingleLayerVectorPmtilesOptions& options) {
    const auto archiveOptions = make_vector_archive_options(encodedTiles, options);
    notice("%s: writing %zu PMTiles tiles to %s", __func__, encodedTiles.size(), outFile.c_str());
    pm_core::write_pmtiles_archive(outFile, std::move(encodedTiles), archiveOptions);
}

void pm_vector::write_single_layer_vector_pmtiles_archive_from_blob(const std::string& outFile,
    const std::string& blobFile, std::vector<pm_core::StoredTilePayloadRef> tiles,
    const SingleLayerVectorPmtilesOptions& options) {
    const auto archiveOptions = make_vector_archive_options(tiles, options);
    pm_core::write_pmtiles_archive_from_blob_file(outFile, blobFile, std::move(tiles), archiveOptions);
}

void pm_raster::write_png_raster_pmtiles_archive(const std::string& pngFile,
    const std::string& outFile,
    const std::string& blobLocation,
    const RasterBounds& bounds,
    int32_t minZoom,
    int32_t maxZoom) {
    validate_raster_archive_options(bounds, minZoom, maxZoom, __func__);

    Image2D<Rgba8> src = load_png_rgba8(pngFile);
    std::filesystem::path blobParent = std::filesystem::path(blobLocation).parent_path();
    if (blobParent.empty()) blobParent = ".";
    std::filesystem::create_directories(blobParent);
    ScopedTempDir scratch(blobParent);
    const auto blobPath = scratch.path / "tiles.blob";
    const auto tempBlobFile = blobPath.string();
    std::ofstream blob(blobPath, std::ios::binary | std::ios::trunc);
    if (!blob.is_open()) {
        error("%s: cannot open temporary PMTiles blob %s", __func__, tempBlobFile.c_str());
    }

    std::vector<pm_core::StoredTilePayloadRef> tiles;
    RgbaPyramidWriter pyramid(minZoom, maxZoom, ParentAlpha::Maximum, blob, tempBlobFile, tiles);
    const auto z = static_cast<uint8_t>(maxZoom);
    int64_t txA = 0, tyA = 0, txB = 0, tyB = 0;
    double lx = 0.0, ly = 0.0;
    pm_core::epsg3857_to_tilecoord(bounds.xmin, bounds.ymax, z, txA, tyA, lx, ly);
    pm_core::epsg3857_to_tilecoord(bounds.xmax, bounds.ymin, z, txB, tyB, lx, ly);
    const TileRectangle rect{
        clamp_tile_coord(std::min(txA, txB), z), clamp_tile_coord(std::min(tyA, tyB), z),
        clamp_tile_coord(std::max(txA, txB), z), clamp_tile_coord(std::max(tyA, tyB), z)};
    visit_hilbert_tiles(RasterTileKey{}, z, rect, [&](const RasterTileKey& key) {
        Image2D<Rgba8> tile(kRasterTileSize, kRasterTileSize, Rgba8{0, 0, 0, 0});
        bool nonEmpty = false;
        for (int32_t py = 0; py < kRasterTileSize; ++py) {
            for (int32_t px = 0; px < kRasterTileSize; ++px) {
                double mx = 0.0;
                double my = 0.0;
                pm_core::tilecoord_to_epsg3857(key.x, key.y, px + 0.5, py + 0.5, z, mx, my);
                if (mx < bounds.xmin || mx > bounds.xmax || my < bounds.ymin || my > bounds.ymax) {
                    continue;
                }
                tile(py, px) = sample_nearest(src, mx, my, bounds);
                nonEmpty |= tile(py, px).a != 0;
            }
        }
        if (nonEmpty) pyramid.append(key, tile);
    });
    pyramid.finish();
    blob.close();
    if (!blob) error("%s: cannot close %s", __func__, tempBlobFile.c_str());
    write_png_raster_pmtiles_archive_from_blob(
        outFile, tempBlobFile, std::move(tiles), bounds, minZoom, maxZoom);
}

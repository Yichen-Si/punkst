#pragma once

#include "pmtiles_utils.hpp"
#include "utils.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <map>
#include <deque>
#include <tuple>
#include <clipper2/clipper.h>

namespace pm_scan {

using nlohmann::json;
using Clipper2Lib::Point64;

using Tile = pmtiles::entry_zxy;
using Box = std::array<double, 4>;
using TileBox = std::array<int64_t, 4>;
constexpr double world = 20037508.3428;
constexpr double maxLatitude = 85.0511287798066;
constexpr double pi = 3.14159265358979323846;

inline bool overlaps(const TileBox& a, const TileBox& b) {
    return a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3];
}

inline bool contains(const TileBox& a, const TileBox& b) {
    return a[0] <= b[0] && a[1] <= b[1] && a[2] >= b[2] && a[3] >= b[3];
}

inline uint64_t zoom_base(unsigned zoom) {
    return zoom == 32 ? UINT64_MAX / 3 : ((uint64_t{1} << (2 * zoom)) - 1) / 3;
}

inline constexpr size_t decoded_batch_target = 96ULL * 1024 * 1024;

inline std::string decompress(std::string_view data, uint8_t compression) {
    if (compression == pmtiles::COMPRESSION_NONE) return std::string(data);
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
            error("Expected a vector MVT or MLT PMTiles archive");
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

    static void sort_payloads(std::vector<Tile>& tiles) {
        std::sort(tiles.begin(), tiles.end(), [](const auto& a, const auto& b) {
            return std::tie(a.offset, a.length, a.x, a.y) < std::tie(b.offset, b.length, b.x, b.y);
        });
    }

    void cache_tiles(size_t bytes) { cacheLimit_ = bytes; }

    bool profiling() const { return profile_; }

    // This writer assigns the source coordinate to exactly one tile, then rounds
    // tile-local coordinates. A point at the upper extent may be a home record.
    bool rounds_home_points_to_edge() const {
        const auto generator = metadata.find("generator");
        return generator != metadata.end() && *generator == "pmpoint build-point-pmtiles";
    }

    ~Archive() {
        if (profile_) notice("PMTiles archive: %llu range reads, %llu bytes, read %.3fs, inflate %.3fs",
            static_cast<unsigned long long>(readCount_), static_cast<unsigned long long>(readBytes_),
            readSeconds_, inflateSeconds_);
    }

    template<class Visitor>
    size_t payload_batch(const std::vector<Tile>& tiles, size_t i, const Visitor& visit,
        const std::function<bool()>& pause = {}) {
        const auto covered = [&](const Tile& tile) {
            return tile.offset >= rangeStart_ && tile.offset - rangeStart_ <= range_.size() &&
                tile.length <= range_.size() - (tile.offset - rangeStart_);
        };
        size_t j = i;
        const auto retained = covered(tiles[i]);
        size_t lastFetched = i;
        std::pair<uint64_t, uint32_t> previous{};
        std::string raw;
        while (j < tiles.size()) {
            const auto& tile = tiles[j];
            const auto key = std::make_pair(tile.offset, tile.length);
            auto found = cache_.find(key);
            if (found != cache_.end()) {
                visit(tile, found->second);
            } else {
                if (!covered(tile)) {
                    if (j != i || retained) break;
                    rangeStart_ = tile.offset;
                    auto end = tile.offset + tile.length;
                    lastFetched = j + 1;
                    while (lastFetched < tiles.size() && tiles[lastFetched].offset >= rangeStart_ &&
                        tiles[lastFetched].offset <= end &&
                        tiles[lastFetched].offset + tiles[lastFetched].length - rangeStart_ <= 8 * 1024 * 1024) {
                        end = std::max(end, tiles[lastFetched].offset + tiles[lastFetched].length);
                        ++lastFetched;
                    }
                    range_ = read(rangeStart_, end - rangeStart_);
                }
                if (j == i || previous != key) {
                    const auto start = profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    raw = decompress(std::string_view(range_).substr(tile.offset - rangeStart_, tile.length),
                        header.tile_compression);
                    if (profile_) inflateSeconds_ += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start).count();
                    if (cacheLimit_ && raw.size() <= cacheLimit_) {
                        while (cachedBytes_ + raw.size() > cacheLimit_) {
                            const auto it = cache_.find(cacheOrder_.front());
                            cachedBytes_ -= it->second.size();
                            cache_.erase(it);
                            cacheOrder_.pop_front();
                        }
                        cache_.emplace(key, raw);
                        cacheOrder_.push_back(key);
                        cachedBytes_ += raw.size();
                    }
                    previous = key;
                }
                visit(tile, raw);
            }
            ++j;
            if (pause && pause()) break;
        }
        return j;
    }

    template<class Visitor>
    void payloads(std::vector<Tile>& tiles, const Visitor& visit) {
        sort_payloads(tiles);
        for (size_t i = 0; i < tiles.size();) i = payload_batch(tiles, i, visit);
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
        const auto start = profile_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        std::string data;
        if (!reader_->read_at(offset, length, data) || data.size() != length) {
            error("PMTiles range read failed at %llu: %s",
                static_cast<unsigned long long>(offset), flexio::last_error().c_str());
        }
        if (profile_) {
            ++readCount_;
            readBytes_ += data.size();
            readSeconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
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

    bool profile_ = std::getenv("PUNKST_REPORT_PMTILES") != nullptr;
    mutable uint64_t readCount_ = 0, readBytes_ = 0;
    mutable double readSeconds_ = 0;
    double inflateSeconds_ = 0;
    uint64_t rangeStart_ = 0;
    std::string range_;
    size_t cacheLimit_ = 0, cachedBytes_ = 0;
    std::map<std::pair<uint64_t, uint32_t>, std::string> cache_;
    std::deque<std::pair<uint64_t, uint32_t>> cacheOrder_;
    std::unique_ptr<flexio::FlexReader> reader_;
    std::vector<pmtiles::entryv3> root_;
    std::map<std::pair<uint64_t, uint32_t>, std::vector<pmtiles::entryv3>> leaves_;
};

inline bool home_point(uint32_t extent, const pm_vector::LocalPoint& point, bool includeUpperEdge) {
    if (includeUpperEdge) {
        return point.first >= 0 && point.second >= 0 &&
            static_cast<uint32_t>(point.first) <= extent && static_cast<uint32_t>(point.second) <= extent;
    }
    return point.first >= 0 && point.second >= 0 &&
        static_cast<uint32_t>(point.first) < extent && static_cast<uint32_t>(point.second) < extent;
}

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

    TileBox tiles(const Box& box, uint8_t zoom, double distance, double minimumTiles,
        bool includeUpperEdge = false) const {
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
        const auto first = [&](double value) {
            return index(includeUpperEdge ? std::nextafter(value, -INFINITY) : value);
        };
        return {first((left + world) / width - west), first((world - top) / width - north),
            index((right + world) / width + east), index((world - bottom) / width + south)};
    }
};

} // namespace pm_scan

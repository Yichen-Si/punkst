#include "tileoperator.hpp"
#include "tileoperator_common.hpp"
#include "tile_lookup.hpp"
#include "tile_probability.hpp"
#include "pmtiles_points.hpp"
#include "tile_work.hpp"
#include "numerical_utils.hpp"
#include <cstdio>
#include <cstring>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <set>
#include <memory>
#include <unordered_map>
#include <limits>

namespace {

using tileoperator_detail::fmt::append_format;
using tileoperator_detail::io::append_binary_span;
using tileoperator_detail::io::append_binary_value;
using tileoperator_detail::merge::append_placeholder_pairs;
using tileoperator_detail::merge::append_top_probs_prefix;
using tileoperator_detail::merge::tile_key_from_source_xy;
using tileoperator_detail::feature::FeatureRemapPlan;

using Clipper2Lib::Area;
using Clipper2Lib::ClipType;
using Clipper2Lib::Clipper64;
using Clipper2Lib::FillRule;
using Clipper2Lib::IsPositive;
using Clipper2Lib::Path64;
using Clipper2Lib::Paths64;
using Clipper2Lib::Point64;
using Clipper2Lib::PolyPath64;
using Clipper2Lib::PolyTree64;
using Clipper2Lib::SimplifyPaths;
using Clipper2Lib::TrimCollinear;
using json = nlohmann::json;

int64_t rounded_abs_area64(const Path64& path) {
    return static_cast<int64_t>(std::llround(std::abs(Area(path))));
}

void append_filtered_polytree_paths(const PolyPath64& node, uint32_t minHoleArea, Paths64& out) {
    if (!node.IsHole()) {
        Path64 shell = TrimCollinear(node.Polygon(), false);
        if (shell.size() >= 3) {
            out.push_back(std::move(shell));
        }
        for (const auto& child : node) {
            const int64_t holeArea = rounded_abs_area64(child->Polygon());
            if (holeArea >= static_cast<int64_t>(minHoleArea)) {
                Path64 hole = TrimCollinear(child->Polygon(), false);
                if (hole.size() >= 3) {
                    out.push_back(std::move(hole));
                }
            }
            for (const auto& grandchild : *child) {
                append_filtered_polytree_paths(*grandchild, minHoleArea, out);
            }
        }
    } else {
        for (const auto& child : node) {
            append_filtered_polytree_paths(*child, minHoleArea, out);
        }
    }
}

json path64_to_json_ring(const Path64& path, double scale, bool wantPositive) {
    Path64 ringPath = path;
    const bool isPositive = IsPositive(ringPath);
    if (isPositive != wantPositive) {
        std::reverse(ringPath.begin(), ringPath.end());
    }
    json ring = json::array();
    for (const Point64& pt : ringPath) {
        ring.push_back({static_cast<double>(pt.x) * scale, static_cast<double>(pt.y) * scale});
    }
    if (!ringPath.empty()) {
        const Point64& pt0 = ringPath.front();
        ring.push_back({static_cast<double>(pt0.x) * scale, static_cast<double>(pt0.y) * scale});
    }
    return ring;
}

void append_geojson_polygons(const PolyPath64& node, double scale, json& multipolygon) {
    if (!node.IsHole()) {
        json polygon = json::array();
        polygon.push_back(path64_to_json_ring(node.Polygon(), scale, true));
        for (const auto& child : node) {
            polygon.push_back(path64_to_json_ring(child->Polygon(), scale, false));
        }
        multipolygon.push_back(std::move(polygon));
        for (const auto& child : node) {
            for (const auto& grandchild : *child) {
                append_geojson_polygons(*grandchild, scale, multipolygon);
            }
        }
    } else {
        for (const auto& child : node) {
            append_geojson_polygons(*child, scale, multipolygon);
        }
    }
}

} // namespace

void TileOperator::loadDenseTile(const TileInfo& blk, std::istream& in, DenseTile& out, uint8_t bg,
    uint64_t& nOutOfRangeIgnored, uint64_t& nBadLabelIgnored) const {
    if (coord_dim_ != 2) {
        error("%s: Only 2D records are supported", __func__);
    }
    initTileGeom(blk, out.geom);
    const size_t nPix = out.geom.W * out.geom.H;
    out.lab.assign(nPix, bg);
    out.boundary.clear();

    if (usesRasterResolutionOverride()) {
        std::map<std::pair<int32_t, int32_t>, TopProbs> pixelMap;
        loadTileToMap(out.geom.key, pixelMap, nullptr, dynamic_cast<std::ifstream*>(&in));
        for (const auto& kv : pixelMap) {
            if (kv.second.ks.empty() || kv.second.ps.empty()) {
                continue;
            }
            const int32_t xpix = kv.first.first;
            const int32_t ypix = kv.first.second;
            if (xpix < out.geom.pixX0 || xpix >= out.geom.pixX1 || ypix < out.geom.pixY0 || ypix >= out.geom.pixY1) {
                ++nOutOfRangeIgnored;
                continue;
            }
            const int32_t k = kv.second.ks[0];
            if (k < 0 || k >= static_cast<int32_t>(bg)) {
                ++nBadLabelIgnored;
                continue;
            }
            const size_t x0 = static_cast<size_t>(xpix - out.geom.pixX0);
            const size_t y0 = static_cast<size_t>(ypix - out.geom.pixY0);
            out.lab[y0 * out.geom.W + x0] = static_cast<uint8_t>(k);
        }
        return;
    }

    in.clear();
    in.seekg(blk.idx.st);
    if (!in.good()) {
        error("%s: Failed seeking input stream to tile (%d, %d)", __func__, out.geom.key.row, out.geom.key.col);
    }

    TopProbs rec;
    int32_t xpix = 0;
    int32_t ypix = 0;
    uint64_t pos = blk.idx.st;
    while (readNextRecord2DAsPixel(in, pos, blk.idx.ed, xpix, ypix, rec)) {
        if (rec.ks.empty() || rec.ps.empty()) {
            continue;
        }
        if (xpix < out.geom.pixX0 || xpix >= out.geom.pixX1 || ypix < out.geom.pixY0 || ypix >= out.geom.pixY1) {
            ++nOutOfRangeIgnored;
            continue;
        }
        const int32_t k = rec.ks[0];
        if (k < 0 || k >= static_cast<int32_t>(bg)) {
            ++nBadLabelIgnored;
            continue;
        }
        const size_t x0 = static_cast<size_t>(xpix - out.geom.pixX0);
        const size_t y0 = static_cast<size_t>(ypix - out.geom.pixY0);
        out.lab[y0 * out.geom.W + x0] = static_cast<uint8_t>(k);
    }
}

TileOperator::TileCCL TileOperator::tileLocalCCL(const DenseTile& tile, uint8_t bg,
    const TileArray<uint8_t>* boundaryMask, bool keepPixelCid, const std::filesystem::path& pixelFile) const {
    const uint32_t INVALID = std::numeric_limits<uint32_t>::max();
    TileCCL out;
    out.pixX0 = tile.geom.pixX0;
    out.pixX1 = tile.geom.pixX1;
    out.pixY0 = tile.geom.pixY0;
    out.pixY1 = tile.geom.pixY1;
    if (tile.geom.W == 0 || tile.geom.H == 0) {
        return out;
    }
    const size_t nPix = tile.geom.W * tile.geom.H;
    if (nPix > UINT32_MAX) error("Connected components: tile exceeds local indexing limit");
    ScopedTempDir scratch;
    TileArray<uint32_t> parent, root2cid;
    TileArray<uint8_t> rankv;
    if (maxRamBytes_ && tile_memory_bytes(12.L * nPix) > maxRamBytes_ / 4) {
        scratch.init(tempDir_);
        parent.setFile(scratch.path / "parent");
        rankv.setFile(scratch.path / "rank");
        root2cid.setFile(scratch.path / "components");
    }
    parent.assign(nPix, INVALID);
    rankv.assign(nPix, 0);

    auto findRoot = [&](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        uint32_t ra = findRoot(a);
        uint32_t rb = findRoot(b);
        if (ra == rb) return;
        if (rankv[ra] < rankv[rb]) std::swap(ra, rb);
        parent[rb] = ra;
        if (rankv[ra] == rankv[rb]) rankv[ra]++;
    };
    const size_t stripes = std::min<size_t>(std::max(1, threads_),
        std::min(tile.geom.H, 1 + (nPix - 1) / 65536));
    // Connect neighbors inside each stripe before joining the stripe seams.
    const auto processStripe = [&](size_t stripe) {
        const size_t begin = tile.geom.H * stripe / stripes;
        const size_t end = tile.geom.H * (stripe + 1) / stripes;
        for (size_t y = begin; y < end; ++y) {
            const size_t row = y * tile.geom.W;
            for (size_t x = 0; x < tile.geom.W; ++x) {
                const size_t idx = row + x;
                const uint8_t lbl = tile.lab[idx];
                if (lbl == bg) continue;
                parent[idx] = static_cast<uint32_t>(idx);
                if (x > 0 && tile.lab[idx - 1] == lbl) {
                    unite(static_cast<uint32_t>(idx), static_cast<uint32_t>(idx - 1));
                }
                if (y > begin && tile.lab[idx - tile.geom.W] == lbl) {
                    unite(static_cast<uint32_t>(idx), static_cast<uint32_t>(idx - tile.geom.W));
                }
            }
        }
    };
    if (stripes > 1) tbb::parallel_for(size_t{0}, stripes, processStripe);
    else processStripe(0);
    for (size_t stripe = 1; stripe < stripes; ++stripe) {
        const size_t row = (tile.geom.H * stripe / stripes) * tile.geom.W;
        for (size_t x = 0; x < tile.geom.W; ++x) {
            const size_t i = row + x;
            if (tile.lab[i] != bg && tile.lab[i] == tile.lab[i - tile.geom.W]) {
                unite(static_cast<uint32_t>(i), static_cast<uint32_t>(i - tile.geom.W));
            }
        }
    }

    // Keep the original row order for assigning compact component IDs.
    root2cid.assign(nPix, INVALID);
    if (keepPixelCid) {
        out.pixelCid.setFile(pixelFile);
        out.pixelCid.assign(nPix, INVALID);
    }
    for (size_t idx = 0; idx < nPix; ++idx) {
        if (parent[idx] == INVALID) continue;
        uint32_t r = findRoot(static_cast<uint32_t>(idx));
        uint32_t cid = root2cid[r];
        const size_t y = idx / tile.geom.W;
        const size_t x = idx - y * tile.geom.W;
        const int32_t gx = tile.geom.pixX0 + static_cast<int32_t>(x);
        const int32_t gy = tile.geom.pixY0 + static_cast<int32_t>(y);
        if (cid == INVALID) {
            cid = static_cast<uint32_t>(out.compSize.size());
            root2cid[r] = cid;
            out.compSize.push_back(0);
            out.compLabel.push_back(tile.lab[idx]);
            out.compSumX.push_back(0);
            out.compSumY.push_back(0);
            out.compBox.push_back(PixBox{});
        }
        out.compSize[cid] += 1;
        out.compSumX[cid] += static_cast<uint64_t>(gx);
        out.compSumY[cid] += static_cast<uint64_t>(gy);
        out.compBox[cid].include(gx, gy);
        if (keepPixelCid) {
            out.pixelCid[idx] = cid;
        }
    }
    out.ncomp = static_cast<uint32_t>(out.compSize.size());
    auto cidAt = [&](size_t idx) -> uint32_t {
        if (parent[idx] == INVALID) return INVALID;
        uint32_t r = findRoot((uint32_t)idx);
        return root2cid[r];
    };
    // borders
    out.leftCid.assign(tile.geom.H, INVALID);
    out.rightCid.assign(tile.geom.H, INVALID);
    for (size_t y = 0; y < tile.geom.H; ++y) {
        const size_t row = y * tile.geom.W;
        out.leftCid[y] = cidAt(row);
        out.rightCid[y] = cidAt(row + tile.geom.W - 1);
    }
    out.topCid.assign(tile.geom.W, INVALID);
    out.bottomCid.assign(tile.geom.W, INVALID);
    const size_t bottomRow = (tile.geom.H - 1) * tile.geom.W;
    for (size_t x = 0; x < tile.geom.W; ++x) {
        out.topCid[x] = cidAt(x);
        out.bottomCid[x] = cidAt(bottomRow + x);
    }
    if (boundaryMask != nullptr) {
        if (boundaryMask->size() != nPix) {
            error("%s: Boundary mask size mismatch", __func__);
        }
        out.bndPix.reserve(tile.geom.W * 2 + tile.geom.H * 2);
        out.bndCid.reserve(tile.geom.W * 2 + tile.geom.H * 2);
        for (size_t idx = 0; idx < nPix; ++idx) {
            if (tile.lab[idx] == bg || (*boundaryMask)[idx] == 0) continue;
            const uint32_t cid = cidAt(idx);
            if (cid == INVALID || cid >= out.ncomp) continue;
            out.bndPix.push_back(static_cast<uint32_t>(idx));
            out.bndCid.push_back(cid);
        }
    }
    out.pixelCid.discardPages();
    return out;
}

void TileOperator::computeTileBoundaryMasks(std::vector<DenseTile>& tiles) const {
    // Intra-tile boundaries
    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    scheduler.run(tiles.size(), "Shell boundary scan", [&](size_t i) {
        return tile_memory_bytes(2.L * tiles[i].lab.size());
    }, [&](size_t i, size_t) {
        auto& tile = tiles[i];
        const size_t nPix = tile.geom.W * tile.geom.H;
        tile.boundary.assign(nPix, 0);
        const auto scanRow = [&](size_t y) {
            const size_t row = y * tile.geom.W;
            for (size_t x = 0; x < tile.geom.W; ++x) {
                const size_t idx = row + x;
                const uint8_t c = tile.lab[idx];
                bool isBoundary = false;
                if (x > 0 && tile.lab[idx - 1] != c) isBoundary = true;
                if (x + 1 < tile.geom.W && tile.lab[idx + 1] != c) isBoundary = true;
                if (y > 0 && tile.lab[idx - tile.geom.W] != c) isBoundary = true;
                if (y + 1 < tile.geom.H && tile.lab[idx + tile.geom.W] != c) isBoundary = true;
                tile.boundary[idx] = isBoundary ? 1 : 0;
            }
        };
        if (threads_ > 1 && nPix >= 65536) tbb::parallel_for(size_t{0}, tile.geom.H, scanRow);
        else for (size_t y = 0; y < tile.geom.H; ++y) scanRow(y);
        tile.lab.discardPages();
        tile.boundary.discardPages();
    });
    // right/down inter-tile boundaries
    for (size_t i = 0; i < tiles.size(); ++i) {
        const TileKey key = tiles[i].geom.key;
        const auto rightIt = tile_lookup_.find(TileKey{key.row, key.col + 1});
        if (rightIt != tile_lookup_.end()) {
            size_t j = rightIt->second;
            if (j < tiles.size() && tiles[i].geom.W > 0 && tiles[j].geom.W > 0) {
                auto& a = tiles[i];
                auto& b = tiles[j];
                const int32_t y0 = std::max(a.geom.pixY0, b.geom.pixY0);
                const int32_t y1 = std::min(a.geom.pixY1, b.geom.pixY1);
                for (int32_t gy = y0; gy < y1; ++gy) {
                    const size_t ay = static_cast<size_t>(gy - a.geom.pixY0);
                    const size_t by = static_cast<size_t>(gy - b.geom.pixY0);
                    const size_t ia = ay * a.geom.W + (a.geom.W - 1);
                    const size_t ib = by * b.geom.W;
                    if (a.lab[ia] != b.lab[ib]) {
                        a.boundary[ia] = 1;
                        b.boundary[ib] = 1;
                    }
                }
            }
        }

        const auto downIt = tile_lookup_.find(TileKey{key.row + 1, key.col});
        if (downIt != tile_lookup_.end()) {
            size_t j = downIt->second;
            if (j < tiles.size() && tiles[i].geom.H > 0 && tiles[j].geom.H > 0) {
                auto& a = tiles[i];
                auto& b = tiles[j];
                const int32_t x0 = std::max(a.geom.pixX0, b.geom.pixX0);
                const int32_t x1 = std::min(a.geom.pixX1, b.geom.pixX1);
                for (int32_t gx = x0; gx < x1; ++gx) {
                    const size_t ax = static_cast<size_t>(gx - a.geom.pixX0);
                    const size_t bx = static_cast<size_t>(gx - b.geom.pixX0);
                    const size_t ia = (a.geom.H - 1) * a.geom.W + ax;
                    const size_t ib = bx;
                    if (a.lab[ia] != b.lab[ib]) {
                        a.boundary[ia] = 1;
                        b.boundary[ib] = 1;
                    }
                }
            }
        }
    }
}

TileOperator::BorderRemapInfo TileOperator::remapTileToBorderComponents(TileCCL& t, uint32_t invalid) const {
    BorderRemapInfo out;
    out.oldCompSize = std::move(t.compSize);
    out.oldCompLabel = std::move(t.compLabel);
    out.oldCompSumX = std::move(t.compSumX);
    out.oldCompSumY = std::move(t.compSumY);
    out.oldCompBox = std::move(t.compBox);
    if (out.oldCompSize.size() != out.oldCompLabel.size()) {
        error("%s: Component size/label length mismatch", __func__);
    }
    if (out.oldCompSize.size() != out.oldCompSumX.size() ||
        out.oldCompSize.size() != out.oldCompSumY.size() ||
        out.oldCompSize.size() != out.oldCompBox.size()) {
        error("%s: Component stat length mismatch", __func__);
    }
    const size_t oldN = out.oldCompSize.size();
    out.remap.assign(oldN, invalid);

    std::vector<uint8_t> isBorder(oldN, 0);
    auto markBorder = [&](const std::vector<uint32_t>& edgeCids) {
        for (uint32_t cid : edgeCids) {
            if (cid != invalid && cid < oldN) {
                isBorder[cid] = 1;
            }
        }
    };
    markBorder(t.leftCid);
    markBorder(t.rightCid);
    markBorder(t.topCid);
    markBorder(t.bottomCid);

    std::vector<uint32_t> borderCompSize;
    std::vector<uint8_t> borderCompLabel;
    std::vector<uint64_t> borderCompSumX;
    std::vector<uint64_t> borderCompSumY;
    std::vector<PixBox> borderCompBox;
    borderCompSize.reserve(oldN);
    borderCompLabel.reserve(oldN);
    borderCompSumX.reserve(oldN);
    borderCompSumY.reserve(oldN);
    borderCompBox.reserve(oldN);
    for (uint32_t cid = 0; cid < oldN; ++cid) {
        if (!isBorder[cid]) continue;
        out.remap[cid] = static_cast<uint32_t>(borderCompSize.size());
        borderCompSize.push_back(out.oldCompSize[cid]);
        borderCompLabel.push_back(out.oldCompLabel[cid]);
        borderCompSumX.push_back(out.oldCompSumX[cid]);
        borderCompSumY.push_back(out.oldCompSumY[cid]);
        borderCompBox.push_back(out.oldCompBox[cid]);
    }

    auto remapEdge = [&](std::vector<uint32_t>& edgeCids) {
        for (auto& cid : edgeCids) {
            if (cid == invalid) continue;
            if (cid >= out.remap.size() || out.remap[cid] == invalid) {
                error("%s: Unexpected non-border component on tile boundary", __func__);
            }
            cid = out.remap[cid];
        }
    };
    remapEdge(t.leftCid);
    remapEdge(t.rightCid);
    remapEdge(t.topCid);
    remapEdge(t.bottomCid);

    t.compSize.swap(borderCompSize);
    t.compLabel.swap(borderCompLabel);
    t.compSumX.swap(borderCompSumX);
    t.compSumY.swap(borderCompSumY);
    t.compBox.swap(borderCompBox);
    t.ncomp = static_cast<uint32_t>(t.compSize.size());
    return out;
}

TileOperator::BorderDSUState TileOperator::mergeBorderComponentsWithDSU(
    const std::vector<TileCCL>& perTile, uint8_t bg, uint32_t invalid) const {
    BorderDSUState out;
    if (perTile.size() != blocks_.size()) {
        error("%s: perTile/block size mismatch", __func__);
    }
    out.globalBase.assign(perTile.size() + 1, 0);
    for (size_t i = 0; i < perTile.size(); ++i) {
        out.globalBase[i + 1] = out.globalBase[i] + static_cast<size_t>(perTile[i].ncomp);
    }
    const size_t nGlobalComp = out.globalBase.back();
    out.rootSize.assign(nGlobalComp, 0);
    out.rootLabel.assign(nGlobalComp, bg);
    out.rootSumX.assign(nGlobalComp, 0);
    out.rootSumY.assign(nGlobalComp, 0);
    out.rootBox.assign(nGlobalComp, PixBox{});
    out.tileRoot.resize(perTile.size());
    for (size_t i = 0; i < perTile.size(); ++i) {
        out.tileRoot[i].assign(static_cast<size_t>(perTile[i].ncomp), 0);
    }
    if (nGlobalComp == 0) return out;

    if (nGlobalComp > std::numeric_limits<uint32_t>::max()) {
        warning("%s: Total number of border components %zu exceeds uint32_t max", __func__, nGlobalComp);
    }

    DisjointSet dsu(nGlobalComp);
    for (size_t i = 0; i < perTile.size(); ++i) {
        const TileCCL& a = perTile[i];
        const TileKey key{blocks_[i].idx.row, blocks_[i].idx.col};
        const auto rightIt = tile_lookup_.find(TileKey{key.row, key.col + 1});
        if (rightIt != tile_lookup_.end()) {
            const size_t j = rightIt->second;
            if (j < perTile.size()) {
                const TileCCL& b = perTile[j];
                const int32_t y0 = std::max(a.pixY0, b.pixY0);
                const int32_t y1 = std::min(a.pixY1, b.pixY1);
                uint32_t last_ca = invalid, last_cb = invalid;
                for (int32_t gy = y0; gy < y1; ++gy) {
                    const uint32_t ca = a.rightCid[static_cast<size_t>(gy - a.pixY0)];
                    const uint32_t cb = b.leftCid[static_cast<size_t>(gy - b.pixY0)];
                    if (ca == invalid || cb == invalid || (ca == last_ca && cb == last_cb)) continue;
                    last_ca = ca; last_cb = cb;
                    if (a.compLabel[ca] != b.compLabel[cb]) continue;
                    dsu.unite(out.globalBase[i] + static_cast<size_t>(ca),
                              out.globalBase[j] + static_cast<size_t>(cb));
                }
            }
        }
        const auto downIt = tile_lookup_.find(TileKey{key.row + 1, key.col});
        if (downIt != tile_lookup_.end()) {
            const size_t j = downIt->second;
            if (j < perTile.size()) {
                const TileCCL& b = perTile[j];
                const int32_t x0 = std::max(a.pixX0, b.pixX0);
                const int32_t x1 = std::min(a.pixX1, b.pixX1);
                uint32_t last_ca = invalid, last_cb = invalid;
                for (int32_t gx = x0; gx < x1; ++gx) {
                    const uint32_t ca = a.bottomCid[static_cast<size_t>(gx - a.pixX0)];
                    const uint32_t cb = b.topCid[static_cast<size_t>(gx - b.pixX0)];
                    if (ca == invalid || cb == invalid || (ca == last_ca && cb == last_cb)) continue;
                    last_ca = ca; last_cb = cb;
                    if (a.compLabel[ca] != b.compLabel[cb]) continue;
                    dsu.unite(out.globalBase[i] + static_cast<size_t>(ca),
                              out.globalBase[j] + static_cast<size_t>(cb));
                }
            }
        }
    }

    dsu.compress_all();
    for (size_t i = 0; i < perTile.size(); ++i) {
        const TileCCL& t = perTile[i];
        for (size_t cid = 0; cid < t.ncomp; ++cid) {
            const size_t gid = out.globalBase[i] + cid;
            const size_t root = dsu.parent[gid];
            out.tileRoot[i][cid] = root;
            out.rootSize[root] += static_cast<uint64_t>(t.compSize[cid]);
            out.rootSumX[root] += t.compSumX[cid];
            out.rootSumY[root] += t.compSumY[cid];
            out.rootBox[root].include(t.compBox[cid]);
            if (out.rootLabel[root] == bg) {
                out.rootLabel[root] = t.compLabel[cid];
            } else if (out.rootLabel[root] != t.compLabel[cid]) {
                error("%s: Label mismatch after seam union", __func__);
            }
        }
    }
    return out;
}

std::unique_ptr<tileoperator_detail::TileLookup> TileOperator::loadTileLookup(const TileKey& key,
    size_t pairs, uint64_t tableBytes, const std::vector<int32_t>* featureRemap,
    const std::filesystem::path& scratch, bool parallelSort,
    std::map<std::array<int32_t, 4>, double>* weights, int32_t countColumn,
    const pm_scan::PointRegion* region) const {
    using tileoperator_detail::TileLookup;
    const auto found = tile_lookup_.find(key);
    if (found == tile_lookup_.end()) return std::unique_ptr<TileLookup>{};
    const auto& index = blocks_[found->second].idx;
    auto lookup = std::make_unique<TileLookup>(pairs, index.n, tableBytes, scratch, parallelSort);
    std::ifstream stream(dataFile_, std::ios::binary);
    stream.seekg(static_cast<std::streamoff>(index.st));
    if (!stream) error("Annotation: cannot seek input %s", dataFile_.c_str());
    int32_t x = 0, y = 0, z = 0;
    uint32_t feature = 0;
    uint64_t pos = index.st;
    TopProbs probs;
    std::string line;
    for (;;) {
        bool read;
        if (hasFeatureIndex()) {
            read = coord_dim_ == 3
                ? readNextRecord3DFeatureAsPixel(stream, pos, index.ed, x, y, z, feature, probs, region)
                : readNextRecord2DFeatureAsPixel(stream, pos, index.ed, x, y, feature, probs, region);
        } else {
            read = coord_dim_ == 3
                ? readNextRecord3DAsPixel(stream, pos, index.ed, x, y, z, probs, weights ? &line : nullptr, region)
                : readNextRecord2DAsPixel(stream, pos, index.ed, x, y, probs, weights ? &line : nullptr, region);
        }
        if (!read) break;
        uint32_t canonical = feature;
        if (hasFeatureIndex() && featureRemap != nullptr) {
            const auto& local = *featureRemap;
            if (feature >= local.size() || local[feature] < 0) {
                error("Annotation: invalid feature index %u in %s", feature, dataFile_.c_str());
            }
            canonical = static_cast<uint32_t>(local[feature]);
        }
        const tileoperator_detail::LookupKey lookupKey{x, y, z, static_cast<int32_t>(canonical)};
        if (weights) weights->try_emplace(lookupKey, probability_tsv_count(line, countColumn));
        lookup->append(lookupKey, probs);
    }
    lookup->finish();
    return lookup;
}

void TileOperator::annotateTileChunks(const TileReader& reader, const TileKey& tile,
    const std::vector<MergeSourcePlan>& plans, const FeatureRemapPlan* remap,
    const std::unordered_map<std::string, uint32_t>* features, uint32_t ntok,
    int32_t icol_x, int32_t icol_y, int32_t icol_z, int32_t icol_f,
    float resXY, float resZ, bool keepAllMain, bool keepAll, bool annoKeepAll,
    const std::filesystem::path& scratch, const AnnotationBatch& batch) const {
    using tileoperator_detail::LookupKey;
    using tileoperator_detail::TileLookup;
    const auto* query = reader.getTileEntry(tile);
    if (query == nullptr || query->ed <= query->st) return;
    const bool use3d = coord_dim_ == 3;
    const bool locateAuxiliary = features == nullptr && plans.size() > 1;
    const uint64_t tableBytes = maxRamBytes_
        ? std::max<uint64_t>(64 << 10, maxRamBytes_ / (3 * plans.size() * (locateAuxiliary ? 9 : 1)))
        : 0;
    const auto load = [&](size_t source, const TileKey& key, bool parallelSort = true) {
        const auto& plan = plans[source];
        return plan.op->loadTileLookup(key, plan.keepK, tableBytes,
            remap != nullptr ? &remap->localToCanonical[source] : nullptr, scratch, parallelSort && threads_ > 1);
    };

    struct SourceCache {
        std::map<TileKey, std::unique_ptr<TileLookup>> tables;
        std::mutex mutex;
    };
    std::vector<SourceCache> sources(plans.size());
    const auto preload = [&](size_t source) { sources[source].tables.emplace(tile, load(source, tile)); };
    if (query->n >= 16384 && threads_ > 1) tbb::parallel_for(size_t{0}, plans.size(), preload);
    else for (size_t source = 0; source < plans.size(); ++source) preload(source);

    const auto cuts = indexed_range_cuts(reader.getInputFile(), query->st, query->ed, std::max(1, threads_));
    const size_t ranges = cuts.size() - 1;

    const auto process = [&](size_t chunk) {
        batch(chunk, [&](const AnnotatedRow& emit) {
            BoundedReadline in(reader.getInputFile(), cuts[chunk], cuts[chunk + 1], true);
            std::vector<TileLookup::ReadCache> readCaches(plans.size());
            std::vector<const TileLookup*> lastLookups(plans.size());
            std::vector<TileKey> lastTiles(plans.size(), tile);
            for (size_t source = 0; source < plans.size(); ++source) {
                const auto& cache = sources[source];
                const std::lock_guard<std::mutex> lock(sources[source].mutex);
                lastLookups[source] = cache.tables.at(tile).get();
            }
            const bool batchLookups = (maxRamBytes_ && locateAuxiliary) ||
                std::any_of(lastLookups.begin(), lastLookups.end(),
                    [](const TileLookup* table) { return table && table->spilled(); });
            const uint64_t slots = std::max(1, threads_);
            const uint64_t batchBytes = batchLookups
                ? std::clamp<uint64_t>(maxRamBytes_ / 16 / slots / slots, 4 << 10, 512 << 10) : 0;
            const size_t pairs = std::accumulate(plans.begin(), plans.end(), size_t{0},
                [](size_t sum, const MergeSourcePlan& plan) { return sum + plan.keepK; });

            struct QueryRow {
                std::string line;
                std::vector<std::string> tokens;
                float x = 0, y = 0, z = 0;
                int32_t ix = 0, iy = 0, iz = 0;
                uint32_t featureCode = 0;
                bool featureKnown = false, mainFound = false, anyFound = false, allFound = true;
                TopProbs merged;
            };
            struct Probe {
                const TileLookup* table;
                LookupKey key;
                size_t row;
            };
            std::vector<QueryRow> rows(1);
            std::vector<Probe> probes;
            size_t used = 0;
            uint64_t bytes = 0;
            TopProbs found;

            const auto processRows = [&] {
                for (size_t source = 0; source < plans.size(); ++source) {
                    const auto& plan = plans[source];
                    const bool withFeature = plan.op->hasFeatureIndex();
                    const auto join = [&](QueryRow& row, const TileLookup* table, const LookupKey& key) {
                        if (table && table->find(key, found, readCaches[source])) {
                            row.anyFound = true;
                            row.mainFound = row.mainFound || source == 0;
                            append_top_probs_prefix(row.merged, found, plan.keepK);
                        } else {
                            row.allFound = false;
                            append_placeholder_pairs(row.merged, plan.keepK);
                        }
                    };
                    probes.clear();
                    for (size_t i = 0; i < used; ++i) {
                        auto& row = rows[i];
                        const int32_t sx = floor_div_int32(row.ix, plan.ratioXY);
                        const int32_t sy = floor_div_int32(row.iy, plan.ratioXY);
                        const int32_t sz = plan.srcDim == 3 ? floor_div_int32(row.iz, plan.ratioZ) : 0;
                        if (locateAuxiliary) {
                            const TileKey target = tile_key_from_source_xy(sx, sy, plan.srcResXY, plan.tileSize);
                            if (!(lastTiles[source] == target)) {
                                const std::lock_guard<std::mutex> lock(sources[source].mutex);
                                auto& tables = sources[source].tables;
                                auto position = tables.lower_bound(target);
                                if (position == tables.end() || !(position->first == target)) {
                                    position = tables.emplace_hint(position, target, load(source, target, false));
                                }
                                lastTiles[source] = target;
                                lastLookups[source] = position->second.get();
                            }
                        }
                        const auto* table = withFeature && !row.featureKnown ? nullptr : lastLookups[source];
                        const LookupKey key{sx, sy, sz, withFeature ? static_cast<int32_t>(row.featureCode) : 0};
                        if (used > 1 && table && table->spilled()) probes.push_back({table, key, i});
                        else join(row, table, key);
                    }
                    // Sort probes by table and key so each spill block is read
                    // once per batch, then emit rows in their original order.
                    std::sort(probes.begin(), probes.end(), [](const Probe& a, const Probe& b) {
                        if (a.table != b.table) return std::less<const TileLookup*>{}(a.table, b.table);
                        return a.key < b.key;
                    });
                    for (const auto& probe : probes) join(rows[probe.row], probe.table, probe.key);
                }
                for (size_t i = 0; i < used; ++i) {
                    const auto& row = rows[i];
                    if (annoKeepAll || (keepAll ? row.anyFound : (keepAllMain ? row.mainFound : row.allFound))) {
                        emit(row.line, row.tokens, row.x, row.y, row.z, row.featureKnown, row.featureCode, row.merged);
                    }
                }
                used = 0;
                bytes = 0;
            };

            std::string line;
            uint64_t rowsScanned = 0;
            while (in.next(line)) {
                if (line.empty() || line[0] == '#') continue;
                ++rowsScanned;
                if (used == rows.size()) rows.emplace_back();
                auto& row = rows[used];
                row.line.swap(line);
                row.tokens.clear();
                split(row.tokens, "\t", row.line, ntok + 1, true, false, true);
                if (row.tokens.size() < ntok || !str2float(row.tokens[icol_x], row.x) ||
                    !str2float(row.tokens[icol_y], row.y) || (use3d && !str2float(row.tokens[icol_z], row.z))) {
                    error("Annotation: invalid query row: %s", row.line.c_str());
                }
                const auto feature = features != nullptr ? features->find(row.tokens[icol_f])
                    : std::unordered_map<std::string, uint32_t>::const_iterator{};
                row.featureKnown = features != nullptr && feature != features->end();
                if (features != nullptr && !row.featureKnown && !annoKeepAll) continue;
                row.featureCode = row.featureKnown ? feature->second : 0;
                row.ix = static_cast<int32_t>(std::floor(row.x / resXY));
                row.iy = static_cast<int32_t>(std::floor(row.y / resXY));
                row.iz = use3d ? static_cast<int32_t>(std::floor(row.z / resZ)) : 0;
                row.merged.ks.clear();
                row.merged.ps.clear();
                row.mainFound = row.anyFound = false;
                row.allFound = true;
                ++used;
                if (batchLookups) {
                    bytes += sizeof(QueryRow) + sizeof(Probe) + 2 * row.line.size() +
                        sizeof(std::string) * row.tokens.size() + 8 * pairs;
                }
                if (bytes >= batchBytes) processRows();
            }
            if (used) processRows();
            return rowsScanned;
        });
    };
    if (ranges > 1) tbb::parallel_for(size_t{0}, ranges, process);
    else process(0);
}

uint64_t TileOperator::estimateLookupBytes(const TileKey& tile) const {
    const auto found = tile_lookup_.find(tile);
    if (found == tile_lookup_.end()) return 0;
    const auto& entry = blocks_[found->second].idx;
    const long double bytesPerRecord = 40 + 16.0L * k_;
    return std::max(tile_memory_bytes(bytesPerRecord * entry.n),
        tile_memory_bytes(2.0L * (entry.ed - entry.st)));
}

namespace {

void write_indexed_chunks(const TileKey& key, int32_t tileSize,
    std::vector<TileOutputChunk>& chunks, FILE* fp, int fdMain, int fdIndex, long& offset) {
    uint64_t rows = 0, bytes = 0;
    for (const auto& chunk : chunks) {
        rows += chunk.rows;
        bytes = tile_memory_add(bytes, chunk.size());
    }
    if (rows == 0) return;
    if (rows > UINT32_MAX || bytes > static_cast<uint64_t>(LONG_MAX - offset)) {
        error("Tile output: tile or output exceeds index limits");
    }
    for (auto& chunk : chunks) chunk.write(fp, fdMain);
    if (fdIndex >= 0) {
        IndexEntryF entry(key.row, key.col);
        tile2bound(key, entry.xmin, entry.xmax, entry.ymin, entry.ymax, tileSize);
        entry.st = offset;
        entry.ed = offset + bytes;
        entry.n = static_cast<uint32_t>(rows);
        if (!write_all(fdIndex, &entry, sizeof(entry))) error("Tile output: cannot write tile index");
    }
    offset += static_cast<long>(bytes);
}

} // namespace

void TileOperator::writeAnnotationTiles(const TileReader& reader, const std::vector<MergeSourcePlan>& plans,
    const FeatureRemapPlan* remap, const std::unordered_map<std::string, uint32_t>* features,
    uint32_t ntok, int32_t icol_x, int32_t icol_y, int32_t icol_z, int32_t icol_f,
    float resXY, float resZ, bool keepAllMain, bool keepAll, bool annoKeepAll,
    FILE* fp, int fdIndex, long& currentOffset) const {
    std::vector<TileKey> tiles;
    reader.getTileList(tiles);
    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    TileOutputScratch scratch(tempDir_, maxRamBytes_, scheduler.slots());
    std::mutex writer;
    scheduler.run(tiles.size(), "TSV annotation", [&](size_t index) {
        uint64_t bytes = 0;
        for (const auto& plan : plans) bytes = tile_memory_add(bytes, plan.op->estimateLookupBytes(tiles[index]));
        return tile_memory_add(std::min(bytes, maxRamBytes_ / 3), scheduler.slots() * (2 * scratch.limit()));
    }, [&](size_t index, size_t) {
        std::vector<TileOutputChunk> output(scheduler.slots());
        const auto& tile = tiles[index];
        annotateTileChunks(reader, tile, plans, remap, features, ntok, icol_x, icol_y, icol_z, icol_f,
            resXY, resZ, keepAllMain, keepAll, annoKeepAll, tempDir_,
            [&](size_t chunk, const AnnotationRange& process) {
                std::string line;
                process([&](const std::string& query, const auto&, float, float, float,
                    bool, uint32_t, const TopProbs& probs) {
                    line = query;
                    appendTopProbsText(line, probs);
                    line.push_back('\n');
                    output[chunk].append(line.data(), line.size(), scratch, index, chunk);
                    ++output[chunk].rows;
                });
                output[chunk].seal();
            });
        const std::lock_guard<std::mutex> lock(writer);
        write_indexed_chunks(tile, formatInfo_.tileSize, output, fp, -1, fdIndex, currentOffset);
    });
}

void TileOperator::writeMergedTiles(const std::vector<TileKey>& tiles,
    const std::vector<MergeSourcePlan>& plans, const FeatureRemapPlan* remap,
    bool keepAllMain, bool keepAll, bool binaryOutput, FILE* fp, int fdMain, int fdIndex,
    long& currentOffset) const {
    using tileoperator_detail::LookupKey;
    using tileoperator_detail::TileLookup;
    const bool use3d = coord_dim_ == 3;
    const float resXY = getPixelResolution() > 0 ? getPixelResolution() : 1.0f;
    const float resZ = getPixelResolutionZ() > 0 ? getPixelResolutionZ() : resXY;
    const uint64_t tableBytes = maxRamBytes_
        ? std::max<uint64_t>(64 << 10, maxRamBytes_ / (27 * plans.size()))
        : 0;
    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    TileOutputScratch scratch(tempDir_, maxRamBytes_, scheduler.slots());
    std::mutex writer;

    scheduler.run(tiles.size(), "Tile merge", [&](size_t index) {
        uint64_t bytes = 0;
        for (const auto& plan : plans) bytes = tile_memory_add(bytes, plan.op->estimateLookupBytes(tiles[index]));
        return tile_memory_add(std::min(bytes, maxRamBytes_ / 3), scheduler.slots() * (2 * scratch.limit()));
    }, [&](size_t index, size_t) {
        const auto tile = tiles[index];
        struct Source {
            std::map<TileKey, std::unique_ptr<TileLookup>> lookups;
            std::mutex mutex;
        };
        std::vector<Source> sources(plans.size());
        std::vector<const TileLookup*> atTile(plans.size());
        const auto load = [&](size_t i, const TileKey& key, bool parallelSort = true) {
            return plans[i].op->loadTileLookup(key, plans[i].keepK, tableBytes,
                remap != nullptr ? &remap->localToCanonical[i] : nullptr, tempDir_, parallelSort && threads_ > 1);
        };
        auto main = load(0, tile);
        if (!main || main->size() == 0) return;
        atTile[0] = main.get();
        sources[0].lookups.emplace(tile, std::move(main));
        const auto loadSource = [&](size_t i) {
            auto lookup = load(i, tile);
            atTile[i] = lookup.get();
            sources[i].lookups.emplace(tile, std::move(lookup));
        };
        if (atTile[0]->size() >= 16384 && threads_ > 1) {
            tbb::parallel_for(size_t{1}, plans.size(), loadSource);
        } else {
            for (size_t i = 1; i < plans.size(); ++i) loadSource(i);
        }
        const size_t nChunks = std::min<uint64_t>(scheduler.slots(), 1 + (atTile[0]->size() - 1) / 16384);
        std::vector<LookupKey> cutKeys;
        TileLookup::ReadCache cutsCache;
        for (size_t i = 1; i < nChunks; ++i) {
            cutKeys.push_back(atTile[0]->keyAt(atTile[0]->size() * i / nChunks, cutsCache));
        }
        std::vector<TileOutputChunk> output(nChunks);
        const auto process = [&](size_t chunk) {
            const size_t sourceCount = keepAll ? plans.size() : 1;
            std::vector<TileLookup::ReadCache> keyCaches(sourceCount), valueCaches(plans.size());
            std::vector<TileKey> lastTiles(plans.size(), tile);
            auto lastTables = atTile;
            std::vector<uint64_t> cursor(sourceCount, 0);
            const auto transformed = [&](size_t i, uint64_t row) {
                auto key = atTile[i]->keyAt(row, keyCaches[i]);
                for (size_t dim = 0; dim < (use3d ? 3u : 2u); ++dim) {
                    const int64_t value = static_cast<int64_t>(key[dim]) *
                        (dim == 2 ? plans[i].ratioZ : plans[i].ratioXY);
                    if (value < INT32_MIN || value > INT32_MAX) error("Tile merge: coordinate overflow");
                    key[dim] = static_cast<int32_t>(value);
                }
                return key;
            };
            using Candidate = std::pair<LookupKey, size_t>;
            std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> keys;
            for (size_t i = 0; i < sourceCount; ++i) {
                if (!atTile[i]) continue;
                uint64_t lo = 0, hi = atTile[i]->size();
                if (chunk > 0) {
                    while (lo < hi) {
                        const uint64_t mid = lo + (hi - lo) / 2;
                        if (transformed(i, mid) < cutKeys[chunk - 1]) lo = mid + 1;
                        else hi = mid;
                    }
                }
                cursor[i] = lo;
                if (lo < atTile[i]->size()) keys.emplace(transformed(i, lo), i);
            }
            std::optional<LookupKey> previous;
            TopProbs merged, found;
            std::string text;
            std::vector<char> data;
            while (!keys.empty()) {
                const auto [key, i] = keys.top();
                if (chunk < cutKeys.size() && !(key < cutKeys[chunk])) break;
                keys.pop();
                if (++cursor[i] < atTile[i]->size()) keys.emplace(transformed(i, cursor[i]), i);
                if (previous && *previous == key) continue;
                previous = key;
                merged.ks.clear();
                merged.ps.clear();
                bool anyFound = false, mainFound = false, allFound = true;
                for (size_t source = 0; source < plans.size(); ++source) {
                    const auto& plan = plans[source];
                    const LookupKey probe{floor_div_int32(key[0], plan.ratioXY),
                        floor_div_int32(key[1], plan.ratioXY),
                        plan.srcDim == 3 ? floor_div_int32(key[2], plan.ratioZ) : 0,
                        plan.op->hasFeatureIndex() ? key[3] : 0};
                    const auto target = source == 0 ? tile
                        : tile_key_from_source_xy(probe[0], probe[1], plan.srcResXY, plan.tileSize);
                    if (!(target == lastTiles[source])) {
                        const std::lock_guard<std::mutex> lock(sources[source].mutex);
                        auto& lookups = sources[source].lookups;
                        auto it = lookups.lower_bound(target);
                        if (it == lookups.end() || !(it->first == target)) {
                            it = lookups.emplace_hint(it, target, load(source, target, false));
                        }
                        lastTiles[source] = target;
                        lastTables[source] = it->second.get();
                    }
                    if (lastTables[source] && lastTables[source]->find(probe, found, valueCaches[source])) {
                        anyFound = true;
                        mainFound = mainFound || source == 0;
                        append_top_probs_prefix(merged, found, plan.keepK);
                    } else {
                        allFound = false;
                        append_placeholder_pairs(merged, plan.keepK);
                    }
                }
                if (!(keepAll ? anyFound : (keepAllMain ? mainFound : mainFound && allFound))) continue;
                const uint32_t feature = static_cast<uint32_t>(key[3]);
                if (binaryOutput) {
                    data.clear();
                    append_binary_value(data, key[0]);
                    append_binary_value(data, key[1]);
                    if (use3d) append_binary_value(data, key[2]);
                    if (remap) append_binary_value(data, feature);
                    append_binary_span(data, merged.ks);
                    append_binary_span(data, merged.ps);
                    output[chunk].append(data.data(), data.size(), scratch, index, chunk);
                } else {
                    text.clear();
                    append_format(text, "%.2f\t%.2f", key[0] * static_cast<double>(resXY),
                        key[1] * static_cast<double>(resXY));
                    if (use3d) append_format(text, "\t%.2f", key[2] * static_cast<double>(resZ));
                    if (remap) {
                        if (feature >= remap->canonicalNames.size()) error("Tile merge: invalid feature index");
                        text += '\t';
                        text += remap->canonicalNames[feature];
                    }
                    appendTopProbsText(text, merged);
                    text += '\n';
                    output[chunk].append(text.data(), text.size(), scratch, index, chunk);
                }
                ++output[chunk].rows;
            }
            output[chunk].seal();
        };
        if (nChunks > 1) tbb::parallel_for(size_t{0}, nChunks, process);
        else process(0);
        const std::lock_guard<std::mutex> lock(writer);
        write_indexed_chunks(tile, formatInfo_.tileSize, output, fp, fdMain, fdIndex, currentOffset);
    });
}

size_t TileOperator::probDotJoinedTiles(const std::set<TileKey>& commonTiles,
    const std::vector<TileOperator*>& ops, const std::vector<uint32_t>& k2keep,
    const FeatureRemapPlan* remap, TileProbabilitySums& sums, PairedProbabilityCoverage* coverage,
    int32_t countColumn, const pm_scan::PointRegion* region) {
    using tileoperator_detail::TileLookup;
    std::vector<TileKey> tiles;
    for (const auto& tile : commonTiles) {
        if (!region || region->intersects(blocks_[tile_lookup_.at(tile)].idx)) tiles.push_back(tile);
    }
    const size_t nSets = ops.size();
    const uint64_t tableBytes = maxRamBytes_ ? std::max<uint64_t>(64 << 10, maxRamBytes_ / (3 * nSets)) : 0;
    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    std::atomic<size_t> count{0};
    std::mutex coverageMutex;
    scheduler.run(tiles.size(), "Joint probability", [&](size_t index) {
        uint64_t bytes = 0;
        for (const auto* op : ops) bytes = tile_memory_add(bytes, op->estimateLookupBytes(tiles[index]));
        return tile_memory_add(std::min(bytes, maxRamBytes_ / 3),
            tile_memory_bytes(80.L * sums.localLimit() * scheduler.slots()));
    }, [&](size_t index, size_t) {
        const auto& tile = tiles[index];
        std::vector<std::unique_ptr<TileLookup>> tables(nSets);
        std::map<tileoperator_detail::LookupKey, double> weights;
        const auto load = [&](size_t i) {
            tables[i] = ops[i]->loadTileLookup(tile, k2keep[i], tableBytes,
                remap != nullptr ? &remap->localToCanonical[i] : nullptr, tempDir_,
                true, countColumn >= 0 && i == 0 ? &weights : nullptr, countColumn, i == 0 ? region : nullptr);
        };
        const auto *main = ops[0];
        if (threads_ > 1 && main->blocks_[main->tile_lookup_.at(tile)].idx.n >= 16384) {
            tbb::parallel_for(size_t{0}, nSets, load);
        } else {
            for (size_t i = 0; i < nSets; ++i) load(i);
        }
        if (std::any_of(tables.begin(), tables.end(), [](const auto& table) {
                return table == nullptr || table->size() == 0;
            })) return;
        const uint64_t size = tables[0]->size();
        const size_t nChunks = std::min<uint64_t>(scheduler.slots(), 1 + (size - 1) / 16384);
        const auto process = [&](size_t chunk) {
            TileProbabilitySums::Partial partial;
            std::vector<TileLookup::ReadCache> cache(nSets);
            TileLookup::ReadCache keys;
            TopProbs joined, values;
            size_t matched = 0;
            PairedProbabilityCoverage localCoverage;
            for (uint64_t row = size * chunk / nChunks; row < size * (chunk + 1) / nChunks; ++row) {
                const auto key = tables[0]->keyAt(row, keys);
                joined.ks.clear();
                joined.ps.clear();
                bool complete = true;
                for (size_t i = 0; i < nSets; ++i) {
                    if (!tables[i]->find(key, values, cache[i])) {
                        complete = false;
                        break;
                    }
                    append_top_probs_prefix(joined, values, k2keep[i]);
                }
                if (!complete) continue;
                ++matched;
                const auto weight = countColumn >= 0 ? weights.at(key) : 1;
                if (weight == 0) continue;
                if (coverage && !localCoverage.observe(sums.hasPairedTopLabels(joined.ks, joined.ps), weight)) continue;
                sums.accumulate(joined.ks, joined.ps, partial, {}, weight);
                sums.submit(partial);
            }
            sums.submit(partial, true);
            count.fetch_add(matched, std::memory_order_relaxed);
            if (coverage) {
                const std::lock_guard<std::mutex> lock(coverageMutex);
                coverage->merge(localCoverage);
            }
        };
        if (nChunks > 1) tbb::parallel_for(size_t{0}, nChunks, process);
        else process(0);
    });
    return count.load(std::memory_order_relaxed);
}

void TileOperator::classifyBlocks(int32_t tileSize) {
    if (blocks_.empty()) return;

    for (auto& b : blocks_) {
        // Check if block is strictly contained in a tile
        float cx = (b.idx.xmin + b.idx.xmax) / 2.0f;
        float cy = (b.idx.ymin + b.idx.ymax) / 2.0f;

        int32_t c = static_cast<int32_t>(std::floor(cx / tileSize));
        int32_t r = static_cast<int32_t>(std::floor(cy / tileSize));

        float tileX0 = c * tileSize;
        float tileX1 = (c + 1) * tileSize;
        float tileY0 = r * tileSize;
        float tileY1 = (r + 1) * tileSize;

        float tol = 1.0f; // 1 unit tolerance

        bool crossesX = (b.idx.xmin < tileX0 - tol) || (b.idx.xmax > tileX1 + tol);
        bool crossesY = (b.idx.ymin < tileY0 - tol) || (b.idx.ymax > tileY1 + tol);

        if (!crossesX && !crossesY) {
            b.contained = true;
            b.row = r;
            b.col = c;
        } else {
            b.contained = false;
        }
    }
}

uint64_t TileOperator::estimateRasterBytes(const TileInfo& block,
    size_t bytesPerPixel, size_t bytesPerRecord) const {
    TileGeom geom;
    initTileGeom(block, geom);
    return tile_memory_bytes(static_cast<long double>(geom.W) * geom.H * bytesPerPixel +
        static_cast<long double>(block.idx.n) * bytesPerRecord);
}

void TileOperator::initTileGeom(const TileInfo& blk, TileGeom& out) const {
    out.key = TileKey{blk.idx.row, blk.idx.col};
    if (analysisBlockWidth_ > 0) {
        tile2bound(out.key, out.pixX0, out.pixX1, out.pixY0, out.pixY1, analysisBlockWidth_);
    } else if (analysisRasterBounds_) {
        out.pixX0 = (*analysisRasterBounds_)[0]; out.pixX1 = (*analysisRasterBounds_)[2];
        out.pixY0 = (*analysisRasterBounds_)[1]; out.pixY1 = (*analysisRasterBounds_)[3];
    } else {
        tile2bound(out.key, out.pixX0, out.pixX1, out.pixY0, out.pixY1, formatInfo_.tileSize);
        if (formatInfo_.pixelResolution > 0.0f) {
            const float res = formatInfo_.pixelResolution;
            out.pixX0 = static_cast<int32_t>(std::floor(static_cast<float>(out.pixX0) / res));
            out.pixX1 = static_cast<int32_t>(std::ceil(static_cast<float>(out.pixX1) / res));
            out.pixY0 = static_cast<int32_t>(std::floor(static_cast<float>(out.pixY0) / res));
            out.pixY1 = static_cast<int32_t>(std::ceil(static_cast<float>(out.pixY1) / res));
        }
    }
    if (usesRasterResolutionOverride()) {
        out.pixX0 = mapPixelToRasterFloor(out.pixX0);
        out.pixX1 = mapPixelToRasterCeil(out.pixX1);
        out.pixY0 = mapPixelToRasterFloor(out.pixY0);
        out.pixY1 = mapPixelToRasterCeil(out.pixY1);
    }
    if (out.pixX1 <= out.pixX0 || out.pixY1 <= out.pixY0) {
        error("%s: Invalid raster bounds in tile (%d, %d)", __func__, out.key.row, out.key.col);
    }
    out.W = static_cast<size_t>(out.pixX1 - out.pixX0);
    out.H = static_cast<size_t>(out.pixY1 - out.pixY0);
    if (out.H > 0 && out.W > std::numeric_limits<size_t>::max() / out.H) {
        error("%s: Raster size overflow in tile (%d, %d)", __func__, out.key.row, out.key.col);
    }
}

TileOperator::TileGeom TileOperator::analysisHalo(const TileGeom& core, int64_t padding) const {
    auto window = core;
    auto edge = [](int64_t value) {
        if (value < INT32_MIN || value > INT32_MAX) error("PMTiles raster halo coordinate out of range");
        return static_cast<int32_t>(value);
    };
    window.pixX0 = edge(core.pixX0 - padding);
    window.pixX1 = edge(core.pixX1 + padding);
    window.pixY0 = edge(core.pixY0 - padding);
    window.pixY1 = edge(core.pixY1 + padding);
    window.W = core.W + 2 * padding;
    window.H = core.H + 2 * padding;
    if (window.W > 65535 || window.H > 65535) error("PMTiles raster halo exceeds pixel indexing limit");
    return window;
}

void TileOperator::visitAnalysisHalo(const TileGeom& window, std::istream& in,
    const std::function<void(uint32_t, const TopProbs&)>& visit) const {
    const auto block = [&](int32_t pos) {
        return static_cast<int32_t>(std::floor(static_cast<double>(pos) / analysisBlockWidth_));
    };
    TopProbs values;
    for (int32_t row = block(window.pixY0); row <= block(window.pixY1 - 1); ++row) {
        for (int32_t col = block(window.pixX0); col <= block(window.pixX1 - 1); ++col) {
            const auto found = tile_lookup_.find({row, col});
            if (found == tile_lookup_.end()) continue;
            const auto& entry = blocks_[found->second].idx;
            if (entry.n == 0) continue;
            in.clear();
            in.seekg(entry.st);
            if (!in) error("Cannot seek PMTiles analysis raster block");
            uint64_t position = entry.st;
            int32_t x, y;
            while (readNextRecord2DAsPixel(in, position, entry.ed, x, y, values)) {
                if (x < window.pixX0 || x >= window.pixX1 || y < window.pixY0 || y >= window.pixY1) continue;
                const uint32_t pixel = static_cast<size_t>(y - window.pixY0) * window.W + (x - window.pixX0);
                visit(pixel, values);
            }
        }
    }
}

void TileOperator::loadSoftMaskTileData(const TileInfo& blk, std::istream& in,
    float minPixelProb, bool keepRecords, bool keepFactorEntries, bool keepFactorMass, SoftMaskTileData& out,
    uint64_t& nOutOfRangeIgnored, uint64_t& nBadFactorIgnored,
    uint64_t* nCollisionIgnored, std::vector<double>* histGlobal) const {
    initTileGeom(blk, out.geom);
    const size_t nPix = out.geom.W * out.geom.H;
    out.seenLocal.assign(nPix, 0);
    out.factorEntries.clear();
    out.factorMass.clear();
    out.records.clear();
    if (keepRecords) {
        out.records.reserve(static_cast<size_t>(blk.idx.n));
    }

    in.clear();
    in.seekg(static_cast<std::streamoff>(blk.idx.st));
    if (!in.good()) {
        error("%s: Failed seeking input stream to tile (%d, %d)", __func__, out.geom.key.row, out.geom.key.col);
    }

    if (histGlobal && histGlobal->size() != static_cast<size_t>(K_)) {
        error("%s: histGlobal size mismatch", __func__);
    }

    if (usesRasterResolutionOverride()) {
        std::map<std::pair<int32_t, int32_t>, TopProbs> pixelMap;
        loadTileToMap(out.geom.key, pixelMap, nullptr, dynamic_cast<std::ifstream*>(&in));
        for (const auto& kv : pixelMap) {
            const int32_t xpix = kv.first.first;
            const int32_t ypix = kv.first.second;
            if (xpix < out.geom.pixX0 || xpix >= out.geom.pixX1 ||
                ypix < out.geom.pixY0 || ypix >= out.geom.pixY1) {
                ++nOutOfRangeIgnored;
                continue;
            }
            const size_t x0 = static_cast<size_t>(xpix - out.geom.pixX0);
            const size_t y0 = static_cast<size_t>(ypix - out.geom.pixY0);
            const uint32_t localIdx = static_cast<uint32_t>(y0 * out.geom.W + x0);
            if (out.seenLocal[localIdx]) {
                if (nCollisionIgnored) {
                    ++(*nCollisionIgnored);
                }
                continue;
            }
            out.seenLocal[localIdx] = 1;

            const TopProbs& rec = kv.second;
            for (size_t i = 0; i < rec.ks.size() && i < rec.ps.size(); ++i) {
                const int32_t k = rec.ks[i];
                const float p = rec.ps[i];
                if (k < 0 || k >= K_) {
                    if (k >= 0) {
                        ++nBadFactorIgnored;
                    }
                    continue;
                }
                if (histGlobal) {
                    (*histGlobal)[static_cast<size_t>(k)] += static_cast<double>(p);
                }
                if (p < minPixelProb) {
                    continue;
                }
                if (keepFactorEntries) {
                    out.factorEntries[k].emplace_back(localIdx, p);
                }
                if (keepFactorMass) {
                    out.factorMass[k] += static_cast<double>(p);
                }
            }

            if (keepRecords) {
                SoftMaskSparseRec stored;
                stored.localIdx = localIdx;
                stored.rec = rec;
                out.records.push_back(std::move(stored));
            }
        }
        return;
    }

    TopProbs rec;
    int32_t xpix = 0;
    int32_t ypix = 0;
    uint64_t pos = blk.idx.st;
    while (readNextRecord2DAsPixel(in, pos, blk.idx.ed, xpix, ypix, rec)) {
        if (xpix < out.geom.pixX0 || xpix >= out.geom.pixX1 ||
            ypix < out.geom.pixY0 || ypix >= out.geom.pixY1) {
            ++nOutOfRangeIgnored;
            continue;
        }
        const size_t x0 = static_cast<size_t>(xpix - out.geom.pixX0);
        const size_t y0 = static_cast<size_t>(ypix - out.geom.pixY0);
        const uint32_t localIdx = static_cast<uint32_t>(y0 * out.geom.W + x0);
        if (out.seenLocal[localIdx]) {
            if (nCollisionIgnored) {
                ++(*nCollisionIgnored);
            }
            continue;
        }
        out.seenLocal[localIdx] = 1;

        for (size_t i = 0; i < rec.ks.size() && i < rec.ps.size(); ++i) {
            const int32_t k = rec.ks[i];
            const float p = rec.ps[i];
            if (k < 0 || k >= K_) {
                if (!analysisRasterBounds_ || k >= 0) ++nBadFactorIgnored;
                continue;
            }
            if (histGlobal) {
                (*histGlobal)[static_cast<size_t>(k)] += static_cast<double>(p);
            }
            if (p < minPixelProb) {
                continue;
            }
            if (keepFactorEntries) {
                out.factorEntries[k].emplace_back(localIdx, p);
            }
            if (keepFactorMass) {
                out.factorMass[k] += static_cast<double>(p);
            }
        }

        if (keepRecords) {
            SoftMaskSparseRec stored;
            stored.localIdx = localIdx;
            stored.rec = std::move(rec);
            out.records.push_back(std::move(stored));
        }
    }
}

void TileOperator::buildDenseFactorRaster(const std::vector<std::pair<uint32_t, float>>& entries,
    size_t nPix, std::vector<float>& dense) const {
    dense.assign(nPix, 0.0f);
    for (const auto& kv : entries) {
        dense[kv.first] += kv.second;
    }
}

void TileOperator::applyBinaryMorphologyStep(std::vector<uint8_t>& mask, size_t W, size_t H, int32_t step) const {
    if (mask.size() != W * H) {
        error("%s: Mask size mismatch", __func__);
    }
    if (step == 0) {
        error("%s: morphology step must not be 0", __func__);
    }
    const int32_t kernelSize = std::abs(step);
    if (kernelSize <= 0 || (kernelSize % 2) == 0) {
        error("%s: morphology kernel size must be a positive odd integer", __func__);
    }
    if (kernelSize == 1 || W == 0 || H == 0) {
        return;
    }

    const int32_t radius = (kernelSize - 1) / 2;
    std::vector<uint32_t> summed;
    ::boxFilterSum2D<uint8_t, uint32_t, uint32_t>(mask, W, H, radius, summed, threads_ > 1);

    std::vector<uint8_t> out(mask.size(), 0);
    const size_t r = static_cast<size_t>(radius);
    for (size_t idx = 0; idx < mask.size(); ++idx) {
        const size_t y = idx / W;
        const size_t x = idx - y * W;
        const size_t x0 = (x > r) ? (x - r) : 0;
        const size_t x1 = std::min(W - 1, x + r);
        const size_t y0 = (y > r) ? (y - r) : 0;
        const size_t y1 = std::min(H - 1, y + r);
        const uint32_t clippedArea = static_cast<uint32_t>((x1 - x0 + 1) * (y1 - y0 + 1));
        if (step > 0) {
            out[idx] = (summed[idx] > 0) ? 1 : 0;
        } else {
            out[idx] = (summed[idx] == clippedArea) ? 1 : 0;
        }
    }
    mask.swap(out);
}

void TileOperator::buildSoftMaskBinary(const std::vector<float>& dense,
    const std::vector<uint8_t>& seenLocal,
    size_t W, size_t H, int32_t radius, double neighborhoodThreshold,
    const SoftMaskThresholdConfig& config,
    std::vector<uint8_t>& mask, std::vector<float>* filteredOut,
    std::vector<float>* observedFilteredOut) const {
    if (dense.size() != W * H || seenLocal.size() != W * H) {
        error("%s: Input size mismatch", __func__);
    }
    std::vector<float> filtered;
    ::boxFilterSum2D<float, float, double>(dense, W, H, radius, filtered, threads_ > 1);
    if (filteredOut) {
        *filteredOut = filtered;
    }

    mask.assign(W * H, 0);
    if (!config.useObservedDenominator) {
        for (size_t idx = 0; idx < mask.size(); ++idx) {
            mask[idx] = (filtered[idx] >= neighborhoodThreshold) ? 1 : 0;
        }
        if (observedFilteredOut) {
            observedFilteredOut->clear();
        }
    } else {
        std::vector<float> observed(mask.size(), 0.0f);
        for (size_t idx = 0; idx < observed.size(); ++idx) {
            observed[idx] = seenLocal[idx] ? 1.0f : 0.0f;
        }
        std::vector<float> observedFiltered;
        ::boxFilterSum2D<float, float, double>(observed, W, H, radius, observedFiltered, threads_ > 1);
        if (observedFilteredOut) {
            *observedFilteredOut = observedFiltered;
        }

        const size_t r = static_cast<size_t>(std::max(radius, 0));
        for (size_t idx = 0; idx < mask.size(); ++idx) {
            const size_t y = idx / W;
            const size_t x = idx - y * W;
            const size_t x0 = (x > r) ? (x - r) : 0;
            const size_t x1 = std::min(W - 1, x + r);
            const size_t y0 = (y > r) ? (y - r) : 0;
            const size_t y1 = std::min(H - 1, y + r);
            const double observedCount = static_cast<double>(observedFiltered[idx]);
            const double windowMass = static_cast<double>(filtered[idx]);
            bool sparseEmptyCenter = false;
            if (config.applySparseEmptyCenterRule && !seenLocal[idx]) {
                int32_t nonEmptyAdjacent = 0;
                if (x > 0 && seenLocal[idx - 1]) ++nonEmptyAdjacent;
                if (x + 1 < W && seenLocal[idx + 1]) ++nonEmptyAdjacent;
                if (y > 0 && seenLocal[idx - W]) ++nonEmptyAdjacent;
                if (y + 1 < H && seenLocal[idx + W]) ++nonEmptyAdjacent;
                sparseEmptyCenter = (nonEmptyAdjacent <= 2);
            }
            mask[idx] = (!sparseEmptyCenter && observedCount > 0.0 &&
                windowMass >= config.minWindowMass &&
                windowMass >= neighborhoodThreshold * observedCount) ? 1 : 0;
        }
    }

    for (int32_t step : config.morphologySteps) {
        if (step != 0) {
            applyBinaryMorphologyStep(mask, W, H, step);
        }
    }
}

uint64_t TileOperator::filterMaskByMinComponentArea4(std::vector<uint8_t>& mask,
    size_t W, size_t H, uint32_t minComponentArea) const {
    if (mask.size() != W * H) error("%s: Mask size mismatch", __func__);
    if (minComponentArea <= 1) {
        return std::count_if(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; });
    }
    if (mask.size() > UINT32_MAX) error("Mask exceeds local indexing limit");
    const bool spill = maxRamBytes_ && 5ULL * mask.size() > maxRamBytes_ / 4;
    ScopedTempDir scratch;
    TileArray<uint8_t> seen;
    TileArray<uint32_t> diskQueue;
    std::vector<uint32_t> queue;
    if (spill) {
        scratch.init(tempDir_);
        seen.setFile(scratch.path / "seen");
        diskQueue.setFile(scratch.path / "queue");
        diskQueue.assign(mask.size(), 0);
    }
    seen.assign(mask.size(), 0);
    uint64_t kept = 0;
    for (size_t start = 0; start < mask.size(); ++start) {
        if (mask[start] == 0 || seen[start]) continue;
        queue.clear();
        size_t count = 0;
        const auto push = [&](uint32_t idx) {
            if (mask[idx] == 0 || seen[idx]) return;
            seen[idx] = 1;
            if (spill) diskQueue[count] = idx;
            else queue.push_back(idx);
            ++count;
        };
        const auto at = [&](size_t i) { return spill ? diskQueue[i] : queue[i]; };
        push(static_cast<uint32_t>(start));
        for (size_t head = 0; head < count; ++head) {
            const uint32_t idx = at(head);
            const size_t x = idx % W, y = idx / W;
            if (x > 0) push(idx - 1);
            if (x + 1 < W) push(idx + 1);
            if (y > 0) push(static_cast<uint32_t>(idx - W));
            if (y + 1 < H) push(static_cast<uint32_t>(idx + W));
        }
        if (count < minComponentArea) {
            for (size_t i = 0; i < count; ++i) mask[at(i)] = 0;
        } else {
            kept += count;
        }
    }
    return kept;
}

TileOperator::BinaryMaskCCL TileOperator::buildBinaryMaskCCL4(std::vector<uint8_t>& mask,
    const std::vector<float>& mass, size_t W, size_t H, double minComponentMass) const {
    if (mask.size() != W * H || (!mass.empty() && mass.size() != mask.size())) {
        error("%s: Mask size mismatch", __func__);
    }
    BinaryMaskCCL out;
    out.W = W;
    out.H = H;
    if (W == 0 || H == 0) return out;
    if (W > INT32_MAX || H > INT32_MAX || mask.size() > UINT32_MAX) error("Mask exceeds local indexing limit");
    constexpr uint32_t invalid = UINT32_MAX;
    ScopedTempDir scratch;
    DenseTile labels;
    labels.geom.W = W;
    labels.geom.H = H;
    labels.geom.pixX1 = static_cast<int32_t>(W);
    labels.geom.pixY1 = static_cast<int32_t>(H);
    if (maxRamBytes_ && tile_memory_bytes(8.L * mask.size()) > maxRamBytes_ / 4) {
        scratch.init(tempDir_);
        labels.lab.setFile(scratch.path / "labels");
    }
    labels.lab.assign(mask.size(), 0);
    for (size_t i = 0; i < mask.size(); ++i) labels.lab[i] = mask[i];
    auto components = tileLocalCCL(labels, 0, nullptr, true,
        scratch.enabled ? scratch.path / "ids" : std::filesystem::path{});
    std::vector<double> masses;
    if (!mass.empty()) {
        masses.resize(components.ncomp, 0.0);
        for (size_t i = 0; i < mask.size(); ++i) {
            const auto cid = components.pixelCid[i];
            if (cid != invalid) masses[cid] += static_cast<double>(mass[i]);
        }
    }
    std::vector<uint32_t> remap(components.ncomp, invalid);
    for (uint32_t cid = 0; cid < components.ncomp; ++cid) {
        const double amount = mass.empty() ? components.compSize[cid] : masses[cid];
        if (amount < minComponentMass) continue;
        remap[cid] = out.ncomp++;
        out.keptArea += components.compSize[cid];
        out.compArea.push_back(components.compSize[cid]);
        if (analysisBlockWidth_ > 0) out.compMass.push_back(amount);
        const auto& box = components.compBox[cid];
        out.compBox.push_back(box);
        out.compTouchesBorder.push_back(box.minX == 0 || box.minY == 0 ||
            box.maxX + 1 == static_cast<int32_t>(W) || box.maxY + 1 == static_cast<int32_t>(H));
    }
    out.pixelCid = std::move(components.pixelCid);
    const auto apply = [&](size_t i) {
        const auto id = out.pixelCid[i];
        if (id == invalid) return;
        out.pixelCid[i] = remap[id];
        if (remap[id] == invalid) mask[i] = 0;
    };
    if (threads_ > 1 && mask.size() >= 65536) tbb::parallel_for(size_t{0}, mask.size(), apply);
    else for (size_t i = 0; i < mask.size(); ++i) apply(i);
    const auto borders = [&](std::vector<uint32_t> border) {
        for (auto& cid : border) if (cid != invalid) cid = remap[cid];
        return border;
    };
    out.leftCid = borders(std::move(components.leftCid));
    out.rightCid = borders(std::move(components.rightCid));
    out.topCid = borders(std::move(components.topCid));
    out.bottomCid = borders(std::move(components.bottomCid));
    return out;
}

Clipper2Lib::Paths64 TileOperator::normalizeMaskPolygons(const Clipper2Lib::Paths64& paths) const {
    Paths64 trimmed;
    trimmed.reserve(paths.size());
    for (const Path64& path : paths) {
        Path64 path2 = TrimCollinear(path, false);
        if (path2.size() >= 3 && rounded_abs_area64(path2) > 0) {
            trimmed.push_back(std::move(path2));
        }
    }
    if (trimmed.empty()) {
        return {};
    }

    Paths64 cleaned = Clipper2Lib::Union(trimmed, FillRule::NonZero);
    Paths64 out;
    out.reserve(cleaned.size());
    for (const Path64& path : cleaned) {
        Path64 path2 = TrimCollinear(path, false);
        if (path2.size() >= 3 && rounded_abs_area64(path2) > 0) {
            out.push_back(std::move(path2));
        }
    }
    return out;
}

Clipper2Lib::Paths64 TileOperator::cleanupMaskPolygons(const Clipper2Lib::Paths64& paths, uint32_t minHoleArea, double simplifyTolerance) const {
    Paths64 cleaned = normalizeMaskPolygons(paths);
    if (cleaned.empty()) {
        return {};
    }
    if (simplifyTolerance > 0.0) {
        cleaned = SimplifyPaths(cleaned, simplifyTolerance);
        cleaned = normalizeMaskPolygons(cleaned);
    }
    if (minHoleArea == 0) {
        return cleaned;
    }

    PolyTree64 tree;
    Paths64 open_paths;
    Clipper64 clipper;
    clipper.AddSubject(cleaned);
    clipper.Execute(ClipType::Union, FillRule::NonZero, tree, open_paths);
    Paths64 filtered;
    for (const auto& child : tree) {
        append_filtered_polytree_paths(*child, minHoleArea, filtered);
    }
    Paths64 out;
    out.reserve(filtered.size());
    for (const Path64& path : filtered) {
        Path64 path2 = TrimCollinear(path, false);
        if (path2.size() >= 3 && rounded_abs_area64(path2) > 0) {
            out.push_back(std::move(path2));
        }
    }
    return out;
}

Clipper2Lib::Paths64 TileOperator::buildMaskComponentRuns(const BinaryMaskCCL& ccl, uint32_t cid, const TileGeom& geom) const {
    if (cid >= ccl.ncomp) {
        error("%s: Component id out of range", __func__);
    }
    Paths64 runs;
    const PixBox& box = ccl.compBox[cid];
    if (box.minX > box.maxX || box.minY > box.maxY) {
        return {};
    }
    runs.reserve(static_cast<size_t>(box.maxY - box.minY + 1));
    for (int32_t ly = box.minY; ly <= box.maxY; ++ly) {
        const size_t row = static_cast<size_t>(ly) * ccl.W;
        int32_t lx = box.minX;
        while (lx <= box.maxX) {
            const size_t idx = row + static_cast<size_t>(lx);
            if (ccl.pixelCid[idx] != cid) {
                ++lx;
                continue;
            }
            int32_t lx1 = lx + 1;
            while (lx1 <= box.maxX &&
                   ccl.pixelCid[row + static_cast<size_t>(lx1)] == cid) {
                ++lx1;
            }
            const int64_t gx0 = static_cast<int64_t>(geom.pixX0 + lx);
            const int64_t gx1 = static_cast<int64_t>(geom.pixX0 + lx1);
            const int64_t gy0 = static_cast<int64_t>(geom.pixY0 + ly);
            const int64_t gy1 = gy0 + 1;
            runs.push_back(Path64{
                Point64(gx0, gy0),
                Point64(gx1, gy0),
                Point64(gx1, gy1),
                Point64(gx0, gy1)
            });
            lx = lx1;
        }
    }
    return runs;
}

Clipper2Lib::Paths64 TileOperator::buildMaskComponentPolygons(const BinaryMaskCCL& ccl, uint32_t cid, const TileGeom& geom,
    uint32_t minHoleArea, double simplifyTolerance) const {
    return cleanupMaskPolygons(buildMaskComponentRuns(ccl, cid, geom), minHoleArea, simplifyTolerance);
}

Clipper2Lib::Paths64 TileOperator::buildLabelComponentPolygons(const TileArray<uint32_t>& pixelCid, size_t W, uint32_t cid,
    const PixBox& box, const TileGeom& geom, uint32_t minHoleArea, double simplifyTolerance) const {
    if (W == 0 || pixelCid.empty()) {
        return {};
    }
    Paths64 runs;
    if (box.minX > box.maxX || box.minY > box.maxY) {
        return {};
    }
    runs.reserve(static_cast<size_t>(box.maxY - box.minY + 1));
    for (int32_t gy = box.minY; gy <= box.maxY; ++gy) {
        const int32_t ly = gy - geom.pixY0;
        if (ly < 0) continue;
        const size_t row = static_cast<size_t>(ly) * W;
        int32_t gx = box.minX;
        while (gx <= box.maxX) {
            const int32_t lx = gx - geom.pixX0;
            if (lx < 0) {
                ++gx;
                continue;
            }
            const size_t idx = row + static_cast<size_t>(lx);
            if (idx >= pixelCid.size() || pixelCid[idx] != cid) {
                ++gx;
                continue;
            }
            int32_t gx1 = gx + 1;
            while (gx1 <= box.maxX) {
                const int32_t lx1 = gx1 - geom.pixX0;
                if (lx1 < 0) break;
                const size_t idx1 = row + static_cast<size_t>(lx1);
                if (idx1 >= pixelCid.size() || pixelCid[idx1] != cid) break;
                ++gx1;
            }
            runs.push_back(Path64{
                Point64(static_cast<int64_t>(gx), static_cast<int64_t>(gy)),
                Point64(static_cast<int64_t>(gx1), static_cast<int64_t>(gy)),
                Point64(static_cast<int64_t>(gx1), static_cast<int64_t>(gy + 1)),
                Point64(static_cast<int64_t>(gx), static_cast<int64_t>(gy + 1))
            });
            gx = gx1;
        }
    }
    return cleanupMaskPolygons(runs, minHoleArea, simplifyTolerance);
}

nlohmann::json TileOperator::maskPathsToMultiPolygonGeoJSON(const Clipper2Lib::Paths64& paths) const {
    json multipolygon = json::array();
    if (paths.empty()) {
        return json{{"type", "MultiPolygon"}, {"coordinates", multipolygon}};
    }
    const double scale = static_cast<double>(getRasterPixelResolution() > 0.0f ? getRasterPixelResolution() : 1.0f);
    PolyTree64 tree;
    Paths64 open_paths;
    Clipper64 clipper;
    clipper.AddSubject(paths);
    clipper.Execute(ClipType::Union, FillRule::NonZero, tree, open_paths);
    for (const auto& child : tree) {
        append_geojson_polygons(*child, scale, multipolygon);
    }
    return json{{"type", "MultiPolygon"}, {"coordinates", std::move(multipolygon)}};
}

int32_t TileOperator::ceilDivInt32(int32_t value, int32_t divisor) {
    return -floor_div_int32(-value, divisor);
}

int32_t TileOperator::mapPixelToRasterFloor(int32_t value) const {
    if (!hasRasterResolutionOverride_) {
        return value;
    }
    return floor_div_int32(value, rasterRatioXY_);
}

int32_t TileOperator::mapPixelToRasterCeil(int32_t value) const {
    if (!hasRasterResolutionOverride_) {
        return value;
    }
    return ceilDivInt32(value, rasterRatioXY_);
}


Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
TileOperator::accumulateConfusionTiles(double resolution) const {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using tileoperator_detail::TileLookup;
    const int32_t K = K_;
    const bool featureAware = hasFeatureIndex();
    float res = getPixelResolution() > 0.f ? getPixelResolution() : 1.f;
    if (resolution > 0) res /= resolution;
    const auto square = [&](int32_t coordinate) {
        return static_cast<int32_t>(std::floor(coordinate * res));
    };
    Matrix total = Matrix::Zero(K, K);
    TileWorkScheduler scheduler(threads_, maxRamBytes_);
    const uint64_t tableLimit = maxRamBytes_ ? maxRamBytes_ / 3 : 0;
    std::mutex reduce;
    scheduler.run(blocks_.size(), "Confusion matrix", [&](size_t i) {
        const auto& block = blocks_[i];
        const uint64_t lookupBytes = estimateLookupBytes({block.row, block.col});
        const long double squareRows = resolution > 0 ? std::min<long double>(
            block.idx.n, 2.L + (block.idx.ymax - static_cast<long double>(block.idx.ymin)) / resolution) : 0;
        return tile_memory_add(std::min(lookupBytes, tableLimit),
            tile_memory_bytes(scheduler.slots() * (8.L * K * K + squareRows * (8.L * K + 64))));
    }, [&](size_t i, size_t) {
        const auto& block = blocks_[i];
        const auto lookup = loadTileLookup({block.row, block.col}, k_,
            tableLimit, nullptr, tempDir_);
        if (!lookup || lookup->size() == 0) return;
        const uint64_t rows = lookup->size();
        const size_t chunks = std::min<uint64_t>(scheduler.slots(), 1 + (rows - 1) / 16384);
        std::vector<uint64_t> cuts(chunks + 1);
        cuts.back() = rows;
        TileLookup::ReadCache search;
        for (size_t chunk = 1; chunk < chunks; ++chunk) {
            uint64_t cut = rows * chunk / chunks;
            if (resolution > 0) {
                const auto bin = square(lookup->keyAt(cut, search)[0]);
                uint64_t lo = cuts[chunk - 1], hi = cut;
                while (lo < hi) {
                    const uint64_t mid = lo + (hi - lo) / 2;
                    if (square(lookup->keyAt(mid, search)[0]) < bin) lo = mid + 1;
                    else hi = mid;
                }
                cut = lo;
            }
            cuts[chunk] = cut;
        }
        const auto process = [&](size_t chunk) {
            if (cuts[chunk] == cuts[chunk + 1]) return;
            Matrix local = Matrix::Zero(K, K);
            TileLookup::ReadCache cache;
            TopProbs values;
            std::optional<int32_t> currentX;
            std::map<int32_t, Eigen::VectorXd> sums;
            const auto flush = [&] {
                for (auto& [_, sum] : sums) {
                    const double mass = sum.sum();
                    if (mass == 0.) continue;
                    sum /= mass;
                    local += sum * sum.transpose() * mass;
                }
                sums.clear();
            };
            const auto valid = [&](int32_t factor) {
                if (factor >= 0 && factor < K) return true;
                if (!featureAware) error("Confusion matrix: factor %d out of range [0,%d)", factor, K);
                return false;
            };
            for (uint64_t row = cuts[chunk]; row < cuts[chunk + 1]; ++row) {
                const auto key = lookup->keyAt(row, cache);
                lookup->find(key, values, cache);
                if (resolution > 0) {
                    const int32_t x = square(key[0]), y = square(key[1]);
                    if (currentX && *currentX != x) flush();
                    currentX = x;
                    auto& sum = sums[y];
                    if (sum.size() == 0) sum.setZero(K);
                    for (size_t k = 0; k < values.ks.size(); ++k) {
                        if (valid(values.ks[k])) sum[values.ks[k]] += values.ps[k];
                    }
                } else {
                    for (size_t a = 0; a < values.ks.size(); ++a) {
                        if (!valid(values.ks[a])) continue;
                        for (size_t b = 0; b < values.ks.size(); ++b) {
                            if (!valid(values.ks[b])) continue;
                            local(values.ks[a], values.ks[b]) += featureAware
                                ? static_cast<double>(values.ps[a]) * values.ps[b]
                                : static_cast<double>(values.ps[a] * values.ps[b]);
                        }
                    }
                }
            }
            flush();
            const std::lock_guard<std::mutex> lock(reduce);
            total += local;
        };
        if (chunks > 1) tbb::parallel_for(size_t{0}, chunks, process);
        else process(0);
    });
    return total;
}

#include "tileoperator.hpp"
#include "tile_work.hpp"
#include "region_query.hpp"
#include <cstdio>
#include <numeric>
#include <limits>
#include <chrono>
#include <tbb/blocked_range.h>
#include <tbb/combinable.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>

namespace {

class MaskPathStore {
public:
    explicit MaskPathStore(const std::filesystem::path& parent) : scratch_(parent) {}

    template<class Fragment>
    Fragment append(const Clipper2Lib::Paths64& paths) {
        if (paths.empty()) return {};
        const std::lock_guard<std::mutex> lock(mutex_);
        if (!file_.is_open()) {
            file_.open(scratch_.path(0, 0), std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        }
        file_.seekp(static_cast<std::streamoff>(offset_));
        const uint64_t start = offset_;
        for (const auto& path : paths) {
            const uint64_t count = path.size();
            file_.write(reinterpret_cast<const char*>(&count), sizeof(count));
            file_.write(reinterpret_cast<const char*>(path.data()), count * sizeof(Clipper2Lib::Point64));
            offset_ += sizeof(count) + count * sizeof(Clipper2Lib::Point64);
        }
        if (!file_) error("Factor masks: cannot write polygon fragment");
        return Fragment{start, offset_ - start, paths.size()};
    }

    template<class Fragment>
    void read(const Fragment& fragment, Clipper2Lib::Paths64& paths) {
        if (fragment.paths == 0) return;
        file_.seekg(static_cast<std::streamoff>(fragment.offset));
        uint64_t remaining = fragment.bytes;
        for (uint64_t i = 0; i < fragment.paths; ++i) {
            uint64_t count = 0;
            if (remaining < sizeof(count) || !file_.read(reinterpret_cast<char*>(&count), sizeof(count)) ||
                count > (remaining - sizeof(count)) / sizeof(Clipper2Lib::Point64)) {
                error("Factor masks: invalid polygon fragment");
            }
            remaining -= sizeof(count);
            auto& path = paths.emplace_back(static_cast<size_t>(count));
            const size_t bytes = count * sizeof(Clipper2Lib::Point64);
            if (!file_.read(reinterpret_cast<char*>(path.data()), bytes)) {
                error("Factor masks: truncated polygon fragment");
            }
            remaining -= bytes;
        }
    }

private:
    TileOutputScratch scratch_;
    std::fstream file_;
    std::mutex mutex_;
    uint64_t offset_ = 0;
};

enum class TemplateGeoJSONKind {
    RootFeatureCollection,
    RootFeature,
    WrappedFeatureCollection,
    WrappedFeature
};

struct TemplateGeoJSON {
    nlohmann::json base;
    TemplateGeoJSONKind kind = TemplateGeoJSONKind::RootFeatureCollection;
};

struct FocalMaskRegion {
    int32_t focalK = -1;
    PreparedRegionMask2D region;
};

void write_factor_mask_info(const std::string& outHist,
    const std::vector<uint64_t>& tileCount,
    const std::vector<uint64_t>& maskArea,
    const std::vector<uint64_t>& nComponents) {
    FILE* fp = fopen(outHist.c_str(), "w");
    if (!fp) {
        error("%s: Cannot open output file %s", __func__, outHist.c_str());
    }
    fprintf(fp, "k\tn_tiles\tmask_area_pix\tn_components\n");
    for (size_t k = 0; k < maskArea.size(); ++k) {
        fprintf(fp, "%zu\t%llu\t%llu\t%llu\n",
            k,
            static_cast<unsigned long long>(tileCount[k]),
            static_cast<unsigned long long>(maskArea[k]),
            static_cast<unsigned long long>(nComponents[k]));
    }
    fclose(fp);
}

void write_factor_mask_component_histogram(const std::string& outHist,
    const std::vector<std::unordered_map<uint64_t, uint64_t>>& perFactorHist) {
    FILE* fp = fopen(outHist.c_str(), "w");
    if (!fp) {
        error("%s: Cannot open output file %s", __func__, outHist.c_str());
    }
    fprintf(fp, "k\tsize\tn_components\n");
    for (size_t k = 0; k < perFactorHist.size(); ++k) {
        std::vector<std::pair<uint64_t, uint64_t>> entries(
            perFactorHist[k].begin(), perFactorHist[k].end());
        std::sort(entries.begin(), entries.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& kv : entries) {
            fprintf(fp, "%zu\t%llu\t%llu\n",
                k,
                static_cast<unsigned long long>(kv.first),
                static_cast<unsigned long long>(kv.second));
        }
    }
    fclose(fp);
}

TemplateGeoJSON load_template_json(const std::string& templateFile) {
    auto isGeometryType = [](const std::string& type) {
        return type == "Point" || type == "MultiPoint" ||
            type == "LineString" || type == "MultiLineString" ||
            type == "Polygon" || type == "MultiPolygon" ||
            type == "GeometryCollection";
    };
    std::ifstream in(templateFile);
    if (!in.is_open()) {
        error("%s: Cannot open template GeoJSON file %s", __func__, templateFile.c_str());
    }
    TemplateGeoJSON out;
    in >> out.base;
    if (!out.base.is_object()) {
        error("%s: Template must be a JSON object", __func__);
    }
    if (out.base.contains("type") && out.base["type"].is_string()) {
        const std::string type = out.base["type"].get<std::string>();
        if (type == "FeatureCollection") {
            out.kind = TemplateGeoJSONKind::RootFeatureCollection;
            out.base.erase("features");
        } else if (type == "Feature") {
            out.kind = TemplateGeoJSONKind::RootFeature;
            out.base.erase("geometry");
            out.base.erase("properties");
        } else if (isGeometryType(type)) {
            nlohmann::json stripped = out.base;
            for (auto key : {"coordinates", "geometries"}) {
                stripped.erase(key);
            }
            stripped["type"] = "FeatureCollection";
            stripped.erase("features");
            out.base = std::move(stripped);
            out.kind = TemplateGeoJSONKind::RootFeatureCollection;
        } else {
            error("%s: Unsupported GeoJSON template type '%s'", __func__, type.c_str());
        }
        return out;
    }
    if (out.base.contains("geometry") &&
        out.base["geometry"].is_object() &&
        out.base["geometry"].contains("type") &&
        out.base["geometry"]["type"].is_string()) {
        const std::string type = out.base["geometry"]["type"].get<std::string>();
        if (type == "FeatureCollection") {
            out.kind = TemplateGeoJSONKind::WrappedFeatureCollection;
            out.base["geometry"].erase("features");
        } else if (type == "Feature") {
            out.kind = TemplateGeoJSONKind::WrappedFeature;
            out.base.erase("geometry");
        } else if (isGeometryType(type)) {
            out.kind = TemplateGeoJSONKind::WrappedFeature;
            out.base.erase("geometry");
        } else {
            error("%s: Unsupported embedded GeoJSON template type '%s'", __func__, type.c_str());
        }
        return out;
    }
    error("%s: Template must be a GeoJSON object or contain a GeoJSON object in 'geometry'", __func__);
    return TemplateGeoJSON{};
}

void write_factor_template_geojson(const std::string& outFile, const TemplateGeoJSON& templateGeoJSON,
    int32_t factor, const nlohmann::json& feature) {
    nlohmann::json outJson = templateGeoJSON.base;
    outJson["title"] = std::to_string(factor);
    switch (templateGeoJSON.kind) {
        case TemplateGeoJSONKind::RootFeatureCollection:
            outJson["features"] = nlohmann::json::array({feature});
            break;
        case TemplateGeoJSONKind::RootFeature:
            outJson["geometry"] = feature.at("geometry");
            outJson["properties"] = feature.value("properties", nlohmann::json::object());
            break;
        case TemplateGeoJSONKind::WrappedFeatureCollection:
            outJson["geometry"]["features"] = nlohmann::json::array({feature});
            break;
        case TemplateGeoJSONKind::WrappedFeature:
            outJson["geometry"] = feature;
            break;
    }
    std::ofstream out(outFile);
    if (!out.is_open()) {
        error("%s: Cannot open output file %s", __func__, outFile.c_str());
    }
    out << outJson.dump();
    out << "\n";
    out.close();
}

size_t pair_index_upper(size_t i, size_t j, size_t n) {
    return i * (2 * n - i - 1) / 2 + (j - i - 1);
}

int32_t parse_feature_factor(const nlohmann::json& feature) {
    const auto propIt = feature.find("properties");
    if (propIt == feature.end() || !propIt->is_object()) {
        error("%s: Mask feature is missing object-valued 'properties'", __func__);
    }
    const nlohmann::json& props = *propIt;
    const auto it = props.find("Factor");
    if (it == props.end()) {
        error("%s: Mask feature is missing integer property 'Factor'", __func__);
    }
    if (!it->is_number_integer() && !it->is_number_unsigned()) {
        error("%s: Mask feature property 'Factor' must be an integer", __func__);
    }
    return it->get<int32_t>();
}

std::vector<FocalMaskRegion> load_focal_mask_regions(const std::string& geojsonFile,
    int32_t tileSize, const std::vector<uint8_t>& selectedFocal, std::vector<uint8_t>* foundFocal) {
    std::ifstream in(geojsonFile);
    if (!in.is_open()) {
        error("%s: Cannot open GeoJSON file %s", __func__, geojsonFile.c_str());
    }

    nlohmann::json root;
    in >> root;
    if (!root.is_object()) {
        error("%s: GeoJSON root must be an object", __func__);
    }

    std::vector<FocalMaskRegion> out;
    std::vector<uint8_t> seenFeatureFactor(foundFocal ? foundFocal->size() : 0, 0);
    auto addFeature = [&](const nlohmann::json& feature) {
        if (!feature.is_object()) {
            error("%s: GeoJSON feature must be an object", __func__);
        }
        const auto typeIt = feature.find("type");
        if (typeIt == feature.end() || !typeIt->is_string() || typeIt->get<std::string>() != "Feature") {
            error("%s: Expected GeoJSON Feature entries", __func__);
        }
        const int32_t focalK = parse_feature_factor(feature);
        if (focalK < 0 || static_cast<size_t>(focalK) >= selectedFocal.size()) {
            error("%s: Focal factor %d in GeoJSON is out of range", __func__, focalK);
        }
        if (!selectedFocal.empty() && !selectedFocal[static_cast<size_t>(focalK)]) {
            return;
        }
        if (!seenFeatureFactor.empty() && seenFeatureFactor[static_cast<size_t>(focalK)]) {
            error("%s: Duplicate feature for focal factor %d in GeoJSON", __func__, focalK);
        }
        const auto geomIt = feature.find("geometry");
        if (geomIt == feature.end() || !geomIt->is_object()) {
            error("%s: Mask feature for focal factor %d is missing object-valued geometry", __func__, focalK);
        }
        FocalMaskRegion entry;
        entry.focalK = focalK;
        try {
            entry.region = prepareRegionFromGeoJSONGeometry(*geomIt, tileSize);
        } catch (const std::exception& ex) {
            warning("%s: Skipping focal factor %d due to invalid/empty geometry: %s",
                __func__, focalK, ex.what());
            return;
        }
        out.push_back(std::move(entry));
        if (foundFocal) {
            (*foundFocal)[static_cast<size_t>(focalK)] = 1;
        }
        if (!seenFeatureFactor.empty()) {
            seenFeatureFactor[static_cast<size_t>(focalK)] = 1;
        }
    };

    const auto typeIt = root.find("type");
    if (typeIt == root.end() || !typeIt->is_string()) {
        error("%s: GeoJSON root is missing string field 'type'", __func__);
    }
    const std::string type = typeIt->get<std::string>();
    if (type == "FeatureCollection") {
        const auto featuresIt = root.find("features");
        if (featuresIt == root.end() || !featuresIt->is_array()) {
            error("%s: GeoJSON FeatureCollection is missing array-valued 'features'", __func__);
        }
        for (const auto& feature : *featuresIt) {
            addFeature(feature);
        }
    } else if (type == "Feature") {
        addFeature(root);
    } else {
        error("%s: Expected GeoJSON FeatureCollection or Feature, got '%s'", __func__, type.c_str());
    }

    std::sort(out.begin(), out.end(),
        [](const FocalMaskRegion& a, const FocalMaskRegion& b) { return a.focalK < b.focalK; });
    return out;
}

} // namespace

TileOperator::BorderMergeResult TileOperator::mergeSoftMaskTileBorders(
    const std::vector<SoftMaskTileResult>& perTile, uint32_t invalid) const {
    if (perTile.size() != blocks_.size()) {
        error("%s: perTile/block size mismatch", __func__);
    }

    std::vector<std::vector<size_t>> borderBase(perTile.size());
    size_t totalBorderComps = 0;
    for (size_t ti = 0; ti < perTile.size(); ++ti) {
        const SoftMaskTileResult& tile = perTile[ti];
        borderBase[ti].assign(tile.factors.size(), std::numeric_limits<size_t>::max());
        for (size_t fi = 0; fi < tile.factors.size(); ++fi) {
            const auto& factorRes = tile.factors[fi];
            if (factorRes.borderCompAreas.empty()) {
                continue;
            }
            borderBase[ti][fi] = totalBorderComps;
            totalBorderComps += factorRes.borderCompAreas.size();
        }
    }

    BorderMergeResult out;
    out.rootArea.assign(totalBorderComps, 0);
    if (analysisBlockWidth_ > 0) out.rootMass.assign(totalBorderComps, 0.0);
    out.rootFactor.assign(totalBorderComps, -1);
    out.rootMembers.resize(totalBorderComps);
    if (totalBorderComps == 0) {
        return out;
    }

    DisjointSet dsu(totalBorderComps);
    for (size_t ti = 0; ti < perTile.size(); ++ti) {
        const SoftMaskTileResult& aTile = perTile[ti];
        const TileKey key{blocks_[ti].idx.row, blocks_[ti].idx.col};
        const auto rightIt = tile_lookup_.find(TileKey{key.row, key.col + 1});
        if (rightIt != tile_lookup_.end()) {
            const size_t tj = rightIt->second;
            const SoftMaskTileResult& bTile = perTile[tj];
            for (size_t afi = 0; afi < aTile.factors.size(); ++afi) {
                const auto& a = aTile.factors[afi];
                if (a.borderCompAreas.empty()) continue;
                const auto bIt = bTile.factorToIndex.find(a.factor);
                if (bIt == bTile.factorToIndex.end()) continue;
                const auto& b = bTile.factors[bIt->second];
                if (b.borderCompAreas.empty()) continue;
                const int32_t y0 = std::max(aTile.geom.pixY0, bTile.geom.pixY0);
                const int32_t y1 = std::min(aTile.geom.pixY1, bTile.geom.pixY1);
                uint32_t lastA = invalid, lastB = invalid;
                for (int32_t gy = y0; gy < y1; ++gy) {
                    const uint32_t ca = a.rightCid[static_cast<size_t>(gy - aTile.geom.pixY0)];
                    const uint32_t cb = b.leftCid[static_cast<size_t>(gy - bTile.geom.pixY0)];
                    if (ca == invalid || cb == invalid || (ca == lastA && cb == lastB)) continue;
                    lastA = ca;
                    lastB = cb;
                    dsu.unite(borderBase[ti][afi] + static_cast<size_t>(ca),
                        borderBase[tj][bIt->second] + static_cast<size_t>(cb));
                }
            }
        }

        const auto downIt = tile_lookup_.find(TileKey{key.row + 1, key.col});
        if (downIt != tile_lookup_.end()) {
            const size_t tj = downIt->second;
            const SoftMaskTileResult& bTile = perTile[tj];
            for (size_t afi = 0; afi < aTile.factors.size(); ++afi) {
                const auto& a = aTile.factors[afi];
                if (a.borderCompAreas.empty()) continue;
                const auto bIt = bTile.factorToIndex.find(a.factor);
                if (bIt == bTile.factorToIndex.end()) continue;
                const auto& b = bTile.factors[bIt->second];
                if (b.borderCompAreas.empty()) continue;
                const int32_t x0 = std::max(aTile.geom.pixX0, bTile.geom.pixX0);
                const int32_t x1 = std::min(aTile.geom.pixX1, bTile.geom.pixX1);
                uint32_t lastA = invalid, lastB = invalid;
                for (int32_t gx = x0; gx < x1; ++gx) {
                    const uint32_t ca = a.bottomCid[static_cast<size_t>(gx - aTile.geom.pixX0)];
                    const uint32_t cb = b.topCid[static_cast<size_t>(gx - bTile.geom.pixX0)];
                    if (ca == invalid || cb == invalid || (ca == lastA && cb == lastB)) continue;
                    lastA = ca;
                    lastB = cb;
                    dsu.unite(borderBase[ti][afi] + static_cast<size_t>(ca),
                        borderBase[tj][bIt->second] + static_cast<size_t>(cb));
                }
            }
        }
    }
    dsu.compress_all();

    for (size_t ti = 0; ti < perTile.size(); ++ti) {
        const SoftMaskTileResult& tile = perTile[ti];
        for (size_t fi = 0; fi < tile.factors.size(); ++fi) {
            const auto& factorRes = tile.factors[fi];
            if (factorRes.borderCompAreas.empty()) continue;
            const size_t base = borderBase[ti][fi];
            for (size_t cid = 0; cid < factorRes.borderCompAreas.size(); ++cid) {
                const size_t gid = base + cid;
                const size_t root = dsu.parent[gid];
                out.rootArea[root] += factorRes.borderCompAreas[cid];
                if (!factorRes.borderCompMass.empty()) out.rootMass[root] += factorRes.borderCompMass[cid];
                if (out.rootFactor[root] < 0) out.rootFactor[root] = factorRes.factor;
                else if (out.rootFactor[root] != factorRes.factor) {
                    error("%s: Label mismatch after seam union", __func__);
                }
                out.rootMembers[root].push_back(BorderComponentRef{ti, fi, cid});
            }
        }
    }

    return out;
}

void TileOperator::profileSoftFactorMasks(const std::string& outPrefix,
    int32_t focalK, int32_t radius, double neighborhoodThresholdFrac,
    double minFactorFrac, float minPixelProb,
    const std::vector<int32_t>& morphologySteps,
    uint32_t minComponentArea, bool skipMaskOverlap) {
    requireNoFeatureIndex(__func__);
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    if (coord_dim_ != 2 || (mode_ & 0x8) != 0) {
        error("%s: Only 2D regular tiles are supported", __func__);
    }
    if (isTextInput() && !canSeekTextInput()) {
        error("%s: This operation requires seekable input", __func__);
    }
    if (K_ <= 0) {
        error("%s: K must be known and positive", __func__);
    }
    if (focalK < 0 || focalK >= K_) {
        error("%s: focalK=%d out of range [0, %d)", __func__, focalK, K_);
    }
    if (radius < 0) {
        error("%s: radius must be >= 0", __func__);
    }
    if (neighborhoodThresholdFrac < 0.0 || neighborhoodThresholdFrac > 1.0) {
        error("%s: neighborhoodThresholdFrac must be in [0,1]", __func__);
    }
    if (minFactorFrac < 0.0 || minFactorFrac >= 1.0) {
        error("%s: minFactorFrac must be in [0,1)", __func__);
    }
    if (minPixelProb < 0.0) {
        error("%s: minPixelProb must be >= 0", __func__);
    }
    for (int32_t step : morphologySteps) {
        if (step == 0 || (std::abs(step) % 2) == 0) {
            error("%s: morphology steps must be non-zero odd integers", __func__);
        }
    }

    const double neighborhoodThreshold = neighborhoodThresholdFrac *
        static_cast<double>((2 * radius + 1) * (2 * radius + 1));

    struct Stage1Accum {
        std::vector<double> histMask;
        std::vector<double> histGlobal;
        uint64_t focalArea = 0;
        uint64_t outOfRange = 0;
        uint64_t badFactor = 0;
        uint64_t collisions = 0;

        explicit Stage1Accum(int32_t K)
            : histMask(static_cast<size_t>(K), 0.0),
              histGlobal(static_cast<size_t>(K), 0.0) {}
    };

    const auto t0 = std::chrono::steady_clock::now();
    Stage1Accum stage1Global(K_);


    auto processStage1Tile = [&](size_t bi, std::istream& in, Stage1Accum& accum) {
        const TileInfo& blk = blocks_[bi];
        SoftMaskTileData tileData;
        loadSoftMaskTileData(blk, in, minPixelProb, true, true, true, tileData,
            accum.outOfRange, accum.badFactor, &accum.collisions, &accum.histGlobal);
        const size_t nPix = tileData.geom.W * tileData.geom.H;
        std::vector<float> denseFocal;
        std::vector<uint8_t> focalMask;
        auto focalIt = tileData.factorEntries.find(focalK);
        if (focalIt != tileData.factorEntries.end()) {
            buildDenseFactorRaster(focalIt->second, nPix, denseFocal);
        } else {
            denseFocal.assign(nPix, 0.0f);
        }
        buildSoftMaskBinary(denseFocal, tileData.seenLocal, tileData.geom.W, tileData.geom.H,
            radius, neighborhoodThreshold,
            SoftMaskThresholdConfig{false, false, 0.0, 0.0, morphologySteps},
            focalMask);
        const uint64_t keptArea = filterMaskByMinComponentArea4(
            focalMask, tileData.geom.W, tileData.geom.H, minComponentArea);
        accum.focalArea += keptArea;
        for (const auto& stored : tileData.records) {
            if (!focalMask[stored.localIdx]) continue;
            const TopProbs& top = stored.rec;
            for (size_t i = 0; i < top.ks.size() && i < top.ps.size(); ++i) {
                const int32_t k = top.ks[i];
                if (k < 0 || k >= K_) continue;
                accum.histMask[static_cast<size_t>(k)] += static_cast<double>(top.ps[i]);
            }
        }
    };

    {
        TileWorkScheduler scheduler(threads_, maxRamBytes_);
        std::mutex reduce;
        scheduler.run(blocks_.size(), "Focal mask", [&](size_t i) {
            return estimateRasterBytes(blocks_[i], 32, (120 + 16 * k_));
        }, [&](size_t i, size_t) {
            auto stream = openSpatialInput();
            auto& in = *stream;
            Stage1Accum local(K_);
            processStage1Tile(i, in, local);
            const std::lock_guard<std::mutex> lock(reduce);
            for (size_t k = 0; k < stage1Global.histMask.size(); ++k) {
                stage1Global.histMask[k] += local.histMask[k];
                stage1Global.histGlobal[k] += local.histGlobal[k];
            }
            stage1Global.focalArea += local.focalArea;
            stage1Global.outOfRange += local.outOfRange;
            stage1Global.badFactor += local.badFactor;
            stage1Global.collisions += local.collisions;
        });
    }
    const auto tStage1 = std::chrono::steady_clock::now();

    double histMaskTotal = std::accumulate(stage1Global.histMask.begin(), stage1Global.histMask.end(), 0.0);
    double histGlobalTotal = std::accumulate(stage1Global.histGlobal.begin(), stage1Global.histGlobal.end(), 0.0);
    std::string outHist = outPrefix + ".factor_hist.tsv";
    FILE* fpHist = fopen(outHist.c_str(), "w");
    if (!fpHist) {
        error("%s: Cannot open output file %s", __func__, outHist.c_str());
    }
    fprintf(fpHist, "k\tmass_in_mask\tfrac_in_mask\tmass_global\tfrac_global\n");
    for (int32_t k = 0; k < K_; ++k) {
        const double fracMask = (histMaskTotal > 0.0) ? stage1Global.histMask[static_cast<size_t>(k)] / histMaskTotal : 0.0;
        const double fracGlobal = (histGlobalTotal > 0.0) ? stage1Global.histGlobal[static_cast<size_t>(k)] / histGlobalTotal : 0.0;
        fprintf(fpHist, "%d\t%.3e\t%.3e\t%.3e\t%.3e\n",
            k,
            stage1Global.histMask[static_cast<size_t>(k)],
            fracMask,
            stage1Global.histGlobal[static_cast<size_t>(k)],
            fracGlobal);
    }
    fclose(fpHist);

    if (skipMaskOverlap) {
        return;
    }

    std::vector<int32_t> selectedFactors;
    selectedFactors.reserve(static_cast<size_t>(K_));
    selectedFactors.push_back(focalK);
    if (histMaskTotal > 0.0) {
        for (int32_t k = 0; k < K_; ++k) {
            if (k == focalK) continue;
            if (stage1Global.histMask[static_cast<size_t>(k)] / histMaskTotal > minFactorFrac) {
                selectedFactors.push_back(k);
            }
        }
    }
    const size_t nSelected = selectedFactors.size();
    if (nSelected < 2) {
        notice("%s: No factors passed the minFactorFrac threshold", __func__);
        return;
    }

    std::string outPairwise = outPrefix + ".pairwise.tsv";
    FILE* fpPairwise = fopen(outPairwise.c_str(), "w");
    if (!fpPairwise) {
        error("%s: Cannot open output file %s", __func__, outPairwise.c_str());
    }
    fprintf(fpPairwise, "k1\tk2\tarea1_pix\tarea2_pix\tarea_ovlp_pix\tarea_ovlp_f1\tarea_ovlp_f2\tarea_jaccard\tmass1_in_ovlp\tmass2_in_ovlp\tmass_ovlp_f1\tmass_ovlp_f2\n");

    if (histMaskTotal <= 0.0 || nSelected < 2) {
        fclose(fpPairwise);
        const auto tDone = std::chrono::steady_clock::now();
        notice("%s: Wrote histogram to %s", __func__, outHist.c_str());
        notice("%s: Wrote empty pairwise summary to %s", __func__, outPairwise.c_str());
        notice("%s: timing(ms): stage1=%lld total=%lld n_selected=%zu focal_area=%llu",
            __func__,
            static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage1 - t0).count()),
            static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tDone - t0).count()),
            nSelected,
            static_cast<unsigned long long>(stage1Global.focalArea));
        if (stage1Global.outOfRange > 0) {
            warning("%s: Ignored %llu out-of-tile records", __func__, static_cast<unsigned long long>(stage1Global.outOfRange));
        }
        if (stage1Global.badFactor > 0) {
            warning("%s: Ignored %llu invalid factor entries", __func__, static_cast<unsigned long long>(stage1Global.badFactor));
        }
        if (stage1Global.collisions > 0) {
            warning("%s: Encountered %llu duplicate pixel records", __func__, static_cast<unsigned long long>(stage1Global.collisions));
        }
        return;
    }

    const size_t nPairs = nSelected * (nSelected - 1) / 2;
    std::vector<int32_t> factorToSelected(static_cast<size_t>(K_), -1);
    for (size_t s = 0; s < nSelected; ++s) {
        factorToSelected[static_cast<size_t>(selectedFactors[s])] = static_cast<int32_t>(s);
    }

    struct Stage3Accum {
        std::vector<uint64_t> maskArea;
        std::vector<uint64_t> areaIntersection;
        std::vector<double> mass1Intersection;
        std::vector<double> mass2Intersection;

        Stage3Accum(size_t nSel, size_t nPair)
            : maskArea(nSel, 0),
              areaIntersection(nPair, 0),
              mass1Intersection(nPair, 0.0),
              mass2Intersection(nPair, 0.0) {}
    };

    Stage3Accum stage3Global(nSelected, nPairs);

    auto processStage3Tile = [&](size_t bi, std::istream& in, Stage3Accum& accum) {
        const TileInfo& blk = blocks_[bi];
        SoftMaskTileData tileData;
        uint64_t ignoredOutOfRange = 0;
        uint64_t ignoredBadFactor = 0;
        loadSoftMaskTileData(blk, in, minPixelProb, true, true, true, tileData,
            ignoredOutOfRange, ignoredBadFactor, nullptr, nullptr);
        const size_t nPix = tileData.geom.W * tileData.geom.H;
        if (nPix == 0) return;

        std::vector<std::vector<std::pair<uint32_t, float>>> entries(nSelected);
        for (size_t s = 0; s < nSelected; ++s) {
            auto it = tileData.factorEntries.find(selectedFactors[s]);
            if (it != tileData.factorEntries.end()) {
                entries[s] = it->second;
            }
        }

        std::vector<std::vector<uint8_t>> builtMasks(nSelected);
        std::vector<const std::vector<uint8_t>*> maskPtrs(nSelected, nullptr);

        std::vector<float> dense;
        for (size_t s = 0; s < nSelected; ++s) {
            buildDenseFactorRaster(entries[s], nPix, dense);
            buildSoftMaskBinary(dense, tileData.seenLocal, tileData.geom.W, tileData.geom.H,
                radius, neighborhoodThreshold,
                SoftMaskThresholdConfig{false, false, 0.0, 0.0, morphologySteps},
                builtMasks[s]);
            const uint64_t keptArea = filterMaskByMinComponentArea4(
                builtMasks[s], tileData.geom.W, tileData.geom.H, minComponentArea);
            accum.maskArea[s] += keptArea;
            maskPtrs[s] = &builtMasks[s];
        }

        for (size_t idx = 0; idx < nPix; ++idx) {
            for (size_t i = 0; i < nSelected; ++i) {
                if (!(*maskPtrs[i])[idx]) continue;
                for (size_t j = i + 1; j < nSelected; ++j) {
                    if ((*maskPtrs[j])[idx]) {
                        accum.areaIntersection[pair_index_upper(i, j, nSelected)]++;
                    }
                }
            }
        }

        std::vector<double> selectedProb(nSelected, 0.0);
        for (const auto& stored : tileData.records) {
            const uint32_t localIdx = stored.localIdx;
            std::fill(selectedProb.begin(), selectedProb.end(), 0.0);
            const TopProbs& top = stored.rec;
            for (size_t i = 0; i < top.ks.size() && i < top.ps.size(); ++i) {
                const int32_t k = top.ks[i];
                if (k < 0 || k >= K_) continue;
                const double p = static_cast<double>(top.ps[i]);
                const int32_t selIdx = factorToSelected[static_cast<size_t>(k)];
                if (selIdx >= 0) {
                    selectedProb[static_cast<size_t>(selIdx)] += p;
                }
            }
            for (size_t i = 0; i < nSelected; ++i) {
                if (!(*maskPtrs[i])[localIdx]) continue;
                for (size_t j = i + 1; j < nSelected; ++j) {
                    if (!(*maskPtrs[j])[localIdx]) continue;
                    const size_t pidx = pair_index_upper(i, j, nSelected);
                    accum.mass1Intersection[pidx] += selectedProb[i];
                    accum.mass2Intersection[pidx] += selectedProb[j];
                }
            }
        }
    };

    {
        TileWorkScheduler scheduler(threads_, maxRamBytes_);
        std::mutex reduce;
        scheduler.run(blocks_.size(), "Mask overlap", [&](size_t i) {
            return estimateRasterBytes(blocks_[i], 32 + nSelected, (120 + 16 * k_));
        }, [&](size_t i, size_t) {
            auto stream = openSpatialInput();
            auto& in = *stream;
            Stage3Accum local(nSelected, nPairs);
            processStage3Tile(i, in, local);
            const std::lock_guard<std::mutex> lock(reduce);
            for (size_t i = 0; i < nSelected; ++i) {
                stage3Global.maskArea[i] += local.maskArea[i];
            }
            for (size_t i = 0; i < nPairs; ++i) {
                stage3Global.areaIntersection[i] += local.areaIntersection[i];
                stage3Global.mass1Intersection[i] += local.mass1Intersection[i];
                stage3Global.mass2Intersection[i] += local.mass2Intersection[i];
            }
        });
    }
    const auto tStage3 = std::chrono::steady_clock::now();

    auto safe_ratio = [](double num, double den) {
        return (den > 0.0) ? (num / den) : 0.0;
    };
    for (size_t i = 0; i < nSelected; ++i) {
        for (size_t j = i + 1; j < nSelected; ++j) {
            const size_t pidx = pair_index_upper(i, j, nSelected);
            const double area1 = static_cast<double>(stage3Global.maskArea[i]);
            const double area2 = static_cast<double>(stage3Global.maskArea[j]);
            const double areaI = static_cast<double>(stage3Global.areaIntersection[pidx]);
            const double areaJ = safe_ratio(areaI, area1 + area2 - areaI);
            const double mass1I = stage3Global.mass1Intersection[pidx];
            const double mass2I = stage3Global.mass2Intersection[pidx];
            const double totalMass1 = stage1Global.histGlobal[static_cast<size_t>(selectedFactors[i])];
            const double totalMass2 = stage1Global.histGlobal[static_cast<size_t>(selectedFactors[j])];
            fprintf(fpPairwise, "%d\t%d\t%llu\t%llu\t%llu\t%.3e\t%.3e\t%.3e\t%.3e\t%.3e\t%.3e\t%.3e\n",
                selectedFactors[i], selectedFactors[j],
                static_cast<unsigned long long>(stage3Global.maskArea[i]),
                static_cast<unsigned long long>(stage3Global.maskArea[j]),
                static_cast<unsigned long long>(stage3Global.areaIntersection[pidx]),
                safe_ratio(areaI, area1), safe_ratio(areaI, area2), areaJ,
                mass1I, mass2I,
                safe_ratio(mass1I, totalMass1),
                safe_ratio(mass2I, totalMass2));
        }
    }
    fclose(fpPairwise);

    const auto tDone = std::chrono::steady_clock::now();
    notice("%s: Wrote histogram to %s", __func__, outHist.c_str());
    notice("%s: Wrote pairwise mask summary to %s", __func__, outPairwise.c_str());
    notice("%s: timing(ms): stage1=%lld stage3=%lld total=%lld n_selected=%zu focal_area=%llu",
        __func__,
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage1 - t0).count()),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage3 - tStage1).count()),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tDone - t0).count()),
        nSelected,
        static_cast<unsigned long long>(stage3Global.maskArea[0]));
    if (stage1Global.outOfRange > 0) {
        warning("%s: Ignored %llu out-of-tile records",
            __func__, static_cast<unsigned long long>(stage1Global.outOfRange));
    }
    if (stage1Global.badFactor > 0) {
        warning("%s: Ignored %llu invalid factor entries",
            __func__, static_cast<unsigned long long>(stage1Global.badFactor));
    }
    if (stage1Global.collisions > 0) {
        warning("%s: Encountered %llu duplicate pixel records",
            __func__, static_cast<unsigned long long>(stage1Global.collisions));
    }
}

void TileOperator::softFactorMask(const std::string& outPrefix,
    int32_t radius, double neighborhoodThreshold,
    float minPixelProb, const std::vector<int32_t>& morphologySteps,
    double minTileFactorMass, uint32_t minComponentArea, uint32_t minHoleArea,
    double simplifyTolerance, bool skipBoundaries,
    const std::string& templateGeoJSON, const std::string& templateOutPrefix) {
    requireNoFeatureIndex(__func__);
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    if (coord_dim_ != 2 || (mode_ & 0x8) != 0) {
        error("%s: Only 2D regular tiles are supported", __func__);
    }
    if (isTextInput() && !canSeekTextInput()) {
        error("%s: This operation requires seekable input", __func__);
    }
    if (K_ <= 0) {
        error("%s: K must be known and positive", __func__);
    }
    if (radius < 0) {
        error("%s: radius must be >= 0", __func__);
    }
    if (neighborhoodThreshold < 0.0 || neighborhoodThreshold > 1.0) {
        error("%s: neighborhoodThreshold must be in [0,1]", __func__);
    }
    if (minPixelProb < 0.0f) {
        error("%s: minPixelProb must be >= 0", __func__);
    }
    if (minTileFactorMass < 0.0) {
        error("%s: minTileFactorMass must be >= 0", __func__);
    }
    if (simplifyTolerance < 0.0) {
        error("%s: simplifyTolerance must be >= 0", __func__);
    }
    for (int32_t step : morphologySteps) {
        if (step == 0 || (std::abs(step) % 2) == 0) {
            error("%s: morphology steps must be non-zero odd integers", __func__);
        }
    }

    struct StageAccum {
        std::vector<uint64_t> tileCount;
        uint64_t outOfRange = 0;
        uint64_t badFactor = 0;
        uint64_t collisions = 0;

        explicit StageAccum(int32_t K)
            : tileCount(static_cast<size_t>(K), 0) {}
    };

    const uint32_t INVALID = std::numeric_limits<uint32_t>::max();
    const auto t0 = std::chrono::steady_clock::now();
    MaskPathStore pathStore(tempDir_);
    std::vector<SoftMaskTileResult> perTile(blocks_.size());
    StageAccum globalAccum(K_);


    const bool withHalo = analysisBlockWidth_ > 0;
    int64_t halo = std::max<int64_t>(1, radius);
    for (const auto step : morphologySteps) halo += std::abs(static_cast<int64_t>(step)) / 2;
    const int64_t haloWidth = analysisBlockWidth_ + 2 * halo;
    if (withHalo && (haloWidth > 65535 || haloWidth * haloWidth > maxRamBytes_ / 48)) {
        error("Soft-mask halo exceeds the raster memory budget");
    }

    auto processTile = [&](size_t bi, std::istream& in, StageAccum& accum) {
        const TileInfo& blk = blocks_[bi];
        SoftMaskTileResult tileOut;
        initTileGeom(blk, tileOut.geom);
        const size_t nPix = tileOut.geom.W * tileOut.geom.H;
        if (nPix == 0) {
            perTile[bi] = std::move(tileOut);
            return;
        }

        SoftMaskTileData tileData;
        if (withHalo) {
            tileData.geom = analysisHalo(tileOut.geom, halo);
            tileData.seenLocal.assign(tileData.geom.W * tileData.geom.H, 0);
            visitAnalysisHalo(tileData.geom, in, [&](uint32_t pixel, const TopProbs& values) {
                tileData.seenLocal[pixel] = 1;
                for (size_t i = 0; i < values.ks.size(); ++i) {
                    const auto factor = values.ks[i];
                    const auto probability = values.ps[i];
                    if (factor < 0 || factor >= K_ || probability < minPixelProb) continue;
                    tileData.factorEntries[factor].emplace_back(pixel, probability);
                    tileData.factorMass[factor] += probability;
                }
            });
        } else {
            loadSoftMaskTileData(blk, in, minPixelProb, false, true, true, tileData,
                accum.outOfRange, accum.badFactor, &accum.collisions, nullptr);
        }

        std::vector<int32_t> factorsToProcess;
        factorsToProcess.reserve(tileData.factorMass.size());
        for (const auto& kv : tileData.factorMass) {
            if (kv.second >= minTileFactorMass) {
                factorsToProcess.push_back(kv.first);
                accum.tileCount[static_cast<size_t>(kv.first)] += 1;
            }
        }
        std::sort(factorsToProcess.begin(), factorsToProcess.end());
        if (factorsToProcess.empty()) {
            perTile[bi] = std::move(tileOut);
            return;
        }

        std::vector<float> dense;
        std::vector<uint8_t> mask;
        const SoftMaskThresholdConfig maskConfig{true, true, 0.0, 1.0, morphologySteps};

        for (int32_t factor : factorsToProcess) {
            auto it = tileData.factorEntries.find(factor);
            if (it == tileData.factorEntries.end()) {
                continue;
            }
            const auto& window = tileData.geom;
            buildDenseFactorRaster(it->second, window.W * window.H, dense);
            buildSoftMaskBinary(dense, tileData.seenLocal, window.W, window.H,
                radius, neighborhoodThreshold, maskConfig, mask);
            if (withHalo) {
                for (size_t y = 0; y < tileOut.geom.H; ++y) {
                    const size_t from = (y + halo) * window.W + halo;
                    const size_t to = y * tileOut.geom.W;
                    std::copy_n(mask.begin() + from, tileOut.geom.W, mask.begin() + to);
                    std::copy_n(dense.begin() + from, tileOut.geom.W, dense.begin() + to);
                }
                mask.resize(nPix);
                dense.resize(nPix);
            }
            BinaryMaskCCL ccl = buildBinaryMaskCCL4(mask, dense, tileOut.geom.W, tileOut.geom.H,
                withHalo ? 0.0 : static_cast<double>(minComponentArea));
            if (ccl.ncomp == 0 || ccl.keptArea == 0) continue;

            SoftMaskTileFactorResult factorOut;
            factorOut.factor = factor;
            if (!withHalo) factorOut.maskArea = ccl.keptArea;
            std::vector<uint32_t> borderRemap(ccl.ncomp, INVALID);
            std::vector<uint32_t> borderCidOrder;
            if (!skipBoundaries) {
                factorOut.borderPolys.resize(ccl.ncomp);
            }
            for (uint32_t cid = 0; cid < ccl.ncomp; ++cid) {
                if (ccl.compTouchesBorder[cid]) {
                    borderRemap[cid] = static_cast<uint32_t>(factorOut.borderCompAreas.size());
                    borderCidOrder.push_back(cid);
                    factorOut.borderCompAreas.push_back(ccl.compArea[cid]);
                    if (withHalo) factorOut.borderCompMass.push_back(ccl.compMass[cid]);
                } else {
                    if (withHalo && ccl.compMass[cid] < minComponentArea) continue;
                    factorOut.interiorCompAreas.push_back(ccl.compArea[cid]);
                    if (withHalo) factorOut.maskArea += ccl.compArea[cid];
                }
                if (!skipBoundaries) {
                    Clipper2Lib::Paths64 polys;
                    if (ccl.compTouchesBorder[cid]) {
                        polys = normalizeMaskPolygons(buildMaskComponentRuns(ccl, cid, tileOut.geom));
                        factorOut.borderPolys[static_cast<size_t>(cid)] = pathStore.append<PolygonFragment>(polys);
                    } else { // Internal: finalize (normalize + simplify)
                        polys = buildMaskComponentPolygons(ccl, cid, tileOut.geom, minHoleArea, simplifyTolerance);
                        if (!polys.empty()) {
                            factorOut.interiorPolys.push_back(pathStore.append<PolygonFragment>(polys));
                        }
                    }
                }
            }
            if (factorOut.interiorCompAreas.empty() && factorOut.borderCompAreas.empty()) continue;

            factorOut.leftCid.assign(ccl.leftCid.size(), INVALID);
            factorOut.rightCid.assign(ccl.rightCid.size(), INVALID);
            factorOut.topCid.assign(ccl.topCid.size(), INVALID);
            factorOut.bottomCid.assign(ccl.bottomCid.size(), INVALID);
            for (size_t i = 0; i < ccl.leftCid.size(); ++i) {
                const uint32_t cid = ccl.leftCid[i];
                if (cid != INVALID && cid < borderRemap.size()) factorOut.leftCid[i] = borderRemap[cid];
            }
            for (size_t i = 0; i < ccl.rightCid.size(); ++i) {
                const uint32_t cid = ccl.rightCid[i];
                if (cid != INVALID && cid < borderRemap.size()) factorOut.rightCid[i] = borderRemap[cid];
            }
            for (size_t i = 0; i < ccl.topCid.size(); ++i) {
                const uint32_t cid = ccl.topCid[i];
                if (cid != INVALID && cid < borderRemap.size()) factorOut.topCid[i] = borderRemap[cid];
            }
            for (size_t i = 0; i < ccl.bottomCid.size(); ++i) {
                const uint32_t cid = ccl.bottomCid[i];
                if (cid != INVALID && cid < borderRemap.size()) factorOut.bottomCid[i] = borderRemap[cid];
            }

            if (!skipBoundaries && !factorOut.borderCompAreas.empty()) {
                std::vector<PolygonFragment> compactBorderPolys(factorOut.borderCompAreas.size());
                for (size_t i = 0; i < borderCidOrder.size(); ++i) {
                    compactBorderPolys[i] = std::move(factorOut.borderPolys[borderCidOrder[i]]);
                }
                factorOut.borderPolys.swap(compactBorderPolys);
            } else {
                factorOut.borderPolys.clear();
            }

            tileOut.factorToIndex[factor] = tileOut.factors.size();
            tileOut.factors.push_back(std::move(factorOut));
        }

        perTile[bi] = std::move(tileOut);
    };

    {
        TileWorkScheduler scheduler(threads_, maxRamBytes_);
        std::mutex reduce;
        scheduler.run(blocks_.size(), "Soft factor mask", [&](size_t i) {
            if (!withHalo) return estimateRasterBytes(blocks_[i], 48, 32 + 16 * k_);
            return tile_memory_bytes(haloWidth * static_cast<long double>(haloWidth) * (48 + 16L * k_));
        }, [&](size_t i, size_t) {
            auto stream = openSpatialInput();
            auto& in = *stream;
            StageAccum local(K_);
            processTile(i, in, local);
            const std::lock_guard<std::mutex> lock(reduce);
            for (size_t k = 0; k < globalAccum.tileCount.size(); ++k) {
                globalAccum.tileCount[k] += local.tileCount[k];
            }
            globalAccum.outOfRange += local.outOfRange;
            globalAccum.badFactor += local.badFactor;
            globalAccum.collisions += local.collisions;
        });
    }
    const auto tStage1 = std::chrono::steady_clock::now();

    std::vector<std::vector<PolygonFragment>> finalPathsByFactor(static_cast<size_t>(K_));
    std::vector<uint64_t> finalArea(static_cast<size_t>(K_), 0);
    std::vector<uint64_t> finalComponents(static_cast<size_t>(K_), 0);
    std::vector<std::unordered_map<uint64_t, uint64_t>> componentHist(static_cast<size_t>(K_));

    for (size_t ti = 0; ti < perTile.size(); ++ti) {
        const SoftMaskTileResult& tile = perTile[ti];
        for (size_t fi = 0; fi < tile.factors.size(); ++fi) {
            const SoftMaskTileFactorResult& factorRes = tile.factors[fi];
            finalArea[static_cast<size_t>(factorRes.factor)] += factorRes.maskArea;
            for (uint32_t area : factorRes.interiorCompAreas) {
                finalComponents[static_cast<size_t>(factorRes.factor)] += 1;
                componentHist[static_cast<size_t>(factorRes.factor)][static_cast<uint64_t>(area)] += 1;
            }
            if (!skipBoundaries) {
                auto& fragments = finalPathsByFactor[static_cast<size_t>(factorRes.factor)];
                fragments.insert(fragments.end(), factorRes.interiorPolys.begin(), factorRes.interiorPolys.end());
            }
        }
    }

    const BorderMergeResult borderMerge = mergeSoftMaskTileBorders(perTile, INVALID);
    for (size_t root = 0; root < borderMerge.rootFactor.size(); ++root) {
        const int32_t factor = borderMerge.rootFactor[root];
        if (factor < 0 || borderMerge.rootArea[root] == 0) continue;
        if (withHalo) {
            if (borderMerge.rootMass[root] < minComponentArea) continue;
            finalArea[static_cast<size_t>(factor)] += borderMerge.rootArea[root];
        }
        finalComponents[static_cast<size_t>(factor)] += 1;
        componentHist[static_cast<size_t>(factor)][borderMerge.rootArea[root]] += 1;
        if (skipBoundaries || borderMerge.rootMembers[root].empty()) continue;
        Clipper2Lib::Paths64 rootPaths;
        for (const BorderComponentRef& ref : borderMerge.rootMembers[root]) {
            const auto& factorRes = perTile[ref.tileIdx].factors[ref.factorIdx];
            if (ref.localCid >= factorRes.borderPolys.size()) {
                continue;
            }
            pathStore.read(factorRes.borderPolys[ref.localCid], rootPaths);
        }
        Clipper2Lib::Paths64 merged = cleanupMaskPolygons(rootPaths, minHoleArea, simplifyTolerance);
        if (merged.empty()) continue;
        finalPathsByFactor[static_cast<size_t>(factor)].push_back(pathStore.append<PolygonFragment>(merged));
    }
    const auto tStage2 = std::chrono::steady_clock::now();

    std::string outHist = outPrefix + ".factor_summary.tsv";
    write_factor_mask_info(outHist, globalAccum.tileCount, finalArea, finalComponents);
    std::string outCompHist = outPrefix + ".component_hist.tsv";
    write_factor_mask_component_histogram(outCompHist, componentHist);

    std::string outGeoJSON = outPrefix + ".geojson";
    if (!skipBoundaries) {
        TemplateGeoJSON templateGeoJSONData;
        const bool writeTemplateJSON = !templateGeoJSON.empty();
        const std::string factorOutPrefix = templateOutPrefix.empty() ? outPrefix : templateOutPrefix;
        if (writeTemplateJSON) {
            templateGeoJSONData = load_template_json(templateGeoJSON);
        }
        std::ofstream geojsonOut(outGeoJSON);
        if (!geojsonOut) error("%s: Cannot open output file %s", __func__, outGeoJSON.c_str());
        geojsonOut << "{\"type\":\"FeatureCollection\",\"features\":[";
        bool first = true;
        for (int32_t k = 0; k < K_; ++k) {
            const auto& fragments = finalPathsByFactor[static_cast<size_t>(k)];
            if (fragments.empty()) continue;
            Clipper2Lib::Paths64 paths;
            uint64_t bytes = 0;
            for (const auto& frag : fragments) bytes = tile_memory_add(bytes, frag.bytes);
            if (maxRamBytes_ && bytes > maxRamBytes_ / 4) {
                warning("Factor masks: polygon assembly for factor %d may exceed the RAM target", k);
            }
            for (const auto& frag : fragments) pathStore.read(frag, paths);
            Clipper2Lib::Paths64 factorPaths = normalizeMaskPolygons(paths);
            if (factorPaths.empty()) continue;
            nlohmann::json feature;
            feature["type"] = "Feature";
            feature["properties"] = {
                {"Factor", k},
                {"n_tiles", globalAccum.tileCount[static_cast<size_t>(k)]},
                {"mask_area_pix", finalArea[static_cast<size_t>(k)]},
                {"n_components", finalComponents[static_cast<size_t>(k)]}
            };
            feature["geometry"] = maskPathsToMultiPolygonGeoJSON(factorPaths);
            if (writeTemplateJSON) {
                const std::string outFactor = factorOutPrefix + ".k" + std::to_string(k) + ".geojson";
                write_factor_template_geojson(outFactor, templateGeoJSONData, k, feature);
            }
            if (!first) geojsonOut << ',';
            first = false;
            geojsonOut << feature.dump();
        }
        geojsonOut << "]}\n";
        geojsonOut.close();
        if (!geojsonOut) error("%s: Cannot write %s", __func__, outGeoJSON.c_str());
    }

    const auto tDone = std::chrono::steady_clock::now();
    notice("%s: Wrote factor histogram to %s", __func__, outHist.c_str());
    notice("%s: Wrote component size histogram to %s", __func__, outCompHist.c_str());
    if (!skipBoundaries) {
        notice("%s: Wrote soft-mask GeoJSON to %s", __func__, outGeoJSON.c_str());
    }
    notice("%s: timing(ms): stage1=%lld stage2=%lld total=%lld",
        __func__,
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage1 - t0).count()),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage2 - tStage1).count()),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tDone - t0).count()));
    if (globalAccum.outOfRange > 0) {
        warning("%s: Ignored %llu out-of-tile records",
            __func__, static_cast<unsigned long long>(globalAccum.outOfRange));
    }
    if (globalAccum.badFactor > 0) {
        warning("%s: Ignored %llu invalid factor entries",
            __func__, static_cast<unsigned long long>(globalAccum.badFactor));
    }
    if (globalAccum.collisions > 0) {
        warning("%s: Encountered %llu duplicate pixel records",
            __func__, static_cast<unsigned long long>(globalAccum.collisions));
    }
}

void TileOperator::softMaskComposition(const std::string& outPrefix,
    const std::string& maskGeoJSON, const std::vector<int32_t>& focalFactors,
    bool skipGlobalHistogram) {
    requireNoFeatureIndex(__func__);
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    if (coord_dim_ != 2 || (mode_ & 0x8) != 0) {
        error("%s: Only 2D regular tiles are supported", __func__);
    }
    if (isTextInput() && !canSeekTextInput()) {
        error("%s: This operation requires seekable input", __func__);
    }
    if (K_ <= 0) {
        error("%s: K must be known and positive", __func__);
    }
    if (maskGeoJSON.empty()) {
        error("%s: maskGeoJSON must not be empty", __func__);
    }

    std::vector<uint8_t> selectedFocal(static_cast<size_t>(K_), focalFactors.empty() ? 1u : 0u);
    if (!focalFactors.empty()) {
        for (int32_t focalK : focalFactors) {
            if (focalK < 0 || focalK >= K_) {
                error("%s: focal factor %d out of range [0, %d)", __func__, focalK, K_);
            }
            if (selectedFocal[static_cast<size_t>(focalK)]) {
                warning("%s: Ignoring duplicated focal factor id %d", __func__, focalK);
                continue;
            }
            selectedFocal[static_cast<size_t>(focalK)] = 1;
        }
    }

    std::vector<uint8_t> foundFocal(static_cast<size_t>(K_), 0);
    std::vector<FocalMaskRegion> masks = load_focal_mask_regions(
        maskGeoJSON, formatInfo_.tileSize, selectedFocal, &foundFocal);
    if (masks.empty()) {
        if (skipGlobalHistogram) {
            warning("%s: No focal masks selected from %s and global histogram is skipped; output will contain only the header",
                __func__, maskGeoJSON.c_str());
        } else {
            warning("%s: No focal masks selected from %s; output will contain only the global histogram",
                __func__, maskGeoJSON.c_str());
        }
    }
    size_t nMasks = masks.size();
    if (!focalFactors.empty()) {
        for (int32_t focalK = 0; focalK < K_; ++focalK) {
            if (selectedFocal[static_cast<size_t>(focalK)] && !foundFocal[static_cast<size_t>(focalK)]) {
                warning("%s: Requested focal factor %d was not found in %s",
                    __func__, focalK, maskGeoJSON.c_str());
            }
        }
    }

    std::unordered_map<TileKey, std::vector<size_t>, TileKeyHash> masksByTile;
    for (size_t mi = 0; mi < nMasks; ++mi) {
        for (const auto& kv : masks[mi].region.tile_bins) {
            masksByTile[kv.first].push_back(mi);
        }
    }

    struct TileMaskCandidate {
        size_t maskIdx = 0;
        RegionTileState state = RegionTileState::Outside;
    };

    std::vector<std::vector<std::pair<TileKey, RegionTileState>>> statesByMask(nMasks);
    if (!masks.empty()) {
        if (threads_ > 1 && nMasks > 1) { // parallelize over masks
            tbb::global_control global_limit(tbb::global_control::max_allowed_parallelism, static_cast<size_t>(threads_));
            tbb::parallel_for(tbb::blocked_range<size_t>(0, nMasks),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t mi = range.begin(); mi < range.end(); ++mi) {
                        auto& out = statesByMask[mi];
                        out.reserve(masks[mi].region.tile_bins.size());
                        for (const auto& kv : masks[mi].region.tile_bins) {
                            out.push_back({kv.first, masks[mi].region.classifyTile(kv.first)});
                        }
                    }
                });
        } else {
            for (size_t mi = 0; mi < nMasks; ++mi) {
                auto& out = statesByMask[mi];
                out.reserve(masks[mi].region.tile_bins.size());
                for (const auto& kv : masks[mi].region.tile_bins) {
                    out.push_back({kv.first, masks[mi].region.classifyTile(kv.first)});
                }
            }
        }
    }

    std::unordered_map<TileKey, std::vector<TileMaskCandidate>, TileKeyHash> tileCandidates;
    tileCandidates.reserve(masksByTile.size());
    for (const auto& kv : masksByTile) {
        tileCandidates.emplace(kv.first, std::vector<TileMaskCandidate>{});
    }
    for (size_t mi = 0; mi < statesByMask.size(); ++mi) {
        for (const auto& entry : statesByMask[mi]) {
            if (entry.second == RegionTileState::Outside) {
                continue;
            }
            auto it = tileCandidates.find(entry.first);
            if (it == tileCandidates.end()) {
                continue;
            }
            it->second.push_back(TileMaskCandidate{mi, entry.second});
        }
    }

    if (analysisRasterBounds_) {
        tileCandidates.clear();
        for (const auto& block : blocks_) {
            auto& candidates = tileCandidates[{block.idx.row, block.idx.col}];
            for (size_t i = 0; i < masks.size(); ++i) {
                const auto& bounds = masks[i].region.bbox_f;
                if (block.idx.xmax >= bounds.xmin && block.idx.xmin <= bounds.xmax &&
                    block.idx.ymax >= bounds.ymin && block.idx.ymin <= bounds.ymax) {
                    candidates.push_back({i, RegionTileState::Partial});
                }
            }
        }
    }

    std::vector<size_t> blocksToProcess;
    blocksToProcess.reserve(blocks_.size());
    for (size_t bi = 0; bi < blocks_.size(); ++bi) {
        if (!skipGlobalHistogram) {
            blocksToProcess.push_back(bi);
            continue;
        }
        const TileInfo& blk = blocks_[bi];
        const auto it = tileCandidates.find(TileKey{blk.idx.row, blk.idx.col});
        if (it != tileCandidates.end() && !it->second.empty()) {
            blocksToProcess.push_back(bi);
        }
    }

    struct StageAccum {
        std::vector<double> globalHist;
        std::vector<double> maskHist;
        std::vector<double> maskTotal;
        uint64_t outOfRange = 0;
        uint64_t badFactor = 0;
        uint64_t collisions = 0;

        StageAccum(int32_t K, size_t nMasks)
            : globalHist(static_cast<size_t>(K), 0.0),
              maskHist(static_cast<size_t>(K) * nMasks, 0.0),
              maskTotal(nMasks, 0.0) {}
    };

    const double pixelResolution = static_cast<double>(
        getRasterPixelResolution() > 0.0f ? getRasterPixelResolution() : 1.0f);
    const auto t0 = std::chrono::steady_clock::now();
    StageAccum globalAccum(K_, nMasks);


    auto accumulateRecord = [&](StageAccum& accum, size_t maskIdx, const TopProbs& rec) {
        const size_t base = maskIdx * static_cast<size_t>(K_);
        for (size_t i = 0; i < rec.ks.size() && i < rec.ps.size(); ++i) {
            const int32_t k = rec.ks[i];
            if (k < 0 || k >= K_) {
                continue;
            }
            const double p = static_cast<double>(rec.ps[i]);
            accum.maskHist[base + static_cast<size_t>(k)] += p;
            accum.maskTotal[maskIdx] += p;
        }
    };

    auto processTile = [&](size_t bi, std::istream& in, StageAccum& accum) {
        const TileInfo& blk = blocks_[bi];
        const TileKey tileKey{blk.idx.row, blk.idx.col};
        const auto candIt = tileCandidates.find(tileKey);
        if (candIt == tileCandidates.end() || candIt->second.empty()) {
            if (skipGlobalHistogram) {
                return;
            }
            SoftMaskTileData tileData;
            loadSoftMaskTileData(blk, in, 0.0f, false, false, false, tileData,
                accum.outOfRange, accum.badFactor, &accum.collisions, &accum.globalHist);
            return;
        }

        SoftMaskTileData tileData;
        std::vector<double>* histGlobal = skipGlobalHistogram ? nullptr : &accum.globalHist;
        loadSoftMaskTileData(blk, in, 0.0f, true, false, false, tileData,
            accum.outOfRange, accum.badFactor, &accum.collisions, histGlobal);
        if (tileData.records.empty()) {
            return;
        }

        std::vector<size_t> insideMasks;
        std::vector<size_t> partialMasks;
        insideMasks.reserve(candIt->second.size());
        partialMasks.reserve(candIt->second.size());
        for (const TileMaskCandidate& candidate : candIt->second) {
            switch (candidate.state) {
                case RegionTileState::Inside:
                    insideMasks.push_back(candidate.maskIdx);
                    break;
                case RegionTileState::Partial:
                    partialMasks.push_back(candidate.maskIdx);
                    break;
                case RegionTileState::Outside:
                    break;
            }
        }
        if (insideMasks.empty() && partialMasks.empty()) {
            return;
        }

        const size_t maskCount = insideMasks.size() + partialMasks.size();
        const auto reduceMask = [&](size_t mi) {
            const bool inside = mi < insideMasks.size();
            const size_t maskIdx = inside ? insideMasks[mi] : partialMasks[mi - insideMasks.size()];
            for (const SoftMaskSparseRec& stored : tileData.records) {
                if (!inside) {
                    const size_t y = stored.localIdx / tileData.geom.W;
                    const size_t x = stored.localIdx % tileData.geom.W;
                    const float px = (tileData.geom.pixX0 + static_cast<double>(x) + 0.5) * pixelResolution;
                    const float py = (tileData.geom.pixY0 + static_cast<double>(y) + 0.5) * pixelResolution;
                    if (!masks[maskIdx].region.containsPoint(px, py, analysisRasterBounds_ ? nullptr : &tileData.geom.key)) continue;
                }
                accumulateRecord(accum, maskIdx, stored.rec);
            }
        };
        if (threads_ > 1 && maskCount > 1 && tileData.records.size() >= 16384) {
            tbb::parallel_for(size_t{0}, maskCount, reduceMask);
        } else {
            for (size_t mi = 0; mi < maskCount; ++mi) reduceMask(mi);
        }
    };

    {
        TileWorkScheduler scheduler(threads_, maxRamBytes_);
        std::mutex reduce;
        scheduler.run(blocksToProcess.size(), "Mask composition", [&](size_t i) {
            return estimateRasterBytes(blocks_[blocksToProcess[i]], 4, (120 + 16 * k_)) + tile_memory_bytes(8.L * K_ * nMasks);
        }, [&](size_t i, size_t) {
            auto stream = openSpatialInput();
            auto& in = *stream;
            StageAccum local(K_, nMasks);
            processTile(blocksToProcess[i], in, local);
            const std::lock_guard<std::mutex> lock(reduce);
            for (size_t i = 0; i < globalAccum.globalHist.size(); ++i) {
                globalAccum.globalHist[i] += local.globalHist[i];
            }
            for (size_t i = 0; i < globalAccum.maskHist.size(); ++i) {
                globalAccum.maskHist[i] += local.maskHist[i];
            }
            for (size_t i = 0; i < globalAccum.maskTotal.size(); ++i) {
                globalAccum.maskTotal[i] += local.maskTotal[i];
            }
            globalAccum.outOfRange += local.outOfRange;
            globalAccum.badFactor += local.badFactor;
            globalAccum.collisions += local.collisions;
        });
    }

    const double globalTotal = skipGlobalHistogram ? 0.0 : std::accumulate(
        globalAccum.globalHist.begin(), globalAccum.globalHist.end(), 0.0);
    const std::string outFile = outPrefix + ".mask_composition.tsv";
    FILE* fp = fopen(outFile.c_str(), "w");
    if (!fp) {
        error("%s: Cannot open output file %s", __func__, outFile.c_str());
    }
    fprintf(fp, "k_focal\tk\tmass\tfrac\n");
    for (size_t mi = 0; mi < nMasks; ++mi) {
        const size_t base = mi * static_cast<size_t>(K_);
        const double denom = globalAccum.maskTotal[mi];
        for (int32_t k = 0; k < K_; ++k) {
            const double mass = globalAccum.maskHist[base + static_cast<size_t>(k)];
            const double frac = (denom > 0.0) ? (mass / denom) : 0.0;
            fprintf(fp, "%d\t%d\t%.4e\t%.4e\n", masks[mi].focalK, k, mass, frac);
        }
    }
    if (!skipGlobalHistogram) {
        for (int32_t k = 0; k < K_; ++k) {
            const double mass = globalAccum.globalHist[static_cast<size_t>(k)];
            const double frac = (globalTotal > 0.0) ? (mass / globalTotal) : 0.0;
            fprintf(fp, "%d\t%d\t%.4e\t%.4e\n", -1, k, mass, frac);
        }
    }
    fclose(fp);

    const auto tDone = std::chrono::steady_clock::now();
    notice("%s: Wrote mask-composition histogram to %s", __func__, outFile.c_str());
    notice("%s: timing(ms): total=%lld",
        __func__,
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tDone - t0).count()));
    if (globalAccum.outOfRange > 0) {
        warning("%s: Ignored %llu out-of-tile records",
            __func__, static_cast<unsigned long long>(globalAccum.outOfRange));
    }
    if (globalAccum.badFactor > 0) {
        warning("%s: Ignored %llu invalid factor entries",
            __func__, static_cast<unsigned long long>(globalAccum.badFactor));
    }
    if (globalAccum.collisions > 0) {
        warning("%s: Encountered %llu duplicate pixel records",
            __func__, static_cast<unsigned long long>(globalAccum.collisions));
    }
}

void TileOperator::hardFactorMask(const std::string& outPrefix, uint32_t minComponentSize, bool skipBoundaries, const std::string& templateGeoJSON, const std::string& templateOutPrefix) {
    requireNoFeatureIndex(__func__);
    if (blocks_.empty()) {
        warning("%s: No tiles to process", __func__);
        return;
    }
    if (!regular_labeled_raster_ || coord_dim_ != 2) {
        error("%s only supports raster 2D data with regular tiles", __func__);
    }
    if (K_ <= 0 || K_ > 255) {
        error("%s: K must be in [1, 255], got %d", __func__, K_);
    }
    const int32_t K = K_;
    const uint8_t BG = static_cast<uint8_t>(K);
    const uint32_t INVALID = std::numeric_limits<uint32_t>::max();
    const auto t0 = std::chrono::steady_clock::now();

    struct StageAccum {
        std::vector<uint64_t> tileCount;
        uint64_t outOfRange = 0;
        uint64_t badLabel = 0;

        explicit StageAccum(int32_t K_) : tileCount(static_cast<size_t>(K_), 0) {}
    };

    MaskPathStore pathStore(tempDir_);
    TileOutputScratch cclScratch(tempDir_);
    std::vector<TileCCL> perTile(blocks_.size());
    StageAccum globalAccum(K_);


    auto processTile = [&](size_t bi, std::istream& in, StageAccum& accum) {
        DenseTile dense;
        loadDenseTile(blocks_[bi], in, dense, BG, accum.outOfRange, accum.badLabel);
        perTile[bi] = tileLocalCCL(dense, BG, nullptr, !skipBoundaries,
            maxRamBytes_ && !skipBoundaries ? cclScratch.path(bi, 0) : std::filesystem::path{});
        std::vector<uint8_t> seen(static_cast<size_t>(K), 0);
        for (uint8_t lbl : dense.lab) {
            if (lbl < BG) seen[static_cast<size_t>(lbl)] = 1;
        }
        for (size_t k = 0; k < seen.size(); ++k) {
            accum.tileCount[k] += static_cast<uint64_t>(seen[k]);
        }
    };

    {
        TileWorkScheduler scheduler(threads_, maxRamBytes_);
        std::mutex reduce;
        scheduler.run(blocks_.size(), "Hard factor mask", [&](size_t i) {
            return estimateRasterBytes(blocks_[i], 48, usesRasterResolutionOverride() ? 192 : 0);
        }, [&](size_t i, size_t) {
            auto stream = openSpatialInput();
            auto& in = *stream;
            StageAccum local(K_);
            processTile(i, in, local);
            const std::lock_guard<std::mutex> lock(reduce);
            for (size_t k = 0; k < globalAccum.tileCount.size(); ++k) {
                globalAccum.tileCount[k] += local.tileCount[k];
            }
            globalAccum.outOfRange += local.outOfRange;
            globalAccum.badLabel += local.badLabel;
        });
    }
    const auto tStage1 = std::chrono::steady_clock::now();

    std::vector<std::vector<PolygonFragment>> finalPathsByFactor(static_cast<size_t>(K));
    std::vector<uint64_t> finalArea(static_cast<size_t>(K), 0);
    std::vector<uint64_t> finalComponents(static_cast<size_t>(K), 0);
    std::vector<std::unordered_map<uint64_t, uint64_t>> componentHist(static_cast<size_t>(K));
    std::vector<SoftMaskTileResult> borderTiles(blocks_.size());

    for (size_t ti = 0; ti < perTile.size(); ++ti) {
        TileCCL& t = perTile[ti];
        if (t.ncomp == 0) continue;
        TileGeom geom;
        initTileGeom(blocks_[ti], geom);

        const BorderRemapInfo remapInfo = remapTileToBorderComponents(t, INVALID);
        SoftMaskTileResult tileOut;
        tileOut.geom = geom;
        std::vector<uint32_t> newCidToOld(t.ncomp, INVALID);
        for (uint32_t oldCid = 0; oldCid < remapInfo.remap.size(); ++oldCid) {
            const uint8_t lbl = remapInfo.oldCompLabel[oldCid];
            const uint64_t size = static_cast<uint64_t>(remapInfo.oldCompSize[oldCid]);
            if (lbl >= BG || size == 0) continue;
            const uint32_t newCid = remapInfo.remap[oldCid];
            if (newCid == INVALID) {
                if (size < static_cast<uint64_t>(minComponentSize)) continue;
                finalArea[static_cast<size_t>(lbl)] += size;
                finalComponents[static_cast<size_t>(lbl)] += 1;
                componentHist[static_cast<size_t>(lbl)][size] += 1;
                if (!skipBoundaries && oldCid < remapInfo.oldCompBox.size()) {
                    Clipper2Lib::Paths64 oldPolys = buildLabelComponentPolygons(
                        t.pixelCid, geom.W, oldCid, remapInfo.oldCompBox[oldCid], geom, 0, 0.0);
                    if (!oldPolys.empty()) {
                    finalPathsByFactor[static_cast<size_t>(lbl)].push_back(pathStore.append<PolygonFragment>(oldPolys));
                    }
                }
            } else if (newCid < newCidToOld.size()) {
                newCidToOld[newCid] = oldCid;
            }
        }

        std::vector<uint32_t> newCidToFactorLocal(t.ncomp, INVALID);
        std::vector<int32_t> newCidToFactorIndex(t.ncomp, -1);
        for (uint32_t cid = 0; cid < t.ncomp; ++cid) {
            const uint8_t lbl = t.compLabel[cid];
            if (lbl >= BG) continue;
            auto it = tileOut.factorToIndex.find(static_cast<int32_t>(lbl));
            size_t fi = 0;
            if (it == tileOut.factorToIndex.end()) {
                fi = tileOut.factors.size();
                tileOut.factorToIndex[static_cast<int32_t>(lbl)] = fi;
                tileOut.factors.push_back(SoftMaskTileFactorResult{});
                tileOut.factors.back().factor = static_cast<int32_t>(lbl);
                tileOut.factors.back().leftCid.assign(geom.H, INVALID);
                tileOut.factors.back().rightCid.assign(geom.H, INVALID);
                tileOut.factors.back().topCid.assign(geom.W, INVALID);
                tileOut.factors.back().bottomCid.assign(geom.W, INVALID);
            } else {
                fi = it->second;
            }
            SoftMaskTileFactorResult& factorRes = tileOut.factors[fi];
            newCidToFactorIndex[cid] = static_cast<int32_t>(fi);
            newCidToFactorLocal[cid] = static_cast<uint32_t>(factorRes.borderCompAreas.size());
            factorRes.borderCompAreas.push_back(t.compSize[cid]);
            factorRes.maskArea += static_cast<uint64_t>(t.compSize[cid]);
            if (!skipBoundaries && cid < newCidToOld.size()) {
                const uint32_t oldCid = newCidToOld[cid];
                factorRes.borderSourceCid.push_back(oldCid);
                if (oldCid != INVALID && oldCid < remapInfo.oldCompBox.size()) {
                    factorRes.borderSourceBox.push_back(remapInfo.oldCompBox[oldCid]);
                } else {
                    factorRes.borderSourceBox.push_back(PixBox{});
                }
            }
        }

        for (size_t y = 0; y < t.leftCid.size(); ++y) {
            const uint32_t cid = t.leftCid[y];
            if (cid != INVALID && cid < newCidToFactorIndex.size() && newCidToFactorIndex[cid] >= 0) {
                tileOut.factors[static_cast<size_t>(newCidToFactorIndex[cid])].leftCid[y] = newCidToFactorLocal[cid];
            }
        }
        for (size_t y = 0; y < t.rightCid.size(); ++y) {
            const uint32_t cid = t.rightCid[y];
            if (cid != INVALID && cid < newCidToFactorIndex.size() && newCidToFactorIndex[cid] >= 0) {
                tileOut.factors[static_cast<size_t>(newCidToFactorIndex[cid])].rightCid[y] = newCidToFactorLocal[cid];
            }
        }
        for (size_t x = 0; x < t.topCid.size(); ++x) {
            const uint32_t cid = t.topCid[x];
            if (cid != INVALID && cid < newCidToFactorIndex.size() && newCidToFactorIndex[cid] >= 0) {
                tileOut.factors[static_cast<size_t>(newCidToFactorIndex[cid])].topCid[x] = newCidToFactorLocal[cid];
            }
        }
        for (size_t x = 0; x < t.bottomCid.size(); ++x) {
            const uint32_t cid = t.bottomCid[x];
            if (cid != INVALID && cid < newCidToFactorIndex.size() && newCidToFactorIndex[cid] >= 0) {
                tileOut.factors[static_cast<size_t>(newCidToFactorIndex[cid])].bottomCid[x] = newCidToFactorLocal[cid];
            }
        }

        borderTiles[ti] = std::move(tileOut);
    }

    const BorderMergeResult borderMerge = mergeSoftMaskTileBorders(borderTiles, INVALID);
    for (size_t root = 0; root < borderMerge.rootFactor.size(); ++root) {
        const int32_t factor = borderMerge.rootFactor[root];
        if (factor < 0 || borderMerge.rootArea[root] < static_cast<uint64_t>(minComponentSize)) continue;
        finalArea[static_cast<size_t>(factor)] += borderMerge.rootArea[root];
        finalComponents[static_cast<size_t>(factor)] += 1;
        componentHist[static_cast<size_t>(factor)][borderMerge.rootArea[root]] += 1;
        if (skipBoundaries || borderMerge.rootMembers[root].empty()) continue;
        Clipper2Lib::Paths64 rootPaths;
        for (const BorderComponentRef& ref : borderMerge.rootMembers[root]) {
            const auto& factorRes = borderTiles[ref.tileIdx].factors[ref.factorIdx];
            if (ref.localCid >= factorRes.borderSourceCid.size() ||
                ref.localCid >= factorRes.borderSourceBox.size()) {
                continue;
            }
            const uint32_t oldCid = factorRes.borderSourceCid[ref.localCid];
            if (oldCid == INVALID) {
                continue;
            }
            const TileGeom& geom = borderTiles[ref.tileIdx].geom;
            Clipper2Lib::Paths64 polys = buildLabelComponentPolygons(
                perTile[ref.tileIdx].pixelCid, geom.W, oldCid,
                factorRes.borderSourceBox[ref.localCid], geom, 0, 0.0);
            rootPaths.insert(rootPaths.end(), polys.begin(), polys.end());
        }
        Clipper2Lib::Paths64 merged = cleanupMaskPolygons(rootPaths, 0, 0.0);
        if (merged.empty()) continue;
        finalPathsByFactor[static_cast<size_t>(factor)].push_back(pathStore.append<PolygonFragment>(merged));
    }
    const auto tStage2 = std::chrono::steady_clock::now();

    std::string outHist = outPrefix + ".factor_summary.tsv";
    write_factor_mask_info(outHist, globalAccum.tileCount, finalArea, finalComponents);
    std::string outCompHist = outPrefix + ".component_hist.tsv";
    write_factor_mask_component_histogram(outCompHist, componentHist);

    std::string outGeoJSON = outPrefix + ".geojson";
    if (!skipBoundaries) {
        TemplateGeoJSON templateGeoJSONData;
        const bool writeTemplateJSON = !templateGeoJSON.empty();
        const std::string factorOutPrefix = templateOutPrefix.empty() ? outPrefix : templateOutPrefix;
        if (writeTemplateJSON) {
            templateGeoJSONData = load_template_json(templateGeoJSON);
        }
        std::ofstream geojsonOut(outGeoJSON);
        if (!geojsonOut) error("%s: Cannot open output file %s", __func__, outGeoJSON.c_str());
        geojsonOut << "{\"type\":\"FeatureCollection\",\"features\":[";
        bool first = true;
        for (int32_t k = 0; k < K; ++k) {
            const auto& fragments = finalPathsByFactor[static_cast<size_t>(k)];
            if (fragments.empty()) continue;
            Clipper2Lib::Paths64 paths;
            uint64_t bytes = 0;
            for (const auto& frag : fragments) bytes = tile_memory_add(bytes, frag.bytes);
            if (maxRamBytes_ && bytes > maxRamBytes_ / 4) {
                warning("Factor masks: polygon assembly for factor %d may exceed the RAM target", k);
            }
            for (const auto& frag : fragments) pathStore.read(frag, paths);
            Clipper2Lib::Paths64 factorPaths = cleanupMaskPolygons(paths, 0, 0.0);
            if (factorPaths.empty()) continue;
            nlohmann::json feature;
            feature["type"] = "Feature";
            feature["properties"] = {
                {"Factor", k},
                {"n_tiles", globalAccum.tileCount[static_cast<size_t>(k)]},
                {"mask_area_pix", finalArea[static_cast<size_t>(k)]},
                {"n_components", finalComponents[static_cast<size_t>(k)]}
            };
            feature["geometry"] = maskPathsToMultiPolygonGeoJSON(factorPaths);
            if (writeTemplateJSON) {
                const std::string outFactor = factorOutPrefix + ".k" + std::to_string(k) + ".geojson";
                write_factor_template_geojson(outFactor, templateGeoJSONData, k, feature);
            }
            if (!first) geojsonOut << ',';
            first = false;
            geojsonOut << feature.dump();
        }
        geojsonOut << "]}\n";
        geojsonOut.close();
        if (!geojsonOut) error("%s: Cannot write %s", __func__, outGeoJSON.c_str());
    }

    const auto tDone = std::chrono::steady_clock::now();
    notice("%s: Wrote factor histogram to %s", __func__, outHist.c_str());
    notice("%s: Wrote component size histogram to %s", __func__, outCompHist.c_str());
    if (!skipBoundaries) {
        notice("%s: Wrote hard-mask GeoJSON to %s", __func__, outGeoJSON.c_str());
    }
    notice("%s: timing(ms): stage1=%lld stage2=%lld total=%lld",
        __func__,
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage1 - t0).count()),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tStage2 - tStage1).count()),
        static_cast<long long>(std::chrono::duration_cast<std::chrono::milliseconds>(tDone - t0).count()));
    if (globalAccum.outOfRange > 0) {
        warning("%s: Ignored %llu out-of-tile records",
            __func__, static_cast<unsigned long long>(globalAccum.outOfRange));
    }
    if (globalAccum.badLabel > 0) {
        warning("%s: Ignored %llu records with invalid labels",
            __func__, static_cast<unsigned long long>(globalAccum.badLabel));
    }
}

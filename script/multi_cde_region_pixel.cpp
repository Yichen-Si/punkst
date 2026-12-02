#include "weighted_tiles.hpp"
#include "punkst.h"
#include "multi_cde_pixel_common.hpp"
#include "region_query.hpp"
#include "tileoperator.hpp"
#include "utils.h"
#include "glm.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/global_control.h>
#include <tbb/parallel_for.h>

namespace {

struct RegionTileAggLocal {
    MultiSlicePairwiseBinom stat;
    MultiSliceUnitCache cache;
    PairwiseBinomRobust statu;
    Eigen::MatrixXd confusion_neg;
    Eigen::MatrixXd confusion_pos;
    double residual_neg = 0.0;
    double residual_pos = 0.0;

    RegionTileAggLocal(int K, int M, double minCount)
        : stat(K, 2, M, minCount),
          cache(K, M, minCount),
          statu(2, M, minCount),
          confusion_neg(Eigen::MatrixXd::Zero(K, K)),
          confusion_pos(Eigen::MatrixXd::Zero(K, K)) {}
};

} // namespace

int32_t cmdConditionalTestRegionPixel(int32_t argc, char** argv) {
    std::string annoPrefix, annoData, annoIndex;
    std::string pmtilesFile, factorModel;
    std::string ptsPrefix;
    std::string dictFile, outPrefix;
    std::string regionNegFile, regionPosFile;
    std::string regionLabelNeg = "0";
    std::string regionLabelPos = "1";
    std::string auxiSuff;
    PixelDETestOptions testOpts;
    bool isBinary = false;
    double gridSize = 0.0;
    int32_t K = 0;
    int32_t icol_x = 0, icol_y = 1, icol_feature = 2, icol_val = 3;
    double minCount = 10.0;
    double minProb = 0.01;
    int32_t debug_ = 0;
    int32_t nThreads = 1;
    int64_t regionScale = 10;
    PmtilesCdeOptions pmtilesOptions;

    ParamList pl;
    pl.add_option("anno-data", "Input pixel file", annoData)
      .add_option("factor-model", "Stored model in weighted binary annotation", factorModel)
      .add_option("anno-index", "Input pixel index file", annoIndex)
      .add_option("anno", "Prefix of the input pixel data file", annoPrefix)
      .add_option("pmtiles", "Input annotated point PMTiles file (local, http(s), or s3://)", pmtilesFile)
      .add_option("pts", "Prefix of the transcript data file; required for pixel-mode annotation input", ptsPrefix)
      .add_option("region-neg", "GeoJSON file for the negative/reference region", regionNegFile, true)
      .add_option("region-pos", "GeoJSON file for the positive/comparison region", regionPosFile, true)
      .add_option("region-scale", "Integer coordinate scale for GeoJSON preprocessing", regionScale)
      .add_option("region-label-neg", "Label for the negative/reference region", regionLabelNeg)
      .add_option("region-label-pos", "Label for the positive/comparison region", regionLabelPos)
      .add_option("binary", "Annotation file is in binary format", isBinary)
      .add_option("K", "Number of factors in the annotation file; optional for indexed binary inputs with K in the header", K)
      .add_option("scan-pmtiles-features", "Allow a full PMTiles scan to discover features", pmtilesOptions.scanFeatures)
      .add_option("features", "List of features to test; optional for single-molecule annotation input with embedded feature names", dictFile)
      .add_option("grid-size", "Grid size", gridSize, true)
      .add_option("pseudo-rel", "Relative pseudo count fraction w.r.t. null", testOpts.pseudoFracRel)
      .add_option("icol-x", "Column index for x coordinate for files in --pts (0-based)", icol_x)
      .add_option("icol-y", "Column index for y coordinate for files in --pts (0-based)", icol_y)
      .add_option("icol-feature", "Column index for feature for files in --pts (0-based)", icol_feature)
      .add_option("icol-val", "Column index for count/value for files in --pts (0-based)", icol_val)
      .add_option("pmtiles-zoom", "PMTiles zoom level to read (default: archive max zoom)", pmtilesOptions.zoom)
      .add_option("pmtiles-feature-field", "PMTiles point property containing feature names", pmtilesOptions.featureField)
      .add_option("pmtiles-count-field", "PMTiles point property containing count values", pmtilesOptions.countField)
      .add_option("pmtiles-layer", "Name of the PMTiles point layer", pmtilesOptions.layer)
      .add_option("pmtiles-factor-prefix", "PMTiles K/P column prefix selecting one factor annotation group", pmtilesOptions.factorPrefix)
      .add_option("threads", "Number of threads to use", nThreads)
      .add_option("out", "Output prefix", outPrefix, true)
      .add_option("aux-suff", "Suffix for auxiliary output files", auxiSuff)
      .add_option("min-prob", "Minimum probability for a pixel to be included (softly) in a slice", minProb)
      .add_option("min-count-per-feature", "Minimum total count for a feature to be considered", testOpts.minCountPerFeature)
      .add_option("max-pval", "Max p-value for output (default: 1)", testOpts.minPvalOutput)
      .add_option("max-pval-deconv", "If at least two slices reach this p-value, do deconvolution", testOpts.deconvHitP)
      .add_option("min-or", "Minimum odds ratio for output (default: 1)", testOpts.minOROutput)
      .add_option("min-or-perm", "Minimum odds ratio for doing permutation (default: 1.2)", testOpts.minORPerm)
      .add_option("min-count", "Minimum observed factor-specific count for a unit to be included (default: 10)", minCount)
      .add_option("perm", "Number of permutations for beta calibration", testOpts.nPerm)
      .add_option("seed", "Seed for permutations", testOpts.seed)
      .add_option("debug", "Debug", debug_);

    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception& ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }
    if (debug_ > 0) {
        logger::Logger::getInstance().setLevel(logger::LogLevel::DEBUG);
    }
    if (nThreads < 1) {
        nThreads = 1;
    }
    pmtilesOptions.threads = nThreads;
    tbb::global_control global_limit(tbb::global_control::max_allowed_parallelism, nThreads);

    const bool usePmtiles = !pmtilesFile.empty();
    if (usePmtiles && (!annoPrefix.empty() || !annoData.empty() || !annoIndex.empty() || !ptsPrefix.empty())) {
        error("--pmtiles cannot be combined with --anno/--anno-data/--anno-index/--pts");
    }
    if (!usePmtiles && !annoPrefix.empty()) {
        if (!annoData.empty() || !annoIndex.empty()) {
            error("--anno cannot be combined with --anno-data/--anno-index");
        }
        annoData = annoPrefix + (isBinary ? ".bin" : ".tsv");
        annoIndex = annoPrefix + ".index";
    } else if (!usePmtiles && (annoData.empty() || annoIndex.empty())) {
        error("Either --anno or both --anno-data and --anno-index must be specified");
    }
    if (gridSize <= 0) {
        error("--grid-size must be positive");
    }
    std::unique_ptr<TileOperator> tileOpPtr;
    std::unique_ptr<weighted_tiles::Reader> weighted;
    size_t weightedModel = 0;
    const bool useWeighted = !usePmtiles && weighted_tiles::is_index(annoIndex);
    if (!useWeighted && !factorModel.empty()) error("--factor-model requires weighted binary input");
    bool isFeatureInput = false;
    int32_t headerK = 0;
    if (usePmtiles) {
        if (K <= 0) error("--K is required for PMTiles input");
        const int32_t pmtilesK = inferPmtilesCdeFactorCount(pmtilesFile, pmtilesOptions);
        if (pmtilesK > 0 && K != pmtilesK) {
            error("PMTiles input has K=%d in metadata, conflicting with --K=%d", pmtilesK, K);
        }
    } else if (useWeighted) {
        if (!ptsPrefix.empty()) error("--pts is unnecessary for weighted binary annotation input");
        weighted = std::make_unique<weighted_tiles::Reader>(annoData, annoIndex);
        weightedModel = weighted->model(factorModel);
        headerK = weighted->models[weightedModel].count;
    } else {
        tileOpPtr = std::make_unique<TileOperator>(annoData, annoIndex, "", nThreads);
        isFeatureInput = tileOpPtr->hasFeatureIndex();
        headerK = tileOpPtr->getFactorCount();
    }
    if (K <= 0 && headerK > 0) {
        K = headerK;
    }
    if (K > 0 && headerK > 0 && headerK != K) {
        error("Annotation input has K=%d in the index header, expected %d", headerK, K);
    }
    if (K <= 0) {
        error("--K must be specified when it cannot be read from the annotation index header or PMTiles metadata");
    }

    std::unique_ptr<TileReader> reader;
    if (!usePmtiles && !useWeighted && !isFeatureInput) {
        if (ptsPrefix.empty()) {
            error("--pts is required for pixel-mode annotation input");
        }
        reader = std::make_unique<TileReader>(ptsPrefix + ".tsv", ptsPrefix + ".index");
        if (reader->getTileSize() != tileOpPtr->getTileSize()) {
            error("Currently we require the tile size to be the same for the annotation and transcript data (%d vs %d)",
                  tileOpPtr->getTileSize(), reader->getTileSize());
        }
    }

    std::vector<std::string> featureList;
    std::unordered_map<std::string, int32_t> featureIndex;
    if ((usePmtiles || useWeighted) && !dictFile.empty()) {
        featureList = loadCdeFeatureList(dictFile);
    } else if (!dictFile.empty()) {
        lineParserUnival featureParser(icol_x, icol_y, icol_feature, icol_val, dictFile);
        featureParser.getFeatureList(featureList);
    } else if (usePmtiles) {
        featureList = loadPmtilesCdeFeatures(pmtilesFile, pmtilesOptions);
    } else if (useWeighted) {
        featureList = weighted->features;
    } else if (isFeatureInput) {
        featureList = tileOpPtr->getFeatureNames();
    } else {
        error("--features is required for pixel-mode annotation input");
    }
    const int32_t M = static_cast<int32_t>(featureList.size());
    if (M == 0) {
        error("No features found");
    }
    lineParserUnival parser(icol_x, icol_y, icol_feature, icol_val, (usePmtiles || useWeighted) ? "" : dictFile);
    if ((usePmtiles || useWeighted) && !dictFile.empty()) {
        parser.setFeatureDict(featureList);
    }
    for (int32_t m = 0; m < M; ++m) {
        featureIndex[featureList[m]] = m;
    }
    std::vector<int32_t> featureRemap;
    if (isFeatureInput) {
        const auto& annoFeatures = tileOpPtr->getFeatureNames();
        featureRemap.assign(annoFeatures.size(), -1);
        int32_t nMapped = 0;
        for (size_t f = 0; f < annoFeatures.size(); ++f) {
            auto it = featureIndex.find(annoFeatures[f]);
            if (it == featureIndex.end()) {
                continue;
            }
            featureRemap[f] = it->second;
            nMapped++;
        }
        if (nMapped == 0) {
            error("No embedded annotation features map to the requested feature list");
        }
        notice("Mapped %d / %zu embedded features", nMapped, annoFeatures.size());
    }

    const int32_t regionTileSize = (usePmtiles || useWeighted)
        ? std::max<int32_t>(1, static_cast<int32_t>(std::ceil(gridSize)))
        : tileOpPtr->getTileSize();
    PreparedRegionMask2D regionNeg = loadPreparedRegionGeoJSON(regionNegFile, regionTileSize, regionScale);
    PreparedRegionMask2D regionPos = loadPreparedRegionGeoJSON(regionPosFile, regionTileSize, regionScale);
    if (regionNeg.empty()) {
        error("Negative region is empty after preprocessing: %s", regionNegFile.c_str());
    }
    if (regionPos.empty()) {
        error("Positive region is empty after preprocessing: %s", regionPosFile.c_str());
    }

    std::vector<TileKey> tileList;
    std::unordered_map<TileKey, RegionTileState, TileKeyHash> featureTileStatesNeg;
    std::unordered_map<TileKey, RegionTileState, TileKeyHash> featureTileStatesPos;
    if (usePmtiles || useWeighted) {
        tileList.push_back(TileKey{0, 0});
    } else if (isFeatureInput) {
        for (const auto& tileInfo : tileOpPtr->getTileInfo()) {
            TileKey tile{tileInfo.row, tileInfo.col};
            const RegionTileState stateNeg = regionNeg.classifyTile(tile);
            const RegionTileState statePos = regionPos.classifyTile(tile);
            if (stateNeg != RegionTileState::Outside || statePos != RegionTileState::Outside) {
                tileList.push_back(tile);
                featureTileStatesNeg.emplace(tile, stateNeg);
                featureTileStatesPos.emplace(tile, statePos);
            }
        }
    } else {
        std::vector<Rectangle<double>> queryRects;
        queryRects.emplace_back(regionNeg.bbox_f.xmin, regionNeg.bbox_f.ymin,
                                regionNeg.bbox_f.xmax, regionNeg.bbox_f.ymax);
        queryRects.emplace_back(regionPos.bbox_f.xmin, regionPos.bbox_f.ymin,
                                regionPos.bbox_f.xmax, regionPos.bbox_f.ymax);
        std::vector<bool> isContained;
        reader->getTileList(queryRects, tileList, isContained);
    }
    std::sort(tileList.begin(), tileList.end());
    tileList.erase(std::unique(tileList.begin(), tileList.end()), tileList.end());
    if (tileList.empty()) {
        error("No input tiles intersect the two region bounding boxes");
    }

    const float pixelResolution = (!usePmtiles && !useWeighted && tileOpPtr->getPixelResolution() > 0.0f) ? tileOpPtr->getPixelResolution() : 1.0f;
    const PreparedRegionRasterMask2D maskNeg = (usePmtiles || useWeighted || isFeatureInput) ?
        PreparedRegionRasterMask2D{} : prepareRegionRasterMask2D(regionNeg, pixelResolution);
    const PreparedRegionRasterMask2D maskPos = (usePmtiles || useWeighted || isFeatureInput) ?
        PreparedRegionRasterMask2D{} : prepareRegionRasterMask2D(regionPos, pixelResolution);
    const std::vector<Rectangle<float>> pixelRects = {regionNeg.bbox_f, regionPos.bbox_f};
    MultiSlicePairwiseBinom statOp(K, 2, M, minCount);
    PairwiseBinomRobust statUnion(2, M, minCount);
    MultiSliceUnitCache unitCache(K, M, minCount);
    Eigen::MatrixXd confusionNeg = Eigen::MatrixXd::Zero(K, K);
    Eigen::MatrixXd confusionPos = Eigen::MatrixXd::Zero(K, K);
    double residualNeg = 0.0;
    double residualPos = 0.0;
    std::atomic<int32_t> processed{0};

    size_t ntasks = tileList.size();
    if (debug_ > 0) {
        ntasks = std::min<size_t>(ntasks, static_cast<size_t>(debug_ * nThreads));
    }

    if (usePmtiles || useWeighted) {
        RegionTileAggLocal local(K, M, minCount);
        const std::vector<const PreparedRegionMask2D*> regions{&regionNeg, &regionPos};
        const std::vector<Eigen::MatrixXd*> confusions{&local.confusion_neg, &local.confusion_pos};
        const std::vector<double*> residuals{&local.residual_neg, &local.residual_pos};
        auto tileAggs = useWeighted
            ? aggWeightedCde(*weighted, weightedModel, featureIndex, gridSize, minProb, regions, confusions, residuals)
            : aggOnePmtilesCdeMultiRegion(pmtilesFile, pmtilesOptions, featureIndex, gridSize, minProb, K,
                regions, confusions, residuals);
        mergeTileAggGeneric(tileAggs[0], 0, K, testOpts.nPerm, local);
        mergeTileAggGeneric(tileAggs[1], 1, K, testOpts.nPerm, local);
        statOp.merge_from(local.stat);
        unitCache.merge_from(local.cache);
        statUnion.merge_from(local.statu);
        confusionNeg += local.confusion_neg;
        confusionPos += local.confusion_pos;
        residualNeg += local.residual_neg;
        residualPos += local.residual_pos;
    } else {
        tbb::enumerable_thread_specific<RegionTileAggLocal> tls([&] {
            return RegionTileAggLocal(K, M, minCount);
        });

        tbb::parallel_for(tbb::blocked_range<size_t>(0, ntasks),
            [&](const tbb::blocked_range<size_t>& range) {
                auto& local = tls.local();
                std::ifstream tileStream;
                for (size_t ti = range.begin(); ti != range.end(); ++ti) {
                    const TileKey tile = tileList[ti];
                    if (isFeatureInput) {
                        std::vector<PixTopProbsFeature<float>> records;
                        tileOpPtr->loadTileFeatureRecords(tile, records, &tileStream);
                        if (records.empty()) {
                            const int32_t done = processed.fetch_add(1) + 1;
                            if (done % 10 == 0) {
                                notice("... processed %d / %zu region tiles", done, ntasks);
                            }
                            continue;
                        }
                        RegionTileState tileStateNeg = RegionTileState::Partial;
                        RegionTileState tileStatePos = RegionTileState::Partial;
                        auto stateItNeg = featureTileStatesNeg.find(tile);
                        if (stateItNeg != featureTileStatesNeg.end()) {
                            tileStateNeg = stateItNeg->second;
                        }
                        auto stateItPos = featureTileStatesPos.find(tile);
                        if (stateItPos != featureTileStatesPos.end()) {
                            tileStatePos = stateItPos->second;
                        }
                        auto tileAggNeg = aggOneFeatureTileRegion(
                            records, regionNeg, tile, tileStateNeg, featureRemap,
                            gridSize, minProb, K, &local.confusion_neg, &local.residual_neg);
                        auto tileAggPos = aggOneFeatureTileRegion(
                            records, regionPos, tile, tileStatePos, featureRemap,
                            gridSize, minProb, K, &local.confusion_pos, &local.residual_pos);

                        mergeTileAggGeneric(tileAggNeg, 0, K, testOpts.nPerm, local);
                        mergeTileAggGeneric(tileAggPos, 1, K, testOpts.nPerm, local);

                        const int32_t done = processed.fetch_add(1) + 1;
                        if (done % 10 == 0) {
                            notice("... processed %d / %zu region tiles", done, ntasks);
                        }
                        continue;
                    }
                    std::map<std::pair<int32_t, int32_t>, TopProbs> pixelMap;
                    tileOpPtr->loadTileToMap(tile, pixelMap, &pixelRects, &tileStream);
                    if (pixelMap.empty()) {
                        const int32_t done = processed.fetch_add(1) + 1;
                        if (done % 10 == 0) {
                            notice("... processed %d / %zu region tiles", done, ntasks);
                        }
                        continue;
                    }

                    std::unordered_map<std::pair<int32_t, int32_t>, RegionPixelState, PairHash> stateNeg;
                    std::unordered_map<std::pair<int32_t, int32_t>, RegionPixelState, PairHash> statePos;
                    stateNeg.reserve(pixelMap.size());
                    statePos.reserve(pixelMap.size());
                    for (const auto& kv : pixelMap) {
                        stateNeg.emplace(kv.first, maskNeg.classifyPixel(kv.first.first, kv.first.second, &tile));
                        statePos.emplace(kv.first, maskPos.classifyPixel(kv.first.first, kv.first.second, &tile));
                    }

                    auto tileAggNeg = tileOpPtr->aggOneTileRegion(
                        pixelMap, stateNeg, *reader, parser, tile, regionNeg,
                        gridSize, minProb, K, &local.confusion_neg, &local.residual_neg);
                    auto tileAggPos = tileOpPtr->aggOneTileRegion(
                        pixelMap, statePos, *reader, parser, tile, regionPos,
                        gridSize, minProb, K, &local.confusion_pos, &local.residual_pos);

                    mergeTileAggGeneric(tileAggNeg, 0, K, testOpts.nPerm, local);
                    mergeTileAggGeneric(tileAggPos, 1, K, testOpts.nPerm, local);

                    const int32_t done = processed.fetch_add(1) + 1;
                    if (done % 10 == 0) {
                        notice("... processed %d / %zu region tiles", done, ntasks);
                    }
                }
            });

        for (auto& local : tls) {
            statOp.merge_from(local.stat);
            unitCache.merge_from(local.cache);
            statUnion.merge_from(local.statu);
            confusionNeg += local.confusion_neg;
            confusionPos += local.confusion_pos;
            residualNeg += local.residual_neg;
            residualPos += local.residual_pos;
        }
    }
    finalizeConfusionMatrix(confusionNeg, residualNeg, K);
    finalizeConfusionMatrix(confusionPos, residualPos, K);
    statOp.add_to_confusion(0, confusionNeg);
    statOp.add_to_confusion(1, confusionPos);
    notice("Finished collecting sufficient statistics from the two regions");

    std::vector<std::string> dataLabels = {regionLabelNeg, regionLabelPos};
    ContrastDef contrast;
    contrast.name = regionLabelNeg + "_vs_" + regionLabelPos;
    contrast.labels = {-1, 1};
    contrast.group_neg = {0};
    contrast.group_pos = {1};

    return runConditionalPixelTests(outPrefix, auxiSuff, dataLabels, featureList,
                                    {contrast}, statOp, statUnion, unitCache, testOpts);
}

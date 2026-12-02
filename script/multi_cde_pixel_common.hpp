#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "glm.hpp"
#include "region_query.hpp"
#include "tile_io.hpp"
#include "tileoperator.hpp"

struct ContrastDef {
    std::string name;
    std::vector<int8_t> labels;
    std::vector<int32_t> group_neg;
    std::vector<int32_t> group_pos;
};

struct PixelDETestOptions {
    double minCountPerFeature = 100.0;
    double pseudoFracRel = 0.05;
    double minPvalOutput = 1.0;
    double deconvHitP = 0.05;
    double minOROutput = 1.0;
    double minORPerm = 1.2;
    int32_t nPerm = 0;
    uint64_t seed = 1;
};

namespace pm_scan { class Archive; }

struct PmtilesCdeOptions {
    int32_t zoom = -1;
    std::string featureField;
    std::string countField;
    std::string factorPrefix, layer;
    int32_t threads = 1;
    bool scanFeatures = false;
    mutable std::unordered_map<std::string, std::shared_ptr<pm_scan::Archive>> archives;
    mutable std::unordered_map<std::string, std::vector<std::string>> featureLists;
};

struct PmtilesCdeMetadata {
    int32_t K = 0;
    std::vector<std::string> features;
    size_t nRecords = 0;
};

void buildPairwiseContrasts(const std::vector<std::string>& dataLabels,
                            std::vector<ContrastDef>& contrasts);

Eigen::MatrixXd readConfusionMatrixFile(const std::string& path, int K);

void accumulateConfusionFromTopProbs(const TopProbs& tp,
                                     Eigen::MatrixXd& confusion,
                                     double& residualAccum);

void finalizeConfusionMatrix(Eigen::MatrixXd& confusion,
                             double residualAccum,
                             int K);

template<typename LocalAggT>
void mergeTileAggGeneric(const std::unordered_map<int32_t, TileOperator::Slice>& tileAgg,
                         int group,
                         int K,
                         int nPerm,
                         LocalAggT& local) {
    for (const auto& kv : tileAgg) {
        const int32_t k = kv.first;
        if (k < 0 || k > K) {
            continue;
        }
        if (k == K) {
            for (const auto& unitKv : kv.second) {
                const auto& obs = unitKv.second;
                local.statu.add_unit(group, obs.totalCount, obs.featureCounts);
            }
            continue;
        }
        for (const auto& unitKv : kv.second) {
            const auto& obs = unitKv.second;
            local.stat.slice(k).add_unit(group, obs.totalCount, obs.featureCounts);
            if (nPerm > 0) {
                local.cache.add_unit(k, group, obs.totalCount, obs.featureCounts);
            }
        }
    }
}

std::unordered_map<int32_t, TileOperator::Slice> aggOneFeatureTile(
    const std::vector<PixTopProbsFeature<float>>& records,
    const std::vector<int32_t>& featureRemap,
    double gridSize,
    double minProb,
    int32_t union_key,
    Eigen::MatrixXd* confusion,
    double* residualAccum);

std::unordered_map<int32_t, TileOperator::Slice> aggOneFeatureTileRegion(
    const std::vector<PixTopProbsFeature<float>>& records,
    const PreparedRegionMask2D& region,
    const TileKey& tile,
    RegionTileState tileState,
    const std::vector<int32_t>& featureRemap,
    double gridSize,
    double minProb,
    int32_t union_key,
    Eigen::MatrixXd* confusion,
    double* residualAccum);

PmtilesCdeMetadata scanPmtilesCdeMetadata(const std::string& pmtilesPath,
                                          const PmtilesCdeOptions& options);

int32_t inferPmtilesCdeFactorCount(const std::string& pmtilesPath,
                                   const PmtilesCdeOptions& options);

std::vector<std::string> loadCdeFeatureList(const std::string& path);

std::vector<std::string> loadPmtilesCdeFeatures(
    const std::string& pmtilesPath,
    const PmtilesCdeOptions& options);

namespace weighted_tiles { class Reader; }

std::vector<std::unordered_map<int32_t, TileOperator::Slice>> aggWeightedCde(
    weighted_tiles::Reader& input, size_t model,
    const std::unordered_map<std::string, int32_t>& featureIndex, double gridSize, double minProb,
    const std::vector<const PreparedRegionMask2D*>& regions,
    const std::vector<Eigen::MatrixXd*>& confusions, const std::vector<double*>& residuals);

std::unordered_map<int32_t, TileOperator::Slice> aggOnePmtilesCde(
    const std::string& pmtilesPath,
    const PmtilesCdeOptions& options,
    const std::unordered_map<std::string, int32_t>& featureIndex,
    double gridSize,
    double minProb,
    int32_t union_key,
    const PreparedRegionMask2D* region,
    Eigen::MatrixXd* confusion,
    double* residualAccum);

std::vector<std::unordered_map<int32_t, TileOperator::Slice>> aggOnePmtilesCdeMultiRegion(
    const std::string& pmtilesPath,
    const PmtilesCdeOptions& options,
    const std::unordered_map<std::string, int32_t>& featureIndex,
    double gridSize,
    double minProb,
    int32_t union_key,
    const std::vector<const PreparedRegionMask2D*>& regions,
    std::vector<Eigen::MatrixXd*> confusions,
    std::vector<double*> residualAccums);

int32_t runConditionalPixelTests(const std::string& outPrefix,
                                 const std::string& auxSuffix,
                                 const std::vector<std::string>& dataLabels,
                                 const std::vector<std::string>& featureList,
                                 const std::vector<ContrastDef>& contrasts,
                                 MultiSlicePairwiseBinom& statOp,
                                 PairwiseBinomRobust& statUnion,
                                 MultiSliceUnitCache& unitCache,
                                 const PixelDETestOptions& opts);

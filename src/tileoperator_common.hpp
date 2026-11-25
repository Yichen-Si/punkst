#pragma once

#include "tileoperator.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace tileoperator_detail {

namespace fmt {

template<typename... Args>
inline void append_format(std::string& out, const char* fmtStr, Args... args) {
    char stackBuf[256];
    int n = std::snprintf(stackBuf, sizeof(stackBuf), fmtStr, args...);
    if (n < 0) {
        error("%s: snprintf failed", __func__);
    }
    if (static_cast<size_t>(n) < sizeof(stackBuf)) {
        out.append(stackBuf, static_cast<size_t>(n));
        return;
    }
    std::string temp(static_cast<size_t>(n), '\0');
    if (std::snprintf(temp.data(), temp.size() + 1, fmtStr, args...) != n) {
        error("%s: snprintf failed", __func__);
    }
    out.append(temp);
}

} // namespace fmt

namespace io {

struct TextOutputHandle {
    FILE* fp = stdout;
    int fdIndex = -1;
    std::string outFile = "stdout";
    std::string outIndex;

    bool writeStdout() const {
        return fp == stdout;
    }
};

inline TextOutputHandle open_text_output(const std::string& outPrefix,
    const char* funcName) {
    TextOutputHandle out;
    if (outPrefix.empty() || outPrefix == "-") {
        return out;
    }
    out.outFile = outPrefix + ".tsv";
    out.outIndex = outPrefix + ".index";
    out.fp = std::fopen(out.outFile.c_str(), "w");
    if (!out.fp) {
        error("%s: Cannot open output file %s", funcName, out.outFile.c_str());
    }
    out.fdIndex = open(out.outIndex.c_str(),
        O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (out.fdIndex < 0) {
        error("%s: Cannot open output index %s", funcName, out.outIndex.c_str());
    }
    return out;
}

inline void close_text_output(TextOutputHandle& out) {
    if (out.fp != nullptr && out.fp != stdout) {
        std::fclose(out.fp);
        out.fp = nullptr;
    }
    if (out.fdIndex >= 0) {
        close(out.fdIndex);
        out.fdIndex = -1;
    }
}

template<typename T>
inline void append_binary_value(std::vector<char>& out, const T& value) {
    const size_t oldSize = out.size();
    out.resize(oldSize + sizeof(T));
    std::memcpy(out.data() + oldSize, &value, sizeof(T));
}

template<typename T>
inline void append_binary_span(std::vector<char>& out, const std::vector<T>& values) {
    if (values.empty()) {
        return;
    }
    const size_t byteCount = values.size() * sizeof(T);
    const size_t oldSize = out.size();
    out.resize(oldSize + byteCount);
    std::memcpy(out.data() + oldSize, values.data(), byteCount);
}

} // namespace io

namespace merge {

inline void check_k2keep(std::vector<uint32_t>& k2keep, std::vector<TileOperator*>& opPtrs) {
    size_t nSources = opPtrs.size();
    if (!k2keep.empty() && k2keep.size() != nSources) {
        error("%s: expected %zu K values in k2keep, got %zu",
            __func__, nSources, k2keep.size());
    }
    if (k2keep.empty()) {
        for (const auto* op : opPtrs) {
            k2keep.push_back(op->getK());
        }
    } else {
        for (uint32_t i = 0; i < nSources; ++i) {
            if (k2keep[i] > opPtrs[i]->getK()) {
                warning("%s: Invalid value k (%d) specified for the %d-th source", __func__, k2keep[i], i);
                k2keep[i] = opPtrs[i]->getK();
            }
        }
    }
    if (nSources > 7) {
        const int32_t k = *std::min_element(k2keep.begin(), k2keep.end());
        k2keep.assign(nSources, static_cast<uint32_t>(k));
        warning("%s: More than 7 files to merge, keep %d values each", __func__, k);
    }
}

inline std::vector<std::string> build_merge_column_names(
    const std::vector<uint32_t>& k2keep,
    const std::vector<std::string>& mergePrefixes) {
    std::vector<std::string> out;
    size_t totalPairs = 0;
    for (uint32_t keep : k2keep) {
        totalPairs += static_cast<size_t>(keep);
    }
    out.reserve(totalPairs * 2);
    if (!mergePrefixes.empty() && mergePrefixes.size() != k2keep.size()) {
        error("%s: expected %zu merge prefixes, got %zu",
            __func__, k2keep.size(), mergePrefixes.size());
    }
    if (mergePrefixes.empty()) {
        uint32_t idx = 1;
        for (uint32_t keep : k2keep) {
            for (uint32_t j = 0; j < keep; ++j) {
                out.push_back("K" + std::to_string(idx));
                out.push_back("P" + std::to_string(idx));
                ++idx;
            }
        }
        return out;
    }
    for (size_t srcIdx = 0; srcIdx < k2keep.size(); ++srcIdx) {
        const std::string& prefix = mergePrefixes[srcIdx];
        if (prefix.empty()) {
            error("%s: merge prefixes must be non-empty", __func__);
        }
        for (uint32_t j = 0; j < k2keep[srcIdx]; ++j) {
            const uint32_t slot = j + 1;
            out.push_back(prefix + "_K" + std::to_string(slot));
            out.push_back(prefix + "_P" + std::to_string(slot));
        }
    }
    return out;
}

inline void append_top_probs_prefix(TopProbs& out, const TopProbs& src, uint32_t keepK) {
    const size_t keep = std::min<size_t>(keepK, std::min(src.ks.size(), src.ps.size()));
    out.ks.insert(out.ks.end(), src.ks.begin(), src.ks.begin() + keep);
    out.ps.insert(out.ps.end(), src.ps.begin(), src.ps.begin() + keep);
}

inline void append_placeholder_pairs(TopProbs& out, uint32_t keepK) {
    out.ks.insert(out.ks.end(), keepK, -1);
    out.ps.insert(out.ps.end(), keepK, 0.0f);
}

inline TileKey tile_key_from_source_xy(int32_t x, int32_t y, float resXY, int32_t tileSize) {
    const double worldX = static_cast<double>(x) * static_cast<double>(resXY);
    const double worldY = static_cast<double>(y) * static_cast<double>(resXY);
    return TileKey{
        static_cast<int32_t>(std::floor(worldY / static_cast<double>(tileSize))),
        static_cast<int32_t>(std::floor(worldX / static_cast<double>(tileSize)))
    };
}

} // namespace merge

namespace feature {

inline std::unordered_map<std::string, uint32_t> build_feature_index_map(
    const std::vector<std::string>& featureNames) {
    std::unordered_map<std::string, uint32_t> out;
    out.reserve(featureNames.size());
    for (uint32_t i = 0; i < featureNames.size(); ++i) {
        const auto ret = out.emplace(featureNames[i], i);
        if (!ret.second) {
            error("%s: duplicate feature name '%s' in dictionary",
                __func__, featureNames[i].c_str());
        }
    }
    return out;
}

struct FeatureRemapPlan {
    std::vector<std::string> canonicalNames;
    std::unordered_map<std::string, uint32_t> canonicalIndex;
    std::vector<std::vector<int32_t>> localToCanonical;
    std::vector<std::vector<int32_t>> canonicalToLocal;
};

inline FeatureRemapPlan build_feature_remap_plan(
    const std::vector<TileOperator*>& opPtrs, const char* funcName) {
    if (opPtrs.empty()) {
        error("%s: no operators provided for feature remapping", funcName);
    }
    FeatureRemapPlan plan;
    plan.localToCanonical.resize(opPtrs.size());
    plan.canonicalToLocal.resize(opPtrs.size());
    plan.canonicalNames = opPtrs[0]->getFeatureNames();
    if (plan.canonicalNames.empty()) {
        error("%s: main input is feature-bearing but has no embedded feature dictionary",
            funcName);
    }
    plan.canonicalIndex = build_feature_index_map(plan.canonicalNames);
    for (size_t srcIdx = 1; srcIdx < opPtrs.size(); ++srcIdx) {
        const TileOperator* op = opPtrs[srcIdx];
        if (!op->hasFeatureIndex()) {
            continue;
        }
        if (op->getFeatureNames().empty()) {
            error("%s: source %zu is feature-bearing but has no embedded feature dictionary",
                funcName, srcIdx);
        }
        for (const auto& featureName : op->getFeatureNames()) {
            if (plan.canonicalIndex.emplace(featureName,
                    static_cast<uint32_t>(plan.canonicalNames.size())).second) {
                plan.canonicalNames.push_back(featureName);
            }
        }
    }
    for (size_t srcIdx = 0; srcIdx < opPtrs.size(); ++srcIdx) {
        const TileOperator* op = opPtrs[srcIdx];
        if (!op->hasFeatureIndex()) {
            continue;
        }
        const auto& sourceNames = op->getFeatureNames();
        plan.localToCanonical[srcIdx].assign(sourceNames.size(), -1);
        plan.canonicalToLocal[srcIdx].assign(plan.canonicalNames.size(), -1);
        for (size_t localIdx = 0; localIdx < sourceNames.size(); ++localIdx) {
            const auto it = plan.canonicalIndex.find(sourceNames[localIdx]);
            if (it == plan.canonicalIndex.end()) {
                error("%s: feature '%s' is missing from canonical dictionary",
                    funcName, sourceNames[localIdx].c_str());
            }
            const int32_t canonicalIdx = static_cast<int32_t>(it->second);
            plan.localToCanonical[srcIdx][localIdx] = canonicalIdx;
            plan.canonicalToLocal[srcIdx][canonicalIdx] = static_cast<int32_t>(localIdx);
        }
    }
    return plan;
}

} // namespace feature

namespace cellagg {

using FactorSums = std::pair<std::unordered_map<int32_t, double>, int32_t>;

struct CellAgg {
    FactorSums sums;
    std::map<std::string, FactorSums> compSums;
    bool boundary = false;
};

inline void write_top_factors(FILE* fp, const FactorSums& sums, uint32_t k_out) {
    std::vector<std::pair<int32_t, double>> items;
    items.reserve(sums.first.size());
    for (const auto& kv : sums.first) {
        if (kv.second != 0.0) {
            items.emplace_back(kv.first, kv.second / sums.second);
        }
    }
    uint32_t keep = std::min<uint32_t>(k_out, static_cast<uint32_t>(items.size()));
    if (keep > 0) {
        std::partial_sort(items.begin(), items.begin() + keep, items.end(),
            [](const auto& a, const auto& b) {
                if (a.second == b.second) return a.first < b.first;
                return a.second > b.second;
            });
    }
    std::fprintf(fp, "\t%d", sums.second);
    for (uint32_t i = 0; i < keep; ++i) {
        std::fprintf(fp, "\t%d\t%.4e", items[i].first, items[i].second);
    }
    for (uint32_t i = keep; i < k_out; ++i) {
        std::fprintf(fp, "\t-1\t0");
    }
}

inline void write_cell_row(FILE* fp, const std::string& cellId, const std::string& comp,
    const FactorSums& sums, uint32_t k_out, bool writeComp) {
    if (writeComp) {
        std::fprintf(fp, "%s\t%s", cellId.c_str(), comp.c_str());
    } else {
        std::fprintf(fp, "%s", cellId.c_str());
    }
    write_top_factors(fp, sums, k_out);
    std::fprintf(fp, "\n");
}

} // namespace cellagg

} // namespace tileoperator_detail

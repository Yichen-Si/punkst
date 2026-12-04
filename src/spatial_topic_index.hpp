#pragma once

#include "topic_support.hpp"
#include "tiles2minibatch.hpp"

// For each observation, select the anchor whose prefix certifies the largest
// reduction in the upper bound on excluded scores. All neighbors still
// contribute to every candidate score.
class SpatialTopicIndex {
    struct Anchor {
        TopicSupport prefix;
        float maximum;
        float outside;
    };
    std::vector<Anchor> anchors_;

public:
    enum Result { FullScore, FirstAnchor, SecondAnchor };
    static uint64_t memoryBytes(uint64_t anchors) {
        return tile_memory_bytes(static_cast<long double>(anchors) * sizeof(Anchor));
    }
    static bool supports(int k) { return k >= 128; }
    explicit SpatialTopicIndex(const RowMajorMatrixXf& theta) : anchors_(theta.rows()) {
        std::vector<float> work(theta.cols());
        for (int a = 0; a < theta.rows(); ++a) {
            const auto row = theta.row(a);
            auto& anchor = anchors_[a];
            anchor.maximum = row.maxCoeff();
            anchor.outside = anchor.maximum;
            if (!row.allFinite()) {
                anchor.maximum = std::numeric_limits<float>::infinity();
                continue;
            }
            if (anchor.maximum > 0) continue;
            std::copy_n(row.data(), row.size(), work.begin());
            auto firstExcluded = work.begin() + TopicSupport::capacity;
            std::nth_element(work.begin(), firstExcluded, work.end(), std::greater<float>());
            anchor.outside = *firstExcluded;
            // Ties at the threshold can be omitted together. Strict selection
            // keeps the IDs ordered and limits the prefix to its capacity.
            for (int k = 0; k < row.size(); ++k)
                if (row[k] > anchor.outside) anchor.prefix.ids[anchor.prefix.size++] = k;
        }
    }

    // By default a failed first-anchor certificate requests full scoring.
    // C++ replays can opt into the experimental second-anchor retry.
    template<bool ExperimentalSecondAnchorRetry = false>
    Result normalize(Minibatch& batch, int i, const RowMajorMatrixXf& beta,
                   const Eigen::VectorXf& featureMax, const RowMajorMatrixXf& theta,
                   int outputWidth, double logCutoff, int* retryScored = nullptr) const {
        const int g = batch.featureIdx[i];
        const auto begin = batch.rowOffsets[i], end = batch.rowOffsets[i + 1];
        if (end - begin > 64 || !(featureMax[g] <= 0) || outputWidth < 1 ||
            outputWidth > TopicSupport::capacity) return FullScore;
        double upper = featureMax[g], bestDrop = 0, nextDrop = 0;
        const Anchor* first = nullptr;
        const Anchor* second = nullptr;
        for (auto e = begin; e < end; ++e) {
            const auto& a = anchors_[batch.edgeAnchorIdx[e]];
            const double w = batch.psiVal[e];
            if (!(w >= 0 && a.maximum <= 0)) return FullScore;
            upper += w * a.maximum;
            const double drop = w * (double(a.maximum) - a.outside);
            if (drop > bestDrop) {
                if constexpr (ExperimentalSecondAnchorRetry) {
                    if (&a != first) {
                        second = first;
                        nextDrop = bestDrop;
                    }
                }
                bestDrop = drop;
                first = &a;
            } else if constexpr (ExperimentalSecondAnchorRetry) {
                if (&a != first && drop > nextDrop) {
                    nextDrop = drop;
                    second = &a;
                }
            }
        }
        if (!first || !std::isfinite(upper)) return FullScore;
        auto roundedBound = [&](double drop) {
            const double h = upper - drop;
            return h + (1 + std::abs(h)) * (4.0 * (end - begin) + 4)
                * std::numeric_limits<float>::epsilon();
        };
        auto scoreTopics = [&](const int* ids, int n, float* scores) {
            for (int j = 0; j < n; ++j) scores[j] = beta(g, ids[j]);
            for (auto e = begin; e < end; ++e) {
                const auto anchor = theta.row(batch.edgeAnchorIdx[e]);
                for (int j = 0; j < n; ++j)
                    scores[j] += batch.psiVal[e] * anchor[ids[j]];
            }
        };
        // Leave scores intact on failure so the retry scores only the difference.
        auto certify = [&](const int* ids, int n, float* scores, double bound) {
            if (n < outputWidth) return false;
            const float maximum = *std::max_element(scores, scores + n);
            const double cutoff = double(maximum) + std::min(-34.0, logCutoff);
            if (!std::isfinite(maximum) || !(bound < cutoff)) return false;
            auto& support = batch.topicSupports[i];
            Eigen::Array<float, TopicSupport::capacity, 1> shifted;
            shifted.setConstant(-std::numeric_limits<float>::infinity());
            int retained = 0;
            for (int j = 0; j < n; ++j) {
                if (scores[j] < cutoff) continue;
                if (retained == TopicSupport::capacity) return false;
                support.ids[retained] = ids[j];
                shifted[retained++] = scores[j] - maximum;
            }
            if (retained < outputWidth) {
                if (std::count_if(scores, scores+n, [&](float x){ return x > bound; }) < outputWidth)
                    return false;
                for (int j = 0; j < n; ++j)
                    if (scores[j] >= cutoff) scores[j] = -std::numeric_limits<float>::infinity();
                while (retained < outputWidth) {
                    float* best = std::max_element(scores, scores+n);
                    support.ids[retained] = ids[best-scores];
                    shifted[retained++] = *best - maximum;
                    *best = -std::numeric_limits<float>::infinity();
                }
            }
            support.store(batch.phi.row(i), shifted, retained);
            return true;
        };
        constexpr int width = TopicSupport::capacity;
        const auto& a = first->prefix;
        std::array<float, width> scores;
        scoreTopics(a.ids.data(), a.size, scores.data());
        if (certify(a.ids.data(), a.size, scores.data(), roundedBound(bestDrop))) return FirstAnchor;
        if constexpr (!ExperimentalSecondAnchorRetry) return FullScore;
        if (!second) return FullScore;
        const auto& b = second->prefix;
        std::array<int, width> extra;
        const int added = std::set_difference(b.ids.begin(), b.ids.begin()+b.size,
            a.ids.begin(), a.ids.begin()+a.size, extra.begin()) - extra.begin();
        if (retryScored) *retryScored += added;
        std::array<float, width> extraScores;
        scoreTopics(extra.data(), added, extraScores.data());
        std::array<int, 2*width> merged;
        std::array<float, 2*width> mergedScores;
        int l = 0, r = 0;
        for (int j = 0; j < a.size + added; ++j) {
            if (r == added || (l < a.size && a.ids[l] < extra[r])) {
                merged[j] = a.ids[l];
                mergedScores[j] = scores[l++];
            } else {
                merged[j] = extra[r];
                mergedScores[j] = extraScores[r++];
            }
        }
        return certify(merged.data(), a.size + added, mergedScores.data(),
                       roundedBound(bestDrop + nextDrop)) ? SecondAnchor : FullScore;
    }
};

#pragma once

#include "topic_support.hpp"
#include "tiles2minibatch.hpp"
#include <tbb/parallel_for.h>

// For each observation, select the anchor whose prefix certifies the largest
// reduction in the upper bound on excluded scores. All neighbors still
// contribute to every candidate score.
class SpatialTopicIndex {
    struct Anchor {
        TopicSupport prefix{};
        float maximum;
        float outside;
    };
    std::vector<Anchor> anchors_;
    std::vector<std::pair<uint32_t, Anchor>> probeAnchors_;

    static int completionShards(uint64_t count) {
        return static_cast<int>(std::clamp<uint64_t>(count / 64, 1, 8));
    }

    static Anchor buildAnchor(const RowMajorMatrixXf& theta, uint32_t id, std::vector<float>& work) {
        const auto row = theta.row(id);
        Anchor anchor{};
        anchor.maximum = row.maxCoeff();
        anchor.outside = anchor.maximum;
        if (!row.allFinite()) anchor.maximum = std::numeric_limits<float>::infinity();
        if (anchor.maximum > 0) return anchor;

        std::copy_n(row.data(), row.size(), work.begin());
        auto firstExcluded = work.begin() + TopicSupport::capacity;
        std::nth_element(work.begin(), firstExcluded, work.end(), std::greater<float>());
        anchor.outside = *firstExcluded;
        // Strict selection omits ties at the threshold and preserves ID order.
        for (int k = 0; k < row.size(); ++k)
            if (row[k] > anchor.outside) anchor.prefix.ids[anchor.prefix.size++] = k;
        return anchor;
    }

    const Anchor* getAnchor(uint32_t id) const {
        if (!anchors_.empty()) return &anchors_[id];
        const auto probe = std::lower_bound(probeAnchors_.begin(), probeAnchors_.end(), id,
            [](const auto& anchor, uint32_t key) { return anchor.first < key; });
        return probe != probeAnchors_.end() && probe->first == id ? &probe->second : nullptr;
    }

public:
    enum Result { FullScore, FirstAnchor, SecondAnchor };
    static constexpr int probeRows = 16;
    static constexpr int minRows = 128;
    static constexpr uint32_t maxEdges = 64;

    static uint64_t memoryBytes(uint64_t anchors, int topics) {
        const auto probeCount = std::min<uint64_t>(anchors, probeRows * maxEdges);
        const int shards = completionShards(anchors);
        const auto maskBytes = shards > 1 ? anchors : 0;
        return tile_memory_bytes(static_cast<long double>(anchors) * sizeof(Anchor) +
            probeCount * sizeof(std::pair<uint32_t, Anchor>) + maskBytes +
            static_cast<long double>(shards) * topics * sizeof(float));
    }
    static bool supports(int k) { return k >= 128; }

    explicit SpatialTopicIndex(const RowMajorMatrixXf& theta) {
        complete(theta);
    }

    // Probe only the prefixes needed by the sampled rows.
    template<size_t N>
    SpatialTopicIndex(const RowMajorMatrixXf& theta, const Minibatch& batch, const std::array<int, N>& rows) {
        std::array<uint32_t, N * maxEdges> ids;
        auto end = ids.begin();
        for (int i : rows) {
            const auto first = batch.rowOffsets[i], last = batch.rowOffsets[i + 1];
            if (last - first <= maxEdges)
                end = std::copy(batch.edgeAnchorIdx.begin() + first, batch.edgeAnchorIdx.begin() + last, end);
        }
        std::sort(ids.begin(), end);
        end = std::unique(ids.begin(), end);
        probeAnchors_.reserve(end - ids.begin());
        std::vector<float> work(theta.cols());
        for (auto id = ids.begin(); id != end; ++id)
            probeAnchors_.emplace_back(*id, buildAnchor(theta, *id, work));
    }

    void complete(const RowMajorMatrixXf& theta, bool parallelRows = false) {
        anchors_.resize(theta.rows());
        const int shards = parallelRows ? std::min(completionShards(anchors_.size() - probeAnchors_.size()),
            tbb::this_task_arena::max_concurrency()) : 1;
        if (shards > 1) {
            std::vector<uint8_t> prepared(anchors_.size(), 0);
            for (auto& [id, anchor] : probeAnchors_) {
                anchors_[id] = std::move(anchor);
                prepared[id] = 1;
            }
            tbb::parallel_for(0, shards, [&](int shard) {
                std::vector<float> work(theta.cols());
                const auto first = anchors_.size() * shard / shards;
                const auto last = anchors_.size() * (shard + 1) / shards;
                for (auto a = first; a < last; ++a)
                    if (!prepared[a]) anchors_[a] = buildAnchor(theta, a, work);
            });
        } else {
            std::vector<float> work(theta.cols());
            auto probe = probeAnchors_.begin();
            for (uint32_t a = 0; a < anchors_.size(); ++a) {
                if (probe != probeAnchors_.end() && probe->first == a) {
                    anchors_[a] = std::move(probe->second);
                    ++probe;
                } else {
                    anchors_[a] = buildAnchor(theta, a, work);
                }
            }
        }
        std::vector<std::pair<uint32_t, Anchor>>().swap(probeAnchors_);
    }

    size_t preparedAnchors() const { return anchors_.size() + probeAnchors_.size(); }

    // By default a failed first-anchor certificate requests full scoring.
    // C++ replays can opt into the experimental second-anchor retry.
    template<bool ExperimentalSecondAnchorRetry = false>
    Result normalize(Minibatch& batch, int i, const RowMajorMatrixXf& beta,
                   const Eigen::VectorXf& featureMax, const RowMajorMatrixXf& theta,
                   int outputWidth, double logCutoff, int* retryScored = nullptr, bool write = true) const {
        const int g = batch.featureIdx[i];
        const auto begin = batch.rowOffsets[i], end = batch.rowOffsets[i + 1];
        if (end - begin > maxEdges || !(featureMax[g] <= 0) || outputWidth < 1 ||
            outputWidth > TopicSupport::capacity) return FullScore;
        double upper = featureMax[g], bestDrop = 0, nextDrop = 0;
        const Anchor* first = nullptr;
        const Anchor* second = nullptr;
        for (auto e = begin; e < end; ++e) {
            const auto* a = getAnchor(batch.edgeAnchorIdx[e]);
            const double w = batch.psiVal[e];
            if (!a || !(w >= 0 && a->maximum <= 0)) return FullScore;
            upper += w * a->maximum;
            const double drop = w * (double(a->maximum) - a->outside);
            if (drop > bestDrop) {
                if constexpr (ExperimentalSecondAnchorRetry) {
                    if (a != first) {
                        second = first;
                        nextDrop = bestDrop;
                    }
                }
                bestDrop = drop;
                first = a;
            } else if constexpr (ExperimentalSecondAnchorRetry) {
                if (a != first && drop > nextDrop) {
                    nextDrop = drop;
                    second = a;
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
        auto certify = [&](const int* ids, int n, const float* scores, double bound) {
            if (n < outputWidth) return false;
            const float maximum = *std::max_element(scores, scores + n);
            const double cutoff = double(maximum) + std::min(TopicSupport::maxLogCutoff, logCutoff);
            if (!std::isfinite(maximum) || !(bound < cutoff)) return false;
            TopicSupport support{};
            TopicSupport::Scores shifted = TopicSupport::Scores::Constant(-std::numeric_limits<float>::infinity());
            int retained = 0;
            for (int j = 0; j < n; ++j) {
                if (scores[j] < cutoff) continue;
                if (retained == TopicSupport::capacity) return false;
                support.ids[retained] = ids[j];
                shifted[retained++] = scores[j] - maximum;
            }
            if (retained < outputWidth) {
                // Extra ranks below the cutoff may tie an unscored topic.
                // Their selection is valid as long as it cannot be outranked.
                if (std::count_if(scores, scores + n, [&](float score) { return score >= bound; }) < outputWidth)
                    return false;
                if (write)
                    support.fillOutputRanks(n, [&](int j) { return scores[j]; }, [&](int j) { return ids[j]; },
                        cutoff, maximum, outputWidth, shifted, retained);
            }
            if (write) {
                support.store(batch.phi.row(i), shifted, retained);
                batch.topicSupports[i] = support;
            }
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

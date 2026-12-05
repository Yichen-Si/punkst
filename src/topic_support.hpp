#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <Eigen/Core>

// The dense row remains available for convergence, output and diffuse fallback.
// Only use indexed arithmetic when all significant probabilities fit here.
struct TopicSupport {
    static constexpr int capacity = 16;
    static constexpr double maxLogCutoff = -34.0;
    std::array<int, capacity> ids;
    int size = 0;  // zero selects the dense Eigen kernel
    using Scores = Eigen::Array<float, capacity, 1>;

    template<class Row>
    bool normalize(Row row, double logRelativeCutoff, int outputWidth, bool write = true) {
        size = 0;
        if (outputWidth < 1 || outputWidth > capacity) return false;
        const float maximum = row.maxCoeff();
        if (!std::isfinite(maximum) || !std::isfinite(logRelativeCutoff)) return false;
        // Retain a margin below float precision even on well-conditioned rows.
        const double cutoff = maximum + std::min(maxLogCutoff, logRelativeCutoff);
        int n = 0;
        // Upper-bound each omitted exponential relative to the winning topic.
        // Skip entire contiguous blocks when they all lie below the cutoff.
        constexpr int block = 16;
        for (int first = 0; first < row.size(); first += block) {
            const int end = std::min<int>(first + block, row.size());
            if (end - first == block && row.template segment<block>(first).maxCoeff() < cutoff)
                continue;
            for (int k = first; k < end; ++k) {
                if (row[k] < cutoff) continue;
                if (n == capacity || !std::isfinite(row[k])) return false;
                ids[n++] = k;
            }
        }
        if (!n) return false;
        if (!write) return true;
        Scores shifted = Scores::Constant(-std::numeric_limits<float>::infinity());
        for (int j = 0; j < n; ++j) {
            shifted[j] = row[ids[j]] - maximum;
        }
        if (n < outputWidth) {
            fillOutputRanks(static_cast<int>(row.size()), [&](int k) { return row[k]; },
                [](int k) { return k; }, cutoff, maximum, outputWidth, shifted, n);
        }
        // Evaluate retained exponentials with Eigen and sum in their original
        // topic positions. Changing the reduction order can destabilize the
        // coupled iteration even when the omitted probabilities are tiny.
        store(row, shifted, n);
        return true;
    }

    // Collect any additional output ranks in one pass over the low-score tail.
    template<class Score, class Topic>
    void fillOutputRanks(int count, Score score, Topic topic, double cutoff, float maximum,
                         int width, Scores& shifted, int& n) {
        struct Rank { float score; int id; };
        std::array<Rank, capacity> tail;
        const int needed = width - n;
        int found = 0;
        for (int j = 0; j < count; ++j) {
            const float value = score(j);
            if (!(value < cutoff) || !std::isfinite(value)) continue;
            const Rank rank{value, topic(j)};
            if (found == needed && value <= tail[found - 1].score) continue;
            int pos = std::min(found, needed - 1);
            while (pos > 0 && value > tail[pos - 1].score) {
                tail[pos] = tail[pos - 1];
                --pos;
            }
            tail[pos] = rank;
            found = std::min(found + 1, needed);
        }
        for (int j = 0; j < found; ++j) {
            ids[n] = tail[j].id;
            shifted[n++] = tail[j].score - maximum;
        }
    }

    template<class Row>
    void store(Row row, const Scores& shifted, int n) {
        const Scores weights = shifted.exp();
        row.setZero();
        for (int j = 0; j < n; ++j) row[ids[j]] = weights[j];
        const float inverseSum = 1.0f / row.sum();
        for (int j = 0; j < n; ++j) row[ids[j]] *= inverseSum;
        size = n;
    }
};

template<class Phi, class Values>
inline float topicDot(const TopicSupport* support, const Phi& phi, const Values& values) {
    if (!support || !support->size) return phi.dot(values);
    float sum = 0;
    for (int j = 0; j < support->size; ++j) {
        const int k = support->ids[j];
        sum += phi[k] * values[k];
    }
    return sum;
}

template<class Target, class Phi>
inline void addTopicRow(Target target, float weight, const Phi& phi, const TopicSupport* support) {
    if (!support || !support->size) {
        target += weight * phi;
        return;
    }
    for (int j = 0; j < support->size; ++j) {
        const int k = support->ids[j];
        target[k] += weight * phi[k];
    }
}

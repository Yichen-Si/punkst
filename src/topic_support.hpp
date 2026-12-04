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
    std::array<int, capacity> ids;
    int size = 0;  // zero selects the dense Eigen kernel

    template<class Row>
    bool normalize(Row row, double logRelativeCutoff, int outputWidth) {
        size = 0;
        const float maximum = row.maxCoeff();
        if (!std::isfinite(maximum) || !std::isfinite(logRelativeCutoff)) return false;
        // Retain a margin below float precision even on well-conditioned rows.
        const double cutoff = maximum + std::min(-34.0, logRelativeCutoff);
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
        // Include the requested output ranks even when their probabilities
        // are far below the inference budget.
        if (outputWidth > capacity || !n) return false;
        Eigen::Array<float, capacity, 1> shifted =
            Eigen::Array<float, capacity, 1>::Constant(-std::numeric_limits<float>::infinity());
        for (int j = 0; j < n; ++j) {
            shifted[j] = row[ids[j]] - maximum;
        }
        if (n < outputWidth) {
            // Exact additional ranks from the remaining logits.
            for (int j = 0; j < n; ++j) row[ids[j]] = -std::numeric_limits<float>::infinity();
            while (n < outputWidth) {
                Eigen::Index index;
                const float value = row.maxCoeff(&index);
                if (!std::isfinite(value)) break;
                ids[n] = static_cast<int>(index);
                shifted[n++] = value - maximum;
                row[index] = -std::numeric_limits<float>::infinity();
            }
        }
        // Evaluate retained exponentials with Eigen and sum in their original
        // topic positions. Changing the reduction order can destabilize the
        // coupled iteration even when the omitted probabilities are tiny.
        store(row, shifted, n);
        return true;
    }

    template<class Row>
    void store(Row row, const Eigen::Array<float, capacity, 1>& shifted, int n) {
        const Eigen::Array<float, capacity, 1> weights = shifted.exp();
        row.setZero();
        for (int j = 0; j < n; ++j) row[ids[j]] = weights[j];
        row *= 1.0f / row.sum();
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

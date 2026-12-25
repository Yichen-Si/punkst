#pragma once

#include "utils_sys.hpp"

#include <Eigen/Core>
#include <tbb/task_arena.h>

#include <mutex>

namespace cooc_init {

struct Ranking {
    std::vector<uint32_t> feature; // rank -> feature index
    std::vector<uint32_t> rank;    // feature index -> rank
};

// Stable ranking puts the most frequent pairs in the leading block.
Ranking rank_features(const std::vector<double>& counts);

struct CoOccurrence {
    std::vector<int> featureToRow;
    Eigen::VectorXd scale;
    double maxValue = 0, sum = 0, squaredNorm = 0, s0 = 0;
    uint64_t nnz = 0;

    Eigen::Index denseFeatures() const { return dense.rows(); }
    Eigen::MatrixXd multiply(const Eigen::MatrixXd& input, tbb::task_arena& arena) const;

private:
    friend class PairReducer;
    Eigen::MatrixXd dense;
    std::vector<size_t> offsets;
    std::vector<int> columns;
    std::vector<double> values;
};

class PairReducer {
    struct Pair {
        uint32_t a, b;
        double value;
    };

    static constexpr size_t kBufferPairs = size_t(1) << 22;

public:
    // Each worker reduces its own batches before updating the shared dense
    // block and writing pairs that touch trailing ranks to scratch.
    class Worker {
    public:
        Worker(std::filesystem::path prefix, PairReducer& owner)
            : prefix_(std::move(prefix)), owner_(&owner) {}

        void add(uint32_t a, uint32_t b, double weight) {
            if (a > b) std::swap(a, b);
            rows_.push_back({a, b, a == b ? 2 * weight : weight});
            if (rows_.size() == kBufferPairs) flush();
        }

    private:
        friend class PairReducer;
        std::filesystem::path path();
        std::filesystem::path merge(const std::vector<std::filesystem::path>& runs, size_t begin, size_t end);
        std::filesystem::path finish();
        void flush();

        std::filesystem::path prefix_;
        PairReducer* owner_;
        size_t serial_ = 0;
        uint64_t scratchRecords_ = 0;
        std::vector<Pair> rows_;
        SortedRunLevels levels_;
    };

    explicit PairReducer(uint32_t denseFeatures);
    static size_t workerBufferBytes();
    std::filesystem::path finish(std::vector<Worker>& workers, const std::filesystem::path& directory,
        uint64_t& scratchRecords);
    CoOccurrence build(const std::filesystem::path& path, const Ranking& ranking,
        uint64_t sampled, double pseudocount, int topics, long double solverWidth, uint64_t ram);

private:
    void add_dense(const std::vector<Pair>& sorted);
    static bool pair_less(const Pair& a, const Pair& b);
    static void write_pair(std::ofstream& output, const Pair& pair);
    static void merge_pairs(const std::vector<std::filesystem::path>& paths,
        size_t begin, size_t end, const std::filesystem::path& out);
    template<class Visit>
    static void read_pairs(const std::filesystem::path& path, Visit visit);

    Eigen::MatrixXd dense_;
    std::vector<std::mutex> locks_;
};

} // namespace cooc_init

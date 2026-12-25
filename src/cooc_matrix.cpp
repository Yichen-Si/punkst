#include "cooc_matrix.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <numeric>

namespace cooc_init {
using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
namespace fs = std::filesystem;

namespace {
void add_count(uint64_t& total, uint64_t count) {
    if (UINT64_MAX - total < count) error("Co-occurrence count overflow");
    total += count;
}

} // namespace

Ranking rank_features(const std::vector<double>& counts) {
    Ranking ranking;
    ranking.feature.resize(counts.size());
    std::iota(ranking.feature.begin(), ranking.feature.end(), 0u);
    std::stable_sort(ranking.feature.begin(), ranking.feature.end(), [&](uint32_t a, uint32_t b) {
        return counts[a] > counts[b];
    });
    ranking.rank.resize(ranking.feature.size());
    for (uint32_t r = 0; r < ranking.feature.size(); ++r) ranking.rank[ranking.feature[r]] = r;
    return ranking;
}

bool PairReducer::pair_less(const Pair& a, const Pair& b) {
    return std::tie(a.a, a.b) < std::tie(b.a, b.b);
}

void PairReducer::write_pair(std::ofstream& output, const Pair& pair) {
    output.write(reinterpret_cast<const char*>(&pair), sizeof(pair));
}

// Merge bounded sorted runs, reducing repeated gene pairs at every level.
void PairReducer::merge_pairs(const std::vector<fs::path>& paths, size_t begin, size_t end, const fs::path& out) {
    std::vector<std::ifstream> inputs(end - begin);
    std::vector<Pair> next(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        inputs[i].open(paths[begin + i], std::ios::binary);
        if (!inputs[i]) error("Cannot open co-occurrence scratch run");
    }
    std::ofstream output(out, std::ios::binary);
    std::optional<Pair> current;
    merge_sorted_records(inputs.size(), [&](size_t i) { return read_fixed_record(inputs[i], next[i]); },
        [&](size_t i, size_t j) {
            if (pair_less(next[j], next[i])) return true;
            if (pair_less(next[i], next[j])) return false;
            return i > j;
        }, [&](size_t i) {
            if (current && !pair_less(*current, next[i])) {
                current->value += next[i].value;
            } else {
                if (current) write_pair(output, *current);
                current = next[i];
            }
        });
    if (current) write_pair(output, *current);
    output.close();
    if (!output) error("Cannot write co-occurrence scratch run");
}

PairReducer::PairReducer(uint32_t denseFeatures)
    : dense_(MatrixXd::Zero(denseFeatures, denseFeatures)),
      locks_(std::min<uint32_t>(denseFeatures, 256)) {}

size_t PairReducer::workerBufferBytes() {
    return kBufferPairs * sizeof(Pair);
}

// Store a <= b at (b, a) so each sorted batch walks down contiguous columns.
void PairReducer::add_dense(const std::vector<Pair>& sorted) {
    const uint32_t n = static_cast<uint32_t>(dense_.rows());
    std::unique_lock<std::mutex> held;
    size_t heldStripe = SIZE_MAX;
    for (const Pair& p : sorted) {
        if (p.a >= n) break;
        if (p.b >= n) continue;
        const size_t stripe = static_cast<size_t>(p.a) * locks_.size() / n;
        if (stripe != heldStripe) {
            held = std::unique_lock<std::mutex>(locks_[stripe]);
            heldStripe = stripe;
        }
        dense_(p.b, p.a) += p.value;
    }
}

fs::path PairReducer::Worker::path() {
    return prefix_.string() + "." + std::to_string(serial_++);
}

fs::path PairReducer::Worker::merge(const std::vector<fs::path>& runs, size_t begin, size_t end) {
    auto out = path();
    merge_pairs(runs, begin, end, out);
    return out;
}

void PairReducer::Worker::flush() {
    if (rows_.empty()) return;
    std::sort(rows_.begin(), rows_.end(), pair_less);
    size_t last = 0;
    for (size_t i = 1; i < rows_.size(); ++i) {
        if (pair_less(rows_[last], rows_[i])) rows_[++last] = rows_[i];
        else rows_[last].value += rows_[i].value;
    }
    rows_.resize(last + 1);
    owner_->add_dense(rows_);
    const uint32_t leading = owner_->dense_.rows();
    fs::path out;
    std::ofstream file;
    for (const Pair& pair : rows_) {
        if (pair.b < leading) continue;
        if (!file.is_open()) {
            out = path();
            file.open(out, std::ios::binary);
            if (!file) error("Cannot create co-occurrence scratch run");
        }
        write_pair(file, pair);
        ++scratchRecords_;
    }
    rows_.clear();
    if (!file.is_open()) return;
    file.close();
    if (!file) error("Cannot write co-occurrence scratch run");
    levels_.append(out, [this](const auto& runs, size_t begin, size_t end) {
        return merge(runs, begin, end);
    });
}

fs::path PairReducer::Worker::finish() {
    flush();
    std::vector<Pair>().swap(rows_);
    return levels_.finish([this](const auto& runs, size_t begin, size_t end) {
        return merge(runs, begin, end);
    }, [this] {
        auto out = path();
        std::ofstream file(out, std::ios::binary);
        file.close();
        if (!file) error("Cannot create empty co-occurrence scratch run");
        return out;
    });
}

fs::path PairReducer::finish(std::vector<Worker>& workers, const fs::path& directory,
    uint64_t& scratchRecords) {
    std::vector<fs::path> runs;
    runs.reserve(workers.size());
    for (auto& worker : workers) {
        runs.push_back(worker.finish());
        add_count(scratchRecords, worker.scratchRecords_);
    }
    size_t serial = 0;
    merge_file_runs(runs, [&](size_t begin, size_t end) {
        const auto path = directory / ("merge-" + std::to_string(serial++));
        merge_pairs(runs, begin, end, path);
        return path;
    });
    return runs.front();
}

template<class Visit>
void PairReducer::read_pairs(const fs::path& path, Visit visit) {
    std::ifstream input(path, std::ios::binary);
    if (!input) error("Cannot reopen co-occurrence matrix scratch data");
    for (Pair pair; read_fixed_record(input, pair);) visit(pair);
}

MatrixXd CoOccurrence::multiply(const MatrixXd& input, tbb::task_arena& arena) const {
    using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const RowMatrix rows = input;
    RowMatrix result(rows.rows(), rows.cols());
    arena.execute([&] {
        tbb::parallel_for(tbb::blocked_range<Index>(0, rows.rows(), 64), [&](const auto& range) {
            const Index start = range.begin(), end = range.end();
            result.middleRows(start, end - start).setZero();
            if (start < dense.rows()) {
                const Index count = std::min(end, dense.rows()) - start;
                result.middleRows(start, count).noalias() =
                    dense.middleRows(start, count) * rows.topRows(dense.rows());
            }
            for (Index i = start; i < end; ++i) {
                for (size_t p = offsets[i]; p < offsets[i + 1]; ++p)
                    result.row(i) += values[p] * rows.row(columns[p]);
            }
        });
    });
    return result;
}

CoOccurrence PairReducer::build(const fs::path& path, const Ranking& ranking,
    uint64_t sampled, double pseudocount, int topics, long double solverWidth, uint64_t ram) {
    CoOccurrence matrix;
    const uint32_t ranks = static_cast<uint32_t>(ranking.feature.size());
    const uint32_t leading = static_cast<uint32_t>(dense_.rows());
    VectorXd degree = VectorXd::Zero(ranks);
    for (uint32_t a = 0; a < leading; ++a) {
        for (uint32_t b = a; b < leading; ++b) {
            const double value = dense_(b, a);
            degree(a) += 2 * value;
            if (b != a) degree(b) += 2 * value;
        }
    }
    read_pairs(path, [&](const Pair& p) {
        degree(p.a) += 2 * p.value;
        if (p.b != p.a) degree(p.b) += 2 * p.value;
    });
    if (!(degree.sum() > 0) || !degree.allFinite()) error("Co-occurrence graph has no finite positive edge mass");
    std::vector<int> rankToRow(ranks, -1);
    std::vector<uint32_t> active;
    for (uint32_t r = 0; r < ranks; ++r) {
        if (degree(r) > 0) {
            rankToRow[r] = static_cast<int>(active.size());
            active.push_back(r);
        }
    }
    if (active.size() < static_cast<size_t>(topics))
        error("Co-occurrence graph has fewer active genes than requested topics");
    const int dense = static_cast<int>(std::lower_bound(active.begin(), active.end(), leading) - active.begin());
    matrix.featureToRow.assign(ranks, -1);
    matrix.scale.resize(active.size());
    matrix.s0 = pseudocount * (degree.sum() / sampled);
    if (!std::isfinite(matrix.s0)) error("Nonfinite co-occurrence pseudocount");
    for (size_t row = 0; row < active.size(); ++row) {
        matrix.featureToRow[ranking.feature[active[row]]] = static_cast<int>(row);
        matrix.scale(row) = std::sqrt(degree(active[row]) + matrix.s0);
    }
    if (!matrix.scale.allFinite()) error("Nonfinite co-occurrence normalization scale");

    matrix.offsets.assign(active.size() + 1, 0);
    read_pairs(path, [&](const Pair& p) {
        const int a = rankToRow[p.a], b = rankToRow[p.b];
        add_count(matrix.nnz, a == b ? 1 : 2);
        if (a < dense && b < dense) error("Leading co-occurrence pair found in scratch data");
        ++matrix.offsets[a + 1];
        if (a != b) ++matrix.offsets[b + 1];
    });
    std::partial_sum(matrix.offsets.begin(), matrix.offsets.end(), matrix.offsets.begin());
    const size_t entries = matrix.offsets.back();
    const long double width = std::min<long double>(active.size(), solverWidth);
    // The leading block is already resident; inactive leading features need a compacted copy.
    const long double copy = dense < static_cast<int>(leading) ?
        static_cast<long double>(dense) * dense * sizeof(double) : 0;
    const long double estimate = copy
        + static_cast<long double>(entries) * (sizeof(double) + sizeof(int))
        + 20 * width * active.size() * sizeof(double) + 8 * width * width * sizeof(double)
        + process_rss_bytes().value_or(0);
    if (ram && estimate > ram)
        error("Estimated matrix and solver memory %.2Lf GB exceeds --max-ram-gb",
            estimate / 1e9L);

    const auto record = [&](double value, bool diagonal) {
        if (value == 0) return;
        const int multiplicity = diagonal ? 1 : 2;
        add_count(matrix.nnz, multiplicity);
        matrix.maxValue = std::max(matrix.maxValue, value);
        matrix.sum += multiplicity * value;
        matrix.squaredNorm += multiplicity * value * value;
    };
    if (dense == static_cast<int>(leading)) {
        for (int a = 0; a < dense; ++a) {
            for (int b = a; b < dense; ++b) {
                const double value = dense_(b, a) / matrix.scale(a) / matrix.scale(b);
                dense_(b, a) = value;
                dense_(a, b) = value;
                record(value, a == b);
            }
        }
        matrix.dense = std::move(dense_);
    } else {
        matrix.dense.resize(dense, dense);
        for (int a = 0; a < dense; ++a) {
            for (int b = a; b < dense; ++b) {
                const double value = dense_(active[b], active[a]) / matrix.scale(a) / matrix.scale(b);
                matrix.dense(b, a) = value;
                matrix.dense(a, b) = value;
                record(value, a == b);
            }
        }
        dense_.resize(0, 0);
    }

    matrix.columns.resize(entries);
    matrix.values.resize(entries);
    auto cursor = matrix.offsets;
    const auto put = [&](int a, int b, double value) {
        const size_t at = cursor[a]++;
        matrix.columns[at] = b;
        matrix.values[at] = value;
    };
    read_pairs(path, [&](const Pair& p) {
        const int a = rankToRow[p.a], b = rankToRow[p.b];
        const double value = p.value / matrix.scale(a) / matrix.scale(b);
        put(a, b, value);
        if (a != b) put(b, a, value);
        const int multiplicity = a == b ? 1 : 2;
        matrix.maxValue = std::max(matrix.maxValue, value);
        matrix.sum += multiplicity * value;
        matrix.squaredNorm += multiplicity * value * value;
    });
    if (!(matrix.squaredNorm > 0) || !std::isfinite(matrix.squaredNorm))
        error("Normalized co-occurrence matrix has invalid norm");
    return matrix;
}

} // namespace cooc_init

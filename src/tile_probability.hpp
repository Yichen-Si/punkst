#pragma once

#include "numerical_utils.hpp"
#include "utils_sys.hpp"

#include <array>
#include <iomanip>
#include <queue>
#include <set>

class TileProbabilitySums {
public:
    using Key = std::array<uint32_t, 4>; // source pair, then factor pair
    using Partial = std::map<Key, double>;

    TileProbabilitySums(const std::vector<uint32_t>& offsets, int threads,
        uint64_t budget, const std::filesystem::path& parent)
        : offsets_(offsets), parent_(parent),
          localLimit_(budget ? std::clamp<uint64_t>(budget / (256ULL * std::max(1, threads)), 64, 262144) : 262144),
          totalLimit_(budget ? std::max<uint64_t>(64, budget / 256) : 4194304) {}

    size_t localLimit() const { return localLimit_; }

    bool hasPairedTopLabels(const std::vector<int32_t>& ks, const std::vector<float>& ps) const {
        const auto second = offsets_[1];
        return ks[0] >= 0 && std::isfinite(ps[0]) && ps[0] >= 0 &&
            ks[second] >= 0 && std::isfinite(ps[second]) && ps[second] >= 0;
    }

    template<class Width, class Pair>
    static void accumulate_records(size_t n, double weight, Partial& sums,
                                   const Width& width, const Pair& pair) {
        const auto valid = [](int32_t id, double probability) {
            return id >= 0 && std::isfinite(probability) && probability > 0;
        };
        for (uint32_t a = 0; a < n; ++a) {
            const auto aWidth = width(a);
            for (size_t i = 0; i < aWidth; ++i) {
                const auto [x, p] = pair(a, i);
                if (!valid(x, p)) continue;
                const auto mass = weight * p;
                sums[{a, UINT32_MAX, static_cast<uint32_t>(x), 0}] += mass;
                for (size_t j = i; j < aWidth; ++j) {
                    const auto [y, q] = pair(a, j);
                    if (valid(y, q)) sums[{a, a, static_cast<uint32_t>(std::min(x, y)),
                        static_cast<uint32_t>(std::max(x, y))}] += mass * q;
                }
                for (uint32_t b = a + 1; b < n; ++b) {
                    const auto bWidth = width(b);
                    for (size_t j = 0; j < bWidth; ++j) {
                        const auto [y, q] = pair(b, j);
                        if (valid(y, q)) sums[{a, b, static_cast<uint32_t>(x),
                            static_cast<uint32_t>(y)}] += mass * q;
                    }
                }
            }
        }
    }

    void accumulate(const std::vector<int32_t>& ks, const std::vector<float>& ps,
        Partial& sums, const std::vector<uint32_t>& keepRanks = {}, double count = 1) const {
        accumulate_records(offsets_.size() - 1, count, sums, [&](size_t model) {
            const auto stored = offsets_[model + 1] - offsets_[model];
            return keepRanks.empty() ? stored : std::min(keepRanks[model], stored);
        }, [&](size_t model, size_t rank) {
            const auto i = offsets_[model] + rank;
            return std::make_pair(ks[i], static_cast<double>(ps[i]));
        });
    }

    void submit(Partial& local, bool force = false) {
        if (local.empty() || (!force && local.size() < localLimit_)) return;
        const std::lock_guard<std::mutex> lock(mutex_);
        sums_.merge(local);
        for (const auto& [key, value] : local) sums_.at(key) += value;
        local.clear();
        if (sums_.size() >= totalLimit_) spill();
    }

    void write(const std::string& prefix, int digits) {
        if (runs_.empty()) {
            auto it = sums_.begin();
            while (it != sums_.end()) {
                const auto begin = it;
                const auto series = seriesOf(it->first);
                do { ++it; } while (it != sums_.end() && seriesOf(it->first) == series);
                writeSeries(prefix, digits, series, [&](const auto& read) {
                    for (auto jt = begin; jt != it; ++jt) read(Record{jt->first, jt->second});
                });
            }
        } else {
            spill();
            merge_file_runs(runs_, [&](size_t begin, size_t end) { return mergeRuns(begin, end); });
            std::ifstream in(runs_.front(), std::ios::binary), reread(runs_.front(), std::ios::binary);
            Record record;
            for (uint64_t start = 0; read_fixed_record(in, record); ) {
                const auto series = seriesOf(record.key);
                uint64_t end = start + 1;
                while (read_fixed_record(in, record) && seriesOf(record.key) == series) ++end;
                writeSeries(prefix, digits, series, [&](const auto& read) {
                    reread.seekg(static_cast<std::streamoff>(start * sizeof(Record)));
                    for (uint64_t i = start; i < end; ++i) {
                        Record row;
                        if (!read_fixed_record(reread, row)) error("Probability summary: missing spill record");
                        read(row);
                    }
                });
                start = end;
                if (in.eof()) break;
                in.seekg(static_cast<std::streamoff>(start * sizeof(Record)));
            }
        }
        for (uint32_t i = 0; i + 1 < offsets_.size(); ++i) {
            for (uint32_t j = i; j + 1 < offsets_.size(); ++j) {
                const Series series{i, j};
                if (!written_.count(series)) writeSeries(prefix, digits, series, [](const auto&) {});
            }
            const Series marginal{i, UINT32_MAX};
            if (!written_.count(marginal)) writeSeries(prefix, digits, marginal, [](const auto&) {});
        }
    }

private:
    using Series = std::pair<uint32_t, uint32_t>;
    struct Record { Key key; double value; };
    static Series seriesOf(const Key& key) { return {key[0], key[1]}; }

    std::filesystem::path nextPath() {
        if (!scratch_.enabled) scratch_.init(parent_);
        return scratch_.path / std::to_string(next_++);
    }
    static void appendRecord(std::ofstream& out, const Record& record) {
        out.write(reinterpret_cast<const char*>(&record), sizeof(record));
    }
    void spill() {
        if (sums_.empty()) return;
        const auto path = nextPath();
        std::ofstream out(path, std::ios::binary);
        for (const auto& [key, value] : sums_) appendRecord(out, {key, value});
        out.close();
        if (!out) error("Probability summary: cannot write spill %s", path.c_str());
        sums_.clear();
        runs_.push_back(path);
    }
    std::filesystem::path mergeRuns(size_t begin, size_t end) {
        std::vector<std::ifstream> inputs(end - begin);
        std::vector<Record> rows(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) {
            inputs[i].open(runs_[begin + i], std::ios::binary);
            if (!inputs[i]) error("Probability summary: cannot open spill run");
        }
        const auto path = nextPath();
        std::ofstream out(path, std::ios::binary);
        std::optional<Record> sum;
        merge_sorted_records(inputs.size(),
            [&](size_t i) { return read_fixed_record(inputs[i], rows[i]); },
            [&](size_t a, size_t b) { return std::tie(rows[a].key, a) > std::tie(rows[b].key, b); },
            [&](size_t i) {
                if (!sum || sum->key != rows[i].key) {
                    if (sum) appendRecord(out, *sum);
                    sum = Record{rows[i].key, 0};
                }
                sum->value += rows[i].value;
            });
        if (sum) appendRecord(out, *sum);
        out.close();
        if (!out) error("Probability summary: cannot merge spill %s", path.c_str());
        return path;
    }

    template<class ReadRows>
    void writeSeries(const std::string& prefix, int digits, Series series, ReadRows rows) {
        const auto [a, b] = series;
        const bool marginal = b == UINT32_MAX;
        const bool cross = !marginal && a != b;
        std::string path = prefix + ".";
        if (offsets_.size() > 2) path += std::to_string(a);
        if (cross) path += "v" + std::to_string(b) + ".cross.tsv";
        else {
            if (offsets_.size() > 2) path += ".";
            path += marginal ? "marginal.tsv" : "joint.tsv";
        }
        std::unique_ptr<FILE, decltype(&std::fclose)> out(std::fopen(path.c_str(), "w"), &std::fclose);
        if (!out) error("Probability summary: cannot open %s", path.c_str());
        if (marginal) {
            std::fputs("#K\tSum\n", out.get());
            rows([&](const Record& r) { std::fprintf(out.get(), "%u\t%.*e\n", r.key[2], digits, r.value); });
        } else if (!cross) {
            std::fputs("#K1\tK2\tJoint\n", out.get());
            rows([&](const Record& r) { std::fprintf(out.get(), "%u\t%u\t%.*e\n", r.key[2], r.key[3], digits, r.value); });
        } else {
            std::map<uint32_t, double> rowTotals, columnTotals;
            double mass = 0.0, pseudo = 0.5;
            rows([&](const Record& r) {
                if (r.key[2] == UINT32_MAX) return;
                rowTotals[r.key[2]] += r.value;
                columnTotals[r.key[3]] += r.value;
                mass += r.value;
                if (r.value > 0) pseudo = std::min(pseudo, r.value);
            });
            pseudo *= 0.5;
            std::fputs("#K1\tK2\tJoint\tlog10pval\tlog2OR\n", out.get());
            rows([&](const Record& r) {
                if (r.key[2] == UINT32_MAX) return;
                const double x = r.value, row = rowTotals[r.key[2]], col = columnTotals[r.key[3]];
                const auto stats = chisq2x2_log10p(x, std::max(0., row - x), std::max(0., col - x),
                    std::max(0., mass - row - col + x), pseudo);
                const double odds = std::log2(x + pseudo) - std::log2(row * (col / mass) + pseudo);
                std::fprintf(out.get(), "%u\t%u\t%.*e\t%.4e\t%.4e\n",
                    r.key[2], r.key[3], digits, x, stats.second, odds);
            });
        }
        if (std::fclose(out.release()) != 0) error("Probability summary: cannot write %s", path.c_str());
        written_.insert(series);
    }

    const std::vector<uint32_t>& offsets_;
    std::filesystem::path parent_;
    size_t localLimit_, totalLimit_;
    ScopedTempDir scratch_;
    size_t next_ = 0;
    std::mutex mutex_;
    Partial sums_;
    std::vector<std::filesystem::path> runs_;
    std::set<Series> written_;
};

struct PairedProbabilityCoverage {
    double total = 0, both = 0;

    bool observe(bool hasBoth, double count = 1) {
        total += count;
        if (hasBoth) both += count;
        return hasBoth;
    }

    void merge(const PairedProbabilityCoverage& other) {
        total += other.total;
        both += other.both;
    }

    void write(TileProbabilitySums& sums, const std::string& prefix, int digits) const {
        sums.write(prefix, digits);
        std::ofstream file(prefix + ".coverage.tsv");
        file << "total_count\tboth_count\n" << std::setprecision(17) << total << '\t' << both << '\n';
        file.close();
        if (!file) error("Cannot write probability summary coverage");
    }
};

inline void check_probability_rank_limits(const std::vector<uint32_t>& ranks, size_t models) {
    if (!ranks.empty() && (ranks.size() != models ||
            std::any_of(ranks.begin(), ranks.end(), [](uint32_t rank) { return rank == 0; }))) {
        error("--k2keep requires a positive rank limit for each prob-dot model");
    }
}

inline double probability_tsv_count(const std::string& line, int32_t countColumn) {
    if (countColumn < 0) return 1;
    std::vector<std::string> fields;
    split(fields, "\t", line, static_cast<uint32_t>(countColumn) + 1, true, false, true);
    double count;
    if (fields.size() <= static_cast<size_t>(countColumn) ||
        !str2num<double>(fields[countColumn], count) || !std::isfinite(count) ||
        count >= 0x1p64 || count < 0 || std::floor(count) != count) {
        error("Invalid integer count for prob-dot");
    }
    return count;
}

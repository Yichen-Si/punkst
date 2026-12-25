#include "cooc_init.hpp"
#include "kdtree_utils.hpp"
#include "punkst.h"
#include "tile_io.hpp"
#include "tile_work.hpp"
#include "../ext/delaunator/delaunator.hpp"

#include <json.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <array>
#include <iomanip>
#include <numeric>

namespace {
using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Json = nlohmann::json;
namespace fs = std::filesystem;

struct Options {
    std::string input, index, features, out, tempDir;
    std::string graph = "delaunay", method = "nmf";
    int x = 0, y = 1, feature = 2, count = -1, topics = 0, threads = 1;
    int seed = 1, knn = 6, denseGenes = 5500, nmfIterations = 100, icaIterations = 1000;
    double densityCap = 5, pseudocount = 10, nmfTolerance = 1e-3, icaTolerance = 1e-5, maxRamGb = 0;
};

struct Features {
    std::vector<std::string> names;
    std::vector<double> counts;
    std::unordered_map<std::string, uint32_t> ids;
    double total = 0;
};

Features read_features(const std::string& path) {
    Features result;
    TextLineReader reader(path, true);
    std::vector<std::string> fields;
    for (std::string line; reader.getline(line);) {
        if (line.empty() || line.front() == '#') continue;
        split(fields, "\t", line);
        double count = 0;
        if (fields.size() < 2 || fields[0].empty() || !str2num(fields[1], count) ||
            !std::isfinite(count) || count < 0)
            error("Invalid feature name or molecule total in %s: %s", path.c_str(), line.c_str());
        if (result.names.size() >= INT32_MAX) error("Too many features");
        if (!result.ids.emplace(fields[0], result.names.size()).second)
            error("Duplicate feature in %s: %s", path.c_str(), fields[0].c_str());
        result.names.push_back(fields[0]);
        result.counts.push_back(count);
        result.total += count;
    }
    if (!(result.total > 0) || !std::isfinite(result.total)) error("Feature count total must be finite and positive");
    return result;
}

void add_count(uint64_t& total, uint64_t count) {
    if (UINT64_MAX - total < count) error("Co-occurrence count overflow");
    total += count;
}

struct Pair {
    uint32_t a, b;
    double value;
};

bool pair_less(const Pair& a, const Pair& b) {
    return std::tie(a.a, a.b) < std::tie(b.a, b.b);
}

void write_pair(std::ofstream& output, const Pair& pair) {
    output.write(reinterpret_cast<const char*>(&pair), sizeof(pair));
}

// Merge bounded sorted runs, reducing repeated gene pairs at every level.
void merge_pairs(const std::vector<fs::path>& paths, size_t begin, size_t end, const fs::path& out) {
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

class PairRuns {
    auto merger() {
        return [this](const std::vector<fs::path>& runs, size_t begin, size_t end) {
            auto out = path();
            merge_pairs(runs, begin, end, out);
            return out;
        };
    }

public:
    explicit PairRuns(fs::path prefix) : prefix_(std::move(prefix)) {}
    void add(uint32_t a, uint32_t b, double weight) {
        if (a > b) std::swap(a, b);
        rows_.push_back({a, b, a == b ? 2 * weight : weight});
        if (rows_.size() == (1u << 18)) flush();
    }
    fs::path finish() {
        flush();
        return levels_.finish(merger(), [&] {
            auto out = path();
            std::ofstream file(out, std::ios::binary);
            file.close();
            if (!file) error("Cannot create empty co-occurrence scratch run");
            return out;
        });
    }

private:
    fs::path path() { return prefix_.string() + "." + std::to_string(serial_++); }
    void flush() {
        if (rows_.empty()) return;
        std::sort(rows_.begin(), rows_.end(), pair_less);
        auto out = path();
        std::ofstream file(out, std::ios::binary);
        Pair current = rows_.front();
        for (size_t i = 1; i < rows_.size(); ++i) {
            if (pair_less(current, rows_[i])) {
                write_pair(file, current);
                current = rows_[i];
            } else {
                current.value += rows_[i].value;
            }
        }
        write_pair(file, current);
        file.close();
        if (!file) error("Cannot write co-occurrence scratch run");
        rows_.clear();
        levels_.append(out, merger());
    }

    fs::path prefix_;
    size_t serial_ = 0;
    std::vector<Pair> rows_;
    SortedRunLevels levels_;
};

struct Stats {
    uint64_t records = 0, eligible = 0, sampled = 0, vertices = 0;
    uint64_t candidateEdges = 0, spatialEdges = 0, fallbacks = 0;
    long double spatialMoleculeEdges = 0, coincidentMoleculeEdges = 0;

    void merge(const Stats& other) {
        add_count(records, other.records);
        add_count(eligible, other.eligible);
        add_count(sampled, other.sampled);
        add_count(vertices, other.vertices);
        add_count(candidateEdges, other.candidateEdges);
        add_count(spatialEdges, other.spatialEdges);
        add_count(fallbacks, other.fallbacks);
        spatialMoleculeEdges += other.spatialMoleculeEdges;
        coincidentMoleculeEdges += other.coincidentMoleculeEdges;
    }
};

using XY = std::array<double, 2>;
using Edge = std::pair<uint32_t, uint32_t>;

void unique_edges(std::vector<Edge>& edges) {
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
}

bool triangulate(const std::vector<XY>& points, std::vector<Edge>& edges) {
    std::vector<double> coords;
    coords.reserve(2 * points.size());
    // Center at the first coordinate to avoid feeding large global offsets to
    // the triangle predicates.
    for (const XY& xy : points) {
        coords.push_back(xy[0] - points.front()[0]);
        coords.push_back(xy[1] - points.front()[1]);
    }
    try {
        const delaunator::Delaunator triangulation(coords);
        const auto& triangles = triangulation.triangles;
        if (triangles.empty() || triangles.size() % 3) return false;
        std::vector<bool> seen(points.size(), false);
        for (size_t i = 0; i < triangles.size(); ++i) {
            const auto a = triangles[i], b = triangles[i % 3 == 2 ? i - 2 : i + 1];
            if (a >= points.size() || b >= points.size() || a == b) return false;
            seen[a] = true;
            if (a < b || triangulation.halfedges[i] == delaunator::INVALID_INDEX)
                edges.emplace_back(std::min(a, b), std::max(a, b));
        }
        unique_edges(edges);
        return edges.size() <= 3 * points.size() - 6 &&
            std::all_of(seen.begin(), seen.end(), [](bool value) { return value; });
    } catch (const std::runtime_error&) {
        return false;
    }
}

std::vector<Edge> make_edges(const std::vector<XY>& points, const Options& options, Stats& stats) {
    if (points.size() < 2) return {};
    if (points.size() == 2) return {{0, 1}};
    std::vector<Edge> edges;
    if (options.graph == "delaunay") {
        if (triangulate(points, edges)) return edges;
        ++stats.fallbacks;
        edges.clear();
    }
    KDTreeVectorOfVectorsAdaptor<std::vector<XY>, double, 2> tree(2, points);
    const size_t count = std::min(points.size(), static_cast<size_t>(options.knn) + 1);
    std::vector<size_t> ids(count);
    std::vector<double> distances(count);
    for (size_t i = 0; i < points.size(); ++i) {
        tree.query(points[i].data(), count, ids.data(), distances.data());
        int added = 0;
        for (size_t j : ids) {
            if (j == i) continue;
            edges.emplace_back(std::min(i, j), std::max(i, j));
            if (++added == options.knn) break;
        }
    }
    unique_edges(edges);
    return edges;
}

double quantile(std::vector<double>& values, double fraction) {
    const double rank = fraction * (values.size() - 1);
    const size_t lower = static_cast<size_t>(rank);
    auto pivot = values.begin() + lower;
    std::nth_element(values.begin(), pivot, values.end());
    if (lower + 1 == values.size()) return *pivot;
    const double upper = *std::min_element(pivot + 1, values.end());
    return *pivot + (rank - lower) * (upper - *pivot);
}

struct Observation {
    XY xy;
    uint32_t gene;
    uint64_t count;
};

Stats process_tile(const Options& options, const Features& features, const IndexHeader& header,
    const IndexEntryF& tile, double probability, PairRuns& pairs) {
    Stats stats;
    BoundedReadline reader(options.input, tile.st, tile.ed, true);
    const size_t fieldCount = 1 + static_cast<size_t>(
        std::max({options.x, options.y, options.feature, options.count}));
    std::seed_seq seed{static_cast<uint32_t>(options.seed),
        static_cast<uint32_t>(tile.row), static_cast<uint32_t>(tile.col)};
    std::mt19937_64 rng(seed);
    std::vector<Observation> rows;
    std::vector<std::string> fields;
    for (std::string line; reader.next(line);) {
        if (line.empty() || line.front() == '#') continue;
        ++stats.records;
        split(fields, "\t", line, fieldCount, true, false, true);
        if (fields.size() < fieldCount) error("Too few columns in indexed molecule TSV");
        const auto feature = features.ids.find(fields[options.feature]);
        if (feature == features.ids.end()) continue;
        int64_t count = 1;
        if (options.count >= 0 && (!str2int64(fields[options.count], count) || count <= 0))
            error("Expected a positive integer molecule count in indexed TSV");
        add_count(stats.eligible, count);
        const uint64_t retained = probability == 1 ? count :
            std::binomial_distribution<int64_t>(count, probability)(rng);
        if (!retained) continue;
        double x, y;
        if (!str2num(fields[options.x], x) || !str2num(fields[options.y], y))
            error("Invalid XY coordinate in indexed molecule TSV");
        std::tie(x, y) = native_indexed_xy(header.mode, header.pixelResolution, x, y);
        if (!std::isfinite(x) || !std::isfinite(y)) error("Nonfinite XY coordinate in indexed molecule TSV");
        rows.push_back({{x, y}, feature->second, retained});
        add_count(stats.sampled, retained);
    }
    if (rows.size() >= UINT32_MAX) error("Too many retained records in a single tile");
    std::sort(rows.begin(), rows.end(), [](const Observation& a, const Observation& b) {
        return std::tie(a.xy, a.gene) < std::tie(b.xy, b.gene);
    });
    size_t unique = 0;
    for (const auto row : rows) {
        if (unique && rows[unique - 1].xy == row.xy && rows[unique - 1].gene == row.gene) {
            add_count(rows[unique - 1].count, row.count);
        } else {
            rows[unique++] = row;
        }
    }
    rows.resize(unique);
    std::vector<XY> vertices;
    std::vector<size_t> offsets;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i == 0 || rows[i - 1].xy != rows[i].xy) {
            vertices.push_back(rows[i].xy);
            offsets.push_back(i);
        }
    }
    offsets.push_back(rows.size());
    stats.vertices = vertices.size();
    auto edges = make_edges(vertices, options, stats);
    stats.candidateEdges = edges.size();

    std::vector<double> lengths, logs;
    lengths.reserve(edges.size());
    logs.reserve(edges.size());
    for (auto [i, j] : edges) {
        const double length = std::hypot(vertices[i][0] - vertices[j][0], vertices[i][1] - vertices[j][1]);
        if (!(length > 0) || !std::isfinite(length)) error("Invalid molecule edge length");
        lengths.push_back(length);
        logs.push_back(std::log10(length));
    }
    if (!edges.empty()) {
        const double median = quantile(logs, 0.5);
        for (double& value : logs) value = std::abs(value - median);
        const double mad = quantile(logs, 0.5);
        const double cutoff = median + 2 * 1.4826 * mad;
        std::vector<double> kept;
        kept.reserve(edges.size());
        for (size_t i = 0; i < edges.size(); ++i) {
            const double logLength = std::log10(lengths[i]);
            if (mad == 0 ? logLength <= median : logLength < cutoff) kept.push_back(lengths[i]);
            else lengths[i] = 0;
        }
        stats.spatialEdges = kept.size();
        const double scale = quantile(kept, 0.3);
        for (size_t e = 0; e < edges.size(); ++e) {
            if (lengths[e] == 0) continue;
            auto [i, j] = edges[e];
            const double weight = scale / std::max(scale, lengths[e]);
            for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
                for (size_t b = offsets[j]; b < offsets[j + 1]; ++b) {
                    const long double combinations = static_cast<long double>(rows[a].count) * rows[b].count;
                    stats.spatialMoleculeEdges += combinations;
                    pairs.add(rows[a].gene, rows[b].gene, weight * combinations);
                }
            }
        }
    }
    for (size_t i = 0; i < vertices.size(); ++i) {
        for (size_t a = offsets[i]; a < offsets[i + 1]; ++a) {
            for (size_t b = a; b < offsets[i + 1]; ++b) {
                const long double combinations = static_cast<long double>(rows[a].count) *
                    (a == b ? rows[a].count - 1 : rows[b].count) / (a == b ? 2 : 1);
                if (combinations == 0) continue;
                stats.coincidentMoleculeEdges += combinations;
                pairs.add(rows[a].gene, rows[b].gene, combinations);
            }
        }
    }
    return stats;
}

template<class Visit>
void read_pairs(const fs::path& path, Visit visit) {
    std::ifstream input(path, std::ios::binary);
    if (!input) error("Cannot reopen co-occurrence matrix scratch data");
    for (Pair pair; read_fixed_record(input, pair);) visit(pair);
}

struct CoOccurrence {
    std::vector<int> featureToRow;
    VectorXd scale;
    MatrixXd dense;
    std::vector<size_t> offsets;
    std::vector<int> columns;
    std::vector<double> values;
    double maxValue = 0, sum = 0, squaredNorm = 0, s0 = 0;
    uint64_t nnz = 0;

    MatrixXd multiply(const MatrixXd& input, tbb::task_arena& arena) const {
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
};

CoOccurrence load_matrix(const fs::path& path, const Features& features,
    const Stats& stats, const Options& options, uint64_t ram) {
    CoOccurrence matrix;
    VectorXd degree = VectorXd::Zero(features.names.size());
    read_pairs(path, [&](const Pair& p) {
        degree(p.a) += 2 * p.value;
        if (p.b != p.a) degree(p.b) += 2 * p.value;
    });
    if (!(degree.sum() > 0) || !degree.allFinite()) error("Co-occurrence graph has no finite positive edge mass");
    std::vector<int> active;
    for (Index i = 0; i < degree.size(); ++i) {
        if (degree(i) > 0) active.push_back(static_cast<int>(i));
    }
    if (active.size() < static_cast<size_t>(options.topics))
        error("Co-occurrence graph has fewer active genes than requested topics");
    std::stable_sort(active.begin(), active.end(), [&](int a, int b) {
        return features.counts[a] > features.counts[b];
    });
    matrix.featureToRow.assign(features.names.size(), -1);
    matrix.scale.resize(active.size());
    matrix.s0 = options.pseudocount * (degree.sum() / stats.sampled);
    if (!std::isfinite(matrix.s0)) error("Nonfinite co-occurrence pseudocount");
    for (size_t i = 0; i < active.size(); ++i) {
        matrix.featureToRow[active[i]] = static_cast<int>(i);
        matrix.scale(i) = std::sqrt(degree(active[i]) + matrix.s0);
    }

    const int dense = std::min(static_cast<int>(active.size()), options.denseGenes);
    matrix.offsets.assign(active.size() + 1, 0);
    read_pairs(path, [&](const Pair& p) {
        const int a = matrix.featureToRow[p.a], b = matrix.featureToRow[p.b];
        add_count(matrix.nnz, a == b ? 1 : 2);
        if (a < dense && b < dense) return;
        ++matrix.offsets[a + 1];
        if (a != b) ++matrix.offsets[b + 1];
    });
    if (!matrix.scale.allFinite()) error("Nonfinite co-occurrence normalization scale");
    std::partial_sum(matrix.offsets.begin(), matrix.offsets.end(), matrix.offsets.begin());
    const size_t entries = matrix.offsets.back();
    const long double width = options.method == "ica" ?
        std::min<long double>(active.size(), 3.0L * options.topics + 24) : options.topics;
    const long double estimate = static_cast<long double>(dense) * dense * sizeof(double)
        + static_cast<long double>(entries) * (sizeof(double) + sizeof(int))
        + 20 * width * active.size() * sizeof(double) + 8 * width * width * sizeof(double)
        + process_rss_bytes().value_or(0);
    if (ram && estimate > ram)
        error("Estimated matrix and solver memory %.2Lf GB exceeds --max-ram-gb",
            estimate / 1e9L);

    matrix.dense = MatrixXd::Zero(dense, dense);
    matrix.columns.resize(entries);
    matrix.values.resize(entries);
    auto cursor = matrix.offsets;
    const auto put = [&](int a, int b, double value) {
        if (a < dense && b < dense) {
            matrix.dense(a, b) = value;
        } else {
            const size_t at = cursor[a]++;
            matrix.columns[at] = b;
            matrix.values[at] = value;
        }
    };
    read_pairs(path, [&](const Pair& p) {
        const int a = matrix.featureToRow[p.a], b = matrix.featureToRow[p.b];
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

class Phase {
public:
    Phase(Json& diagnostics, const char* name)
        : diagnostics_(diagnostics), name_(name), start_(std::chrono::steady_clock::now()),
          sampler_([this] {
              std::unique_lock<std::mutex> lock(mutex_);
              do {
                  peak_ = std::max(peak_, process_rss_bytes().value_or(0));
              } while (!finished_.wait_for(lock, std::chrono::milliseconds(100), [&] { return stop_; }));
          }) {}

    ~Phase() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        finished_.notify_one();
        sampler_.join();
        peak_ = std::max(peak_, process_rss_bytes().value_or(0));
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_;
        diagnostics_[name_] = {{"seconds", elapsed.count()},
            {"sampled_peak_rss_bytes", peak_ ? Json(peak_) : Json(nullptr)}};
    }

private:
    Json& diagnostics_;
    const char* name_;
    std::chrono::steady_clock::time_point start_;
    std::mutex mutex_;
    std::condition_variable finished_;
    bool stop_ = false;
    uint64_t peak_ = 0;
    std::thread sampler_;
};

int run(const Options& options) {
    const fs::path modelOut = options.out + ".model.tsv", reportOut = options.out + ".json";
    for (const auto& output : {modelOut, reportOut}) {
        if (fs::is_directory(output)) error("Co-occurrence output is a directory: %s", output.c_str());
        for (const auto& input : {options.input, options.index, options.features}) {
            if (fs::weakly_canonical(output) == fs::weakly_canonical(input))
                error("Co-occurrence output would overwrite an input file: %s", input.c_str());
        }
    }
    const auto features = read_features(options.features);
    if (static_cast<size_t>(options.topics) > features.names.size())
        error("Requested more topics than listed features");
    const auto index = loadTileIndexData(options.index);
    const auto& h = index.header;
    if (h.tileSize <= 0 || index.entries.empty() || (h.mode & 0x9u))
        error("cooc-init requires a nonempty regular-grid TSV index");
    if ((h.mode & 2u) && (!(h.pixelResolution > 0) || !std::isfinite(h.pixelResolution)))
        error("Invalid indexed coordinate scale");
    std::vector<std::pair<int32_t, int32_t>> keys;
    keys.reserve(index.entries.size());
    for (const auto& tile : index.entries) {
        if (tile.row == INT32_MIN || tile.col == INT32_MIN)
            error("cooc-init requires indexed tile row and column IDs");
        keys.emplace_back(tile.row, tile.col);
    }
    std::sort(keys.begin(), keys.end());
    if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) error("Duplicate indexed tile");
    const double area = static_cast<double>(index.entries.size()) * h.tileSize * h.tileSize;
    const double density = features.total / area;
    const double probability = options.densityCap > 0 ? std::min(1.0, options.densityCap / density) : 1;
    const uint64_t ram = static_cast<uint64_t>(static_cast<long double>(options.maxRamGb) * 1e9L);
    const fs::path prefix(options.out);
    const fs::path outputParent = prefix.has_parent_path() ? prefix.parent_path() : fs::path(".");
    ScopedTempDir scratch(options.tempDir.empty() ? outputParent : fs::path(options.tempDir));
    Stats stats;
    Json phases;
    fs::path matrixPath;
    {
        Phase phase(phases, "graph_and_pair_reduction");
        const int threads = static_cast<int>(std::min<size_t>(options.threads, index.entries.size()));
        TileWorkScheduler scheduler(threads, ram);
        std::vector<PairRuns> workers;
        for (int i = 0; i < threads; ++i)
            workers.emplace_back(scratch.path / ("worker-" + std::to_string(i)));
        std::vector<Stats> partials(threads);
        scheduler.run(index.entries.size(), "Co-occurrence graph",
            [&](size_t job) {
                // Counted rows may survive thinning with probability greater than the
                // per-molecule rate, so use the full indexed row count for those.
                const double rowFraction = options.count >= 0 ? 1 : probability;
                const long double estimate = 8 * 1024 * 1024 + index.entries[job].n * rowFraction *
                    std::max(384.0L, 256.0L + 16.0L * options.knn);
                return estimate >= 0x1p64L ? UINT64_MAX : static_cast<uint64_t>(estimate);
            },
            [&](size_t job, size_t slot) {
                partials[slot].merge(process_tile(options, features, h, index.entries[job],
                    probability, workers[slot]));
            });
        std::vector<fs::path> runs;
        for (int i = 0; i < threads; ++i) {
            stats.merge(partials[i]);
            runs.push_back(workers[i].finish());
        }
        size_t serial = 0;
        merge_file_runs(runs, [&](size_t begin, size_t end) {
            const auto path = scratch.path / ("merge-" + std::to_string(serial++));
            merge_pairs(runs, begin, end, path);
            return path;
        });
        matrixPath = runs.front();
    }
    if (stats.fallbacks) warning("Used kNN fallback on %" PRIu64 " tiles", stats.fallbacks);
    CoOccurrence matrix;
    {
        Phase phase(phases, "matrix");
        matrix = load_matrix(matrixPath, features, stats, options, ram);
    }
    cooc_init::Fit fit;
    {
        Phase phase(phases, "factorization");
        tbb::task_arena arena(options.threads);
        std::mt19937_64 rng(options.seed);
        const cooc_init::Product multiply = [&](const MatrixXd& input) { return matrix.multiply(input, arena); };
        if (options.method == "nmf") {
            fit = cooc_init::nmf(multiply, matrix.scale.size(), options.topics, matrix.maxValue,
                matrix.sum, matrix.squaredNorm, matrix.scale, options.nmfTolerance,
                options.nmfIterations, rng);
        } else {
            fit = cooc_init::ica(multiply, matrix.scale.size(), options.topics,
                options.icaTolerance, options.icaIterations, rng);
        }
        const Eigen::RowVectorXd mass = fit.profiles.colwise().sum();
        if (!fit.profiles.allFinite() || !mass.allFinite() || (mass.array() <= 0).any())
            error("Co-occurrence factorization produced an invalid or collapsed topic");
        fit.profiles.array().rowwise() /= mass.array();
    }
    if (fit.whiteningHitCap) warning("Co-occurrence ICA whitening reached its iteration cap (relative residual %.3g)", fit.whiteningResidual);
    if (fit.hitCap) warning("Co-occurrence %s reached its iteration cap", options.method.c_str());

    std::vector<double> minority;
    for (Index k = 0; k < fit.minorityMass.size(); ++k) minority.push_back(fit.minorityMass(k));
    const Json diagnostics{
        {"method", options.method}, {"graph", options.graph}, {"seed", options.seed},
        {"tiles", index.entries.size()}, {"features", features.names.size()},
        {"topics", options.topics}, {"estimated_molecules", features.total},
        {"eligible_molecules", stats.eligible}, {"retained_molecules", stats.sampled},
        {"indexed_records_read", stats.records}, {"estimated_density", density},
        {"retention_probability", probability}, {"unique_vertices", stats.vertices},
        {"candidate_vertex_edges", stats.candidateEdges}, {"kept_vertex_edges", stats.spatialEdges},
        {"spatial_molecule_edges", static_cast<double>(stats.spatialMoleculeEdges)},
        {"coincident_molecule_edges", static_cast<double>(stats.coincidentMoleculeEdges)},
        {"fallback_tiles", stats.fallbacks}, {"matrix_nnz", matrix.nnz},
        {"active_features", matrix.scale.size()}, {"dense_features", matrix.dense.rows()}, {"s0", matrix.s0},
        {"iterations", fit.iterations}, {"residual", fit.residual}, {"hit_iteration_cap", fit.hitCap},
        {"residual_kind", options.method == "nmf" ? "relative_symmetric_frobenius" : "rotation_change"},
        {"minority_sign_mass", minority}, {"stages", phases},
        {"whitening_residual", options.method == "ica" ? Json(fit.whiteningResidual) : Json(nullptr)},
        {"whitening_hit_iteration_cap", fit.whiteningHitCap}
    };

    ScopedTempDir staged(outputParent);
    std::ofstream model(staged.path / "model.tsv");
    model << "Feature";
    for (int k = 0; k < options.topics; ++k) model << '\t' << k;
    model << '\n' << std::setprecision(17);
    const double topicMass = features.total / options.topics;
    for (size_t i = 0; i < features.names.size(); ++i) {
        model << features.names[i];
        const int row = matrix.featureToRow[i];
        for (int k = 0; k < options.topics; ++k) {
            const double value = row < 0 ? 0 : fit.profiles(row, k) * topicMass;
            model << '\t' << std::max(1e-3, value);
        }
        model << '\n';
    }
    model.close();
    std::ofstream report(staged.path / "diagnostics.json");
    report << diagnostics.dump(2) << '\n';
    report.close();
    if (!model || !report) error("Could not write co-occurrence model or diagnostics");
    fs::rename(staged.path / "diagnostics.json", reportOut);
    fs::rename(staged.path / "model.tsv", modelOut);
    return 0;
}
} // namespace

int32_t cmdCoocInit(int32_t argc, char** argv) {
    Options o;
    ParamList args;
    args.add_option("in-tsv", "Molecule-level tiled TSV", o.input, true)
        .add_option("in-index", "Regular-grid tiles index", o.index, true)
        .add_option("features", "Ordered feature names and raw molecule totals in columns 1 and 2", o.features, true)
        .add_option("n-topics", "Number of initial topic profiles", o.topics, true)
        .add_option("out-prefix", "Output prefix for .model.tsv and .json", o.out, true)
        .add_option("icol-x", "X column (0-based)", o.x)
        .add_option("icol-y", "Y column (0-based)", o.y)
        .add_option("icol-feature", "Feature column (0-based)", o.feature)
        .add_option("icol-int", "Positive integer count column (0-based, -1 for one molecule per row)", o.count)
        .add_option("cooc-method", "Factorization: nmf or ica", o.method)
        .add_option("cooc-graph", "Tile graph: delaunay or knn", o.graph)
        .add_option("cooc-knn", "Neighbors per vertex for kNN and Delaunay fallback", o.knn)
        .add_option("cooc-density-cap", "Estimated molecules per square micron (0 disables thinning)", o.densityCap)
        .add_option("cooc-dense-max-genes", "Maximum genes in the dense block (0 uses sparse storage)", o.denseGenes)
        .add_option("cooc-pseudocount", "Degree regularization in molecule units", o.pseudocount)
        .add_option("cooc-nmf-tol", "Symmetric NMF relative improvement tolerance", o.nmfTolerance)
        .add_option("cooc-nmf-max-iter", "Symmetric NMF iteration cap", o.nmfIterations)
        .add_option("cooc-ica-tol", "FastICA rotation tolerance", o.icaTolerance)
        .add_option("cooc-ica-max-iter", "FastICA rotation iteration cap", o.icaIterations)
        .add_option("seed", "Sampling and factorization seed", o.seed)
        .add_option("threads", "Tile and matrix worker count", o.threads)
        .add_option("temp-dir", "Scratch base directory (default: output parent)", o.tempDir)
        .add_option("max-ram-gb", "Best-effort RAM target in decimal GB (0 disables)", o.maxRamGb);
    try {
        args.readArgs(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        args.print_help_noexit();
        return 1;
    }
    if (o.method != "nmf" && o.method != "ica") error("--cooc-method must be nmf or ica");
    if (o.graph != "delaunay" && o.graph != "knn") error("--cooc-graph must be delaunay or knn");
    if (o.x < 0 || o.y < 0 || o.feature < 0 || o.count < -1)
        error("Invalid molecule TSV column index");
    if (o.topics <= 0 || o.threads <= 0 || o.knn <= 0 || o.denseGenes < 0 ||
        o.nmfIterations <= 0 || o.icaIterations <= 0)
        error("Invalid cooc-init topic, thread, neighbor, storage, or iteration count");
    if (!std::isfinite(o.densityCap) || o.densityCap < 0 ||
        !std::isfinite(o.pseudocount) || o.pseudocount < 0 ||
        !std::isfinite(o.nmfTolerance) || o.nmfTolerance <= 0 ||
        !std::isfinite(o.icaTolerance) || o.icaTolerance <= 0 ||
        !std::isfinite(o.maxRamGb) || o.maxRamGb < 0 ||
        static_cast<long double>(o.maxRamGb) * 1e9L >= 0x1p64L)
        error("Invalid cooc-init density, pseudocount, tolerance, or RAM target");
    return run(o);
}

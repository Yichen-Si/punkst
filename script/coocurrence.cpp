#include "tiles2cooccurrence.hpp"
#include "analysis_points.hpp"

#include <iomanip>
#include <numeric>
#include <thread>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

namespace {

using WindowCell = std::pair<int64_t, int64_t>;
using Counts = Tiles2FeatureCooccurrence::Counts;
using Marginals = Tiles2FeatureCooccurrence::Marginals;

struct WindowCellHash {
    size_t operator()(const WindowCell& cell) const {
        const auto x = std::hash<int64_t>{}(cell.first);
        const auto y = std::hash<int64_t>{}(cell.second);
        return x ^ (y + 0x9e3779b9 + (x << 6) + (x >> 2));
    }
};

WindowCell window_cell(double x, double y, double width) {
    const auto cx = std::floor(x / width), cy = std::floor(y / width);
    constexpr double bound = 0x1p63;
    if (!std::isfinite(cx) || !std::isfinite(cy) || cx <= -bound || cx >= bound || cy <= -bound || cy >= bound) {
        error("Neighborhood grid coordinate out of range");
    }
    return {static_cast<int64_t>(cx), static_cast<int64_t>(cy)};
}

struct WindowObservation {
    int64_t wx, wy;
    double x, y;
    uint64_t count;
    uint32_t label;

    WindowCell window() const { return {wx, wy}; }
};

using RingKey = std::tuple<size_t, uint32_t, uint32_t>;

struct WindowCounts {
    std::map<RingKey, double> pairs;
    Marginals marginals;
};

WindowCounts count_window(const std::vector<WindowObservation>& window, const std::vector<double>& radii,
    double halflife, uint32_t minNeighbor, bool byCount, int threads, tbb::task_arena& arena) {
    const double maxRadius = radii.back();
    std::unordered_map<WindowCell, std::vector<size_t>, WindowCellHash> cells;
    for (size_t i = 0; i < window.size(); ++i) {
        cells[window_cell(window[i].x, window[i].y, maxRadius)].push_back(i);
    }
    const auto& spatial = cells;
    const size_t jobs = std::min<size_t>(threads, 1 + window.size() / 1024);
    std::vector<WindowCounts> partials(jobs);
    arena.execute([&] {
        tbb::parallel_for(size_t{0}, jobs, [&](size_t job) {
            auto& partial = partials[job];
            std::vector<std::pair<size_t, double>> neighbors;
            for (size_t i = job * window.size() / jobs; i < (job + 1) * window.size() / jobs; ++i) {
                const auto& a = window[i];
                auto& marginal = partial.marginals[a.label];
                ++marginal[0];
                if (UINT64_MAX - marginal[1] < a.count) error("Co-occurrence molecule total overflows");
                marginal[1] += a.count;
                const auto [x, y] = window_cell(a.x, a.y, maxRadius);
                neighbors.clear();
                for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
                    const auto candidates = spatial.find({x + dx, y + dy});
                    if (candidates == spatial.end()) continue;
                    for (size_t j : candidates->second) {
                        const auto& b = window[j];
                        const double d = std::hypot(a.x - b.x, a.y - b.y);
                        if (d <= maxRadius) neighbors.emplace_back(j, d);
                    }
                }
                if (neighbors.size() < minNeighbor) continue;
                ++marginal[2];
                marginal[3] += neighbors.size();
                for (const auto& [j, distance] : neighbors) {
                    const auto& b = window[j];
                    const auto ring = std::lower_bound(radii.begin(), radii.end(), distance) - radii.begin();
                    const double scaled = halflife > 0 ? distance / halflife : 0;
                    const double weight = byCount ? static_cast<double>(a.count) * b.count : 1;
                    partial.pairs[{ring, a.label, b.label}] += weight * (halflife > 0 ? std::exp2(-scaled * scaled) : 1);
                }
            }
        });
    });
    auto result = std::move(partials.front());
    for (size_t i = 1; i < partials.size(); ++i) {
        for (const auto& [key, value] : partials[i].pairs) result.pairs[key] += value;
        for (const auto& [label, sums] : partials[i].marginals) {
            auto& total = result.marginals[label];
            for (size_t j = 0; j < total.size(); ++j) {
                if (UINT64_MAX - total[j] < sums[j]) error("Co-occurrence marginal overflows");
                total[j] += sums[j];
            }
        }
    }
    return result;
}

template<class Commit>
void scan_windows(analysis_points::Input& input, const analysis_points::Grid& grid, bool aligned,
    const std::vector<pm_scan::Box>& boxes, const pm_scan::RegionIndex* roi,
    const pm_scan::Frame& frame, bool fixedLabels, std::unordered_map<std::string, uint32_t>& labels,
    size_t workers, const std::filesystem::path& scratchParent, const Commit& emit) {
    const auto xy = [&](double x, double y) { return window_cell(x - grid.x, y - grid.y, grid.width); };
    const auto blocks = input.block_bounds();
    std::vector<size_t> order;
    std::map<WindowCell, size_t> last;
    if (aligned) {
        order.resize(blocks.size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<WindowCell> center;
        center.reserve(blocks.size());
        for (const auto& b : blocks) center.push_back(xy((b[0] + b[2]) / 2, (b[1] + b[3]) / 2));
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return center[a] < center[b]; });
        for (size_t i = 0; i < order.size(); ++i) {
            const auto& b = blocks[order[i]];
            // Upper-edge coordinates can round onto the edge of the next window.
            const auto hi = xy(std::nextafter(b[2], INFINITY), std::nextafter(b[3], INFINITY));
            const auto lo = xy(std::nextafter(b[0], -INFINITY), std::nextafter(b[1], -INFINITY));
            if (static_cast<long double>(hi.first) - lo.first > 2 ||
                static_cast<long double>(hi.second) - lo.second > 2) {
                aligned = false;
                break;
            }
            for (auto x = lo.first; x <= hi.first; ++x) {
                for (auto y = lo.second; y <= hi.second; ++y) last[{x, y}] = i;
            }
        }
    }

    const auto less = [](const WindowObservation& a, const WindowObservation& b) {
        return std::tie(a.wx, a.wy, a.x, a.y, a.label, a.count) <
            std::tie(b.wx, b.wy, b.x, b.y, b.label, b.count);
    };
    using Sorter = FixedRecordSorter<WindowObservation, decltype(less)>;
    ScopedTempDir scratch;
    std::unique_ptr<Sorter> spool;
    if (!aligned) {
        order.clear();
        scratch.init(scratchParent);
        spool = std::make_unique<Sorter>(scratch.path / "windows", 262144, less);
    }
    std::vector<std::pair<size_t, WindowCell>> complete;
    if (aligned) {
        for (const auto& [key, pos] : last) complete.emplace_back(pos, key);
        std::sort(complete.begin(), complete.end());
    }
    std::map<WindowCell, std::vector<WindowObservation>> active;
    struct Block {
        std::vector<WindowObservation> records;
        std::unordered_map<std::string, uint32_t> labelIds;
        std::vector<std::string> labelNames;
    };
    const auto& dictionary = labels;
    std::vector<Block> partials(workers);
    size_t finished = 0, completedBlock = 0;
    input.scan(workers, [&](size_t slot, const analysis_points::Scan& scan) {
        auto& part = partials[slot];
        std::vector<size_t> matches;
        scan([&](pm_scan::Point&& point, uint64_t count) {
            if (!analysis_points::contains(boxes, point.x, point.y)) return;
            if (roi) {
                roi->find(point.x, point.y, frame, matches);
                if (matches.empty()) return;
            }
            uint32_t label;
            if (input.uses_factors()) {
                if (point.factors.empty() || point.factors.front().empty() || !point.factors.front().front().first) return;
                label = point.factors.front().front().id;
            } else if (fixedLabels) {
                const auto it = dictionary.find(point.gene);
                if (it == dictionary.end()) return;
                label = it->second;
            } else {
                if (point.gene.empty()) return;
                const auto [it, fresh] = part.labelIds.try_emplace(point.gene, part.labelNames.size());
                if (fresh) part.labelNames.push_back(point.gene);
                label = it->second;
            }
            const auto [wx, wy] = xy(point.x, point.y);
            part.records.push_back({wx, wy, point.x, point.y, count, label});
        });
    }, [&](size_t slot) {
        auto& part = partials[slot];
        std::vector<uint32_t> remap;
        for (const auto& name : part.labelNames) remap.push_back(labels.try_emplace(name, labels.size()).first->second);
        for (auto& point : part.records) {
            if (!remap.empty()) point.label = remap[point.label];
            if (aligned) {
                auto it = last.find(point.window());
                if (it == last.end() || it->second < completedBlock) error("Point outside its indexed block bounds");
                active[point.window()].push_back(point);
            } else {
                spool->append(point);
            }
        }
        while (finished < complete.size() && complete[finished].first == completedBlock) {
            const auto key = complete[finished++].second;
            const auto it = active.find(key);
            if (it == active.end()) continue;
            std::sort(it->second.begin(), it->second.end(), less);
            emit(it->second);
            active.erase(it);
        }
        ++completedBlock;
        part = {};
    }, order);

    if (!spool) return;
    std::ifstream sorted(spool->finish(), std::ios::binary);
    if (!sorted) error("Cannot open windowed co-occurrence scratch data");
    std::vector<WindowObservation> window;
    for (WindowObservation entry; read_fixed_record(sorted, entry);) {
        if (!window.empty() && entry.window() != window.back().window()) {
            emit(window);
            window.clear();
        }
        window.push_back(entry);
    }
    if (!window.empty()) emit(window);
}

void cooccurrence(analysis_points::Input& input, const std::vector<pm_scan::Box>& boxes,
    const std::string& roiFile, const std::string& out, const std::string& dictionary,
    const analysis_points::Grid& grid, bool aligned, const std::vector<double>& radii,
    bool rings, double halflife, bool byCount, double minimum, uint32_t minNeighbor,
    bool binary, double sparse, int debug, size_t threads, const std::string& tempDir) {
    const pm_scan::Frame frame{false, 1, 100};
    const auto regions = roiFile.empty() ? std::vector<pm_scan::Region>{} : pm_scan::load_regions(roiFile, frame);
    const pm_scan::RegionIndex roi(regions);
    std::vector<pm_scan::Box> query;
    for (const auto& region : regions) {
        if (boxes.empty()) query.push_back(region.bounds);
        for (const auto& b : boxes) {
            auto clipped = pm_scan::Box{std::max(b[0], region.bounds[0]), std::max(b[1], region.bounds[1]),
                std::min(b[2], region.bounds[2]), std::min(b[3], region.bounds[3])};
            if (clipped[0] <= clipped[2] && clipped[1] <= clipped[3]) query.push_back(clipped);
        }
    }

    auto labels = analysis_points::feature_dictionary(dictionary);
    std::vector<std::string> names(labels.size());
    for (const auto& [name, id] : labels) names[id] = name;
    const auto label = [&](uint32_t id) { return input.uses_factors() ? std::to_string(id) : names.at(id); };
    Counts combined;
    Marginals marginals;
    std::ofstream pairs, marginal;
    if (rings) {
        pairs.open(out + ".window_pairs.tsv");
        marginal.open(out + ".window_marginals.tsv");
        if (!pairs || !marginal) error("Cannot open windowed co-occurrence outputs");
        pairs << "window_x\twindow_y\tradius_min\tradius_max\tlabel_a\tlabel_b\tcount\n" << std::setprecision(17);
        marginal << "window_x\twindow_y\tlabel\tn_records\tmolecule_count\n";
    }
    size_t processed = 0;
    tbb::task_arena arena(threads);
    const auto scratch = tempDir.empty() ? std::filesystem::path(out).parent_path() : std::filesystem::path(tempDir);
    const auto emit = [&](const std::vector<WindowObservation>& window) {
        if (debug > 0 && processed >= size_t(debug)) return;
        ++processed;
        const auto [wx, wy] = window.front().window();
        const auto result = count_window(window, radii, halflife, minNeighbor, byCount, threads, arena);
        if (names.size() < labels.size() && rings) {
            names.resize(labels.size());
            for (const auto& [name, id] : labels) names[id] = name;
        }
        if (rings) {
            std::map<uint32_t, std::array<uint64_t, 4>> sorted(result.marginals.begin(), result.marginals.end());
            for (const auto& [id, totals] : sorted)
                marginal << wx << '\t' << wy << '\t' << label(id) << '\t' << totals[0] << '\t' << totals[1] << '\n';
        }
        for (const auto& [key, count] : result.pairs) {
            const auto [ring, a, b] = key;
            if (!std::isfinite(count) || count >= 0x1p63) error("Co-occurrence pair total overflows");
            if (rings) {
                pairs << wx << '\t' << wy << '\t' << (ring ? radii[ring - 1] : 0) << '\t' << radii[ring]
                      << '\t' << label(a) << '\t' << label(b) << '\t' << count << '\n';
            } else if (count >= minimum) {
                auto& total = combined[a][b];
                total += count;
                if (!std::isfinite(total) || total >= 0x1p63) error("Co-occurrence pair total overflows");
            }
        }
        if (!rings) for (const auto& [labelId, sums] : result.marginals) {
            auto& total = marginals[labelId];
            for (size_t j = 0; j < total.size(); ++j) {
                if (UINT64_MAX - total[j] < sums[j]) error("Co-occurrence marginal overflows");
                total[j] += sums[j];
            }
        }
    };

    if (roiFile.empty() || !query.empty()) {
        input.select(roiFile.empty() ? boxes : query);
        scan_windows(input, grid, aligned, boxes, roiFile.empty() ? nullptr : &roi, frame, !dictionary.empty(),
            labels, threads, scratch.empty() ? "." : scratch, emit);
    }
    if (rings) {
        pairs.close();
        marginal.close();
        if (!pairs || !marginal) error("Cannot finish windowed co-occurrence outputs");
    } else {
        Tiles2FeatureCooccurrence::Names matrixNames;
        if (!input.uses_factors() && dictionary.empty()) {
            std::vector<std::pair<std::string, uint32_t>> sorted(labels.begin(), labels.end());
            std::sort(sorted.begin(), sorted.end());
            std::vector<uint32_t> remap(labels.size());
            const bool numeric = std::all_of(sorted.begin(), sorted.end(), [&](const auto& entry) {
                auto& id = remap[entry.second];
                return str2num<uint32_t>(entry.first, id) && id < UINT32_MAX && std::to_string(id) == entry.first;
            });
            for (uint32_t i = 0; i < sorted.size(); ++i) {
                const auto& [name, old] = sorted[i];
                if (!numeric) remap[old] = i;
                matrixNames.emplace(remap[old], name);
            }
            Counts reordered;
            for (auto& [a, row] : combined) {
                auto& dest = reordered[remap[a]];
                for (auto& [b, count] : row) dest.emplace(remap[b], count);
            }
            Marginals reorderedMarginals;
            for (const auto& [id, totals] : marginals) reorderedMarginals.emplace(remap[id], totals);
            combined = std::move(reordered);
            marginals = std::move(reorderedMarginals);
        } else if (!input.uses_factors()) {
            for (const auto& [name, id] : labels) matrixNames.emplace(id, name);
        }
        Tiles2FeatureCooccurrence(out, binary, halflife > 0, sparse).write(
            std::move(combined), std::move(marginals), matrixNames);
    }
    std::ofstream meta(out + ".windows.json");
    meta << nlohmann::json{{"window_size", grid.width}, {"window_origin", {grid.x, grid.y}},
        {"radii", radii}, {"n_windows", processed},
        {"input_zoom", input.zoom() >= 0 ? nlohmann::json(input.zoom()) : nlohmann::json(nullptr)}}.dump(2) << '\n';
    meta.close();
    if (!meta) error("Cannot write co-occurrence window metadata");
}

} // namespace

int32_t cmdTiles2FeatureCooccurrence(int32_t argc, char** argv) {
    std::string outPref, dictFile, tempDir, roiFile;
    double radius = 0, halflife = -1, localMin = 0, windowSize = 0, sparseThr = 0.4;
    std::vector<double> radii, origin, boundingBoxes;
    int nThreads = 1, debug = 0, minNeighbor = 1;
    bool binaryOutput = false, weightByCount = false;

    analysis_points::Options opts;
    ParamList pl;
    opts.add_options(pl, "icol-val");
    pl.add_option("feature-dict", "Ordered feature names to include", dictFile)
        .add_option("geojson", "Polygon ROI in the point coordinate system", roiFile)
        .add_option("bounding-boxes", "Rectangular regions (xmin ymin xmax ymax)*", boundingBoxes)
        .add_option("weight-by-count", "Weight each pair by the product of the record counts", weightByCount)
        .add_option("radius", "Radius to count co-occurrence", radius)
        .add_option("radii", "Increasing radii for windowed co-occurrence", radii)
        .add_option("window-size", "Width of square analysis windows", windowSize)
        .add_option("window-origin", "X and Y origin for an explicit window size", origin)
        .add_option("temp-dir", "Scratch directory for windowed co-occurrence", tempDir)
        .add_option("halflife", "Distance at which the pair weight falls to one half", halflife)
        .add_option("min-neighbor", "Minimum number of neighbors within the radius", minNeighbor)
        .add_option("local-min", "Minimum pair count to retain within an analysis window", localMin)
        .add_option("threads", "Number of worker threads", nThreads)
        .add_option("out", "Output prefix", outPref, true)
        .add_option("binary", "Write the single-radius matrix in binary format", binaryOutput)
        .add_option("sparsity-threshold", "Threshold to decide between sparse or dense output", sparseThr)
        .add_option("debug", "Debug window limit", debug);
    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception& ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }
    if (roiFile.empty()) roiFile = opts.pmtiles.roi;
    else if (!opts.pmtiles.roi.empty()) error("Use one of --geojson and --pmtiles-roi");
    opts.pmtiles.roi.clear();

    const bool rings = pl.was_provided("radii");
    if (rings == pl.was_provided("radius") || (rings && radii.empty()))
        error("Specify one of --radius and --radii");
    if (rings && (binaryOutput || localMin != 0 || minNeighbor != 1 || debug != 0))
        error("--radii requires default single-radius controls");
    if (!rings) radii.push_back(radius);
    double previous = 0;
    for (double r : radii) {
        if (!std::isfinite(r) || r <= previous) error("Radii must be finite, positive, and strictly increasing");
        previous = r;
    }
    if (!std::isfinite(halflife) || !std::isfinite(localMin) || localMin < 0 ||
        !std::isfinite(sparseThr) || sparseThr < 0 || sparseThr > 1 || minNeighbor < 0 || debug < 0)
        error("Invalid neighborhood parameters");
    if (pl.was_provided("window-size") && (!(windowSize > 0) || !std::isfinite(windowSize)))
        error("--window-size must be finite and positive");
    if (!origin.empty() && (!windowSize || origin.size() != 2 || !std::isfinite(origin[0]) || !std::isfinite(origin[1])))
        error("--window-origin requires --window-size and two finite coordinates");
    std::vector<pm_scan::Box> boxes;
    if (boundingBoxes.size() % 4 != 0) error("--bounding-boxes requires groups of four coordinates");
    for (size_t i = 0; i < boundingBoxes.size(); i += 4) {
        pm_scan::Box b{boundingBoxes[i], boundingBoxes[i + 1], boundingBoxes[i + 2], boundingBoxes[i + 3]};
        if (!std::all_of(b.begin(), b.end(), [](double p) { return std::isfinite(p); }) || b[0] >= b[2] || b[1] >= b[3])
            error("Invalid rectangle bounds");
        boxes.push_back(b);
    }
    const bool factors = !opts.models.empty() || !opts.pmtiles.factors.empty() || !opts.pmtiles.factorCounts.empty();
    if (factors && (opts.models.size() > 1 || opts.pmtiles.factors.size() > 1 ||
        opts.pmtiles.factorCounts.size() > 1 || !dictFile.empty())) error("Select one model for factor co-occurrence");
    analysis_points::Input input(std::move(opts), !factors);
    const auto nativeGrid = input.grid();
    const auto grid = windowSize ? analysis_points::Grid{windowSize, origin.empty() ? 0 : origin[0],
        origin.empty() ? 0 : origin[1]} : nativeGrid;
    const bool aligned = input.regularly_tiled() && grid.width == nativeGrid.width &&
        grid.x == nativeGrid.x && grid.y == nativeGrid.y;
    cooccurrence(input, boxes, roiFile, outPref, dictFile, grid, aligned, radii, rings, halflife,
        weightByCount, localMin, minNeighbor, binaryOutput, sparseThr, debug, std::max(1, nThreads), tempDir);
    return 0;
}


// TODO: allow input to have different sets of features
// Add up multiple co-occurrence matrices
static void accumulate_file(const std::string& fname,
                            bool binary, bool dense,
                            int valueBytes, uint32_t nRows, uint32_t nCols,
                            std::vector<double>& localQ) {
    std::ifstream ifs;
    if (binary)  ifs.open(fname, std::ios::binary);
    else         ifs.open(fname);
    if (!ifs)  {
        warning("Cannot open matrix: %s", fname.c_str());
        return;
    }

    if (dense) {
        if (binary) {
            uint32_t M;
            ifs.read(reinterpret_cast<char*>(&M), sizeof(M));
            if (!ifs || (M != nRows || M != nCols)) {
                warning("Matrix %s has dimension %u, but expected %u. Skipping.", fname.c_str(), M, nRows);
                return;
            }
            std::vector<double> buffer(nRows * nCols);
            ifs.read(reinterpret_cast<char*>(buffer.data()), nRows * nCols * valueBytes);
            if (ifs.gcount() != static_cast<std::streamsize>(nRows * nCols * valueBytes)) {
                warning("Incomplete read from dense binary file: %s. Skipping.", fname.c_str());
                return;
            }
            for (size_t i = 0; i < localQ.size(); ++i) {
                localQ[i] += buffer[i];
            }
        } else {
            for (uint32_t r = 0; r < nRows; ++r) {
                std::string line;
                if (!std::getline(ifs, line)) break;
                std::istringstream iss(line);
                for (uint32_t c = 0; c < nCols; ++c) {
                    double val;
                    if (!(iss >> val)) break;
                    localQ[r * nCols + c] += val;
                }
            }
        }
    } else {
        size_t npairs = 0;
        if (binary) {
            uint32_t f1, f2;  double val;
            while (ifs.read(reinterpret_cast<char*>(&f1), sizeof(f1))) {
                ifs.read(reinterpret_cast<char*>(&f2), sizeof(f2));
                ifs.read(reinterpret_cast<char*>(&val), valueBytes);
                if (f1 < nRows && f2 < nCols)
                    localQ[f1 * nCols + f2] += val;

                if (++npairs % 5'000'000 == 0)
                    notice("[thread] %s : %zu pairs", fname.c_str(), npairs);
            }
        } else {
            std::string line;
            while (std::getline(ifs, line)) {
                uint32_t f1, f2;  double val;
                std::istringstream iss(line);
                if (!(iss >> f1 >> f2 >> val)) continue;
                if (f1 < nRows && f2 < nCols)
                    localQ[f1 * nCols + f2] += val;

                if (++npairs % 5'000'000 == 0)
                    notice("[thread] %s : %zu pairs", fname.c_str(), npairs);
            }
        }
    }
}

int32_t cmdMergeCooccurrenceMtx(int32_t argc, char** argv) {
    std::string inList, outPref, outFile;
    int32_t nRows = -1, nCols = -1;
    uint32_t idxBytes = 4;
    int32_t valueBytes = 8;
    bool binaryInput = false, binaryOutput = false;
    bool denseInput = false, denseOutput = false;
    int nThreads = 1;
    double eps = 1e-8;

    ParamList pl;
    pl.add_option("in-list", "List of co-occurrence files to merge", inList, true)
        .add_option("binary", "Input matrix is in binary format", binaryInput)
        .add_option("dense", "Input are dense matricies", denseInput)
        .add_option("value-bytes", "Number of bytes for each value in the matrix (default: 8, only used for binary input)", valueBytes)
        .add_option("eps", "Skip values below this threshold (default: 1e-8)", eps)
        .add_option("shared-nrows", "", nRows, true)
        .add_option("shared-ncols", "", nCols)
        .add_option("threads", "Number of threads to use (default: 1)", nThreads);
    pl.add_option("out", "Output prefix", outPref, true)
        .add_option("binary-output", "Output matrix in binary format", binaryOutput)
        .add_option("dense-output", "Output dense matrix", denseOutput);

    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception &ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }

    if (nRows <= 0) {
        error("--shared-nrows must be positive");
    }
    if (nCols <= 0) {
        nCols = nRows;
    }
    denseOutput |= denseInput;

    std::vector<std::string> inFiles;
    std::ifstream ifs(inList);
    if (!ifs) {
        error("Error opening input list: %s", inList.c_str());
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::vector<std::string> tokens;
        split(tokens, " \t", line, 1, true, true, true);
        if (tokens.size() < 1) {
            warning("Invalid line in input list: %s", line.c_str());
            continue;
        }
        inFiles.push_back(tokens[0]);
    }
    ifs.close();
    notice("Input list contains %d files", inFiles.size());

    std::vector<double> Q(nRows * nCols, 0.0);

    if (nThreads > 1) {
        std::vector<std::vector<double>> partialQ(nThreads,
                std::vector<double>(nRows * nCols, 0.0));
        std::vector<std::thread> workers;
        // Launch reader threads
        for (unsigned t = 0; t < nThreads; ++t) {
            workers.emplace_back([&, t] {
                for (size_t idx = t; idx < inFiles.size(); idx += nThreads) {
                    accumulate_file(inFiles[idx], binaryInput, denseInput,
                                    valueBytes, nRows, nCols, partialQ[t]);
                }
            });
        }
        for (auto& th : workers) th.join();
        notice("Finished threaded reading");

        // Sum each partialQ into the final Q
        for (unsigned t = 0; t < nThreads; ++t) {
            const auto& buf = partialQ[t];
            for (size_t i = 0; i < buf.size(); ++i)
                Q[i] += buf[i];
        }
    } else {
        int32_t nfiles = 0;
        for (const auto& filename : inFiles) {
            notice("Reading %s", filename.c_str());
            accumulate_file(filename, binaryInput, denseInput, valueBytes, nRows, nCols, Q);
            nfiles++;
        }
        notice("Finished summing over %d files", nfiles);
    }

    if (denseOutput) {
        if (binaryOutput) {
            outFile = outPref + ".dense.bin";
            std::ofstream ofs(outFile, std::ios::binary);
            if (!ofs) error("Cannot open output: %s", outFile.c_str());
            ofs.write(reinterpret_cast<const char*>(&nRows), sizeof(nRows));
            ofs.write(reinterpret_cast<const char*>(Q.data()), Q.size() * valueBytes);
        } else {
            outFile = outPref + ".dense.tsv";
            FILE* ofs = fopen(outFile.c_str(), "w");
            if (!ofs) error("Cannot open output: %s", outFile.c_str());
            for (uint32_t r = 0; r < nRows; ++r) {
                for (uint32_t c = 0; c < nCols; ++c) {
                    fprintf(ofs, "%.6f%c", Q[r * nCols + c], (c == nCols - 1) ? '\n' : '\t');
                }
            }
            fclose(ofs);
        }
        notice("Wrote output to %s", outFile.c_str());
        return 0;
    }

    if (binaryOutput) {
        outFile = outPref + ".mtx.bin";
        std::ofstream ofs(outFile, std::ios::binary);
        if (!ofs) {
            error("Cannot open output: %s", outFile.c_str());
        }
        for (uint32_t r = 0; r < nRows; ++r) {
            for (uint32_t c = 0; c < nCols; ++c) {
                if (Q[r * nCols + c] < eps) continue;
                ofs.write(reinterpret_cast<const char*>(&r), idxBytes);
                ofs.write(reinterpret_cast<const char*>(&c), idxBytes);
                ofs.write(reinterpret_cast<const char*>(&Q[r*nCols+c]), valueBytes);
            }
        }
    } else {
        outFile = outPref + ".mtx.tsv";
        FILE* ofs = fopen(outFile.c_str(), "w");
        if (!ofs) {
            error("Cannot open output: %s", outFile.c_str());
        }
        for (uint32_t r = 0; r < nRows; ++r) {
            for (uint32_t c = 0; c < nCols; ++c) {
                fprintf(ofs, "%u\t%u\t%.2f\n", r, c, Q[r*nCols+c]);
            }
        }
        fclose(ofs);
    }
    notice("Wrote output to %s", outFile.c_str());
    return 0;
}

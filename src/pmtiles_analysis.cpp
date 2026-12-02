#include "pmtiles_analysis.hpp"

#include "mlt_utils.hpp"
#include "mvt_utils.hpp"
#include "tile_probability.hpp"
#include "tile_work.hpp"

#include <iomanip>

namespace pm_scan {
namespace {

bool selected(const Point& point, const std::vector<Box>& boxes) {
    return boxes.empty() || std::any_of(boxes.begin(), boxes.end(), [&](const Box& b) {
        return point.x >= b[0] && point.x < b[2] && point.y >= b[1] && point.y < b[3];
    });
}

using Mass = std::map<int32_t, double>;

std::string named_property(const json& obj, const std::string& field) {
    const auto it = obj.find(field);
    if (it == obj.end()) return {};
    auto value = scalar_name(*it);
    if (value == "NA" || value == "UNASSIGNED" || value == "-1" || value == ".") return {};
    return value;
}

} // namespace

std::vector<Region> load_vector_regions(const std::string& input, const std::string& field,
    const std::vector<Box>& boxes, const Frame& destination, const std::string& selectedLayer, bool requireDomainId) {
    Archive archive(input);
    const auto frame = tissue_frame(archive.metadata);
    const auto zoom = archive.header.max_zoom;
    std::vector<Tile> entries;
    if (boxes.empty()) entries = archive.tiles(zoom, Archive::world_tiles(zoom));
    else for (const auto& box : boxes) {
        auto more = archive.tiles(zoom, frame.tiles(box, zoom, 0, std::max(1.0, known_polygon_margin(archive.metadata, zoom))));
        entries.insert(entries.end(), more.begin(), more.end());
    }
    Archive::sort_payloads(entries);
    entries.erase(std::unique(entries.begin(), entries.end(), [](const Tile& a, const Tile& b) {
        return a.x == b.x && a.y == b.y;
    }), entries.end());
    const auto canonical = polygon_id_fields(archive.metadata);
    std::map<std::string, Paths64> cells;
    std::map<std::string, std::string> domainLabels, labelKeys;
    std::string observedLayer = selectedLayer;
    const auto decoder = archive.header.tile_type == pmtiles::TILETYPE_MVT
        ? mvt_pmtiles::visit_features : mlt_pmtiles::visit_features;
    archive.payloads(entries, [&](const Tile& tile, const std::string& raw) {
        decoder(raw, [&](const std::string& layer, uint32_t extent, pm_vector::VectorFeature&& feature) {
            if (feature.polygons.empty() || (!selectedLayer.empty() && layer != selectedLayer)) return;
            if (observedLayer.empty()) observedLayer = layer;
            if (layer != observedLayer) error("Multiple PMTiles polygon layers; select a polygon layer explicitly");
            auto id = named_property(feature.properties, field);
            if (requireDomainId) {
                if (field.empty() && (!canonical.is_array() || canonical.empty())) {
                    error("Specify --pmtiles-domain-id-field for archives without declared canonical IDs");
                }
                const auto identity = polygon_identity(feature, field, canonical);
                if (!identity.contains("values")) error("PMTiles domain polygon lacks its required stable ID");
                const auto& values = identity["values"];
                const auto label = values.size() == 1 ? scalar_name(values.front()) : values.dump();
                id = identity.dump();
                domainLabels.emplace(id, label);
                auto [it, inserted] = labelKeys.emplace(label, id);
                if (!inserted && it->second != id) error("Distinct PMTiles domain IDs produce the same label '%s'", label.c_str());
            } else if (id.empty()) {
                const auto identity = polygon_identity(feature, {}, canonical);
                if (identity.contains("feature_id")) id = scalar_name(identity["feature_id"]);
                if (identity.contains("values")) {
                    const auto& values = identity["values"];
                    id = values.size() == 1 ? scalar_name(values.front()) : values.dump();
                }
            }
            if (id.empty()) error("PMTiles polygon has no stable ID");
            for (const auto& polygon : feature.polygons) {
                for (size_t i = 0; i < polygon.size(); ++i) {
                    Path64 ring;
                    for (const auto& location : polygon[i]) {
                        const auto [x, y] = frame.decode(tile, extent, location);
                        ring.push_back(destination.snap(x, y));
                    }
                    if (Clipper2Lib::Area(ring) == 0) {
                        if (i == 0) break;
                        continue;
                    }
                    orient(ring, i == 0);
                    cells[id].push_back(std::move(ring));
                }
            }
        }, {});
    });
    std::vector<Region> result;
    for (auto& [id, paths] : cells) {
        paths = Clipper2Lib::Union(paths, Clipper2Lib::FillRule::NonZero);
        if (!paths.empty()) {
            const auto box = bounds_of(paths, destination);
            result.push_back({requireDomainId ? domainLabels.at(id) : id, std::move(paths), box});
        }
    }
    return result;
}

bool has_paired_top_labels(const Point& point) {
    return point.factors.size() == 2 &&
        std::all_of(point.factors.begin(), point.factors.end(),
            [](const auto& model) { return !model.empty() && model.front().first; });
}

void accumulate_probability(const Point& p, TileProbabilitySums::Partial& partial,
    const std::vector<uint32_t>& keepRanks) {
    TileProbabilitySums::accumulate_records(p.factors.size(), p.count, partial, [&](size_t model) {
        const auto& factors = p.factors[model];
        if (keepRanks.empty()) return factors.size();
        return static_cast<size_t>(std::upper_bound(factors.begin(), factors.end(), keepRanks[model],
            [](uint32_t rank, const auto& value) { return rank < value.rank; }) - factors.begin());
    }, [&](size_t model, size_t index) {
        const auto& factor = p.factors[model][index];
        return std::make_pair(factor.id, factor.probability);
    });
}

void probability_summary(const PointOptions& options, const PointRegion& region,
    const std::string& out, int digits, uint64_t memory, const std::filesystem::path& scratch, size_t threads,
    bool paired, const std::vector<uint32_t>& keepRanks) {
    PointSource source(options, false, false, true);
    check_probability_rank_limits(keepRanks, source.factor_counts().size());
    if (paired && source.factor_counts().size() != 2) error("--prob-dot-paired requires two models");
    source.select_region(region);
    PairedProbabilityCoverage coverage;
    const auto accept = [&](const Point& point, PairedProbabilityCoverage& counts) {
        if (paired && !counts.observe(has_paired_top_labels(point), point.count)) return false;
        return !point.factors.empty();
    };
    const auto make_offsets = [&] {
        std::vector<uint32_t> offsets{0};
        for (const auto count : source.factor_counts()) {
            if (uint64_t(offsets.back()) + count > UINT32_MAX) error("Too many PMTiles factors");
            offsets.push_back(offsets.back() + count);
        }
        return offsets;
    };
    if (threads > 1) {
        const auto offsets = make_offsets();
        TileProbabilitySums sums(offsets, static_cast<int>(threads), memory, scratch);
        struct Partial {
            TileProbabilitySums::Partial sums;
            PairedProbabilityCoverage coverage;
            bool spilled = false;
        };
        struct Record { TileProbabilitySums::Key key; double mass; };
        ScopedTempDir spoolDir;
        if (memory) spoolDir.init(scratch);
        const auto path = [&](size_t j) { return spoolDir.path / std::to_string(j); };
        std::vector<Partial> partials(threads);
        source.parallel_tiles(threads, memory, [&](size_t job, const PointScan& scan) {
            auto& part = partials[job];
            std::ofstream spool;
            scan([&](Point&& p) {
                if (!accept(p, part.coverage)) return;
                accumulate_probability(p, part.sums, keepRanks);
                if (memory && part.sums.size() >= sums.localLimit()) {
                    if (!part.spilled) spool.open(path(job), std::ios::binary);
                    part.spilled = true;
                    for (const auto& [key, mass] : part.sums) {
                        const Record row{key, mass};
                        spool.write(reinterpret_cast<const char*>(&row), sizeof(row));
                    }
                    if (!spool) error("Cannot write probability partials");
                    part.sums.clear();
                }
            });
            if (part.spilled) {
                spool.close();
                if (!spool) error("Cannot finalize probability partials");
            }
        }, [&](size_t job) {
            auto& part = partials[job];
            coverage.merge(part.coverage);
            part.coverage = {};
            if (part.spilled) {
                TileProbabilitySums::Partial replay;
                std::ifstream in(path(job), std::ios::binary);
                if (!in) error("Cannot read probability partials");
                for (Record row; read_fixed_record(in, row);) {
                    replay[row.key] += row.mass;
                    sums.submit(replay);
                }
                sums.submit(replay, true);
            }
            sums.submit(part.sums, true);
            part.spilled = false;
        });
        if (paired) coverage.write(sums, out, digits);
        else sums.write(out, digits);
        return;
    }
    Point p;
    std::vector<uint32_t> offsets;
    std::unique_ptr<TileProbabilitySums> sums;
    TileProbabilitySums::Partial partial;
    while (source.next(p)) {
        if (!accept(p, coverage)) continue;
        if (!sums) {
            offsets = make_offsets();
            sums = std::make_unique<TileProbabilitySums>(offsets, 1, memory, scratch);
        }
        accumulate_probability(p, partial, keepRanks);
        sums->submit(partial);
    }
    if (!sums) {
        offsets = make_offsets();
        sums = std::make_unique<TileProbabilitySums>(offsets, 1, memory, scratch);
    }
    sums->submit(partial, true);
    if (paired) coverage.write(*sums, out, digits);
    else sums->write(out, digits);
}

void confusion(const PointOptions& options, const std::vector<Box>& boxes,
    const std::string& out, double grid, int k, int digits, uint64_t budget,
    const std::filesystem::path& parent, size_t threads) {
    if (options.factorCounts.size() != 1) error("Confusion requires one PMTiles model and one --K value");
    PointSource source(options, false, false, true);
    source.select(boxes);
    const PointJobs jobs = [&](size_t slots, const PointWork& work, const PointCommit& commit) {
        source.parallel_tiles(slots, budget, work, commit);
    };
    confusion([&](Point& point) { return source.next(point); }, 0, boxes, out, grid, k, digits, budget, parent, threads, jobs);
}

void confusion(const NextPoint& next, size_t model, const std::vector<Box>& boxes,
    const std::string& out, double grid, int k, int digits, uint64_t budget,
    const std::filesystem::path& parent, size_t threads, const PointJobs& jobs) {
    if (!std::isfinite(grid) || grid < 0) error("PMTiles confusion requires a nonnegative grid size");
    const uint64_t memory = budget ? budget : 512ULL * 1024 * 1024;
    if (k <= 0) error("Confusion requires one PMTiles model and one --K value");
    const uint64_t cells = static_cast<uint64_t>(k) * k;
    if (cells >= memory / sizeof(double)) error("Confusion matrix exceeds memory budget");
    const uint64_t matrixBytes = cells * sizeof(double);
    if (!matrixBytes) error("Confusion matrix exceeds memory budget");
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Matrix matrix = Matrix::Zero(k, k);
    const size_t slots = jobs && threads > 1
        ? std::clamp<uint64_t>((memory - matrixBytes) / 4 / matrixBytes, 1, threads) : 1;
    using Bin = std::pair<int64_t, int64_t>;
    struct Record {
        int64_t x, y;
        int32_t factor;
        double mass;
    };
    const auto less = [](const Record& a, const Record& b) {
        return std::tie(a.x, a.y, a.factor) < std::tie(b.x, b.y, b.factor);
    };
    using Sorter = FixedRecordSorter<Record, decltype(less)>;
    std::unique_ptr<Sorter> sorter;
    ScopedTempDir scratch;
    std::map<Bin, Mass> bins;
    const size_t capacity = std::max<uint64_t>(1, (memory - matrixBytes) / (slots > 1 ? 640 : 320));
    size_t entries = 0;
    const auto spill = [&] {
        if (!sorter) {
            if (!scratch.enabled) scratch.init(parent);
            sorter = std::make_unique<Sorter>(scratch.path / "bins", std::min(capacity, size_t{262144}), less);
            for (const auto& [xy, bin] : bins) for (const auto& [id, value] : bin)
                sorter->append({xy.first, xy.second, id, value});
            bins.clear();
        }
    };
    const auto add = [&](const Record& record) {
        if (slots > 1 && entries >= capacity) spill();
        if (sorter) {
            sorter->append(record);
        } else {
            auto [it, inserted] = bins[{record.x, record.y}].try_emplace(record.factor, 0);
            entries += inserted;
            it->second += record.mass;
        }
    };
    const auto accumulate = [&](const Point& p, Matrix& local, const auto& addRecord) {
        const auto& pairs = p.factors[model];
        if (grid == 0) {
            for (const auto& a : pairs) for (const auto& b : pairs)
                local(a.id, b.id) += p.count * a.probability * b.probability;
        } else {
            const auto x = std::floor(p.x / grid), y = std::floor(p.y / grid);
            constexpr double limit = 9223372036854775808.0;
            if (x < -limit || x >= limit || y < -limit || y >= limit) error("Confusion grid coordinate out of range");
            for (const auto& pair : pairs)
                addRecord(Record{static_cast<int64_t>(x), static_cast<int64_t>(y), pair.id, p.count * pair.probability});
        }
    };
    const auto usable = [&](const Point& p) {
        return selected(p, boxes) && model < p.factors.size() && !p.factors[model].empty();
    };
    bool found = false;
    if (slots == 1) {
        Point p;
        while (next(p)) {
            if (!usable(p)) continue;
            found = true;
            if (grid > 0 && entries + p.factors[model].size() > capacity) spill();
            accumulate(p, matrix, add);
        }
    } else {
        struct Partial {
            Matrix matrix;
            std::map<Bin, Mass> bins;
            bool found = false, spilled = false;
        };
        if (grid > 0) scratch.init(parent);
        std::vector<Partial> partials(slots);
        const size_t localLimit = std::max<size_t>(1, capacity / slots / 2);
        const auto path = [&](size_t job) { return scratch.path / ("confusion-" + std::to_string(job)); };
        jobs(slots, [&](size_t job, const PointScan& scan) {
            auto& part = partials[job];
            if (grid == 0) part.matrix.setZero(k, k);
            std::ofstream spool;
            size_t size = 0;
            const auto flush = [&] {
                if (!part.spilled) spool.open(path(job), std::ios::binary);
                if (!spool) error("Cannot write confusion partials");
                part.spilled = true;
                for (const auto& [xy, bin] : part.bins) for (const auto& [id, mass] : bin) {
                    const Record record{xy.first, xy.second, id, mass};
                    spool.write(reinterpret_cast<const char*>(&record), sizeof(record));
                }
                part.bins.clear();
                size = 0;
            };
            scan([&](Point&& p) {
                if (!usable(p)) return;
                part.found = true;
                accumulate(p, part.matrix, [&](const Record& record) {
                    auto [it, inserted] = part.bins[{record.x, record.y}].try_emplace(record.factor, 0);
                    it->second += record.mass;
                    if (inserted && ++size >= localLimit) flush();
                });
            });
            if (part.spilled) {
                spool.close();
                if (!spool) error("Cannot finalize confusion partials");
            }
        }, [&](size_t job) {
            auto& part = partials[job];
            found |= part.found;
            if (grid == 0) matrix += part.matrix;
            if (part.spilled) {
                std::ifstream spool(path(job), std::ios::binary);
                if (!spool) error("Cannot read confusion partials");
                for (Record record; read_fixed_record(spool, record);) add(record);
            }
            for (const auto& [xy, bin] : part.bins) for (const auto& [id, mass] : bin)
                add({xy.first, xy.second, id, mass});
            part.bins.clear();
            part.found = part.spilled = false;
        });
    }
    if (!found) error("No PMTiles factors found");
    const auto reductionStart = std::chrono::steady_clock::now();
    const auto reduce = [&](Matrix& target, const Mass& bin) {
        double total = 0;
        for (const auto& factor : bin) total += factor.second;
        if (total <= 0) return;
        for (const auto& [a, p] : bin) for (const auto& [b, q] : bin) target(a, b) += p * q / total;
    };
    std::vector<Mass> ready;
    long double readyBytes = 0;
    TileWorkScheduler reducer(static_cast<int>(slots), budget);
    const auto flush = [&] {
        const auto count = std::min(slots, ready.size());
        std::vector<Matrix> matrices(count);
        reducer.run(count, "Confusion cell reduction", [&](size_t) { return matrixBytes; },
            [&](size_t i, size_t) {
                auto& local = matrices[i];
                local.setZero(k, k);
                for (size_t j = i * ready.size() / count; j < (i + 1) * ready.size() / count; ++j)
                    reduce(local, ready[j]);
            });
        for (const auto& local : matrices) matrix += local;
        ready.clear();
        readyBytes = 0;
    };
    const auto complete = [&](Mass bin) {
        if (slots == 1) reduce(matrix, bin);
        else {
            readyBytes += 64.L + 80.L * bin.size();
            ready.push_back(std::move(bin));
            if (ready.size() >= slots * 64 || readyBytes >= memory / 8) flush();
        }
    };
    if (sorter) {
        std::ifstream runs(sorter->finish(), std::ios::binary);
        if (!runs) error("Cannot read confusion bin spool");
        std::optional<Bin> previous;
        Mass bin;
        for (Record row; read_fixed_record(runs, row); ) {
            const Bin key{row.x, row.y};
            if (previous && key != *previous) {
                complete(std::move(bin));
                bin.clear();
            }
            previous = key;
            bin[row.factor] += row.mass;
        }
        complete(std::move(bin));
    } else {
        for (auto& [key, bin] : bins) complete(std::move(bin));
    }
    if (!ready.empty()) flush();
    if (std::getenv("PUNKST_REPORT_PMTILES"))
        notice("Confusion final reduction: %.3fs", std::chrono::duration<double>(
            std::chrono::steady_clock::now() - reductionStart).count());
    std::vector<std::string> names;
    for (int i = 0; i < k; ++i) names.push_back(std::to_string(i));
    write_matrix_to_file(out + ".confusion.tsv", matrix, digits, true, names, "K", &names);
}

void cell_summary(const PointOptions& options, const std::vector<Box>& boxes,
    const std::string& out, const std::string& cellField, const std::string& componentField,
    const std::string& boundarySource, unsigned top) {
    PointSource source(options, false, true, true, true);
    source.select(boxes);
    std::vector<Box> cellBoxes = boxes;
    if (cellBoxes.empty() && !options.roi.empty()) {
        for (const auto& region : load_regions(options.roi, source.frame())) cellBoxes.push_back(region.bounds);
    }
    const auto boundaries = boundarySource.empty() ? std::vector<Region>{}
        : load_vector_regions(boundarySource, cellField, cellBoxes, source.frame());
    const RegionIndex index(boundaries);
    std::vector<size_t> matched;
    using Summary = std::pair<double, Mass>;
    std::map<std::pair<std::string, std::string>, Summary> groups;
    std::map<std::string, Summary> components;
    unsigned maxPairs = 0;
    double ambiguous = 0, unassigned = 0;
    Point p;
    while (source.next(p)) {
        if (!selected(p, boxes) || p.factors.empty()) continue;
        if (p.factors.size() != 1) error("Cell annotation requires exactly one factor group");
        if (p.factors.front().empty()) continue;
        auto id = named_property(p.properties, cellField);
        if (id.empty()) {
            index.find(p.x, p.y, source.frame(), matched);
            if (matched.size() == 1) id = boundaries[matched.front()].id;
            if (matched.size() > 1) ambiguous += p.count;
        }
        if (id.empty()) {
            unassigned += p.count;
            continue;
        }
        auto component = named_property(p.properties, componentField);
        auto accumulate = [&](Summary& sums) {
            sums.first += p.count;
            for (const auto& factor : p.factors.front()) sums.second[factor.id] += p.count * factor.probability;
        };
        accumulate(groups[{id, "ALL"}]);
        accumulate(components["ALL"]);
        if (!componentField.empty() && !component.empty() && component != "ALL") {
            accumulate(groups[{id, component}]);
            accumulate(components[component]);
        }
        maxPairs = std::max(maxPairs, static_cast<unsigned>(p.factors.front().size()));
    }
    if (!top) top = maxPairs;
    std::ofstream table(out + ".tsv"), bulk(out + ".pseudobulk.tsv");
    if (!table || !bulk) error("Cannot create cell summary outputs");
    table << "#CellID" << (componentField.empty() ? "" : "\tCellComp") << "\tnQuery";
    for (unsigned i = 1; i <= top; ++i) table << "\tK" << i << "\tP" << i;
    table << '\n';
    for (const auto& [key, summary] : groups) {
        table << key.first;
        if (!componentField.empty()) table << '\t' << key.second;
        table << '\t' << summary.first;
        std::vector<std::pair<double, int32_t>> ordered;
        for (const auto& [id, value] : summary.second) ordered.emplace_back(-value, id);
        std::sort(ordered.begin(), ordered.end());
        for (unsigned i = 0; i < top; ++i) {
            if (i < ordered.size()) table << '\t' << ordered[i].second << '\t' << -ordered[i].first / summary.first;
            else table << "\t-1\t0";
        }
        table << '\n';
    }
    bulk << "CellComp\tFactor\tMass\n";
    for (const auto& [component, summary] : components) {
        for (const auto& [id, value] : summary.second) bulk << component << '\t' << id << '\t' << value << '\n';
    }
    notice("Unassigned molecule count %.0f, including %.0f ambiguous", unassigned, ambiguous);
}

} // namespace pm_scan

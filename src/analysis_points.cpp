#include "analysis_points.hpp"
#include "tile_work.hpp"

#include <numeric>

namespace analysis_points {
namespace {

pm_scan::Box bounds(const IndexEntryF& e) {
    return {double(e.xmin), double(e.ymin), double(e.xmax), double(e.ymax)};
}

bool overlaps(const std::vector<pm_scan::Box>& boxes, const pm_scan::Box& b) {
    if (b[0] > b[2] || b[1] > b[3]) return true;
    return boxes.empty() || std::any_of(boxes.begin(), boxes.end(), [&](const auto& q) {
        return b[0] <= q[2] && b[2] >= q[0] && b[1] <= q[3] && b[3] >= q[1];
    });
}

std::vector<std::string> read_header(const std::string& file) {
    std::ifstream in(file);
    if (!in) error("Cannot open %s", file.c_str());
    std::vector<std::string> result;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        if (line[0] != '#') break;
        if (line.size() > 1 && line[1] != '#') split(result, "\t", line.substr(1));
    }
    return result;
}

uint64_t molecule_count(double count) {
    if (!(count > 0 && count < 0x1p64) || std::floor(count) != count) error("Invalid integer molecule count");
    return static_cast<uint64_t>(count);
}

} // namespace

void Options::add_options(ParamList& parameters, const char* countOption) {
    pmtiles.add_options(parameters);
    parameters.add_option("in-tsv", "Indexed TSV point data", tsv)
        .add_option("in-bin", "Indexed binary point data", binary)
        .add_option("in-index", "Index for local TSV or binary point data", index)
        .add_option("icol-x", "TSV x column (0-based)", x)
        .add_option("icol-y", "TSV y column (0-based)", y)
        .add_option("icol-feature", "TSV feature column (0-based)", feature)
        .add_option(countOption, "TSV molecule count column (0-based)", count)
        .add_option("factor-model", "Factor model name(s), or zero-based model indices for legacy binary", models)
        .add_option("K", "Full factor count per selected model", pmtiles.factorCounts);
}

Input::Input(Options options, bool needFeature) : options_(std::move(options)) {
    if (!options_.models.empty() && !options_.pmtiles.factors.empty()) {
        error("Use one of --factor-model and --pmtiles-factor-prefix");
    }
    if (options_.models.empty()) options_.models = options_.pmtiles.factors;
    useFactors_ = !options_.models.empty() || !options_.pmtiles.factorCounts.empty();
    const bool remote = !options_.pmtiles.source.empty();
    if (int(remote) + int(!options_.tsv.empty()) + int(!options_.binary.empty()) != 1 ||
        remote != options_.index.empty()) {
        error("Specify one of --pmtiles, --in-tsv with --in-index, or --in-bin with --in-index");
    }
    if (remote) {
        options_.pmtiles.factors = options_.models;
        pm_ = std::make_unique<pm_scan::PointSource>(options_.pmtiles, needFeature, false, useFactors_);
        const auto& frame = pm_->frame();
        const auto tileWidth = std::ldexp(2 * pm_scan::world, -pm_->zoom()) / frame.coordScale;
        grid_.width = std::max(1.0, std::round(500.0 / tileWidth)) * tileWidth;
        grid_.x = grid_.y = -pm_scan::world / frame.coordScale;
        regular_ = true;
    } else {
        open_local(needFeature);
    }
}

void Input::select_models(const std::vector<Model>& available) {
    if (!useFactors_) return;
    if (options_.models.empty()) {
        if (available.size() != 1) error("Select the annotated factor model(s) with --factor-model");
        options_.models.push_back(available.front().name);
    }
    const auto& counts = options_.pmtiles.factorCounts;
    if (!counts.empty() && counts.size() != options_.models.size()) error("Supply one --K per selected model");
    for (size_t i = 0; i < options_.models.size(); ++i) {
        const auto& name = options_.models[i];
        const auto found = std::find_if(available.begin(), available.end(), [&](const auto& m) { return m.name == name; });
        if (found == available.end()) error("Unknown factor model '%s'", name.c_str());
        if (std::find(names_.begin(), names_.end(), name) != names_.end()) error("Duplicate factor model '%s'", name.c_str());
        auto model = *found;
        if (!counts.empty()) {
            if (model.count > 0 && model.count != counts[i]) error("--K conflicts with model '%s'", name.c_str());
            model.count = counts[i];
        }
        if (model.count <= 0) error("Supply --K for model '%s'", name.c_str());
        selectedModels_.push_back(std::move(model));
        names_.push_back(name);
    }
}

void Input::open_local(bool needFeature) {
    if (!options_.binary.empty() && weighted_tiles::is_index(options_.index)) {
        weighted_ = std::make_unique<weighted_tiles::Reader>(options_.binary, options_.index);
        if (weighted_->hasZ) error("This analysis requires 2D point input");
        regular_ = true;
        grid_.width = weighted_->tileSize;
        std::vector<Model> available;
        for (size_t i = 0; i < weighted_->models.size(); ++i) {
            const auto& m = weighted_->models[i];
            available.push_back({m.name, m.count, {}, i, m.width});
        }
        select_models(available);
        return;
    }

    indexed_ = loadTileIndexData(options_.index);
    auto& header = indexed_.header;
    const bool binary = !options_.binary.empty();
    if (bool(header.mode & 1) != binary || (header.mode & 0x10)) {
        error("The index must describe 2D data of the selected input type");
    }
    if ((header.mode & 2) && (!(header.pixelResolution > 0) || !std::isfinite(header.pixelResolution))) {
        error("Scaled indexed coordinates require a finite positive pixel resolution");
    }
    regular_ = header.tileSize > 0 && !(header.mode & 8) &&
        std::all_of(indexed_.entries.begin(), indexed_.entries.end(), [](const auto& entry) {
            return entry.xmin <= entry.xmax && entry.ymin <= entry.ymax;
        });
    if (regular_) grid_.width = header.tileSize;
    std::vector<uint32_t> widths;
    storedRanks_ = header.parseKvec(widths);
    const int32_t fullK = header.mode >> 16;
    if (binary) {
        if (!storedRanks_ || (needFeature && indexed_.featureNames.empty())) {
            error("This binary input requires factor records and an embedded feature dictionary for gene analysis");
        }
        const auto expected = (2 + bool(header.mode & 0x40) + 2 * storedRanks_) * sizeof(uint32_t);
        if (header.recordSize != expected) {
            error("Invalid indexed binary record layout");
        }
        std::vector<Model> available;
        size_t offset = 0;
        for (size_t i = 0; i < widths.size(); ++i) {
            available.push_back({std::to_string(i), widths.size() == 1 ? fullK : 0, {}, offset, widths[i]});
            offset += widths[i];
        }
        select_models(available);
        return;
    }

    const auto columns = read_header(options_.tsv);
    const auto find = [&](int& col, std::initializer_list<std::string_view> names) {
        if (col >= 0) return;
        for (size_t i = 0; i < columns.size(); ++i) {
            auto name = columns[i];
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
            if (std::find(names.begin(), names.end(), name) != names.end()) {
                col = i;
                return;
            }
        }
    };
    find(options_.x, {"x"});
    find(options_.y, {"y"});
    find(options_.feature, {"gene", "feature"});
    find(options_.count, {"count", "ct"});
    if (options_.x < 0 || options_.y < 0 || (needFeature && options_.feature < 0)) {
        error("Supply the indexed TSV x, y and, for gene analysis, feature columns");
    }
    std::set<int> used;
    for (int col : {options_.x, options_.y, options_.feature, options_.count}) {
        if (col < 0) continue;
        if (!used.insert(col).second) error("Indexed TSV input columns must be distinct");
        fieldCount_ = std::max(fieldCount_, size_t(col) + 1);
    }
    if (!useFactors_) return;

    std::vector<Model> available;
    for (size_t col = 0; col < columns.size(); ++col) {
        const auto pair = parseFactorTsvColumnName(columns[col]);
        if (!pair.ok) continue;
        const auto prefix = pm_scan::normalize_factor_prefix(pair.prefix);
        const std::string name = prefix.empty() ? "0" : prefix;
        auto model = std::find_if(available.begin(), available.end(), [&](const auto& m) { return m.name == name; });
        if (model == available.end()) {
            available.push_back({name, 0, {}, 0, 0});
            model = std::prev(available.end());
        }
        const size_t rank = pair.idx;
        if (rank > columns.size()) error("Invalid indexed TSV factor rank");
        if (model->columns.size() < rank) model->columns.resize(rank, {-1, -1});
        auto& [k, p] = model->columns[rank - 1];
        (pair.isK ? k : p) = col;
    }
    if (available.size() == 1 && widths.size() == 1) available.front().count = fullK;
    select_models(available);
    for (const auto& model : selectedModels_) {
        for (const auto& [k, p] : model.columns) {
            if (k < 0 && p < 0) continue;
            if (k < 0 || p < 0) error("Model '%s' has an incomplete pair of K/P columns", model.name.c_str());
            fieldCount_ = std::max(fieldCount_, size_t(std::max(k, p)) + 1);
        }
    }
}

bool contains(const std::vector<pm_scan::Box>& boxes, double x, double y) {
    return boxes.empty() || std::any_of(boxes.begin(), boxes.end(), [&](const auto& b) {
        return x >= b[0] && x < b[2] && y >= b[1] && y < b[3];
    });
}

std::unordered_map<std::string, uint32_t> feature_dictionary(const std::string& file) {
    std::unordered_map<std::string, uint32_t> ids;
    if (file.empty()) return ids;
    std::ifstream in(file);
    if (!in) error("Cannot open feature dictionary %s", file.c_str());
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        line.resize(std::min(line.size(), line.find_first_of(" \t\r")));
        if (!line.empty()) ids.try_emplace(line, ids.size());
    }
    if (ids.empty()) error("Feature dictionary %s is empty", file.c_str());
    return ids;
}

void Input::select(const std::vector<pm_scan::Box>& boxes) {
    if (pm_) {
        pm_->select(boxes);
    } else if (weighted_) {
        weighted_->select(boxes);
        ranges_ = weighted_->ranges();
    } else {
        selectedBlocks_.clear();
        for (size_t i = 0; i < indexed_.entries.size(); ++i) {
            if (overlaps(boxes, bounds(indexed_.entries[i]))) selectedBlocks_.push_back(i);
        }
    }
}

std::vector<pm_scan::Box> Input::block_bounds() const {
    std::vector<pm_scan::Box> result;
    if (pm_) {
        for (const auto& [tile, box] : pm_->windows()) result.push_back(box);
    } else if (weighted_) {
        for (const auto& range : ranges_) result.push_back(bounds(weighted_->tile_entry(range.tile)));
    } else {
        for (size_t index : selectedBlocks_) result.push_back(bounds(indexed_.entries[index]));
    }
    return result;
}

void Input::read_tsv(const IndexEntryF& entry, const Visitor& visit) const {
    BoundedReadline reader(options_.tsv, entry.st, entry.ed, true);
    std::vector<std::string> fields;
    for (std::string line; reader.next(line);) {
        if (line.empty() || line[0] == '#') continue;
        split(fields, "\t", line, fieldCount_, true, false, true);
        if (fields.size() < fieldCount_) error("Indexed TSV point has too few columns");
        pm_scan::Point point;
        double x, y;
        if (!str2num<double>(fields[options_.x], x) || !str2num<double>(fields[options_.y], y))
            error("Invalid indexed TSV coordinates");
        const auto& h = indexed_.header;
        std::tie(point.x, point.y) = native_indexed_xy(h.mode, h.pixelResolution, x, y);
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) error("Invalid indexed TSV coordinates");
        if (options_.feature >= 0) point.gene = fields[options_.feature];
        int64_t count = 1;
        if (options_.count >= 0) {
            if (!str2int64(fields[options_.count], count)) {
                error("Invalid indexed TSV count");
            }
            if (count <= 0) continue;
        }
        for (const auto& model : selectedModels_) {
            auto& factors = point.factors.emplace_back();
            for (size_t r = 0; r < model.columns.size(); ++r) {
                const auto [kcol, pcol] = model.columns[r];
                int32_t k;
                double p;
                if (kcol < 0 || !str2int32(fields[kcol], k) || k < 0 ||
                    !str2num<double>(fields[pcol], p) || !std::isfinite(p) || p < 0) continue;
                if (k >= model.count) error("Factor ID exceeds --K for model '%s'", model.name.c_str());
                factors.push_back({k, p, r == 0, static_cast<uint32_t>(r + 1)});
            }
        }
        visit(std::move(point), static_cast<uint64_t>(count));
    }
}

void Input::read_binary(const IndexEntryF& entry, const Visitor& visit) const {
    const auto& h = indexed_.header;
    std::ifstream in(options_.binary, std::ios::binary);
    in.seekg(entry.st);
    if (!in || entry.ed < entry.st || (entry.ed - entry.st) % h.recordSize) error("Invalid binary point block");
    const auto load = [&](auto value) {
        if (!in.read(reinterpret_cast<char*>(&value), sizeof(value))) error("Truncated binary point block");
        return value;
    };
    TopProbs pairs;
    for (uint64_t pos = entry.st; pos < entry.ed; pos += h.recordSize) {
        pm_scan::Point point;
        if (h.mode & 4) {
            point.x = load(int32_t{});
            point.y = load(int32_t{});
        } else {
            point.x = load(float{});
            point.y = load(float{});
        }
        std::tie(point.x, point.y) = native_indexed_xy(h.mode, h.pixelResolution, point.x, point.y);
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) error("Invalid binary coordinates");
        if (h.mode & 0x40) point.gene = indexed_.featureNames.at(load(uint32_t{}));
        if (!pairs.read(in, storedRanks_)) error("Truncated binary factor annotations");
        for (const auto& m : selectedModels_) {
            auto& factors = point.factors.emplace_back();
            for (size_t r = 0; r < m.width; ++r) {
                const auto k = pairs.ks[m.offset + r];
                const auto p = pairs.ps[m.offset + r];
                if (k < 0 || !std::isfinite(p) || p < 0) continue;
                if (k >= m.count) error("Factor ID exceeds --K for model '%s'", m.name.c_str());
                factors.push_back({k, p, r == 0, static_cast<uint32_t>(r + 1)});
            }
        }
        visit(std::move(point), 1);
    }
}

void Input::scan(size_t threads, const Work& work, const pm_scan::PointCommit& commit,
    const std::vector<size_t>& order) {
    if (pm_) {
        if (!order.empty()) pm_->reorder_tiles(order);
        pm_->parallel_tiles(threads, 0, [&](size_t slot, const pm_scan::PointScan& scan) {
            work(slot, [&](const Visitor& visit) {
                scan([&](pm_scan::Point&& point) {
                    const auto count = molecule_count(point.count);
                    visit(std::move(point), count);
                });
            });
        }, commit);
        return;
    }
    TileWorkScheduler scheduler(threads, 0);
    std::vector<std::unique_ptr<weighted_tiles::Reader>> readers(threads);
    const size_t size = weighted_ ? ranges_.size() : selectedBlocks_.size();
    for (size_t start = 0; start < size; start += threads) {
        const auto jobs = std::min(threads, size - start);
        scheduler.run(jobs, "Indexed point blocks", [](size_t) { return uint64_t{0}; }, [&](size_t slot, size_t) {
            const size_t job = order.empty() ? start + slot : order[start + slot];
            work(slot, [&](const Visitor& visit) {
                if (weighted_) {
                    auto& reader = readers[slot];
                    if (!reader) reader = std::make_unique<weighted_tiles::Reader>(options_.binary, options_.index);
                    reader->seek(ranges_[job]);
                    pm_scan::Point point;
                    while (reader->next(point)) {
                        std::vector<std::vector<pm_scan::FactorPair>> factors;
                        for (const auto& m : selectedModels_) factors.push_back(std::move(point.factors[m.offset]));
                        point.factors = std::move(factors);
                        const auto count = molecule_count(point.count);
                        visit(std::move(point), count);
                    }
                } else if (options_.binary.empty()) {
                    read_tsv(indexed_.entries[selectedBlocks_[job]], visit);
                } else {
                    read_binary(indexed_.entries[selectedBlocks_[job]], visit);
                }
            });
        });
        for (size_t j = 0; j < jobs; ++j) commit(j);
    }
}

} // namespace analysis_points

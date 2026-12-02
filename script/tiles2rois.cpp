#include <iomanip>
#include <map>
#include <numeric>

#include "analysis_points.hpp"
#include "pmtiles_analysis.hpp"
#include "punkst.h"

namespace {

struct RoiCounts {
    uint64_t total = 0;
    std::map<uint32_t, uint64_t> featureCounts;

    void add(uint32_t feature, uint64_t count) {
        if (count == 0) {
            return;
        }
        if (UINT64_MAX - total < count) error("ROI molecule total overflows");
        total += count;
        featureCounts[feature] += count;
    }

};

bool passes_min_count(const RoiCounts& counts, uint64_t minCount) {
    if (minCount == 0) {
        return true;
    }
    for (const auto& kv : counts.featureCounts) {
        if (kv.second >= minCount) {
            return true;
        }
    }
    return false;
}

struct RoiFactorTotals {
    uint64_t hard = 0, records = 0;
    double soft = 0, top = 0;

    void add(const pm_scan::FactorPair& pair, uint64_t count, bool topRank) {
        const auto mass = count * pair.probability;
        soft += mass;
        if (!pair.first) return;
        hard += count;
        if (topRank) {
            ++records;
            top += mass;
        }
    }

    void merge(const RoiFactorTotals& other) {
        hard += other.hard;
        records += other.records;
        soft += other.soft;
        top += other.top;
    }
};

using RoiFactorKey = std::pair<size_t, int32_t>;
using RoiGeneFactorKey = std::tuple<size_t, int32_t, std::string>;

struct RoiTotals {
    uint64_t records = 0;
    RoiCounts genes;
    std::map<RoiFactorKey, RoiFactorTotals> factors;
    std::map<RoiGeneFactorKey, RoiFactorTotals> geneFactors;
    std::map<size_t, uint64_t> assigned, assignedRecords;

    void add(const pm_scan::Point& point, uint32_t feature, uint64_t count, bool topRank, uint32_t maxRank) {
        ++records;
        genes.add(feature, count);
        for (size_t model = 0; model < point.factors.size(); ++model) {
            for (const auto& pair : point.factors[model]) {
                if (maxRank && pair.rank > maxRank) continue;
                factors[{model, pair.id}].add(pair, count, topRank);
                geneFactors[{model, pair.id, point.gene}].add(pair, count, topRank);
                if (pair.first) {
                    assigned[model] += count;
                    if (topRank) ++assignedRecords[model];
                }
            }
        }
    }

    void merge(const RoiTotals& other, const std::vector<uint32_t>& featureIds) {
        records += other.records;
        for (const auto& [feature, count] : other.genes.featureCounts) {
            genes.add(featureIds.empty() ? feature : featureIds.at(feature), count);
        }
        for (const auto& [key, value] : other.factors) factors[key].merge(value);
        for (const auto& [key, value] : other.geneFactors) geneFactors[key].merge(value);
        for (const auto& [model, count] : other.assigned) assigned[model] += count;
        for (const auto& [model, count] : other.assignedRecords) assignedRecords[model] += count;
    }
};

void run_rois(analysis_points::Input& source, const pm_scan::Frame& frame,
    const std::vector<pm_scan::Region>& regions, const std::string& file, const std::string& idField,
    const std::string& prefix, const std::string& dictFile, uint64_t minCount, const std::string& domain,
    const std::string& poolId, bool topRank, uint32_t maxRank, int threads,
    const std::vector<pm_scan::Region>& filter) {
    std::vector<pm_scan::Box> boxes;
    const pm_scan::RegionIndex filterIndex(filter);
    std::set<std::string> regionIds;
    if (poolId.empty()) for (const auto& region : regions) {
        if (!regionIds.insert(region.id).second) error("Duplicate region ID '%s'", region.id.c_str());
    }
    auto pooledBox = regions.front().bounds;
    for (const auto& region : regions) {
        boxes.push_back(region.bounds);
        for (size_t d = 0; d < 2; ++d) {
            pooledBox[d] = std::min(pooledBox[d], region.bounds[d]);
            pooledBox[d + 2] = std::max(pooledBox[d + 2], region.bounds[d + 2]);
        }
    }
    if (!filter.empty()) {
        std::vector<pm_scan::Box> filterBoxes;
        for (const auto& region : filter) filterBoxes.push_back(region.bounds);
        boxes = pm_scan::intersect_boxes(boxes, filterBoxes);
    }
    const pm_scan::RegionIndex index(regions);
    const size_t nRegions = poolId.empty() ? regions.size() : 1;
    const auto regionId = [&](size_t r) -> const std::string& {
        return poolId.empty() ? regions[r].id : poolId;
    };
    const auto fixedDict = analysis_points::feature_dictionary(dictFile);
    auto dictionary = fixedDict;
    std::vector<RoiTotals> totals(nRegions);
    struct Partial {
        std::unordered_map<std::string, uint32_t> genes;
        std::vector<std::string> names;
        std::map<size_t, RoiTotals> rois;
    };
    std::vector<Partial> partials(threads);
    const auto work = [&](size_t job, const analysis_points::Scan& scan) {
        auto& part = partials[job];
        std::vector<size_t> matched, allowed;
        scan([&](pm_scan::Point&& point, uint64_t count) {
            if (point.gene.empty()) return;
            const auto feature = fixedDict.find(point.gene);
            if (feature == fixedDict.end() && !dictFile.empty()) return;
            if (!filter.empty()) {
                filterIndex.find(point.x, point.y, frame, allowed);
                if (allowed.empty()) return;
            }
            index.find(point.x, point.y, frame, matched);
            if (matched.empty()) return;
            uint32_t id;
            if (dictFile.empty()) {
                const auto [it, added] = part.genes.try_emplace(point.gene, part.names.size());
                if (added) part.names.push_back(point.gene);
                id = it->second;
            } else {
                id = feature->second;
            }
            if (!poolId.empty()) {
                matched.resize(1);
                matched.front() = 0;
            }
            for (auto r : matched) part.rois[r].add(point, id, count, topRank, maxRank);
        });
    };
    const auto commit = [&](size_t job) {
        auto& part = partials[job];
        std::vector<uint32_t> featureIds;
        featureIds.reserve(part.names.size());
        for (const auto& name : part.names) {
            featureIds.push_back(dictionary.try_emplace(name, dictionary.size()).first->second);
        }
        for (const auto& [r, sums] : part.rois) totals[r].merge(sums, featureIds);
        part = {};
    };
    if (!boxes.empty()) {
        source.select(boxes);
        source.scan(threads, work, commit);
    }

    std::vector<uint32_t> outputIds(dictionary.size());
    std::iota(outputIds.begin(), outputIds.end(), 0);
    size_t nFeatures = dictionary.size();
    if (dictFile.empty()) {
        std::map<std::string, uint32_t> sorted(dictionary.begin(), dictionary.end());
        bool numeric = source.indexed_tsv();
        std::set<uint32_t> numericIds;
        if (numeric) for (const auto& [name, id] : sorted) {
            uint32_t value;
            if (!str2uint32(name, value) || !numericIds.insert(value).second) {
                numeric = false;
                break;
            }
            outputIds[id] = value;
        }
        if (numeric) {
            if (!numericIds.empty()) nFeatures = size_t(*numericIds.rbegin()) + 1;
        } else {
            uint32_t next = 0;
            for (const auto& [name, id] : sorted) outputIds[id] = next++;
        }
        for (auto& [name, id] : dictionary) id = outputIds[id];
    }

    std::ofstream out(prefix + ".tsv"), hist(prefix + ".count_hist.tsv"), meta(prefix + ".json");
    if (!out || !hist || !meta) error("Cannot create ROI output for %s", prefix.c_str());
    out << std::fixed << std::setprecision(4);
    std::map<uint64_t, uint64_t> countHist;
    size_t nUnits = 0;
    for (size_t r = 0; r < nRegions; ++r) {
        if (!passes_min_count(totals[r].genes, minCount)) continue;
        const auto& box = poolId.empty() ? regions[r].bounds : pooledBox;
        out << regionId(r) << '\t' << (box[0] + box[2]) / 2 << '\t'
            << (box[1] + box[3]) / 2 << '\t' << totals[r].genes.featureCounts.size() << '\t' << totals[r].genes.total;
        std::map<uint32_t, uint64_t> orderedCounts;
        for (const auto& [feature, count] : totals[r].genes.featureCounts) orderedCounts[outputIds[feature]] = count;
        for (const auto& [feature, count] : orderedCounts) out << '\t' << feature << ' ' << count;
        out << '\n';
        ++countHist[(totals[r].genes.total / 5) * 5];
        ++nUnits;
    }
    hist << "count_min\tcount_max\tn_units\n";
    for (const auto& [bin, count] : countHist)
        hist << bin << '\t' << bin + std::min<uint64_t>(4, UINT64_MAX - bin) << '\t' << count << '\n';
    nlohmann::json metadata{{"unit_type", domain.empty() ? "geojson_roi" : "pmtiles_roi"},
        {domain.empty() ? "geojson_file" : "pmtiles_domain", domain.empty() ? file : domain},
        {"geojson_id_property", idField}, {"geojson_scale", frame.precision}, {"coord_dim", 2}, {"n_units", nUnits},
        {"n_rois", nRegions}, {"n_features", nFeatures}, {"count_hist_bin_size", 5},
        {"n_modalities", 1}, {"offset_data", 3}, {"header_info", {"roi_id", "x", "y"}},
        {"dictionary", dictionary}};
    if (source.indexed_tsv()) {
        const auto [x, y, feature, count] = source.tsv_columns();
        metadata.update({{"icol_x", x}, {"icol_y", y}, {"icol_feature", feature}, {"icol_count", count}});
    }
    meta << metadata.dump(4) << '\n';
    for (auto* stream : {&out, &hist, &meta}) {
        stream->close();
        if (!*stream) error("Cannot finish ROI output for %s", prefix.c_str());
    }

    if (!source.uses_factors()) return;
    std::ofstream fOut(prefix + ".factor_counts.tsv"), gfOut(prefix + ".gene_factor_counts.tsv");
    if (!fOut || !gfOut) error("Cannot create ROI factor output for %s", prefix.c_str());
    fOut << "roi_id\tmodel\tfactor_id\thard_count\tsoft_mass\ttotal_count\tunassigned_count";
    gfOut << "roi_id\tmodel\tfactor_id\tgene\thard_count\tsoft_mass";
    if (topRank) {
        fOut << "\tp1_mass\thard_records\ttotal_records";
        gfOut << "\tp1_mass\thard_records";
    }
    fOut << '\n' << std::setprecision(15);
    gfOut << '\n' << std::setprecision(15);
    for (size_t r = 0; r < nRegions; ++r) {
        auto& sums = totals[r];
        if (!passes_min_count(sums.genes, minCount)) continue;
        for (size_t model = 0; model < source.models().size(); ++model) {
            const auto unassigned = sums.genes.total - sums.assigned[model];
            auto print = [&](const auto& id, const RoiFactorTotals& factor) {
                fOut << regionId(r) << '\t' << source.models()[model] << '\t' << id << '\t'
                    << factor.hard << '\t' << factor.soft << '\t' << sums.genes.total << '\t' << unassigned;
                if (topRank) fOut << '\t' << factor.top << '\t' << factor.records << '\t' << sums.records;
                fOut << '\n';
            };
            for (auto it = sums.factors.lower_bound({model, 0});
                 it != sums.factors.end() && it->first.first == model; ++it) print(it->first.second, it->second);
            print(".", {unassigned, sums.records - sums.assignedRecords[model]});
        }
        for (const auto& [key, count] : sums.geneFactors) {
            const auto& [model, id, gene] = key;
            gfOut << regionId(r) << '\t' << source.models()[model] << '\t' << id << '\t' << gene
                << '\t' << count.hard << '\t' << count.soft;
            if (topRank) gfOut << '\t' << count.top << '\t' << count.records;
            gfOut << '\n';
        }
    }
    fOut.close();
    gfOut.close();
    if (!fOut || !gfOut) error("Cannot finish ROI factor output for %s", prefix.c_str());
}

} // namespace

int32_t cmdTiles2Rois(int32_t argc, char** argv) {
    std::string out, geojsonFile, idProperty = "title", dictFile, domain, domainLayer, domainId, poolId;
    bool topRank = false;
    uint32_t maxRank = 0;
    int threads = 1;
    int64_t geojsonScale = 100;
    uint64_t minCount = 1;
    int verbose = 1000000;

    analysis_points::Options options;
    ParamList pl;
    options.add_options(pl, "icol-count");
    pl.add_option("out", "Output prefix", out)
      .add_option("geojson", "GeoJSON Polygon or MultiPolygon ROIs", geojsonFile)
      .add_option("geojson-id-prop", "GeoJSON property used as the ROI ID", idProperty)
      .add_option("pmtiles-domain", "Polygon PMTiles defining analysis regions", domain)
      .add_option("pmtiles-domain-id-field", "Polygon property used as a stable region ID", domainId)
      .add_option("pmtiles-domain-layer", "Name of the polygon domain layer", domainLayer)
      .add_option("geojson-scale", "Integer scale for snapping region geometry", geojsonScale)
      .add_option("feature-dict", "Ordered feature names to include", dictFile)
      .add_option("min-count", "Minimum count for at least one feature to emit an ROI row", minCount)
      .add_option("roi-pool-id", "Count the union of the regions under this ID", poolId)
      .add_option("roi-top-rank", "Include top-rank posterior mass and record counts in the factor tables", topRank)
      .add_option("roi-max-rank", "Maximum included rank for factor summaries (0: all)", maxRank)
      .add_option("threads", "Number of worker threads", threads)
      .add_option("verbose", "Verbose", verbose);
    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception& ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }
    if (out.empty() || geojsonFile.empty() == domain.empty() ||
        (domain.empty() && (!domainLayer.empty() || !domainId.empty()))) {
        error("Supply --out and exactly one of --geojson and --pmtiles-domain");
    }
    if (geojsonScale <= 0) error("--geojson-scale must be positive");
    const pm_scan::Frame frame{false, 1, static_cast<double>(geojsonScale)};
    const auto filterFile = std::move(options.pmtiles.roi);
    options.pmtiles.roi.clear();
    analysis_points::Input source(std::move(options), true);
    if ((topRank || maxRank) && !source.uses_factors()) error("Select factor models for rank summaries");
    std::vector<pm_scan::Box> domainBoxes;
    const auto filter = filterFile.empty() ? std::vector<pm_scan::Region>{} : pm_scan::load_regions(filterFile, frame);
    if (!domain.empty()) for (const auto& roi : filter) domainBoxes.push_back(roi.bounds);
    const auto regions = domain.empty() ? pm_scan::load_regions(geojsonFile, frame, idProperty) :
        pm_scan::load_vector_regions(domain, domainId, domainBoxes, frame, domainLayer, true);
    if (regions.empty()) error("No regions found");
    run_rois(source, frame, regions, geojsonFile, domain.empty() ? idProperty : domainId,
        out, dictFile, minCount, domain, poolId, topRank, maxRank, std::max(1, threads), filter);
    return 0;
}

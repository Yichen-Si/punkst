#include "topic_svb.hpp"
#include "lda_prob_dot_join.hpp"

#include <chrono>
#include <iomanip>
#include <limits>
#include <unordered_map>

namespace {

struct FeatureIndex {
    size_t model;
    uint32_t feature;
};

struct PairProduct {
    size_t first;
    size_t second;
    size_t shared = 0;
};

size_t pairIndex(size_t first, size_t second, size_t models) {
    return first * (2 * models - first - 1) / 2 + second - first - 1;
}

struct ComparisonModel {
    std::unique_ptr<LDA4Hex> lda;
    const RowMajorMatrixXd* components = nullptr;
    const MatrixXd* kernel = nullptr;
    VectorXd logBetaNormalizer;
};

struct UnitFit {
    Document doc;
    VectorXd counts, expLogTheta, probability, centeredLogTheta;
    bool hasCenteredLogTheta = false;
    bool eligible = false;
    uint64_t warmed = 0, cold = 0;

    void calculateProbability(const ComparisonModel& model, uint32_t feature) {
        probability = expLogTheta.array() * model.kernel->col(feature).array();
        double total = probability.sum();
        if (total >= std::numeric_limits<double>::min() && std::isfinite(total)) {
            probability /= total;
            return;
        }

        if (!hasCenteredLogTheta) {
            const double alpha = model.lda->get_doc_topic_prior();
            centeredLogTheta = (counts.array() + alpha).unaryExpr(
                [](double value) { return psi(value); });
            const double maximum = centeredLogTheta.maxCoeff();
            centeredLogTheta.array() -= maximum;
            hasCenteredLogTheta = true;
        }
        for (Eigen::Index k = 0; k < counts.size(); ++k) {
            const double logBeta = psi((*model.components)(k, feature) + dirichlet_expectation_epsilon)
                - model.logBetaNormalizer[k];
            probability[k] = centeredLogTheta[k] + logBeta;
        }
        const double maximum = probability.maxCoeff();
        if (!std::isfinite(maximum)) {
            error("Cannot normalize LDA responsibilities for feature index %u", feature);
        }
        probability = (probability.array() - maximum).exp();
        probability /= probability.sum();
    }
};

struct Worker {
    std::vector<UnitFit> fits;
    std::vector<RowMajorMatrixXd> products;
    std::vector<FeatureIndex> active;

    Worker(const std::vector<ComparisonModel>& models, const std::vector<PairProduct>& pairs)
        : fits(models.size()) {
        active.reserve(models.size());
        products.reserve(pairs.size());
        for (const PairProduct& pair : pairs) {
            products.emplace_back(RowMajorMatrixXd::Zero(
                models[pair.first].lda->getNumTopics(), models[pair.second].lda->getNumTopics()));
        }
    }

    void accumulate(const Document& raw, uint64_t unit,
        const std::vector<std::vector<FeatureIndex>>& inputFeatures,
        const std::vector<ComparisonModel>& models, double minCount,
        const std::vector<VectorXd>* compositions) {
        for (UnitFit& fit : fits) {
            fit.doc.ids.clear();
            fit.doc.cnts.clear();
            fit.doc.raw_ct_tot = 0;
            fit.doc.ct_tot = -1;
            fit.doc.counts_weighted = false;
            fit.eligible = false;
        }

        bool hasShared = false;
        for (size_t j = 0; j < raw.ids.size(); ++j) {
            const double count = raw.cnts[j];
            if (!std::isfinite(count) || count < 0 || raw.ids[j] >= inputFeatures.size()) {
                error("Invalid count or feature index in input unit %llu",
                    static_cast<unsigned long long>(unit));
            }
            if (count == 0) continue;
            const auto& matches = inputFeatures[raw.ids[j]];
            hasShared |= matches.size() >= 2;
            for (const FeatureIndex& match : matches) {
                Document& doc = fits[match.model].doc;
                doc.ids.push_back(match.feature);
                doc.cnts.push_back(count);
                doc.raw_ct_tot += count;
            }
        }
        if (!hasShared) return;

        // Infer only models that can contribute to at least one pair in this unit.
        for (size_t j = 0; j < raw.ids.size(); ++j) {
            if (raw.cnts[j] == 0) continue;
            const auto& matches = inputFeatures[raw.ids[j]];
            if (matches.size() < 2) continue;
            active.clear();
            for (const FeatureIndex& match : matches) {
                if (fits[match.model].doc.raw_ct_tot >= minCount) active.push_back(match);
            }
            if (active.size() < 2) continue;
            for (const FeatureIndex& match : active) fits[match.model].eligible = true;
        }
        for (size_t m = 0; m < models.size(); ++m) {
            UnitFit& fit = fits[m];
            if (!fit.eligible) continue;
            fit.hasCenteredLogTheta = false;
            fit.doc.ct_tot = fit.doc.raw_ct_tot;
            models[m].lda->applyWeights(fit.doc);
            if (fit.doc.get_sum() == 0.0) {
                const auto topics = models[m].lda->getNumTopics();
                fit.counts.setZero(topics);
                // The symmetric prior gives every topic the same weight.
                fit.expLogTheta.setOnes(topics);
                fit.centeredLogTheta.setZero(topics);
                fit.hasCenteredLogTheta = true;
                continue;
            }
            const VectorXd* start = nullptr;
            if (compositions) {
                const VectorXd& saved = (*compositions)[m];
                if (saved.size()) {
                    start = &saved;
                    ++fit.warmed;
                } else {
                    ++fit.cold;
                }
            }
            models[m].lda->transform_svb_document(fit.doc, unit, fit.counts, fit.expLogTheta, start);
            if (!fit.counts.allFinite() || !fit.expLogTheta.allFinite()) {
                error("LDA inference returned non-finite values for model %zu in unit %llu",
                    m, static_cast<unsigned long long>(unit));
            }
        }

        for (size_t j = 0; j < raw.ids.size(); ++j) {
            const double count = raw.cnts[j];
            if (count == 0) continue;
            const auto& matches = inputFeatures[raw.ids[j]];
            if (matches.size() < 2) continue;
            active.clear();
            for (const FeatureIndex& match : matches) {
                if (fits[match.model].eligible) active.push_back(match);
            }
            if (active.size() < 2) continue;
            for (const FeatureIndex& match : active) {
                fits[match.model].calculateProbability(models[match.model], match.feature);
            }
            for (size_t a = 0; a < active.size(); ++a) {
                const size_t first = active[a].model;
                for (size_t b = a + 1; b < active.size(); ++b) {
                    const size_t second = active[b].model;
                    products[pairIndex(first, second, models.size())].noalias() +=
                        count * fits[first].probability * fits[second].probability.transpose();
                }
            }
        }
    }
};

struct InputUnit {
    Document doc;
    uint64_t index;
};

std::vector<std::vector<FeatureIndex>> indexFeatures(const HexReader& reader,
    const std::vector<std::vector<std::string>>& vocabularies) {
    std::unordered_map<std::string, size_t> inputIndex;
    inputIndex.reserve(reader.features.size());
    for (size_t f = 0; f < reader.features.size(); ++f) {
        if (reader.features[f].empty()) continue;
        if (!inputIndex.emplace(reader.features[f], f).second) {
            error("Duplicate feature '%s' in input metadata", reader.features[f].c_str());
        }
    }

    std::vector<std::vector<FeatureIndex>> result(reader.features.size());
    for (size_t m = 0; m < vocabularies.size(); ++m) {
        uint32_t projectedIndex = 0;
        for (const auto& name : vocabularies[m]) {
            const auto found = inputIndex.find(name);
            if (found == inputIndex.end()) continue;
            auto& matches = result[found->second];
            if (!matches.empty() && matches.back().model == m) {
                error("Duplicate feature '%s' in LDA model %zu", name.c_str(), m);
            }
            matches.push_back({m, projectedIndex++});
        }
    }
    return result;
}

} // namespace

int32_t cmdLDAProbDot(int argc, char** argv) {
    std::vector<std::string> modelFiles, stateFiles, dgeDirs, barcodes, features, matrices, datasetIds;
    std::vector<std::string> alphaArgs;
    std::vector<std::string> transformResults, resultIdCols;
    std::string inFile, metaFile, outPrefix, featureFile, includeRegex, excludeRegex;
    std::string unitIdCol, tempDir, joinMemory = "4G";
    int32_t threads = 1, batchSize = 1024, seed = 1, modal = 0, maxIter = 100, verbose = 0;
    int32_t minShared = 10, minFeatureCount = 1, weightColumn = -1;
    double minCount = 1.0, tolerance = 1e-3, defaultWeight = -1.0;
    bool sortedByBarcode = false, keepBarcodes = false;

    ParamList pl;
    pl.add_option("in-state", "Two or more standard LDA state files", stateFiles)
      .add_option("in-model", "Two or more legacy LDA model matrices", modelFiles)
      .add_option("alpha", "Positive document-topic prior for each model, in input order", alphaArgs)
      .add_option("in-transform-results", "Dense prior transform results, one per model in input order", transformResults)
      .add_option("unit-id-col", "Custom count metadata column used to match saved results", unitIdCol)
      .add_option("result-id-cols", "Override the ID column name for each prior result table", resultIdCols)
      .add_option("results-join-memory", "Memory budget for joining saved results (default 4G)", joinMemory)
      .add_option("temp-dir", "Parent directory for saved-result join scratch files", tempDir)
      .add_option("out-prefix", "Output matrix prefix", outPrefix, true)
      .add_option("in-data", "Input count file", inFile)
      .add_option("in-meta", "Input count metadata", metaFile)
      .add_option("in-dge-dir", "Input 10X directories", dgeDirs)
      .add_option("in-barcodes", "Input 10X barcode files", barcodes)
      .add_option("in-features", "Input 10X feature files", features)
      .add_option("in-matrix", "Input 10X matrix files", matrices)
      .add_option("dataset-id", "Dataset IDs for joint 10X input", datasetIds)
      .add_option("keep-barcodes", "Match saved 10X results by original barcode instead of index", keepBarcodes)
      .add_option("sorted-by-barcode", "Stream 10X matrices in barcode order", sortedByBarcode)
      .add_option("features", "Feature names and total counts file", featureFile)
      .add_option("min-count-per-feature", "Minimum feature count in --features", minFeatureCount)
      .add_option("include-feature-regex", "Regex for including features", includeRegex)
      .add_option("exclude-feature-regex", "Regex for excluding features", excludeRegex)
      .add_option("icol-weight", "Zero-based weight column in --features", weightColumn)
      .add_option("default-weight", "Default weight for features missing from --features", defaultWeight)
      .add_option("min-shared-features", "Minimum shared features per model pair (default 10, hard floor 2)", minShared)
      .add_option("min-count", "Minimum raw unit count in each compared model's feature panel", minCount)
      .add_option("modal", "Zero-based modality for custom input", modal)
      .add_option("threads", "Worker limit", threads)
      .add_option("minibatch-size", "Maximum units per input batch", batchSize)
      .add_option("seed", "Positive random seed", seed)
      .add_option("max-iter", "Maximum SVB iterations per unit", maxIter)
      .add_option("mean-change-tol", "SVB convergence tolerance", tolerance)
      .add_option("verbose", "Verbosity level", verbose);
    pl.readArgs(argc, argv);

    const bool useState = !stateFiles.empty();
    const auto& files = useState ? stateFiles : modelFiles;
    const size_t nModels = files.size();
    if (stateFiles.empty() == modelFiles.empty() || nModels < 2) {
        error("Specify at least two models using either --in-state or --in-model");
    }
    if (!alphaArgs.empty() && alphaArgs.size() != nModels) {
        error("--alpha requires one value per model");
    }
    if (!transformResults.empty() && transformResults.size() != nModels) {
        error("--in-transform-results requires one file per model");
    }
    if (!resultIdCols.empty() && (transformResults.empty() || resultIdCols.size() != nModels)) {
        error("--result-id-cols requires one name per saved result table");
    }
    std::vector<double> alphas;
    for (const auto& arg : alphaArgs) {
        double alpha;
        if (!str2double(arg, alpha) || !std::isfinite(alpha) || alpha <= 0) {
            error("--alpha values must be finite and positive");
        }
        alphas.push_back(alpha);
    }
    if (minShared < 0 || !std::isfinite(minCount) || minCount < 0 || threads <= 0
            || batchSize <= 0 || seed <= 0 || maxIter <= 0
            || !std::isfinite(tolerance) || tolerance <= 0 || outPrefix.empty()) {
        error("Invalid lda-prob-dot count threshold, inference setting or output prefix");
    }

    HexReader reader;
    std::unique_ptr<DGEReader10X> dge;
    const bool use10X = initHexOrDgeInput(reader, dge, inFile, metaFile,
        dgeDirs, barcodes, features, matrices, datasetIds, keepBarcodes);
    if (modal < 0 || modal >= reader.getNmodal()) error("--modal is out of range");
    if (!featureFile.empty()) {
        if (weightColumn >= 0) {
            reader.setFeatureFilterAndWeights(featureFile, minFeatureCount,
                includeRegex, excludeRegex, weightColumn, defaultWeight, defaultWeight >= 0);
        } else {
            reader.setFeatureFilter(featureFile, minFeatureCount, includeRegex, excludeRegex);
        }
    }

    std::vector<LdaState> states;
    std::vector<std::vector<std::string>> vocabularies(nModels);
    if (useState) states.reserve(nModels);
    for (size_t m = 0; m < nModels; ++m) {
        if (useState) {
            states.push_back(LdaState::read(files[m]));
            if (states.back().has_background) error("Model %zu is a background-aware LDA state", m);
            vocabularies[m] = states.back().features;
        } else {
            LDA4Hex::readModelFeatureNamesFromTsv(files[m], vocabularies[m]);
        }
    }
    const auto inputFeatures = indexFeatures(reader, vocabularies);

    std::vector<PairProduct> pairs;
    for (size_t a = 0; a < nModels; ++a) {
        for (size_t b = a + 1; b < nModels; ++b) pairs.push_back({a, b});
    }
    for (const auto& matches : inputFeatures) {
        for (size_t a = 0; a < matches.size(); ++a) {
            for (size_t b = a + 1; b < matches.size(); ++b) {
                ++pairs[pairIndex(matches[a].model, matches[b].model, nModels)].shared;
            }
        }
    }
    const PairProduct* invalidPair = nullptr;
    bool belowThreshold = false;
    for (const PairProduct& pair : pairs) {
        notice("Models %zu and %zu share %zu retained input features",
            pair.first, pair.second, pair.shared);
        if (pair.shared < 2 && !invalidPair) invalidPair = &pair;
        if (pair.shared < static_cast<size_t>(minShared)) belowThreshold = true;
    }
    if (invalidPair) {
        error("Models %zu and %zu share %zu retained input features; every pair requires at least 2",
            invalidPair->first, invalidPair->second, invalidPair->shared);
    }
    if (belowThreshold) {
        notice("Skipping comparison because a model pair is below --min-shared-features %d", minShared);
        return 0;
    }

    std::vector<ComparisonModel> models(nModels);
    for (size_t m = 0; m < nModels; ++m) {
        HexReader modelReader = reader;
        ComparisonModel& model = models[m];
        model.lda = std::make_unique<LDA4Hex>(modelReader, modal, verbose);
        if (useState) {
            LdaState state = std::move(states[m]);
            if (!alphas.empty()) state.alpha = alphas[m];
            model.lda->initialize_transform(state, seed, threads, verbose, maxIter, tolerance);
        } else {
            model.lda->initialize_transform(files[m], seed, threads, verbose,
                maxIter, tolerance, alphas.empty() ? -1.0 : alphas[m]);
        }
        model.lda->set_reproducible_init();
        model.components = &model.lda->get_model_matrix();
        if (!model.components->allFinite() || (model.components->array() < 0).any()) {
            error("Model %zu contains invalid topic-word parameters", m);
        }
        model.kernel = &model.lda->get_allocation_kernel();
        model.logBetaNormalizer = (model.components->rowwise().sum().array()
            + dirichlet_expectation_epsilon * model.components->cols()).matrix()
            .unaryExpr([](double value) { return psi(value); });
    }
    reader.clearFeatureWeights();
    if (use10X && !dge->setFeatureIndexRemap(reader.features)) {
        error("No retained features overlap with the 10X input");
    }

    ScopedTempDir joinScratch;
    std::vector<lda_prob_dot_join::WarmStartStream> starts;
    if (!transformResults.empty()) {
        const auto joinStart = std::chrono::steady_clock::now();
        const size_t budget = lda_prob_dot_join::memoryBytes(joinMemory);
        size_t countColumn = 0;
        if (!use10X) {
            if (unitIdCol.empty()) error("--unit-id-col is required for custom counts with saved results");
            const auto& header = reader.getInfoHeaderCols();
            countColumn = lda_prob_dot_join::idColumn(header, unitIdCol,
                std::min(header.size(), static_cast<size_t>(reader.getOffset())), metaFile);
        }
        const auto parent = tempDir.empty() ? std::filesystem::temp_directory_path() : std::filesystem::path(tempDir);
        joinScratch.init(parent);
        const auto catalog = lda_prob_dot_join::buildCatalog(joinScratch.path, budget, inFile, countColumn, dge.get());
        starts.reserve(nModels);
        size_t bytesPerUnit = sizeof(std::vector<VectorXd>) + nModels * sizeof(VectorXd);
        for (size_t m = 0; m < nModels; ++m) {
            const auto& names = models[m].lda->get_topic_names();
            const auto idName = resultIdCols.empty() ? (use10X ? "barcode" : unitIdCol) : resultIdCols[m];
            starts.emplace_back(lda_prob_dot_join::prepareResults(
                joinScratch.path / std::to_string(m), budget, catalog, transformResults[m], idName, names));
            bytesPerUnit += names.size() * sizeof(double);
        }
        std::filesystem::remove(catalog);
        batchSize = std::min<size_t>(batchSize, std::max<size_t>(1, budget / bytesPerUnit));
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - joinStart;
        notice("Prepared %zu saved LDA result tables in %.3f seconds", nModels, elapsed.count());
    }

    std::vector<Worker> workers;
    const size_t maxWorkers = std::min(threads, batchSize);
    auto processBatch = [&](const std::vector<InputUnit>& batch, size_t begin, size_t end) {
        std::vector<std::vector<VectorXd>> compositions;
        if (!starts.empty()) {
            compositions.reserve(end - begin);
            for (size_t i = begin; i < end; ++i) {
                auto& row = compositions.emplace_back();
                row.reserve(nModels);
                for (auto& start : starts) row.push_back(start.take(batch[i].index));
            }
        }
        const size_t slots = std::min(maxWorkers, end - begin);
        while (workers.size() < slots) workers.emplace_back(models, pairs);
        auto run = [&](size_t slot) {
            const size_t first = begin + (end - begin) * slot / slots;
            const size_t last = begin + (end - begin) * (slot + 1) / slots;
            for (size_t i = first; i < last; ++i) {
                workers[slot].accumulate(batch[i].doc, batch[i].index, inputFeatures, models, minCount,
                    starts.empty() ? nullptr : &compositions[i - begin]);
            }
        };
        if (slots == 1) run(0);
        if (slots > 1) tbb::parallel_for(size_t{0}, slots, run);
    };

    std::vector<InputUnit> batch;
    if (use10X && !sortedByBarcode) {
        std::unordered_map<int32_t, size_t> barcodeToUnit;
        Document fragment;
        int32_t barcode;
        while (dge->next(fragment, &barcode)) {
            auto position = barcodeToUnit.emplace(barcode, batch.size());
            if (position.second) {
                batch.push_back({std::move(fragment), static_cast<uint64_t>(barcode)});
            } else {
                Document& doc = batch[position.first->second].doc;
                doc.ids.insert(doc.ids.end(), fragment.ids.begin(), fragment.ids.end());
                doc.cnts.insert(doc.cnts.end(), fragment.cnts.begin(), fragment.cnts.end());
            }
        }
        if (!starts.empty()) {
            std::sort(batch.begin(), batch.end(),
                [](const InputUnit& a, const InputUnit& b) { return a.index < b.index; });
        }
        for (size_t begin = 0; begin < batch.size(); begin += batchSize) {
            processBatch(batch, begin, std::min(batch.size(), begin + batchSize));
        }
    } else {
        std::ifstream input;
        if (!use10X) {
            input.open(inFile);
            if (!input) error("Cannot open input counts: %s", inFile.c_str());
        }
        uint64_t row = 0;
        int32_t previousBarcode = -1;
        std::string line;
        while (true) {
            InputUnit unit{Document{}, row++};
            if (use10X) {
                int32_t barcode;
                if (!dge->next(unit.doc, &barcode)) break;
                if (barcode <= previousBarcode) error("--sorted-by-barcode requires 10X counts in barcode order");
                previousBarcode = barcode;
                unit.index = static_cast<uint64_t>(barcode);
            } else {
                if (!std::getline(input, line)) break;
                if (reader.parseLine(unit.doc, line, modal, false) < 0) {
                    error("Error parsing count input at line %llu", static_cast<unsigned long long>(row));
                }
            }
            batch.push_back(std::move(unit));
            if (batch.size() == static_cast<size_t>(batchSize)) {
                processBatch(batch, 0, batch.size());
                batch.clear();
            }
        }
        if (input.bad()) error("Error reading counts from %s", inFile.c_str());
        processBatch(batch, 0, batch.size());
    }

    if (workers.empty()) workers.emplace_back(models, pairs);
    if (!starts.empty()) {
        for (size_t m = 0; m < nModels; ++m) {
            uint64_t warmed = 0, cold = 0;
            for (const auto& worker : workers) {
                warmed += worker.fits[m].warmed;
                cold += worker.fits[m].cold;
            }
            notice("Model %zu used %llu warm starts and %llu cold starts for missing results",
                m, static_cast<unsigned long long>(warmed), static_cast<unsigned long long>(cold));
        }
    }
    for (size_t p = 0; p < pairs.size(); ++p) {
        const PairProduct& pair = pairs[p];
        RowMajorMatrixXd& matrix = workers.front().products[p];
        for (size_t w = 1; w < workers.size(); ++w) matrix += workers[w].products[p];
        if (!matrix.allFinite()) error("Non-finite probability product for models %zu and %zu", pair.first, pair.second);
        const std::string path = outPrefix + "." + std::to_string(pair.first) + "v"
            + std::to_string(pair.second) + ".cross.tsv";
        std::ofstream out(path);
        if (!out) error("Cannot write LDA probability product: %s", path.c_str());
        out << "#Topic\t";
        models[pair.second].lda->writeModelHeader(out);
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        const auto& topics = models[pair.first].lda->get_topic_names();
        for (Eigen::Index k = 0; k < matrix.rows(); ++k) {
            out << topics[k];
            for (Eigen::Index l = 0; l < matrix.cols(); ++l) out << '\t' << matrix(k, l);
            out << '\n';
        }
        out.close();
        if (!out) error("Cannot finish writing LDA probability product: %s", path.c_str());
    }
    return 0;
}

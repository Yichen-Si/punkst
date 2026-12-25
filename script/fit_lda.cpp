#include "topic_svb.hpp"
#include "count_cache_options.hpp"

#include <filesystem>
#include <cmath>
#include <iomanip>
#include <optional>
#include <sstream>
#include <vector>

int32_t cmdLDATransform(int argc, char** argv);

namespace {

void writeTopicUsage(const std::string& path,
        const std::vector<std::string>& initialNames,
        const std::vector<double>& usage,
        const std::vector<int32_t>& outputToInitial,
        const std::vector<std::string>& outputNames) {
    std::vector<int32_t> initialToOutput(initialNames.size(), -1);
    bool renamed = false;
    for (int32_t output = 0; output < static_cast<int32_t>(outputNames.size()); ++output) {
        const int32_t initial = outputToInitial[output];
        initialToOutput[initial] = output;
        renamed |= initialNames[initial] != outputNames[output];
    }
    if (usage.empty() && !renamed) return;

    std::ofstream out(path);
    if (!out) error("Cannot write topic usage file: %s", path.c_str());
    out << "Topic\tMeanForegroundWeight\tRetained\tOutputTopic\n"
        << std::scientific << std::setprecision(8);
    for (size_t initial = 0; initial < initialNames.size(); ++initial) {
        const int32_t output = initialToOutput[initial];
        out << initialNames[initial] << '\t';
        if (!usage.empty()) out << usage[initial];
        out << '\t' << (output >= 0 ? 1 : 0) << '\t';
        if (output >= 0) out << outputNames[output];
        out << '\n';
    }
    out.close();
    if (!out) error("Cannot finish writing topic usage file: %s", path.c_str());
}

enum class TenXFeatureMode {
    Default,
    FeatureFile,
    ModelOnly,
    RegexOnly,
    PostloadCounts
};

void appendFlag(std::vector<std::string>& args, const std::string& name) {
    args.push_back("--" + name);
}

template <typename T>
void appendOption(std::vector<std::string>& args, const std::string& name, const T& value) {
    std::ostringstream oss;
    oss << value;
    args.push_back("--" + name);
    args.push_back(oss.str());
}

template <typename T>
void appendOptions(std::vector<std::string>& args, const std::string& name, const std::vector<T>& values) {
    if (values.empty()) {
        return;
    }
    args.push_back("--" + name);
    for (const auto& value : values) {
        std::ostringstream oss;
        oss << value;
        args.push_back(oss.str());
    }
}

int32_t runDelegatedTransform(const std::string& modelFile,
        bool inputIsState,
        const std::string& outPrefix,
        const std::string& inFile,
        const std::string& metaFile,
        const std::vector<std::string>& dge_dirs,
        const std::vector<std::string>& in_bc,
        const std::vector<std::string>& in_ft,
        const std::vector<std::string>& in_mtx,
        const std::vector<std::string>& dataset_ids,
        const std::string& featureFile,
        int32_t minCountFeature,
        const std::string& includeFeatureRegex,
        const std::string& excludeFeatureRegex,
        double defaultWeight,
        int32_t icolWeight,
        int32_t maxIter,
        double meanChangeTol,
        int32_t nThreads,
        int32_t modal,
        int32_t debugN,
        const std::string& tempDir,
        bool computeResiduals,
        bool cheapFeatureDiagnostics,
        bool useTrainingPrevalence,
        bool unitSimilarityDiagnostics,
        bool pseudobulkAllFeatures,
        int32_t topkOnly, const std::string& topicKernel, std::optional<int32_t> transformSeed) {
    std::vector<std::string> args;
    args.reserve(32);
    args.push_back("lda-transform");
    appendOption(args, inputIsState ? "in-state" : "in-model", modelFile);
    appendOption(args, "out-prefix", outPrefix);
    appendOption(args, "min-count", 1);
    appendOption(args, "threads", nThreads);
    if (transformSeed) appendOption(args, "seed", *transformSeed);
    if (!tempDir.empty()) {
        appendOption(args, "temp-dir", tempDir);
    }
    appendOption(args, "modal", modal);
    appendOption(args, "max-iter", maxIter);
    appendOption(args, "topic-kernel", topicKernel);
    appendOption(args, "mean-change-tol", meanChangeTol);
    if (debugN > 0) {
        appendOption(args, "debug", debugN);
    }
    if (!inFile.empty()) {
        appendOption(args, "in-data", inFile);
        appendOption(args, "in-meta", metaFile);
    } else {
        if (!dge_dirs.empty()) {
            appendOptions(args, "in-dge-dir", dge_dirs);
        } else {
            appendOptions(args, "in-barcodes", in_bc);
            appendOptions(args, "in-features", in_ft);
            appendOptions(args, "in-matrix", in_mtx);
        }
        appendOptions(args, "dataset-id", dataset_ids);
    }
    if (!featureFile.empty()) {
        appendOption(args, "features", featureFile);
    }
    appendOption(args, "min-count-per-feature", minCountFeature);
    if (!includeFeatureRegex.empty()) {
        appendOption(args, "include-feature-regex", includeFeatureRegex);
    }
    if (!excludeFeatureRegex.empty()) {
        appendOption(args, "exclude-feature-regex", excludeFeatureRegex);
    }
    if (!featureFile.empty() && icolWeight >= 0) {
        appendOption(args, "default-weight", defaultWeight);
        appendOption(args, "icol-weight", icolWeight);
    }
    if (computeResiduals) {
        appendFlag(args, "residuals");
        if (useTrainingPrevalence) {
            appendFlag(args, "use-training-prevalence");
        }
    }
    if (cheapFeatureDiagnostics && !useTrainingPrevalence) {
        appendFlag(args, "feature-diagnostics-cheap");
    } else if (cheapFeatureDiagnostics && useTrainingPrevalence) {
        warning("--feature-diagnostics-cheap has no effect when "
            "transforming fitted training data");
    }
    if (unitSimilarityDiagnostics) {
        appendFlag(args, "unit-diagnostics-similarity");
    }
    if (pseudobulkAllFeatures) {
        appendFlag(args, "pseudobulk-all-features");
    }
    if (topkOnly > 0) {
        appendOption(args, "topk-only", topkOnly);
    }

    std::vector<char*> argv;
    argv.reserve(args.size());
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    return cmdLDATransform(static_cast<int32_t>(argv.size()), argv.data());
}

} // namespace

int32_t cmdTopicModelSVI(int argc, char** argv) {
    std::string inFile, metaFile, outPrefix, priorFile, featureFile;
    std::vector<std::string> dge_dirs, in_bc, in_ft, in_mtx, dataset_ids;
    std::string include_ftr_regex, exclude_ftr_regex;
    int32_t seed = -1;
    std::string topicKernel = "dense";
    bool globalUpdateOriginal = false;
    int32_t nEpochs = 1, batchSize = 512;
    int32_t debug_ = 0, verbose = 0;
    int32_t nThreads = 0;
    int32_t modal = 0;
    int32_t minCountTrain = 20, minCountFeature = 1;
    int32_t topk_only = -1;
    int32_t icolWeight = -1;
    double defaultWeight = -1.0;
    bool transform = false;
    bool computeResiduals = false;
    bool cheapFeatureDiagnostics = false;
    bool unitSimilarityDiagnostics = false;
    bool pseudobulk_all_features = false;
    bool sort_topics = false;
    bool renumber_topics = false;
    bool reproducible_init = false;
    bool adaptive_topics = false;
    double min_topic_mean = 1e-5;
    int32_t adaptive_refit_epochs = 1;
    TrainingCountCacheCliOptions count_cache_options;

    double kappa = 0.7, tau0 = 10.0;
    double alpha = -1.0, eta = -1.0;
    int32_t maxIter = 100;
    double mDelta = 1e-3;
    int32_t nTopics = 0;
    double priorScale = -1.0;
    double priorScaleRel = -1.0;
    bool projection_only = false;

    bool fitBackground = false;
    bool fixBackground = false;
    std::string bgPriorFile;
    double a0 = 2, b0 = 8;
    double warmInitEpoch = 0.5;
    double bgInitScale = 0.5;
    double backgroundPrevalencePower = 0.0;
    int32_t warmInitUnits = -1;

    ParamList pl;
    pl.add_option("in-data", "Input hex file", inFile)
      .add_option("in-meta", "Metadata file", metaFile)
      .add_option("out-prefix", "Output prefix for model and results files", outPrefix, true)
      .add_option("transform", "Transform data to topic space after training", transform)
      .add_option("sort-topics", "Sort topics by weight after training", sort_topics)
      .add_option("renumber", "Replace prior topic names with zero-based numbers after pruning or sorting", renumber_topics)
      .add_option("residuals", "Compute residual-based transform summaries in .unit_meta.tsv", computeResiduals)
      .add_option("feature-residuals", "Compute residual-based transform summaries in .unit_meta.tsv", computeResiduals)
      .add_option("feature-diagnostics-cheap", "Skip spool-dependent gain-adjusted feature residual and Pull diagnostics", cheapFeatureDiagnostics)
      .add_option("unit-diagnostics-similarity", "Add cosine and similarity-adjusted entropy unit diagnostics", unitSimilarityDiagnostics)
      .add_option("pseudobulk-all-features", "Include all retained input features in pseudobulk output", pseudobulk_all_features)
      .add_option("topk-only", "Write only top-k factor indices/probabilities to results.tsv", topk_only);
    pl.add_option("adaptive-topics", "Treat --n-topics as an upper bound, prune unused topics, and refit", adaptive_topics)
      .add_option("min-topic-mean", "Minimum mean foreground topic weight retained by --adaptive-topics", min_topic_mean)
      .add_option("adaptive-refit-epochs", "Refit epochs after adaptive topic pruning", adaptive_refit_epochs);

    pl.add_option("in-dge-dir", "Input directory for 10X DGE files", dge_dirs)
      .add_option("in-barcodes", "Input barcodes.tsv.gz", in_bc)
      .add_option("in-features", "Input features.tsv.gz", in_ft)
      .add_option("in-matrix", "Input matrix.mtx.gz", in_mtx)
      .add_option("dataset-id", "Dataset IDs for joint 10X input", dataset_ids);

    pl.add_option("features", "Feature list", featureFile)
      .add_option("min-count-per-feature", "Min count for features to be included", minCountFeature)
      .add_option("default-weight", "Default weight for model/prior features missing from --features when feature weights are active; <0 drops missing features", defaultWeight)
      .add_option("icol-weight", "0-based column index for feature weight in --features; <0 disables feature weights", icolWeight)
      .add_option("include-feature-regex", "Regex for including features", include_ftr_regex)
      .add_option("exclude-feature-regex", "Regex for excluding features", exclude_ftr_regex);

    pl.add_option("seed", "Random seed", seed)
      .add_option("threads", "Number of threads", nThreads)
      .add_option("n-epochs", "Number of epochs", nEpochs)
      .add_option("minibatch-size", "Minibatch size", batchSize)
      .add_option("min-count-train", "Minimum total feature count for a unit to be trained", minCountTrain)
      .add_option("modal", "Modality to use (0-based)", modal)
      .add_option("debug", "If >0, only process this many units", debug_)
      .add_option("verbose", "Verbose level", verbose);
    add_training_count_cache_options(pl, count_cache_options);

    pl.add_option("kappa", "Learning decay rate", kappa)
      .add_option("tau0", "Learning offset", tau0)
      .add_option("eta", "Topic-word prior (default: 1/K)", eta)
      .add_option("max-iter", "Max iterations per doc", maxIter)
      .add_option("topic-kernel", "SVB document topic kernel: dense or adaptive (adaptive requires K >= 128)", topicKernel)
      .add_option("global-update-original", "Use the original SVB statistics and eager global updates", globalUpdateOriginal)
      .add_option("mean-change-tol", "Convergence tolerance per doc", mDelta)
      .add_option("n-topics", "Number of topics", nTopics)
      .add_option("alpha", "Document-topic prior (default: 1/K)", alpha)
      .add_option("reproducible-init", "Enable deterministic per-document random initialization (slower)", reproducible_init);

    pl.add_option("model-prior", "File with initial model matrix for continued training", priorFile)
      .add_option("prior-scale", "Uniform scaling factor for the prior model matrix", priorScale)
      .add_option("prior-scale-rel", "Scale prior model relative to the total feature counts in the data (overrides --prior-scale)", priorScaleRel)
      .add_option("projection-only", "Transform data using prior model without training", projection_only)
      .add_option("fit-background", "Fit a background noise in addition to topics", fitBackground)
      .add_option("background-prior", "File with background prior vector", bgPriorFile)
      .add_option("background-init-scale", "Scaling factor for constructing background prior from total feature counts", bgInitScale)
      .add_option("background-prevalence-power", "Weight empirical background frequencies by feature detection prevalence raised to this power", backgroundPrevalencePower)
      .add_option("fix-background", "Fix the background model during training", fixBackground)
      .add_option("bg-fraction-prior-a0", "Background fraction hyper-parameter a0 in pi~beta(a0, b0)", a0)
      .add_option("bg-fraction-prior-b0", "Background fraction hyper-parameter b0 in pi~beta(a0, b0)", b0)
      .add_option("warm-start-epochs", "Number of epochs to warm start factors before fitting background (could be fractional)", warmInitEpoch);

    try {
        pl.readArgs(argc, argv);
        if (topicKernel != "dense" && topicKernel != "adaptive") error("Unknown --topic-kernel: %s", topicKernel.c_str());
        pl.print_options();
    } catch (const std::exception &ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }

    if (batchSize <= 0) {
        batchSize = 512;
        warning("Minibatch size must be greater than 0, using default value of %d", batchSize);
    }
    if (nEpochs <= 0) {
        nEpochs = 1;
    }
    validate_training_count_cache_options(
        count_cache_options.mode, count_cache_options.memory_budget);
    if (topk_only == 0) {
        error("--topk-only must be a positive integer");
    }
    if (!(min_topic_mean >= 0.0) || !std::isfinite(min_topic_mean)) {
        error("--min-topic-mean must be finite and nonnegative");
    }
    if (adaptive_refit_epochs < 0) {
        error("--adaptive-refit-epochs must be nonnegative");
    }
    if (!(backgroundPrevalencePower >= 0.0)
            || !std::isfinite(backgroundPrevalencePower)) {
        error("--background-prevalence-power must be finite and nonnegative");
    }
    if (adaptive_topics && projection_only) {
        error("--adaptive-topics cannot be used with --projection-only");
    }
    if (cheapFeatureDiagnostics && !computeResiduals) {
        error("--feature-diagnostics-cheap requires --residuals");
    }
    if (unitSimilarityDiagnostics && !computeResiduals) {
        error("--unit-diagnostics-similarity requires --residuals");
    }
    if (seed <= 0) {
        seed = std::random_device{}();
    }
    const bool weights_active = !featureFile.empty() && icolWeight >= 0;
    if (defaultWeight < 0.0) {
        defaultWeight = -1.0;
    }

    int32_t nUnits;
    HexReader reader;
    std::unique_ptr<DGEReader10X> dge_ptr;
    const bool use_10x = initHexOrDgeInput(reader, dge_ptr, inFile, metaFile,
        dge_dirs, in_bc, in_ft, in_mtx, dataset_ids);
    const bool collect_background_prevalence = fitBackground
        && bgPriorFile.empty() && backgroundPrevalencePower > 0.0;
    if (collect_background_prevalence && !use_10x) {
        error("--background-prevalence-power with an empirical background currently requires 10X input");
    }
    if (use_10x) {
        nUnits = dge_ptr->nBarcodes;
    } else {
        nUnits = reader.nUnits;
    }

    TenXFeatureMode tenx_feature_mode = TenXFeatureMode::Default;
    if (use_10x) {
        const bool has_model_prior = !priorFile.empty();
        if (!featureFile.empty()) {
            tenx_feature_mode = TenXFeatureMode::FeatureFile;
            if (weights_active) {
                reader.setFeatureFilterAndWeights(featureFile, minCountFeature,
                    include_ftr_regex, exclude_ftr_regex, icolWeight, defaultWeight,
                    has_model_prior && defaultWeight >= 0.0, true);
            } else {
                reader.setFeatureFilter(featureFile, minCountFeature, include_ftr_regex, exclude_ftr_regex, true);
            }
        } else if (has_model_prior) {
            tenx_feature_mode = TenXFeatureMode::ModelOnly;
        } else if (minCountFeature <= 1) {
            tenx_feature_mode = TenXFeatureMode::RegexOnly;
            if (!include_ftr_regex.empty() || !exclude_ftr_regex.empty()) {
                reader.filterCurrentFeatures(1, include_ftr_regex, exclude_ftr_regex);
            }
        } else {
            tenx_feature_mode = TenXFeatureMode::PostloadCounts;
        }
    } else if (!featureFile.empty()) {
        if (weights_active) {
            reader.setFeatureFilterAndWeights(featureFile, minCountFeature,
                include_ftr_regex, exclude_ftr_regex, icolWeight, defaultWeight,
                !priorFile.empty() && defaultWeight >= 0.0);
        } else {
            reader.setFeatureFilter(featureFile, minCountFeature, include_ftr_regex, exclude_ftr_regex);
        }
    }

    if (projection_only) {
        transform = true;
    }
    if (nTopics <= 0 && priorFile.empty()) {
        error("Number of topics must be greater than 0");
    }

    auto lda4hex = std::make_unique<LDA4Hex>(reader, modal, 10);
    if (!priorFile.empty()) {
        lda4hex->preparePriorFeatureSpace(priorFile);
    }

    if (use_10x) {
        if (tenx_feature_mode == TenXFeatureMode::ModelOnly &&
            ((minCountFeature > 1) || !include_ftr_regex.empty() || !exclude_ftr_regex.empty())) {
            warning("Ignoring --min-count-per-feature and feature regex filters for 10X input because the model prior defines the feature space");
        }
        int32_t n_overlap = dge_ptr->setFeatureIndexRemap(lda4hex->getFeatureNames(), false);
        if (n_overlap == 0) {
            error("No overlapping features found between 10X input and model");
        }
        lda4hex->prepare10XCache(*dge_ptr, minCountTrain, true,
            collect_background_prevalence);

        if (tenx_feature_mode == TenXFeatureMode::PostloadCounts) {
            const int32_t nFeaturesPrev = lda4hex->nFeatures();
            const int32_t nKept = lda4hex->filterCurrentFeatures(minCountFeature, include_ftr_regex, exclude_ftr_regex);
            if (nKept == 0) {
                error("No features remain after applying feature filters");
            }
            if (lda4hex->nFeatures() != nFeaturesPrev) {
                n_overlap = dge_ptr->setFeatureIndexRemap(lda4hex->getFeatureNames(), false);
                if (n_overlap == 0) {
                    error("No overlapping features found between 10X input and model");
                }
                lda4hex->prepare10XCache(*dge_ptr, minCountTrain, true,
                    collect_background_prevalence);
            }
        }
        if (featureFile.empty()) {
            const std::string outFeatures = outPrefix + ".features.tsv";
            std::ofstream outFeatureStream(outFeatures);
            if (!outFeatureStream) {
                error("Error opening output file: %s for writing", outFeatures.c_str());
            }
            const auto featureNames = lda4hex->getFeatureNames();
            const auto& featureSums = lda4hex->getFeatureSumsRaw();
            if (featureNames.size() != featureSums.size()) {
                error("Feature names and total counts have inconsistent sizes (%zu vs %zu)",
                    featureNames.size(), featureSums.size());
            }
            outFeatureStream << std::fixed << std::setprecision(0);
            for (size_t i = 0; i < featureNames.size(); ++i) {
                outFeatureStream << featureNames[i] << "\t" << featureSums[i] << "\n";
            }
            outFeatureStream.close();
            notice("Features and total counts written to %s", outFeatures.c_str());
        }
    }

    lda4hex->initialize_svb(nTopics, seed, nThreads, verbose,
        alpha, eta, kappa, tau0, nUnits,
        priorFile, priorScale, priorScaleRel, maxIter, mDelta);
    lda4hex->set_renumber_topics(renumber_topics);
    lda4hex->set_adaptive_kernel(topicKernel == "adaptive" && !fitBackground);
    lda4hex->set_global_update_original(globalUpdateOriginal);
    lda4hex->set_reproducible_init(reproducible_init);
    if (fitBackground) {
        if (warmInitUnits < 0) {
            warmInitUnits = static_cast<int32_t>(warmInitEpoch * nUnits);
        } else {
            warmInitEpoch = static_cast<double>(warmInitUnits) / nUnits;
        }
        if (debug_ > 0) warmInitUnits = std::min(warmInitUnits, debug_);
        if (warmInitUnits > 0) {
            notice("Warm-start using %d units before introducing background", warmInitUnits);
            int32_t nWarm = 0;
            if (use_10x) {
                nWarm = lda4hex->trainOnline10X(batchSize, warmInitUnits, seed);
            } else {
                nWarm = lda4hex->trainOnline(inFile, batchSize, minCountTrain, warmInitUnits);
            }
            notice("Warm-start processed %d documents", nWarm);
            lda4hex->printTopicAbundance();
        }
        const double bgScale = lda4hex->hasFullFeatureSums() ? bgInitScale : 1.0;
        lda4hex->set_background_prior(bgPriorFile, a0, b0, bgScale,
            fixBackground, backgroundPrevalencePower);
    }

    std::string outModel = outPrefix + ".model.tsv";
    if (!projection_only && !priorFile.empty() && priorFile == outModel) {
        outModel = outPrefix + ".model.updated.tsv";
    }

    if (!projection_only) {
        std::ofstream outFileStream(outModel);
        if (!outFileStream) {
            error("Error opening output file: %s for writing", outModel.c_str());
        }
        outFileStream.close();
        if (std::filesystem::exists(outModel)) {
            std::filesystem::remove(outModel);
        }

        notice("Starting model training....");
        const int32_t maxUnits = debug_ > 0 ? debug_ : INT32_MAX;
        const int32_t planned_count_passes = nEpochs
            + (adaptive_topics ? adaptive_refit_epochs : 0);
        TrainingCountCache count_cache(count_cache_options,
            use_10x, planned_count_passes, lda4hex->nFeatures());
        for (int epoch = 0; epoch < nEpochs; ++epoch) {
            if (adaptive_topics && epoch + 1 == nEpochs) {
                lda4hex->beginTopicUsageCollection();
            }
            int32_t n = 0;
            if (use_10x) {
                n = lda4hex->trainOnline10X(batchSize, maxUnits, seed + epoch);
            } else if (epoch == 0 && count_cache.enabled()) {
                n = lda4hex->trainOnline(inFile, batchSize,
                    minCountTrain, maxUnits, count_cache.sink());
                count_cache.finish();
            } else if (count_cache.resident_batches()) {
                n = lda4hex->trainOnline(
                    *count_cache.resident_batches(), batchSize, maxUnits);
            } else if (count_cache.source()) {
                n = lda4hex->trainOnline(
                    *count_cache.source(), batchSize, maxUnits);
            } else {
                n = lda4hex->trainOnline(inFile, batchSize, minCountTrain, maxUnits);
            }
            notice("Epoch %d/%d, processed %d documents", epoch + 1, nEpochs, n);
            lda4hex->printTopicAbundance();
        }
        const bool track_topic_mapping =
            adaptive_topics || (!priorFile.empty() && sort_topics && renumber_topics);
        std::vector<std::string> initial_topic_names;
        std::vector<double> initial_usage;
        std::vector<int32_t> output_to_initial;
        if (track_topic_mapping) {
            initial_topic_names = lda4hex->get_topic_names();
        }
        if (adaptive_topics) {
            initial_usage = lda4hex->finishTopicUsageCollection();
            output_to_initial = lda4hex->pruneTopicsByUsage(initial_usage, min_topic_mean);
            notice("Adaptive topic selection retained %d/%d topics (threshold %.3g)",
                lda4hex->getNumTopics(), static_cast<int32_t>(initial_usage.size()),
                min_topic_mean);
            if (output_to_initial.size() < initial_usage.size()) {
                for (int epoch = 0; epoch < adaptive_refit_epochs; ++epoch) {
                    int32_t n = 0;
                    if (use_10x) {
                        n = lda4hex->trainOnline10X(
                            batchSize, maxUnits, seed + nEpochs + epoch);
                    } else if (count_cache.resident_batches()) {
                        n = lda4hex->trainOnline(
                            *count_cache.resident_batches(), batchSize, maxUnits);
                    } else if (count_cache.source()) {
                        n = lda4hex->trainOnline(
                            *count_cache.source(), batchSize, maxUnits);
                    } else {
                        n = lda4hex->trainOnline(
                            inFile, batchSize, minCountTrain, maxUnits);
                    }
                    notice("Adaptive refit epoch %d/%d, processed %d documents",
                        epoch + 1, adaptive_refit_epochs, n);
                }
            }
        }
        if (sort_topics) {
            auto order = lda4hex->sortTopicsByWeightWithOrder();
            if (adaptive_topics) {
                for (int32_t& initial : order) initial = output_to_initial[initial];
            }
            output_to_initial = std::move(order);
        }
        if (fitBackground) {
            std::string bgFile = outPrefix + ".background.tsv";
            lda4hex->writeBackgroundModel(bgFile);
            notice("Background profile written to %s", bgFile.c_str());
            const std::string specificityFile =
                outPrefix + ".topic_specificity.tsv";
            lda4hex->writeTopicSpecificity(specificityFile);
            notice("Topic specificity written to %s", specificityFile.c_str());
        }

        lda4hex->writeModelToFile(outModel);
        notice("Model written to %s", outModel.c_str());
        const std::string outState = outPrefix + ".state.tsv";
        lda4hex->writeStateToFile(outState);
        notice("LDA state written to %s", outState.c_str());
        if (track_topic_mapping) {
            writeTopicUsage(outPrefix + ".topic_usage.tsv", initial_topic_names,
                initial_usage, output_to_initial, lda4hex->get_topic_names());
        }
    }

    if (transform) {
        const std::string transformModel = projection_only
            ? priorFile : outPrefix + ".state.tsv";
        return runDelegatedTransform(transformModel, !projection_only,
            outPrefix, inFile, metaFile,
            dge_dirs, in_bc, in_ft, in_mtx, dataset_ids, featureFile, minCountFeature,
            include_ftr_regex, exclude_ftr_regex, defaultWeight, icolWeight,
            maxIter, mDelta, nThreads, modal, debug_,
            count_cache_options.temp_dir, computeResiduals,
            cheapFeatureDiagnostics, !projection_only,
            unitSimilarityDiagnostics,
            pseudobulk_all_features, topk_only, topicKernel,
            reproducible_init ? std::optional<int32_t>(seed) : std::nullopt);
    }

    return 0;
}

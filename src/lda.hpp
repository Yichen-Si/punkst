#pragma once

#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <iostream>
#include <random>
#include <cstdint>
#include <optional>
#include <numeric>
#include <memory>
#include <mutex>
#include <unordered_map>
#include "numerical_utils.hpp"
#include "dataunits.hpp"
#include "error.hpp"
#include "utils.h"
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/blocked_range.h>
#include <tbb/combinable.h>
#include <tbb/global_control.h>

#include <Eigen/Core>
#include "Eigen/Dense"
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::ArrayXd;
using Eigen::RowVectorXd;
using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

namespace lda_support_bounds {

// For n nonnegative summands, (n + 1) * epsilon bounds the relative
// summation error for 32-bit dimensions. Round the bounds outwards after
// division and subtraction as well.
inline double sum_error(int n) {
    return (double(n) + 1.) * std::numeric_limits<double>::epsilon();
}

inline double upper_sum(double sum, int n) {
    if (sum == 0) return 0;
    return std::nextafter(sum / (1. - sum_error(n)), std::numeric_limits<double>::infinity());
}

inline double omitted_upper(double totalUpper, double retained, int nRetained) {
    if (!std::isfinite(totalUpper) || !std::isfinite(retained) || retained < 0)
        return std::numeric_limits<double>::quiet_NaN();
    const double retainedLower = std::nextafter(retained / (1. + sum_error(nRetained)), 0.);
    const double difference = totalUpper - retainedLower;
    if (difference < 0) return std::numeric_limits<double>::quiet_NaN();
    return difference == 0 ? 0 : std::nextafter(difference, std::numeric_limits<double>::infinity());
}

} // namespace lda_support_bounds

enum class InferenceType { SVB, SVB_DN, SCVB0 };

class LatentDirichletAllocation {
public:

    std::vector<std::string> topic_names_;
    std::vector<std::string> feature_names_;

    LatentDirichletAllocation(int n_topics, int n_features,
                              int seed = std::random_device{}(),
                              int nThreads = 0, int verbose = 0,
                              InferenceType algo = InferenceType::SVB,
                              double doc_topic_prior = -1., // alpha
                              double topic_word_prior = -1., // eta
                              double learning_decay = -1., // kappa
                              double learning_offset = -1., // tau
                              int total_doc_count = 1000000,
            const std::string* mfile = nullptr,
            const std::optional<RowMajorMatrixXd>& topic_word_distr = std::nullopt, double pariorScale = -1.)
        : n_topics_(n_topics), n_features_(n_features), seed_(normalize_seed(seed)),
        nThreads_(nThreads), verbose_(verbose), algo_(algo),
        alpha_(doc_topic_prior),
        eta_(topic_word_prior),
        learning_decay_(learning_decay), learning_offset_(learning_offset),
        total_doc_count_(total_doc_count),
        update_count_(0) {
        random_engine_.seed(seed_);
        if (mfile && !(*mfile).empty()) {
            set_model_from_tsv(*mfile, pariorScale);
        } else {
            init_model(topic_word_distr);
        }
        init();
    }

    // Meant for loading a pre-trained model
    LatentDirichletAllocation(
        const std::string& modelFile,
        int seed = std::random_device{}(), int nThreads = 0, int verbose = 0,
        InferenceType algo = InferenceType::SVB,
        double doc_topic_prior = -1.) : seed_(normalize_seed(seed)),
        nThreads_(nThreads), verbose_(verbose), algo_(algo),
        alpha_(doc_topic_prior),
        total_doc_count_(-1), update_count_(0) {
        random_engine_.seed(seed_);
        set_model_from_tsv(modelFile);
        init();
    }
    LatentDirichletAllocation(
        RowMajorMatrixXd& modelMtx,
        int seed = std::random_device{}(), int nThreads = 0, int verbose = 0,
        InferenceType algo = InferenceType::SVB,
        double doc_topic_prior = -1.) : seed_(normalize_seed(seed)),
        nThreads_(nThreads), verbose_(verbose), algo_(algo),
        alpha_(doc_topic_prior),
        total_doc_count_(-1), update_count_(0) {
        random_engine_.seed(seed_);
        set_model_from_matrix(modelMtx);
        init();
    }

    InferenceType get_algorithm() const {
        return algo_;
    }
    const RowMajorMatrixXd& get_model() const {
        materialize_svb();
        return components_;
    }
    const MatrixXd& get_allocation_kernel() const {
        materialize_svb();
        return exp_Elog_beta_;
    }
    const VectorXd& get_background_model() const {
        assert(algo_ == InferenceType::SVB_DN);
        return lambda0_;
    }
    const VectorXd& get_background_prior() const {
        assert(algo_ == InferenceType::SVB_DN);
        return eta0_;
    }
    bool has_background() const {
        return algo_ == InferenceType::SVB_DN;
    }
    bool background_is_fixed() const {
        return fix_background_;
    }
    double get_background_prior_a() const {
        return a0_;
    }
    double get_background_prior_b() const {
        return b0_;
    }
    RowMajorMatrixXd copy_model() const {
        materialize_svb();
        return components_;
    }
    VectorXd copy_background_model() const {
        assert(algo_ == InferenceType::SVB_DN);
        return lambda0_;
    }
    double get_forground_count() const {
        assert(algo_ == InferenceType::SVB_DN);
        return b_;
    }
    double get_background_count() const {
        assert(algo_ == InferenceType::SVB_DN);
        return a_;
    }
    int32_t get_n_topics() const {
        return n_topics_;
    }
    int32_t get_n_features() const {
        return n_features_;
    }
    int32_t get_N_global() const {
        return total_doc_count_;
    }
    double get_doc_topic_prior() const {
        return alpha_;
    }
    double get_topic_word_prior() const {
        return eta_;
    }
    const std::vector<std::string>& get_topic_names();
    void get_topic_abundance(std::vector<double>& weights) const;
    // Sort topics by decreasing total weight. Returns the order applied:
    // the topic now at position i was at position order[i] before the call.
    std::vector<int32_t> sort_topics();
    // Forget the topic names: get_topic_names() then names them 0..K-1
    // in the current order.
    void reset_topic_names() { topic_names_.clear(); }

    void set_nthreads(int nThreads);
    void set_thread_rng_stream(uint64_t stream) {
        thread_stream_map()[this] = stream;
    }
    void set_deterministic_rng(bool enabled = true) {
        deterministic_rng_ = enabled;
    }

    // Set engine specific parameters
    void set_adaptive_kernel(bool enabled) { adaptive_kernel_ = enabled; }
    // A transform-only instance with this instance's transform settings and the given
    // model (K x M, moved from). Plain SVB only; no thread limit (nThreads = 0).
    std::unique_ptr<LatentDirichletAllocation> transform_copy(RowMajorMatrixXd& model) const;
    void set_global_update_original(bool enabled = true) {
        if (enabled) materialize_svb();
        global_update_original_ = enabled;
    }
    void set_svb_parameters(int32_t max_iter = 100, double tol = -1.);
    void set_scvb0_parameters(double s_beta = 1, double s_theta = 1, double tau_theta = 10, double kappa_theta = 0.9, int32_t burnin = 10);
    void set_background_prior(const VectorXd& eta0, double a0, double b0, bool fixed = false);
    void set_background_prior(const std::vector<double>& eta0,
        double a0, double b0, bool fixed = false);
    void set_background_state(const VectorXd& eta0, const VectorXd& lambda0,
        double a0, double b0, double background_count,
        double foreground_count, bool fixed);
    void begin_topic_usage_collection();
    std::vector<double> finish_topic_usage_collection();
    void prune_topics(const std::vector<int32_t>& keep,
        double alpha = -1.0, double eta = -1.0);

    // Set the model matrix
    void set_model_from_matrix(std::vector<std::vector<double>>& lambdaVals);
    void set_model_from_matrix(RowMajorMatrixXd& lambda);
    // Read a model matrix from file
    void set_model_from_tsv(const std::string& modelFile, double scalar = -1.);

    // process a mini-batch of documents to update the global topic-word distribution.
    void partial_fit(const std::vector<Document>& docs) {
        switch (algo_) {
            case InferenceType::SCVB0:
                scvb0_partial_fit(docs);
                break;
            case InferenceType::SVB_DN:
                svbdn_partial_fit(docs);
                break;
            case InferenceType::SVB:
                svb_partial_fit(docs);
                break;
            default:
                error("%s: Unknown inference type", __func__);
        }
    }
    void svb_partial_fit(const std::vector<Document>& docs);
    void svbdn_partial_fit(const std::vector<Document>& docs);
    void scvb0_partial_fit(const std::vector<Document>& docs);

    // Transform: compute document-topic distributions for a list of documents
    // Return gamma (Dirichlet parameters) matrix, D x K
    // countsOnly (SVB only, exploratory): return each document's expected topic counts (the posterior
    // Dirichlet parameter minus the prior alpha) instead of normalized proportions
    RowMajorMatrixXd transform(const std::vector<Document>& docs, std::optional<uint64_t> tileStream = std::nullopt, bool countsOnly = false) {
        return transform_common(docs, [](const auto& d) -> const Document& { return d; }, tileStream, countsOnly);
    }
    RowMajorMatrixXd transform(DocumentView docs) {
        return transform_common(docs, [](const auto& d) -> const Document& { return d; });
    }
    RowMajorMatrixXd transform(const std::vector<SparseObs>& docs, std::optional<uint64_t> tileStream = std::nullopt, bool countsOnly = false) {
        return transform_common(docs, [](const auto& d) -> const Document& { return d.doc; }, tileStream, countsOnly);
    }
    RowMajorMatrixXd transform_gamma(DocumentView docs) {
        return transform_gamma_common(docs, [](const auto& d) -> const Document& { return d; });
    }
    void transform_svb_document(const Document& doc, uint64_t unitIndex,
        VectorXd& counts, VectorXd& expLogTheta, const VectorXd* composition = nullptr);

    // SVB only
    // Compute the score (variational bound) for the given documents
    std::vector<double> score(const std::vector<Document>& docs) {
        assert(algo_ == InferenceType::SVB);
        // Compute document-topic distributions using your transform() method.
        MatrixXd gamma = transform(docs);
        return approx_bound(docs, gamma, false);
    }
    // Compute perplexity for a set of documents.
    double perplexity(const std::vector<Document>& docs, bool sub_sampling = false) {
        assert(algo_ == InferenceType::SVB);
        MatrixXd gamma = transform(docs);
        return _perplexity_precomp_distr(docs, gamma, sub_sampling);
    }

private:
    static int normalize_seed(int seed) {
        return seed > 0 ? seed : static_cast<int>(std::random_device{}());
    }

    template <typename Docs, typename DocAccessor>
    RowMajorMatrixXd transform_common(const Docs& docs, DocAccessor&& doc_of,
                                     std::optional<uint64_t> tileStream = std::nullopt, bool countsOnly = false) {
        if (countsOnly && algo_ != InferenceType::SVB) error("%s: expected counts are available only for SVB", __func__);
        materialize_svb();
        const int n_docs = static_cast<int>(docs.size());
        const int ncol = algo_ == InferenceType::SVB_DN ? n_topics_ + 1 : n_topics_;
        RowMajorMatrixXd gamma(n_docs, ncol);
        if (n_docs == 0) return gamma;
        const auto betaSums = get_svb_beta_sums();

        auto process_doc = [&](int d) {
            const uint64_t stream = deterministic_rng_
                ? doc_stream(static_cast<uint64_t>(d),
                    0x41f2c7d3ULL ^ static_cast<uint64_t>(update_count_),
                    tileStream ? *tileStream : thread_rng_stream())
                : 0;
            const Document& doc = doc_of(docs[d]);
            switch (algo_) {
                case InferenceType::SCVB0: {
                    VectorXd hatNk;
                    scvb0_fit_one_document(hatNk, doc, stream);
                    hatNk /= hatNk.sum();
                    gamma.row(d) = hatNk.transpose();
                    break;
                }
                case InferenceType::SVB_DN: {
                    VectorXd gamma_d, exp_Elog_theta_d;
                    ArrayXd fg_counts;
                    const SvbDnDocumentFit fit = svbdn_fit_one_document(
                        gamma_d, exp_Elog_theta_d, doc, fg_counts, stream);
                    const double gamma_sum = gamma_d.sum();
                    if (gamma_sum > eps_ && std::isfinite(gamma_sum)) {
                        gamma_d /= gamma_sum;
                    } else {
                        gamma_d.setConstant(1.0 / n_topics_);
                    }
                    double bg = a0_ / (a0_ + b0_);
                    const double total =
                        fit.background_count + fit.foreground_count;
                    if (total > 0.0 && std::isfinite(total)) {
                        bg = fit.background_count / total;
                    }
                    bg = std::clamp(bg, 0.0, 1.0);
                    gamma(d, 0) = bg;
                    for (int32_t k = 0; k < n_topics_; ++k) {
                        gamma(d, k + 1) = gamma_d(k);
                    }
                    break;
                }
                case InferenceType::SVB: {
                    VectorXd gamma_d, exp_Elog_theta_d;
                    (void)svb_fit_one_document(gamma_d, exp_Elog_theta_d, doc, stream, true, betaSums.get());
                    if (!countsOnly) {
                        const double total = gamma_d.sum();
                        if (total == 0.0) {
                            gamma_d.setConstant(1.0 / n_topics_);
                        } else {
                            gamma_d /= total;
                        }
                    }
                    gamma.row(d) = gamma_d.transpose();
                    break;
                }
                default:
                    error("%s: Unknown inference type", __func__);
            }
        };

        if (nThreads_ == 1) {
            for (int d = 0; d < n_docs; ++d) process_doc(d);
        } else {
            tbb::parallel_for(0, n_docs, [&](int d) { process_doc(d); });
        }
        return gamma;
    }

    template <typename Docs, typename DocAccessor>
    RowMajorMatrixXd transform_gamma_common(const Docs& docs, DocAccessor&& doc_of) {
        if (algo_ != InferenceType::SVB
                && algo_ != InferenceType::SVB_DN) {
            error("%s: raw gamma transform requires SVB", __func__);
        }
        materialize_svb();
        const int n_docs = static_cast<int>(docs.size());
        const int ncol = algo_ == InferenceType::SVB_DN
            ? n_topics_ + 1 : n_topics_;
        RowMajorMatrixXd gamma(n_docs, ncol);
        if (n_docs == 0) return gamma;
        const auto betaSums = get_svb_beta_sums();

        auto process_doc = [&](int d) {
            const uint64_t stream = deterministic_rng_
                ? doc_stream(static_cast<uint64_t>(d),
                    0x41f2c7d3ULL ^ static_cast<uint64_t>(update_count_))
                : 0;
            VectorXd gamma_d, exp_Elog_theta_d;
            if (algo_ == InferenceType::SVB_DN) {
                ArrayXd fg_counts;
                const Document& doc = doc_of(docs[d]);
                const SvbDnDocumentFit fit = svbdn_fit_one_document(
                    gamma_d, exp_Elog_theta_d, doc, fg_counts, stream);
                const double total =
                    fit.background_count + fit.foreground_count;
                double bg = a0_ / (a0_ + b0_);
                if (total > 0.0 && std::isfinite(total)) {
                    bg = fit.background_count / total;
                }
                gamma(d, 0) = std::clamp(bg, 0.0, 1.0);
                gamma.row(d).segment(1, n_topics_) = gamma_d.transpose();
            } else {
                (void)svb_fit_one_document(gamma_d, exp_Elog_theta_d,
                    doc_of(docs[d]), stream, true, betaSums.get());
                gamma.row(d) = gamma_d.transpose();
            }
        };

        if (nThreads_ == 1) {
            for (int d = 0; d < n_docs; ++d) process_doc(d);
        } else {
            tbb::parallel_for(0, n_docs, [&](int d) { process_doc(d); });
        }
        return gamma;
    }

    InferenceType algo_;
    int n_topics_ = -1, n_features_ = -1;
    int seed_;
    int total_doc_count_;
    int nThreads_;
    mutable RowMajorMatrixXd components_; // lambda in SVB or N_kw in SCVB, K x M
    double alpha_ = -1; // prior for theta
    double eta_ = -1; // prior for beta
    double eps_;
    double learning_decay_  = -1; // kappa
    double learning_offset_ = -1; // tau
    int update_count_; // number of processed minibatches
    int64_t svb_documents_seen_ = 0;
    int32_t verbose_;
    bool deterministic_rng_ = false;
    std::mt19937 random_engine_;
    std::unique_ptr<tbb::global_control> tbb_ctrl_;

    // SVB specific parameters
    // During lazy training, each column stores lambda at its own decay
    // timestamp. Whole-model readers materialize the ordinary dense matrices.
    struct LazySvbState {
        MatrixXd values;
        VectorXd totals;
        std::vector<double> stamps;
        double logDecay = 0;
        std::mutex readerMutex;
    };
    std::unique_ptr<LazySvbState> lazySvb_;
    struct FeatureBetaSums {
        VectorXd upper;
        // Training stores sums only for observed features. Frozen transforms
        // index the full vector directly by feature ID.
        const std::unordered_map<int, size_t>* featureSlots = nullptr;
        double upper_for(int feature) const {
            return upper[featureSlots ? featureSlots->at(feature) : static_cast<size_t>(feature)];
        }
    };
    // Transforms share a completed snapshot. Model updates are serialized
    // with transforms by the caller.
    mutable std::mutex beta_sums_mutex_;
    mutable std::shared_ptr<const FeatureBetaSums> frozen_beta_sums_;
    std::shared_ptr<const FeatureBetaSums> get_svb_beta_sums() const;
    void invalidate_svb_beta_sums() const;
    void fill_svb_beta_sums(const std::vector<int>& features, VectorXd& upper) const;
    void prepare_svb_features(const std::vector<int>& features, VectorXd* upper);
    void update_svb_features(const std::vector<int>& features, const MatrixXd& stats,
                             double rho, double scaledRho);
    void materialize_svb() const;
    mutable MatrixXd exp_Elog_beta_; // exp(E[log beta]), K x M
    bool adaptive_kernel_ = false;
    bool global_update_original_ = false;
    std::optional<bool> last_svb_refinement_notice_;
    int max_doc_update_iter_ = -1; // for per document inner loop
    double mean_change_tol_  = -1; // for per document inner loop
    // SVB_DN specific parameters
    bool fix_background_ = false;
    double a0_, b0_; // prior for background proportion pi
    double a_, b_;
    VectorXd eta0_; // prior for background distribution, M x 1
    VectorXd lambda0_, exp_Elog_beta0_; // background distribution, M x 1
    bool collect_topic_usage_ = false;
    VectorXd topic_usage_estimate_;
    int64_t topic_usage_documents_ = 0;
    int64_t topic_usage_window_ = 0;

    // SCVB0 specific parameters
    double s_beta_ = 1, s_theta_ = 1;
    double tau_theta_ = 10, kappa_theta_ = 0.9;
    int32_t burn_in_ = 10;
    VectorXd Nk_;

    // Update a single document's topic distribution.
    // doc: sparse representation of the document.
    // doc_topic: current/prior document-topic vector (K x 1).
    // Returns the updated document-topic vectors (K x 1).
    int32_t svb_fit_one_document(VectorXd& gamma, VectorXd& exp_Elog_theta,
        const Document &doc, uint64_t rng_stream, bool refineSupport,
        const FeatureBetaSums* betaSums, bool warmStart = false);
    struct SvbDnDocumentFit {
        int32_t iterations = 0;
        double background_count = 0.0;
        double foreground_count = 0.0;
    };
    SvbDnDocumentFit svbdn_fit_one_document(
        VectorXd& gamma, VectorXd& exp_Elog_theta,
        const Document &doc, ArrayXd& fg_counts, uint64_t rng_stream = 0);
    void update_topic_usage_estimate(
        const VectorXd& batch_sum, int64_t documents);
    void scvb0_fit_one_document(MatrixXd& hatNkw, const Document& doc, uint64_t rng_stream = 0);
    void scvb0_fit_one_document(VectorXd& hatNk, const Document& doc, uint64_t rng_stream = 0);

    void init_model(const std::optional<RowMajorMatrixXd>& topic_word_distr = std::nullopt, double scalar = -1.);
    void compute_global_mtx();
    void init();

    struct SplitMix64Engine {
        using result_type = uint64_t;

        explicit SplitMix64Engine(uint64_t seed) : state(seed) {}

        static constexpr result_type min() {
            return 0;
        }

        static constexpr result_type max() {
            return std::numeric_limits<result_type>::max();
        }

        result_type operator()() {
            return ::splitmix64(state++);
        }

        uint64_t state;
    };

    static std::unordered_map<const LatentDirichletAllocation*, uint64_t>& thread_stream_map() {
        thread_local std::unordered_map<const LatentDirichletAllocation*, uint64_t> streams;
        return streams;
    }

    uint64_t thread_rng_stream() const {
        const auto& streams = thread_stream_map();
        auto it = streams.find(this);
        return it == streams.end() ? 0 : it->second;
    }

    uint64_t doc_stream(uint64_t doc_index, uint64_t phase) const {
        return doc_stream(doc_index, phase, thread_rng_stream());
    }

    uint64_t doc_stream(uint64_t doc_index, uint64_t phase, uint64_t tileStream) const {
        uint64_t base = static_cast<uint64_t>(static_cast<uint32_t>(seed_));
        base ^= (tileStream + 1ULL) * 0xd2b74407b1ce6e93ULL;
        uint64_t mixed = base ^ (phase * 0x9e3779b97f4a7c15ULL) ^ (doc_index + 1ULL);
        return ::splitmix64(mixed);
    }

    // SCVB0 specific
    // SCVB0 latent variable update (Eq. 5 for gamma_{ijk} in the paper)
    inline void scvb0_one_word(
            const uint32_t w, const VectorXd& NTheta_j, VectorXd& phi) const {
        // (β_kw + η) / (n_k + M*η) * (N_jk + α)
        VectorXd model = (components_.col(w).array() + eta_) / (Nk_.array() + n_features_ * eta_);
        phi = (components_.col(w).array() + eta_)
              * (NTheta_j.array() + alpha_)
              / (Nk_.array() + n_features_ * eta_);
        phi /= phi.sum();
    }

    // SVB specific
    // Compute the approximate variational bound
    std::vector<double> approx_bound(const std::vector<Document>& docs,
        const MatrixXd& gamma, bool sub_sampling);
    // Compute perplexity from precomputed document-topic distributions.
    double _perplexity_precomp_distr(const std::vector<Document>& docs,
        const MatrixXd& gamma, bool sub_sampling);
};

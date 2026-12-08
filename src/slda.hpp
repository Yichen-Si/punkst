#pragma once

#include "numerical_utils.hpp"
#include "tiles2minibatch.hpp"
#include "spatial_topic_index.hpp"
#include <tbb/parallel_reduce.h>
#include "utils.h"
#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <unordered_map>

using Eigen::VectorXf;
using Eigen::RowVectorXf;
using Eigen::SparseMatrix;
using RowMajorMatrixXf = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct EStepProfile {
    enum Stage { Setup, Theta, PhiUpdate, PhiNormalize, PsiUpdate, PsiNormalize,
                 Gamma, Background, Convergence, SufficientStats, Other, PhiIndexProbe, PhiIndexed, Count };
    using Clock = std::chrono::steady_clock;
    std::array<double, Count> ms{};
    Clock::time_point start{}, previous{};
    int64_t retriedRows = 0, retryCandidates = 0, fullScoredRows = 0;
    int64_t indexedRows = 0; // certified row-sweeps
    void begin() { start = previous = Clock::now(); }
    void mark(Stage stage) {
        const auto now = Clock::now();
        ms[stage] += std::chrono::duration<double, std::milli>(now - previous).count();
        previous = now;
    }
    double total() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
};

class OnlineSLDA {
public:
    int verbose_, debug_;
    // Constructor
    OnlineSLDA() {}
    OnlineSLDA(int K, int M, int N,
        unsigned int seed = std::random_device{}(),
        VectorXf* alpha = nullptr, VectorXf* eta = nullptr,
        double tau0 = 9.0, double kappa = 0.7,
        int iter_inner = 50, double tol = 1e-4,
        int verbose = 0, int debug = 0) {
        init(K, M, N, seed, alpha, eta, tau0, kappa, iter_inner, tol, verbose, debug);
    }

    const RowMajorMatrixXf& get_lambda() const {return lambda_;} // M x K
    const RowMajorMatrixXf& get_Elog_beta() const {return Elog_beta_;} // M x K
    const VectorXf& get_lambda0() const {return lambda0_;} // M x 1
    const VectorXf& get_Elog_beta0() const {return Elog_beta0_;} // M x 1
    const VectorXf& get_background_count() const {return bg_marginal_;} // M x 1
    double get_a() const {return a_;}
    double get_b() const {return b_;}

    void init(int K, int M, int N,
        unsigned int seed = std::random_device{}(),
        VectorXf* alpha = nullptr, VectorXf* eta = nullptr,
        double tau0 = 9.0, double kappa = 0.7,
        int iter_inner = 50, double tol = 1e-4,
        int verbose = 0, int debug = 0) {
        K_ = K;
        M_ = M;
        N_ = N;
        seed_ = seed;
        rng_stream_.store(0, std::memory_order_relaxed);
        tau0_ = std::max(tau0 + 1., 1.0);
        kappa_ = kappa;
        updatect_ = 0;
        max_iter_inner_ = iter_inner;
        tol_ = tol;
        verbose_ = verbose;
        debug_ = debug;
        // Global alpha: expect a K-dimensional vector (K x 1)
        if (alpha && alpha->size() == K_) {
            alpha_ = (*alpha).transpose();
        } else {
            alpha_ = RowVectorXf::Constant(K_, 1./K_);
        }
        // Global eta: stored as a row vector (1 x M)
        if (eta && eta->size() == M_) {
            eta_ = *eta;
            eta_ = eta_.transpose();
        } else {
            eta_ = VectorXf::Constant(M_, 1./K_).transpose();
        }
    }

    void set_heuristic_final_hardcall() {
        heuristic_final_hardcall_ = true;
    }
    void set_compact_width(int width, bool indexed = false, bool experimentalSecondAnchorRetry = false) {
        compactWidth_ = supportsCompactWidth(width) ? width : 0;
        indexedRequested_ = indexed;
        experimentalSecondAnchorRetry_ = experimentalSecondAnchorRetry;
        refresh_score_bounds();
    }
    static bool supportsCompactWidth(int width) {
        return width > 0 && width <= TopicSupport::capacity;
    }
    uint64_t topicScratch(uint64_t rows, uint64_t anchors, bool featureSpecific) const {
        const uint64_t supports = compactWidth_ && !fit_background_
            ? tile_memory_bytes(static_cast<long double>(rows) * sizeof(TopicSupport)) : 0;
        const uint64_t index = featureSpecific && rows >= SpatialTopicIndex::minRows && indexed_scoring()
            ? SpatialTopicIndex::memoryBytes(anchors, K_) : 0;
        return tile_memory_add(supports, index);
    }
    void set_alpha_override(float a) { alpha_override_ = a; } // exploratory, see get_alpha
    void set_spatial_prior_v1(bool enabled = true) {
        spatial_prior_v1_ = enabled;
    }
    void set_thread_rng_stream(uint64_t stream) {
        auto& rngs = thread_rng_map();
        auto it = rngs.find(this);
        if (it != rngs.end() && it->second.stream == stream) {
            return;
        }
        auto rng = make_rng(static_cast<uint64_t>(seed_), stream);
        if (it == rngs.end()) {
            rngs.emplace(this, RngState{std::move(rng), stream});
        } else {
            it->second.rng = std::move(rng);
            it->second.stream = stream;
        }
    }

    // Initialize the global variational parameter lambda for topics.
    template<typename Derived>
    void init_global_parameter(const Eigen::MatrixBase<Derived>& lambda) {
        if (lambda.rows() == K_ && lambda.cols() == M_) {
            lambda_ = lambda.transpose().template cast<float>();
        } else if (lambda.rows() == M_ && lambda.cols() == K_) {
            lambda_ = lambda.template cast<float>();
        } else {
            error("%s: Invalid dimensions of lambda, expected M x K (%d x %d) or K x M, got %d x %d", __func__, M_, K_, lambda.rows(), lambda.cols());
        }
        // finally recompute
        Elog_beta_ = dirichlet_entropy_2d(lambda_, true); // M x K, col-wise
        refresh_score_bounds();
    }

    // If a matrix pointer is provided, use it; otherwise initialize randomly
    template<typename Derived>
    void init_global_parameter(const Eigen::MatrixBase<Derived>* m_lambda = nullptr) {
        if (m_lambda != nullptr) {
            init_global_parameter(*m_lambda);
            return;
        }
        lambda_.resize(M_, K_);
        std::gamma_distribution<float> gamma_dist(100.0, 1.0/100.0);
        auto& rng = thread_rng();
        for (int i = 0; i < M_; i++) {
            for (int j = 0; j < K_; j++) {
                lambda_(i, j) = gamma_dist(rng);
            }
        }
        Elog_beta_ = dirichlet_entropy_2d(lambda_, true); // M x K
        refresh_score_bounds();
    }
    template<typename Derived>
    void set_background_prior(const Eigen::MatrixBase<Derived>& eta0, double a0, double b0) {
        if (eta0.size() != M_) {
            error("%s: Invalid size, expected %d, got %d", __func__, M_, eta0.size());
        }
        eta0_ = eta0.template cast<float>();
        lambda0_ = eta0_;
        Elog_beta0_ = dirichlet_entropy_1d(lambda0_); // M x 1
        a0_ = a0;
        b0_ = b0;
        Elogit_pi0_ = psi(a0_) - psi(b0_);
        a_ = 0;
        b_ = 0;
        bg_marginal_ = VectorXf::Zero(M_);
        fit_background_ = true;
    }

    float do_e_step(Minibatch& batch,
        RowMajorMatrixXf* ss = nullptr,
        std::vector<std::unordered_map<uint32_t, float>>* phi0 = nullptr,
        int32_t* n_iter = nullptr, double* final_meanchange = nullptr,
        bool parallelRows = false, EStepProfile* profile = nullptr,
        const std::function<void(uint64_t, uint64_t)>& memoryObserver = {})
    {
        struct FinishMemory {
            const std::function<void(uint64_t, uint64_t)>& observer;
            ~FinishMemory() noexcept {
                // Optional accounting must not terminate exception unwinding.
                try { if (observer) observer(0, 0); } catch (...) {}
            }
        } finishMemory{memoryObserver};
        batch.topicSupports.clear();
        if (fit_background_ && phi0 == nullptr) {
            error("%s: background mode requires phi0 storage", __func__);
        }
        if (batch.storageMode == Minibatch::StorageMode::SingleMolecule) {
            if (fit_background_) {
                return do_e_step_single_molecule_bg(batch, *phi0, ss, n_iter, final_meanchange, parallelRows, profile, memoryObserver);
            }
            return do_e_step_single_molecule(batch, ss, n_iter, final_meanchange, parallelRows, profile, memoryObserver);
        }
        if (fit_background_) {
            if (profile) error("E-step profiling is unsupported for sparse background SLDA");
            return do_e_step_bg(batch, *phi0, ss, n_iter, final_meanchange, parallelRows, memoryObserver);
        }
        return do_e_step_standard(batch, ss, n_iter, final_meanchange, parallelRows, profile, memoryObserver);
    }

    void approx_ll(Minibatch& batch) {
        // Compute the log-likelihood for a minibatch.
        RowMajorMatrixXf Xb = batch.mtx * Elog_beta_; // (N x K)
        RowMajorMatrixXf ll_mat = batch.psi.transpose() * Xb; // (n x K)
        // log-sum-exp
        VectorXf maxCoeffs = ll_mat.rowwise().maxCoeff();
        ll_mat.colwise() -= maxCoeffs;
        VectorXf lse = ll_mat.array().exp().rowwise().sum().log() + maxCoeffs.array();
        batch.ll = (ll_mat.colwise() - lse).sum() / batch.n;
    }

    // Update the global lambda parameter with one minibatch.
    void update_lambda(Minibatch& batch) {
        double rhot = std::pow(tau0_ + updatect_, -kappa_);
        double scale = static_cast<double>(N_) / batch.N;
        // λ = (1 - rhot) * λ + rhot * ((N / batch.N) * (η + sstats))
        RowMajorMatrixXf ss(M_, K_);
        float f0 = do_e_step(batch, &ss);
        if (fit_background_) {
            VectorXf ss0 = ss.rowwise().sum();
            lambda0_ = (1 - rhot) * lambda0_ + rhot * ((eta0_ + ss0) * scale);
        }
        lambda_ = (1 - rhot) * lambda_ + rhot * ((eta_.replicate(1, K_) + ss) * scale);
        Elog_beta_ = dirichlet_entropy_2d(lambda_, true);
        refresh_score_bounds();
        updatect_++;

        if (verbose_ > 0) {
            auto scores = approx_score(batch);
            printf("%d-th global update. Scores: %.4e, %.4e, %.4e, %.4e, %.4e\n", updatect_, std::get<0>(scores), std::get<1>(scores), std::get<2>(scores), std::get<3>(scores), std::get<4>(scores));

        }
    }

    // Compute approximate scores for monitoring progress.
    std::tuple<double, double, double, double, double> approx_score(Minibatch& batch) {
        // Score for pixels: sum( φ .* (mtx * Elog_beta_)/batch.N )
        RowMajorMatrixXf X = batch.mtx * Elog_beta_;
        double score_pixel = (batch.phi.array() * (X.array() / batch.N)).sum();
        double score_patch = batch.ll;

        // Score for gamma: E[log p(θ | α) - log q(θ | γ)]
        RowMajorMatrixXf Elog_theta = dirichlet_entropy_2d(batch.gamma);
        double score_gamma = ((alpha_.replicate(batch.n, 1) - batch.gamma).array() * Elog_theta.array()).sum();
        for (int i = 0; i < batch.gamma.rows(); i++) {
            double row_sum = batch.gamma.row(i).sum();
            for (int k = 0; k < batch.gamma.cols(); k++) {
                score_gamma += std::lgamma(batch.gamma(i, k));
            }
            score_gamma -= std::lgamma(row_sum);
        }
        score_gamma /= batch.n;

        // Score for beta: E[log p(β | η) - log q(β | λ)]
        double score_beta = ((eta_.replicate(1,K_) - lambda_).array() * Elog_beta_.array()).sum();
        for (int k = 0; k < K_; k++) {
            double col_sum = 0.0;
            for (int j = 0; j < lambda_.rows(); j++) {
                score_beta += std::lgamma(lambda_(j, k));
                col_sum += lambda_(j, k);
            }
            score_beta -= std::lgamma(col_sum);
        }
        double total_score = N_*1./batch.N * batch.n * (score_patch + score_gamma) + score_beta;
        return std::make_tuple(score_pixel, score_patch, score_gamma, score_beta, total_score);
    }

    float do_e_step_standard(Minibatch& batch, RowMajorMatrixXf* ss = nullptr,
        int32_t* n_iter = nullptr, double* final_meanchange = nullptr, bool parallelRows = false,
        EStepProfile* profile = nullptr,
        const std::function<void(uint64_t, uint64_t)>& memoryObserver = {}) {
        // (N x M) * (M x K) = (N x K)
        RowMajorMatrixXf Xb = batch.mtx * Elog_beta_;
        RowMajorMatrixXf alpha = get_alpha(batch);
        // If gamma is not set, initialize with random values
        init_gamma(batch);
        if (batch.psi.size() == 0) {
            batch.psi = batch.wij; // (N x n)
            normalize_spatial_scores(batch.psi);
        }
        if (verbose_ > 1) {
            approx_ll(batch);
            printf("Initialize E-step, E_q[ll] %.4e\n", batch.ll);
        }
        RowMajorMatrixXf gamma_old = batch.gamma;
        RowMajorMatrixXf phi_old;
        RowMajorMatrixXf Elog_theta; // (n x K)
        double meanchange = tol_ + 1;
        double meanchange_phi = tol_ + 1;
        int it = 0;
        const double featureRange = compactWidth_ ? double(Xb.maxCoeff()) - Xb.minCoeff() : 0;
        GammaWorkspace gammaWorkspace(batch.N, batch.n, K_, parallelRows, 8);
        if (profile) profile->mark(EStepProfile::Setup);
        auto reportMemory = [&] {
            if (!memoryObserver) return;
            uint64_t live = tile_memory_bytes(static_cast<long double>(Xb.size() + alpha.size() + gamma_old.size()) * sizeof(float) + 0);
            live = tile_memory_add(live, gammaWorkspace.memoryBytes());
            const uint64_t phiBytes = tile_memory_bytes(static_cast<long double>(batch.phi.size() + phi_old.size()) * sizeof(float));
            live = tile_memory_add(live, phiBytes);
            const uint64_t supports = tile_vector_bytes(batch.topicSupports);
            const uint64_t topicPeak = topicScratch(batch.N, batch.n, false);
            const uint64_t phiPeak = tile_memory_bytes(2.0L * batch.N * K_ * sizeof(float));
            const uint64_t peak = tile_memory_add(live, tile_memory_add(phiPeak > phiBytes ? phiPeak - phiBytes : 0,
                tile_memory_bytes(4.0L * batch.n * K_ * sizeof(float))));
            memoryObserver(tile_memory_add(live, supports), tile_memory_add(peak, std::max(supports, topicPeak)));
        };
        reportMemory();
        while (it < max_iter_inner_ && meanchange_phi > tol_) {
            it++;
            if (compactWidth_ && it > 1) batch.phi.swap(phi_old);
            Elog_theta = dirichlet_entropy_2d(batch.gamma);
            if (profile) profile->mark(EStepProfile::Theta);
            // Update phi.
            // psi: (N x n) * Elog_theta (n x K) → phi: (N x K)
            if (parallelRows && batch.N >= 1024) {
                batch.phi.resize(batch.N, K_);
                tbb::parallel_for(tbb::blocked_range<int>(0, batch.N, 256),
                    [&](const tbb::blocked_range<int>& rows) {
                        for (int i = rows.begin(); i < rows.end(); ++i) {
                            batch.phi.row(i) = Xb.row(i);
                            for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator edge(batch.psi, i); edge; ++edge)
                                batch.phi.row(i) += edge.value() * Elog_theta.row(edge.col());
                        }
                    });
            } else if (compactWidth_) {
                // Accumulate in Eigen's sparse-product order, then add expression
                // while the row is hot. Avoid a tile-sized product temporary.
                batch.phi.resize(batch.N, K_);
                for (int i = 0; i < batch.N; ++i) {
                    auto row = batch.phi.row(i);
                    row.setZero();
                    for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator edge(batch.psi, i); edge; ++edge)
                        row += edge.value() * Elog_theta.row(edge.col());
                    row += Xb.row(i);
                }
            } else {
                batch.phi = batch.psi * Elog_theta + Xb;
            }
            if (profile) {
                profile->fullScoredRows += batch.N;
                profile->mark(EStepProfile::PhiUpdate);
            }
            // exponentiate and row-normalize
            if (compactWidth_) normalize_compact_phi(batch, compact_log_cutoff(Elog_theta, featureRange), parallelRows);
            else softmax_phi(batch.phi, parallelRows);
            if (profile) profile->mark(EStepProfile::PhiNormalize);
            // Update psi.
            // (psi has the same sparsity pattern as logitwij)
            VectorXf extra;
            if (batch.topicSupports.empty()) extra = (batch.phi.array() * Xb.array()).rowwise().sum();
            auto updateRow = [&](int i) {
                const float expression = !batch.topicSupports.empty() ? topicDot(batch.support(i), batch.phi.row(i), Xb.row(i)) : extra(i);
                // Iterate over the nonzero entries
                for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator it1(batch.psi, i), it2(batch.wij, i); it1 && it2; ++it1, ++it2) {
                    int j = it1.col();
                    // dot product of i-th row of phi with j-th row of Elog_theta
                    float sum_val = topicDot(batch.support(i), batch.phi.row(i), Elog_theta.row(j));
                    // Updated value at (i,j)
                    it1.valueRef() = it2.value() + sum_val + expression;
                }
            };
            if (parallelRows && batch.psi.rows() >= 1024)
                tbb::parallel_for(0, static_cast<int>(batch.psi.rows()), updateRow);
            else
                for (int i = 0; i < batch.psi.rows(); ++i) updateRow(i);
            if (profile) profile->mark(EStepProfile::PsiUpdate);
            normalize_spatial_scores(batch.psi);
            if (profile) profile->mark(EStepProfile::PsiNormalize);
            // Update gamma: gamma = alpha + psi^T * phi.
            // psi^T: (n x N), phi: (N x K) → gamma: (n x K)
            if (!gammaWorkspace.accumulate(batch.gamma, alpha, [&](RowMajorMatrixXf& part, int i) {
                    for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator edge(batch.psi, i); edge; ++edge)
                        addTopicRow(part.row(edge.col()), edge.value(), batch.phi.row(i), batch.support(i));
                })) {
                if (!batch.topicSupports.empty()) {
                    batch.gamma = alpha;
                    for (int i = 0; i < batch.N; ++i)
                        for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator edge(batch.psi, i); edge; ++edge)
                            addTopicRow(batch.gamma.row(edge.col()), edge.value(), batch.phi.row(i), batch.support(i));
                } else batch.gamma = alpha + batch.psi.transpose() * batch.phi;
            }
            if (profile) profile->mark(EStepProfile::Gamma);
            // Check convergence
            meanchange = mean_max_row_change(batch.gamma, gamma_old);
            gamma_old = batch.gamma;
            if (it > 0)
                meanchange_phi = mean_max_row_change(batch.phi, phi_old);
            if (!compactWidth_) phi_old = batch.phi;
            if (profile) profile->mark(EStepProfile::Convergence);
            if (it <= 2) reportMemory();
            if (verbose_ > 2 || (verbose_ > 1 && it % 10 == 0)) {
                printf("E-step, iteration %d, mean change in gamma: %.4e; mean change in phi: %.4e\n", it, meanchange, meanchange_phi);
            }
        }
        debug("%s: E-step finished in %d iterations. Final mean change in gamma: %.4e, in phi: %.4e", __func__, it, meanchange, meanchange_phi);
        if (verbose_ > 1) {
            approx_ll(batch);
            printf("E-step finished in %d iterations. E_q[ll] %.4e\n", it, batch.ll);
        }
        if (n_iter) {
            *n_iter = it;
        }
        if (final_meanchange) {
            *final_meanchange = meanchange_phi;
        }
        if (ss != nullptr) {
            *ss = batch.mtx.transpose() * batch.phi; // M x N * N x K → M x K
        }
        if (profile) profile->mark(EStepProfile::SufficientStats);
        if (heuristic_final_hardcall_) { // TEMPORARY TEST - remove anchor level uncertainty
            for (int i = 0; i < gamma_old.rows(); i++) {
                int maxIndex;
                gamma_old.row(i).maxCoeff(&maxIndex);
                for (int j = 0; j < gamma_old.cols(); j++) {
                    if (j != maxIndex) {
                        gamma_old(i, j) = 0.;
                    }
                }
            }
            Elog_theta = dirichlet_entropy_2d(gamma_old);
            batch.phi = batch.psi * Elog_theta + Xb;
            softmax_phi(batch.phi, parallelRows);
            batch.topicSupports.clear();
        }
        if (profile) profile->mark(EStepProfile::Other);
        return 0;
    }

    float do_e_step_single_molecule(Minibatch& batch,
        RowMajorMatrixXf* ss = nullptr,
        int32_t* n_iter = nullptr, double* final_meanchange = nullptr, bool parallelRows = false,
        EStepProfile* profile = nullptr,
        const std::function<void(uint64_t, uint64_t)>& memoryObserver = {}) {
        if (batch.storageMode != Minibatch::StorageMode::SingleMolecule) {
            error("%s: expected SingleMolecule minibatch", __func__);
        }
        if (!batch.checkIfReadySgl()) {
            error("%s: inconsistent SingleMolecule minibatch layout", __func__);
        }

        for (int32_t i = 0; i < batch.N; ++i) {
            if (batch.featureIdx[i] >= static_cast<uint32_t>(M_)) {
                error("%s: feature index %u out of range [0, %d)", __func__, batch.featureIdx[i], M_);
            }
        }
        RowMajorMatrixXf alpha = get_alpha(batch);
        init_gamma(batch);

        RowMajorMatrixXf gamma_old = batch.gamma;
        RowMajorMatrixXf phi_old;
        RowMajorMatrixXf Elog_theta = dirichlet_entropy_2d(batch.gamma);
        double meanchange = tol_ + 1;
        double meanchange_phi = tol_ + 1;
        int it = 0;
        GammaWorkspace gammaWorkspace(batch.N, batch.n, K_, parallelRows,
            tbb::this_task_arena::max_concurrency(), 96u * 1024u * 1024u);
        if (profile) profile->mark(EStepProfile::Setup);
        auto reportMemory = [&] {
            if (!memoryObserver) return;
            uint64_t live = tile_memory_bytes(static_cast<long double>(alpha.size() + gamma_old.size() + Elog_theta.size()) * sizeof(float) + 0);
            live = tile_memory_add(live, gammaWorkspace.memoryBytes());
            const uint64_t phiBytes = tile_memory_bytes(static_cast<long double>(batch.phi.size() + phi_old.size()) * sizeof(float));
            live = tile_memory_add(live, phiBytes);
            const uint64_t supports = tile_vector_bytes(batch.topicSupports);
            const uint64_t topicPeak = topicScratch(batch.N, batch.n, true);
            const uint64_t phiPeak = tile_memory_bytes(2.0L * batch.N * K_ * sizeof(float));
            const uint64_t peak = tile_memory_add(live, tile_memory_add(phiPeak > phiBytes ? phiPeak - phiBytes : 0,
                tile_memory_bytes(4.0L * batch.n * K_ * sizeof(float))));
            memoryObserver(tile_memory_add(live, supports), tile_memory_add(peak, std::max(supports, topicPeak)));
        };
        reportMemory();
        while (it < max_iter_inner_ && meanchange_phi > tol_) {
            it++;
            if (it > 1) batch.phi.swap(phi_old);
            batch.phi.resize(batch.N, K_);
            // Update phi: phi_i = Xb_i + sum_{j in N(i)} psi_ij * Elog_theta_j
            auto updatePhi = [&](int32_t i) {
                batch.phi.row(i) = Elog_beta_.row(batch.featureIdx[i]);
                for (uint32_t e = batch.rowOffsets[i]; e < batch.rowOffsets[i + 1]; ++e) {
                    batch.phi.row(i) += batch.psiVal[e] * Elog_theta.row(batch.edgeAnchorIdx[e]);
                }
            };
            const bool tryIndex = indexed_scoring() && batch.N >= SpatialTopicIndex::minRows;
            const double cutoff = tryIndex ? compact_log_cutoff(Elog_theta, featureLogRange_) : 0;
            if (!(tryIndex && score_indexed_phi(batch, Elog_theta, cutoff, updatePhi, parallelRows, profile))) {
                if (parallelRows && batch.N >= 1024) tbb::parallel_for(0, batch.N, updatePhi);
                else for (int32_t i = 0; i < batch.N; ++i) updatePhi(i);
                if (profile) {
                    profile->fullScoredRows += batch.N;
                    profile->mark(EStepProfile::PhiUpdate);
                }
                if (compactWidth_) normalize_compact_phi(batch,
                    tryIndex ? cutoff : compact_log_cutoff(Elog_theta, featureLogRange_), parallelRows);
                else softmax_phi(batch.phi, parallelRows);
                if (profile) profile->mark(EStepProfile::PhiNormalize);
            }
            update_single_molecule_psi(batch, Elog_theta, parallelRows);
            if (profile) profile->mark(EStepProfile::PsiUpdate);
            auto updateGamma = [&](RowMajorMatrixXf& target, int i) {
                for (uint32_t e = batch.rowOffsets[i]; e < batch.rowOffsets[i + 1]; ++e) {
                    auto anchor = target.row(batch.edgeAnchorIdx[e]);
                    const auto* support = batch.support(i);
                    if (support && support->size) {
                        for (int j = 0; j < support->size; ++j) {
                            const int k = support->ids[j];
                            anchor[k] += (batch.psiVal[e] * batch.phi(i,k)) * batch.featureWeight[i];
                        }
                    } else {
                        anchor += (batch.psiVal[e] * batch.phi.row(i)) * batch.featureWeight[i];
                    }
                }
            };
            if (!gammaWorkspace.accumulate(batch.gamma, alpha, updateGamma)) {
                batch.gamma = alpha;
                for (int i = 0; i < batch.N; ++i) updateGamma(batch.gamma, i);
            }
            if (profile) profile->mark(EStepProfile::Gamma);
            Elog_theta = dirichlet_entropy_2d(batch.gamma);
            if (profile) profile->mark(EStepProfile::Theta);
            meanchange = mean_max_row_change(batch.gamma, gamma_old);
            gamma_old = std::move(batch.gamma);
            if (it > 0)
                meanchange_phi = feature_row_change(batch.phi, phi_old, parallelRows);
            if (profile) profile->mark(EStepProfile::Convergence);
            if (it <= 2) reportMemory();
            if (verbose_ > 2 || (verbose_ > 1 && it % 10 == 0)) {
                printf("SingleMolecule E-step, iteration %d, mean change in gamma: %.4e; mean change in phi: %.4e\n", it, meanchange, meanchange_phi);
            }
        }

        if (n_iter) {
            *n_iter = it;
        }
        if (final_meanchange) {
            *final_meanchange = meanchange_phi;
        }
        if (ss != nullptr) {
            ss->setZero(M_, K_);
            for (int32_t i = 0; i < batch.N; ++i) {
                ss->row(batch.featureIdx[i]) += batch.featureWeight[i] * batch.phi.row(i);
            }
        }
        if (profile) profile->mark(EStepProfile::SufficientStats);
        if (heuristic_final_hardcall_) {
            for (int i = 0; i < gamma_old.rows(); i++) {
                int maxIndex;
                gamma_old.row(i).maxCoeff(&maxIndex);
                for (int j = 0; j < gamma_old.cols(); j++) {
                    if (j != maxIndex) {
                        gamma_old(i, j) = 0.;
                    }
                }
            }
            Elog_theta = dirichlet_entropy_2d(gamma_old);
            batch.phi.resize(batch.N, K_);
            for (int32_t i = 0; i < batch.N; ++i) {
                batch.phi.row(i) = Elog_beta_.row(batch.featureIdx[i]);
                for (uint32_t e = batch.rowOffsets[i]; e < batch.rowOffsets[i + 1]; ++e) {
                    batch.phi.row(i) += batch.psiVal[e] * Elog_theta.row(batch.edgeAnchorIdx[e]);
                }
            }
            softmax_phi(batch.phi, parallelRows);
            batch.topicSupports.clear();
        }
        if (profile) profile->mark(EStepProfile::Other);
        return 0;
    }

    float do_e_step_bg(Minibatch& batch,
        std::vector<std::unordered_map<uint32_t, float>>& phi0,
        RowMajorMatrixXf* ss = nullptr,
        int32_t* n_iter = nullptr, double* final_meanchange = nullptr, bool parallelRows = false,
        const std::function<void(uint64_t, uint64_t)>& memoryObserver = {}) {
        SparseMatrix<float, Eigen::RowMajor> fgmtx = batch.mtx; // N x M
        const float pi0 = static_cast<float> (a0_ / (a0_ + b0_));
        phi0.clear();
        phi0.reserve(batch.mtx.rows());
        for (int i = 0; i < fgmtx.rows(); ++i) {
            std::unordered_map<uint32_t, float> phi0_i;
            for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator it(fgmtx, i); it; ++it) {
                it.valueRef() *= (1. - pi0);
                phi0_i[it.col()] = 0;
            }
            phi0.push_back(std::move(phi0_i));
        }
        // (N x M) * (M x K) = (N x K)
        RowMajorMatrixXf Xb = fgmtx * Elog_beta_;
        RowMajorMatrixXf alpha = get_alpha(batch);
        // If gamma is not set, initialize with random values
        init_gamma(batch);

        if (batch.psi.size() == 0) {
            batch.psi = batch.wij; // (N x n)
            normalize_spatial_scores(batch.psi);
        }
        if (verbose_ > 1) {
            approx_ll(batch);
            printf("Initialize E-step, E_q[ll] %.4e\n", batch.ll);
        }
        RowMajorMatrixXf gamma_old = batch.gamma;
        RowMajorMatrixXf phi_old;
        RowMajorMatrixXf Elog_theta = dirichlet_entropy_2d(batch.gamma);
        double meanchange = tol_ + 1;
        double meanchange_phi = tol_ + 1;
        int it = 0;
        auto reportMemory = [&] {
            if (!memoryObserver) return;
            uint64_t live = tile_memory_bytes(static_cast<long double>(Xb.size() + alpha.size() + gamma_old.size() + Elog_theta.size()) * sizeof(float) + static_cast<long double>(fgmtx.nonZeros()) * (128 + 2 * sizeof(float)));
            const uint64_t phiBytes = tile_memory_bytes(static_cast<long double>(batch.phi.size() + phi_old.size()) * sizeof(float));
            live = tile_memory_add(live, phiBytes);
            const uint64_t phiPeak = tile_memory_bytes(2.0L * batch.N * K_ * sizeof(float));
            memoryObserver(live, tile_memory_add(live, tile_memory_add(phiPeak > phiBytes ? phiPeak - phiBytes : 0,
                tile_memory_bytes(4.0L * batch.n * K_ * sizeof(float)))));
        };
        reportMemory();
        while (it < max_iter_inner_ && meanchange > tol_) {
            it++;
            // Update phi.
            // psi: (N x n) * Elog_theta (n x K) → phi: (N x K)
            batch.phi = batch.psi * Elog_theta + Xb;
            // exponentiate and row-normalize
            rowSoftmaxInPlace(batch.phi);
            // Update psi.
            // (psi has the same sparsity pattern as logitwij)
            VectorXf extra = (batch.phi.array() * Xb.array()).rowwise().sum();
            auto updateRow = [&](int i) {
                // Iterate over the nonzero entries
                for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator it1(batch.psi, i), it2(batch.wij, i); it1 && it2; ++it1, ++it2) {
                    int j = it1.col();
                    float sum_val = batch.phi.row(i).dot(Elog_theta.row(j));
                    // Updated value at (i,j)
                    it1.valueRef() = it2.value() + sum_val + extra(i);
                }
            };
            if (parallelRows && batch.psi.rows() >= 1024)
                tbb::parallel_for(0, static_cast<int>(batch.psi.rows()), updateRow);
            else
                for (int i = 0; i < batch.psi.rows(); ++i) updateRow(i);
            normalize_spatial_scores(batch.psi);
            // Update gamma: gamma = alpha + psi^T * phi.
            // psi^T: (n x N), phi: (N x K) → gamma: (n x K)
            batch.gamma = alpha + batch.psi.transpose() * batch.phi;
            // Update background fractions
            for (int i = 0; i < batch.mtx.rows(); ++i) {
                for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator it1(batch.mtx, i), it2(fgmtx, i); it1 && it2; ++it1, ++it2) {
                    int m = it1.col();
                    float b = Elog_beta0_(m) - batch.phi.row(i).dot(Elog_beta_.row(m));
                    b = expit(Elogit_pi0_ + b);
                    phi0[i][m] = b;
                    it2.valueRef() = it1.value() * (1.-b);
                }
            }
            Elog_theta = dirichlet_entropy_2d(batch.gamma);
            Xb = fgmtx * Elog_beta_;
            // Check convergence
            meanchange = mean_max_row_change(batch.gamma, gamma_old);
            gamma_old = std::move(batch.gamma);
            if (it > 0)
                meanchange_phi = mean_max_row_change(batch.phi, phi_old);
            phi_old = batch.phi;
            if (it <= 2) reportMemory();
            if (verbose_ > 2 || (verbose_ > 1 && it % 10 == 0)) {
                printf("E-step, iteration %d, mean change in gamma: %.4e; mean change in phi: %.4e\n", it, meanchange, meanchange_phi);
            }
        }
        debug("%s: E-step finished in %d iterations. Final mean change in gamma: %.4e, in phi: %.4e", __func__, it, meanchange, meanchange_phi);
        if (verbose_ > 1) {
            approx_ll(batch);
            printf("E-step finished in %d iterations. E_q[ll] %.4e\n", it, batch.ll);

        }
        // record total foreground/background counts
        float c1 = 0.0f;
        VectorXf bg_local = VectorXf::Zero(M_);
        for (int i = 0; i < fgmtx.rows(); ++i) {
            for (SparseMatrix<float, Eigen::RowMajor>::InnerIterator it1(batch.mtx, i), it2(fgmtx, i); it1 && it2; ++it1, ++it2) {
                c1 += it2.value();
                bg_local(it1.col()) += it1.value() - it2.value();
            }
        }
        const float c0 = bg_local.sum();
        {
            std::lock_guard<std::mutex> lock(mutex_bg_);
            a_ += c0;
            b_ += c1;
            bg_marginal_ += bg_local;
        }

        if (n_iter) {
            *n_iter = it;
        }
        if (final_meanchange) {
            *final_meanchange = meanchange_phi;
        }
        if (ss != nullptr) {
            *ss = fgmtx.transpose() * batch.phi; // M x N * N x K → M x K
        }
        return c0/(c0 + c1);
    }

    float do_e_step_single_molecule_bg(Minibatch& batch,
        std::vector<std::unordered_map<uint32_t, float>>& phi0,
        RowMajorMatrixXf* ss = nullptr,
        int32_t* n_iter = nullptr, double* final_meanchange = nullptr, bool parallelRows = false,
        EStepProfile* profile = nullptr,
        const std::function<void(uint64_t, uint64_t)>& memoryObserver = {}) {
        if (batch.storageMode != Minibatch::StorageMode::SingleMolecule) {
            error("%s: expected SingleMolecule minibatch", __func__);
        }
        if (!batch.checkIfReadySgl()) {
            error("%s: inconsistent SingleMolecule minibatch layout", __func__);
        }

        const float pi0 = static_cast<float> (a0_ / (a0_ + b0_));
        RowMajorMatrixXf Xb(batch.N, K_);
        std::vector<float> fgWeight(static_cast<size_t>(batch.N), 0.0f);
        phi0.clear();
        phi0.reserve(static_cast<size_t>(batch.N));
        for (size_t i = 0; i < (size_t) batch.N; ++i) {
            if (batch.featureIdx[i] >= static_cast<uint32_t>(M_)) {
                error("%s: feature index %u out of range [0, %d)", __func__, batch.featureIdx[i], M_);
            }
            phi0.push_back({{batch.featureIdx[i], 0.0f}});
            Xb.row(i) = (1.0 - pi0) * Elog_beta_.row(batch.featureIdx[i]);
        }
        RowMajorMatrixXf alpha = get_alpha(batch);
        init_gamma(batch);

        RowMajorMatrixXf gamma_old = batch.gamma;
        RowMajorMatrixXf phi_old;
        RowMajorMatrixXf Elog_theta = dirichlet_entropy_2d(batch.gamma);
        double meanchange = tol_ + 1;
        double meanchange_phi = tol_ + 1;
        int it = 0;
        if (profile) profile->mark(EStepProfile::Setup);
        auto reportMemory = [&] {
            if (!memoryObserver) return;
            uint64_t live = tile_memory_bytes(static_cast<long double>(Xb.size() + alpha.size() + gamma_old.size() + Elog_theta.size()) * sizeof(float) + static_cast<long double>(batch.N) * 128 + tile_vector_bytes(fgWeight));
            const uint64_t phiBytes = tile_memory_bytes(static_cast<long double>(batch.phi.size() + phi_old.size()) * sizeof(float));
            live = tile_memory_add(live, phiBytes);
            const uint64_t phiPeak = tile_memory_bytes(2.0L * batch.N * K_ * sizeof(float));
            memoryObserver(live, tile_memory_add(live, tile_memory_add(phiPeak > phiBytes ? phiPeak - phiBytes : 0,
                tile_memory_bytes(4.0L * batch.n * K_ * sizeof(float)))));
        };
        reportMemory();
        while (it < max_iter_inner_ && meanchange > tol_) {
            it++;
            batch.phi = Xb;
            auto updatePhi = [&](int32_t i) {
                for (uint32_t e = batch.rowOffsets[i]; e < batch.rowOffsets[i + 1]; ++e) {
                    batch.phi.row(i) += batch.psiVal[e] * Elog_theta.row(batch.edgeAnchorIdx[e]);
                }
            };
            if (parallelRows && batch.N >= 1024) tbb::parallel_for(0, batch.N, updatePhi);
            else for (int32_t i = 0; i < batch.N; ++i) updatePhi(i);
            if (profile) {
                profile->fullScoredRows += batch.N;
                profile->mark(EStepProfile::PhiUpdate);
            }
            softmax_phi(batch.phi, parallelRows);
            if (profile) profile->mark(EStepProfile::PhiNormalize);

            update_single_molecule_psi(batch, Xb, Elog_theta, parallelRows);
            if (profile) profile->mark(EStepProfile::PsiUpdate);
            // Update gamma
            batch.gamma = alpha;
            for (int32_t i = 0; i < batch.N; ++i) {
                for (uint32_t e = batch.rowOffsets[i]; e < batch.rowOffsets[i + 1]; ++e) {
                    batch.gamma.row(batch.edgeAnchorIdx[e]) += (batch.psiVal[e] * batch.phi.row(i)) * batch.featureWeight[i];
                }
            }
            if (profile) profile->mark(EStepProfile::Gamma);
            Elog_theta = dirichlet_entropy_2d(batch.gamma);
            if (profile) profile->mark(EStepProfile::Theta);
            // Update background probabilities
            for (size_t i = 0; i < (size_t) batch.N; ++i) {
                const uint32_t m = batch.featureIdx[i];
                float b = Elog_beta0_(m) - batch.phi.row(i).dot(Elog_beta_.row(m));
                b = expit(Elogit_pi0_ + b);
                phi0[i][m] = b;
                fgWeight[i] = (1.0f - b) * batch.featureWeight[i];
                Xb.row(i) = (1.0f - b) * Elog_beta_.row(m);
            }
            if (profile) profile->mark(EStepProfile::Background);

            meanchange = mean_max_row_change(batch.gamma, gamma_old);
            gamma_old = std::move(batch.gamma);
            if (it > 0)
                meanchange_phi = mean_max_row_change(batch.phi, phi_old);
            phi_old = batch.phi;
            if (profile) profile->mark(EStepProfile::Convergence);
            if (it <= 2) reportMemory();
            if (verbose_ > 2 || (verbose_ > 1 && it % 10 == 0)) {
                printf("SingleMolecule background E-step, iteration %d, mean change in gamma: %.4e; mean change in phi: %.4e\n", it, meanchange, meanchange_phi);
            }
        }

        float c1 = 0.0f;
        VectorXf bg_local = VectorXf::Zero(M_);
        for (size_t i = 0; i < (size_t) batch.N; ++i) {
            const float fg = fgWeight[i];
            c1 += fg;
            bg_local(batch.featureIdx[i]) += batch.featureWeight[i] - fg;
        }
        const float c0 = bg_local.sum();
        {
            std::lock_guard<std::mutex> lock(mutex_bg_);
            a_ += c0;
            b_ += c1;
            bg_marginal_ += bg_local;
        }
        if (profile) profile->mark(EStepProfile::Background);

        if (n_iter) {
            *n_iter = it;
        }
        if (final_meanchange) {
            *final_meanchange = meanchange_phi;
        }
        if (ss != nullptr) {
            ss->setZero(M_, K_);
            for (size_t i = 0; i < (size_t) batch.N; ++i) {
                ss->row(batch.featureIdx[i]) += fgWeight[i] * batch.phi.row(i);
            }
        }
        if (profile) profile->mark(EStepProfile::SufficientStats);
        if (profile) profile->mark(EStepProfile::Other);
        return c0 / (c0 + c1);
    }

private:
    struct GammaWorkspace {
        int nRows = 0;
        int shards = 0;
        std::vector<RowMajorMatrixXf> parts;

        GammaWorkspace(int N, int n, int K, bool parallelRows, int maxShards, size_t scratchBytes = 16u * 1024u * 1024u) : nRows(N) {
            const size_t shardBytes = static_cast<size_t>(n) * static_cast<size_t>(K) * sizeof(float);
            const size_t scratchShards = shardBytes ? scratchBytes / shardBytes : 0;
            shards = parallelRows && N >= 8192
                ? static_cast<int>(std::min({static_cast<size_t>(maxShards),
                    static_cast<size_t>(tbb::this_task_arena::max_concurrency()),
                    static_cast<size_t>(N / 4096), scratchShards})) : 0;
            if (shards < 2) return;
            parts.resize(static_cast<size_t>(shards));
            for (auto& part : parts) part.resize(n, K);
        }

        uint64_t memoryBytes() const {
            uint64_t bytes = tile_vector_bytes(parts);
            for (const auto& part : parts) bytes = tile_memory_add(bytes,
                tile_memory_bytes(static_cast<long double>(part.size()) * sizeof(float)));
            return bytes;
        }

        template<class UpdateRow>
        bool accumulate(RowMajorMatrixXf& gamma, const RowMajorMatrixXf& alpha, UpdateRow updateRow) {
            if (shards < 2) return false;
            tbb::parallel_for(0, shards, [&](int shard) {
                auto& part = parts[static_cast<size_t>(shard)];
                part.setZero();
                const int first = static_cast<int>(static_cast<int64_t>(nRows) * shard / shards);
                const int last = static_cast<int>(static_cast<int64_t>(nRows) * (shard + 1) / shards);
                for (int i = first; i < last; ++i) updateRow(part, i);
            });
            gamma = alpha;
            for (const auto& part : parts) gamma += part;
            return true;
        }
    };

    template<class Row>
    static void normalize_phi_row(Row row) {
        const float maxValue = row.maxCoeff();
        row.array() = (row.array() - maxValue).exp();
        const float sum = row.sum();
        row *= sum < std::numeric_limits<float>::epsilon() ? 1.0f : 1.0f / sum;
    }

    double compact_log_cutoff(const RowMajorMatrixXf& theta, double featureRange) const {
        constexpr double edgeErrorBudget = 1e-3;
        // Twice the L2 norm bounds the anchor score range. Use half the
        // crossover range to leave room for floating-point rounding.
        const double fastRangeLimit = 0.25 * edgeErrorBudget * std::exp(-TopicSupport::maxLogCutoff) / K_;
        const double thetaLimit = 0.5 * (fastRangeLimit - featureRange);
        if (thetaLimit >= 0 && theta.squaredNorm() <= thetaLimit * thetaLimit)
            return TopicSupport::maxLogCutoff;

        const double range = featureRange + (double(theta.maxCoeff()) - theta.minCoeff());
        return std::log(0.5 * std::min(1e-4, edgeErrorBudget / std::max(1.0, range)) / K_);
    }

    template<class UpdatePhi>
    bool score_indexed_phi(Minibatch& batch, const RowMajorMatrixXf& theta, double cutoff,
        UpdatePhi updatePhi, bool parallelRows, EStepProfile* profile) const {
        std::array<int, SpatialTopicIndex::probeRows> samples;
        for (size_t j = 0; j < samples.size(); ++j)
            samples[j] = static_cast<int>(static_cast<int64_t>(j) * batch.N / samples.size());
        SpatialTopicIndex index(theta, batch, samples);
        auto certify = [&](int i, int* extra, bool write) {
            if (experimentalSecondAnchorRetry_)
                return index.normalize<true>(batch, i, Elog_beta_, featureMax_, theta, compactWidth_, cutoff, extra, write);
            return index.normalize(batch, i, Elog_beta_, featureMax_, theta, compactWidth_, cutoff, extra, write);
        };
        const auto hits = std::count_if(samples.begin(), samples.end(),
            [&](int i) { return certify(i, nullptr, false) != SpatialTopicIndex::FullScore; });
        if (profile) profile->mark(EStepProfile::PhiIndexProbe);
        if (hits < SpatialTopicIndex::probeRows / 2) return false;

        index.complete(theta, parallelRows);
        batch.topicSupports.resize(batch.N);
        struct Counts {
            int64_t certified = 0;
            int64_t rescued = 0;
            int64_t extra = 0;
        };
        auto scoreRows = [&](const tbb::blocked_range<int>& rows, Counts count) {
            for (int i = rows.begin(); i < rows.end(); ++i) {
                int extra = 0;
                const auto result = certify(i, &extra, true);
                count.extra += extra;
                if (result != SpatialTopicIndex::FullScore) {
                    ++count.certified;
                    count.rescued += result == SpatialTopicIndex::SecondAnchor;
                    continue;
                }
                updatePhi(i);
                auto row = batch.phi.row(i);
                if (!batch.topicSupports[i].normalize(row, cutoff, compactWidth_))
                    normalize_phi_row(row);
            }
            return count;
        };
        const tbb::blocked_range<int> rows(0, batch.N, 128);
        const Counts count = parallelRows ? tbb::parallel_reduce(rows, Counts{}, scoreRows,
            [](Counts a, Counts b) { return Counts{a.certified + b.certified, a.rescued + b.rescued, a.extra + b.extra}; })
            : scoreRows(rows, {});
        if (profile) {
            profile->indexedRows += count.certified;
            profile->retriedRows += count.rescued;
            profile->retryCandidates += count.extra;
            profile->fullScoredRows += batch.N - count.certified;
            profile->mark(EStepProfile::PhiIndexed);
        }
        return true;
    }

    void normalize_compact_phi(Minibatch& batch, double logCutoff, bool parallelRows) const {
        // For diffuse tiles, the original contiguous Eigen kernels are cheaper.
        // Probe evenly spaced rows again each sweep as the state concentrates.
        const int probes = std::min(batch.N, 32);
        int denseRows = 0;
        for (int j = 0; j < probes; ++j) {
            auto row = batch.phi.row(static_cast<int64_t>(j) * batch.N / probes);
            TopicSupport probe;
            denseRows += !probe.normalize(row, logCutoff, compactWidth_, false);
        }
        if (denseRows * 4 >= 3 * probes) {
            batch.topicSupports.clear();
            softmax_phi(batch.phi, parallelRows);
            return;
        }
        batch.topicSupports.resize(batch.N);
        auto select = [&](int i) {
            auto row = batch.phi.row(i);
            if (!batch.topicSupports[i].normalize(row, logCutoff, compactWidth_))
                normalize_phi_row(row);
        };
        if (parallelRows) tbb::parallel_for(0, batch.N, select);
        else for (int i = 0; i < batch.N; ++i) select(i);
    }

    static void softmax_phi(RowMajorMatrixXf& phi, bool parallelRows) {
        if (!parallelRows || phi.rows() < 1024) {
            rowSoftmaxInPlace(phi);
            return;
        }
        tbb::parallel_for(tbb::blocked_range<int>(0, static_cast<int>(phi.rows()), 256),
            [&](const tbb::blocked_range<int>& rows) {
                for (int i = rows.begin(); i < rows.end(); ++i) {
                    normalize_phi_row(phi.row(i));
                }
            });
    }

    struct RngState {
        std::mt19937 rng;
        uint64_t stream;
    };

    static std::mt19937 make_rng(uint64_t seed, uint64_t stream) {
        uint64_t mixed = ::splitmix64(seed + (stream + 1) * 0x9e3779b97f4a7c15ULL);
        std::seed_seq seq{
            static_cast<uint32_t>(mixed),
            static_cast<uint32_t>(mixed >> 32)
        };
        return std::mt19937(seq);
    }

    static std::unordered_map<const OnlineSLDA*, RngState>& thread_rng_map() {
        thread_local std::unordered_map<const OnlineSLDA*, RngState> rngs;
        return rngs;
    }

    std::mt19937& thread_rng() {
        auto& rngs = thread_rng_map();
        auto it = rngs.find(this);
        if (it == rngs.end()) {
            uint64_t stream = rng_stream_.fetch_add(1, std::memory_order_relaxed);
            auto rng = make_rng(static_cast<uint64_t>(seed_), stream);
            it = rngs.emplace(this, RngState{std::move(rng), stream}).first;
        }
        return it->second.rng;
    }

    void normalize_spatial_scores(SparseMatrix<float, Eigen::RowMajor>& psi) const {
        if (spatial_prior_v1_) {
            rowSoftmaxInPlace(psi);
        } else {
            expitAndRowNormalize(psi);
        }
    }

    static void normalize_single_molecule_psi_row(Minibatch& batch,
        uint32_t start, uint32_t end, float rowsum)
    {
        if (rowsum <= 0.0f || !std::isfinite(rowsum)) {
            const uint32_t degree = end - start;
            const float uniform = 1.0f / static_cast<float>(degree);
            for (uint32_t e = start; e < end; ++e) {
                batch.psiVal[e] = uniform;
            }
            return;
        }
        for (uint32_t e = start; e < end; ++e) {
            batch.psiVal[e] /= rowsum;
        }
    }

    static float feature_row_change(const RowMajorMatrixXf& a,
        const RowMajorMatrixXf& b, bool parallelRows) {
        if (a.rows() != b.rows() || a.cols() != b.cols())
            return std::numeric_limits<float>::infinity();
        if (!parallelRows || a.rows() < 1024) return mean_max_row_change(a, b);
        // Keep the scalar summation order while parallelizing the expensive K-wide scan.
        VectorXf maxima(a.rows());
        tbb::parallel_for(0, static_cast<int>(a.rows()), [&](int i) {
            maxima(i) = (a.row(i) - b.row(i)).cwiseAbs().maxCoeff();
        });
        float total = 0;
        for (int i = 0; i < maxima.size(); ++i) total += maxima(i);
        return total / a.rows();
    }

    void update_single_molecule_psi(Minibatch& batch,
        const RowMajorMatrixXf& theta, bool parallelRows) const {
        update_single_molecule_psi_rows(batch, theta, parallelRows,
            [&](int i) { return topicDot(batch.support(i), batch.phi.row(i), Elog_beta_.row(batch.featureIdx[i])); });
    }

    void update_single_molecule_psi(Minibatch& batch,
        const RowMajorMatrixXf& Xb, const RowMajorMatrixXf& Elog_theta,
        bool parallelRows = false) const
    {
        update_single_molecule_psi_rows(batch, Elog_theta, parallelRows,
            [&](int i) { return batch.phi.row(i).dot(Xb.row(i)); });
    }

    template<class FeatureScore>
    void update_single_molecule_psi_rows(Minibatch& batch,
        const RowMajorMatrixXf& Elog_theta, bool parallelRows, FeatureScore featureScore) const {
        auto updateRow = [&](int32_t i) {
            const uint32_t start = batch.rowOffsets[i];
            const uint32_t end = batch.rowOffsets[i + 1];
            const float extra = featureScore(i);
            if (start == end) {
                return;
            }
            if (spatial_prior_v1_) {
                float rowMax = -std::numeric_limits<float>::infinity();
                for (uint32_t e = start; e < end; ++e) {
                    const uint32_t j = batch.edgeAnchorIdx[e];
                    const float score = batch.wijVal[e] + topicDot(batch.support(i), batch.phi.row(i), Elog_theta.row(j)) + extra;
                    batch.psiVal[e] = score;
                    rowMax = std::max(rowMax, score);
                }
                float rowsum = 0.0f;
                for (uint32_t e = start; e < end; ++e) {
                    const float val = std::exp(batch.psiVal[e] - rowMax);
                    batch.psiVal[e] = val;
                    rowsum += val;
                }
                normalize_single_molecule_psi_row(batch, start, end, rowsum);
            } else {
                float rowsum = 0.0f;
                for (uint32_t e = start; e < end; ++e) {
                    const uint32_t j = batch.edgeAnchorIdx[e];
                    const float score = batch.wijVal[e] + topicDot(batch.support(i), batch.phi.row(i), Elog_theta.row(j)) + extra;
                    const float val = expit(score);
                    batch.psiVal[e] = val;
                    rowsum += val;
                }
                normalize_single_molecule_psi_row(batch, start, end, rowsum);
            }
        };
        if (parallelRows && batch.N >= 1024) tbb::parallel_for(0, batch.N, updateRow);
        else for (int32_t i = 0; i < batch.N; ++i) updateRow(i);
    }

    // Exploratory: symmetric Dirichlet(alpha_override_) document prior for every anchor, replacing the
    // default (the anchor's initial gamma, normalized to total mass 1). Initialization is unchanged.
    RowMajorMatrixXf get_alpha(const Minibatch& batch) const {
        if (alpha_override_ > 0) {
            return RowMajorMatrixXf::Constant(batch.n, K_, alpha_override_);
        }
        if (batch.alpha.size() == batch.n * K_) {  // prior kept apart from the starting gamma
            return batch.alpha;
        }
        if (batch.gamma.size() == batch.n * K_) {
                return batch.gamma;
        }
        return alpha_.replicate(batch.n, 1);
    }

    int K_ = 0;   // number of topics
    int M_ = 0;   // number of features
    int N_;   // total number of pixels (global)
    double tau0_;
    double kappa_;
    int updatect_;
    int max_iter_inner_;
    double tol_;
    unsigned int seed_ = 0;
    std::atomic<uint64_t> rng_stream_{0};

    RowMajorMatrixXf Elog_beta_; // M x K: E[log β]
    RowMajorMatrixXf lambda_;    // M x K: variational parameter for β
    RowVectorXf alpha_;  // 1 X K: global prior for θ
    float alpha_override_ = -1.0f; // >0: symmetric anchor prior (see set_alpha_override)
    RowVectorXf eta_;    // 1 x M: prior for β

    // background model
    bool fit_background_ = false;
    double a0_, b0_; // prior for background proportion pi
    double Elogit_pi0_;
    VectorXf lambda0_, Elog_beta0_; // background distribution, M x 1
    VectorXf eta0_;
    std::mutex mutex_bg_;
    double a_, b_;
    VectorXf bg_marginal_;

    bool heuristic_final_hardcall_ = false;
    int compactWidth_ = 0;
    double featureLogRange_ = 0;
    bool indexedRequested_ = false;
    bool experimentalSecondAnchorRetry_ = false;  // Enable for C++ benchmark replays.
    VectorXf featureMax_;

    bool indexed_scoring() const {
        return compactWidth_ && indexedRequested_ && !fit_background_ && SpatialTopicIndex::supports(K_);
    }

    void refresh_score_bounds() {
        if (!compactWidth_ || !Elog_beta_.size() || Elog_beta_.rows() != M_ || Elog_beta_.cols() != K_) return;
        featureLogRange_ = double(Elog_beta_.maxCoeff()) - Elog_beta_.minCoeff();
        if (indexed_scoring()) {
            featureMax_ = Elog_beta_.rowwise().maxCoeff();
            for (int g = 0; g < M_; ++g)
                if (!Elog_beta_.row(g).allFinite()) featureMax_[g] = std::numeric_limits<float>::infinity();
        }
    }
    bool spatial_prior_v1_ = false;

public:
    // Exploratory online decoding: a worker-private copy with the same configuration and model.
    // Copies every member above except the background state (unsupported), mutex_bg_ and
    // rng_stream_; keep it in sync when adding members.
    std::unique_ptr<OnlineSLDA> clone_for_worker() const {
        if (fit_background_) error("%s: online model update does not support background mode", __func__);
        auto w = std::make_unique<OnlineSLDA>();
        w->verbose_ = verbose_; w->debug_ = debug_;
        w->K_ = K_; w->M_ = M_; w->N_ = N_; w->tau0_ = tau0_; w->kappa_ = kappa_; w->updatect_ = updatect_;
        w->max_iter_inner_ = max_iter_inner_; w->tol_ = tol_; w->seed_ = seed_;
        w->Elog_beta_ = Elog_beta_; w->lambda_ = lambda_; w->alpha_ = alpha_; w->alpha_override_ = alpha_override_; w->eta_ = eta_;
        w->heuristic_final_hardcall_ = heuristic_final_hardcall_; w->compactWidth_ = compactWidth_;
        w->featureLogRange_ = featureLogRange_; w->indexedRequested_ = indexedRequested_;
        w->experimentalSecondAnchorRetry_ = experimentalSecondAnchorRetry_; w->featureMax_ = featureMax_;
        w->spatial_prior_v1_ = spatial_prior_v1_;
        return w;
    }

private:

    void init_gamma(Minibatch& batch) {
        if (batch.gamma.size() == batch.n * K_) {
            return;
        }
        batch.gamma.resize(batch.n, K_);
        std::gamma_distribution<float> gamma_dist(100.0, 1.0/100.0);
        auto& rng = thread_rng();
        for (int i = 0; i < batch.n; i++) {
            for (int j = 0; j < K_; j++) {
                batch.gamma(i, j) = gamma_dist(rng);
            }
        }
    }
};

#include "lda.hpp"

namespace {

struct DocumentFitDiagnostics {
    int64_t iterations = 0;
    int64_t failures = 0;
    int64_t documents = 0;
};

DocumentFitDiagnostics combine_diagnostics(
        const DocumentFitDiagnostics& left,
        const DocumentFitDiagnostics& right) {
    return {
        left.iterations + right.iterations,
        left.failures + right.failures,
        left.documents + right.documents
    };
}

} // namespace

void LatentDirichletAllocation::svb_partial_fit(const std::vector<Document>& docs) {
    if (docs.empty()) return;
    int minibatch_size = docs.size();
    const bool adaptive = adaptive_kernel_ && n_topics_ >= 128;
    const bool refineSupport = update_count_ >= 8 && 20 * svb_documents_seen_ >= total_doc_count_;
    if (adaptive && verbose_ > 0 && last_svb_refinement_notice_ != refineSupport) {
        notice("SVB topic support refinement: %s (%d completed minibatches, %lld documents)",
            refineSupport ? "active" : "warm-up", update_count_, static_cast<long long>(svb_documents_seen_));
        last_svb_refinement_notice_ = refineSupport;
    }
    MatrixXd gamma;
    if (verbose_ > 2) {
        gamma = MatrixXd::Zero(minibatch_size, n_topics_);
    }

    // Feature ownership avoids one K-by-vocabulary statistics matrix per
    // worker. Store postings only for observed features, in document order.
    const bool featureOwned = !global_update_original_;
    const bool lazyUpdates = featureOwned && verbose_ <= 2;
    struct Observation { int document; double count; };
    std::vector<Observation> postings;
    std::vector<int> features;
    std::vector<size_t> postingOffsets;
    MatrixXd documentTheta;
    std::unordered_map<int, size_t> cursors;
    FeatureBetaSums betaSums;
    if (featureOwned || adaptive) {
        for (const auto& doc : docs)
            for (int g : doc.ids)
                ++cursors[g];
        features.reserve(cursors.size());
        for (const auto& [feature, count] : cursors)
            features.push_back(feature);
        std::sort(features.begin(), features.end());
    }
    if (featureOwned) {
        postingOffsets.reserve(features.size() + 1);
        size_t offset = 0;
        for (int g : features) {
            postingOffsets.push_back(offset);
            auto& cursor = cursors.at(g);
            offset += cursor;
            cursor = postingOffsets.back();
        }
        postingOffsets.push_back(offset);
        postings.resize(offset);
        for (int d = 0; d < minibatch_size; ++d)
            for (size_t j = 0; j < docs[d].ids.size(); ++j)
                postings[cursors.at(docs[d].ids[j])++] = {d, docs[d].cnts[j]};
        documentTheta.resize(n_topics_, minibatch_size);
    }
    if (adaptive) {
        betaSums.upper.resize(features.size());
        betaSums.featureSlots = &cursors;
        for (size_t j = 0; j < features.size(); ++j)
            cursors.at(features[j]) = j;
    }
    if (lazyUpdates) prepare_svb_features(features, adaptive ? &betaSums.upper : nullptr);
    else if (adaptive) fill_svb_beta_sums(features, betaSums.upper);
    tbb::combinable<MatrixXd> ss_acc{
        [&]{ return MatrixXd::Zero(n_topics_, n_features_); }
    };
    tbb::combinable<DocumentFitDiagnostics> diagnostics_acc;
    tbb::combinable<VectorXd> usage_acc{
        [&]{ return collect_topic_usage_
            ? VectorXd::Zero(n_topics_) : VectorXd(); }
    };

    tbb::parallel_for(
        tbb::blocked_range<int>(0, minibatch_size),
        [&](const tbb::blocked_range<int>& range) {
        MatrixXd* local_ss = featureOwned ? nullptr : &ss_acc.local();
        auto& local_diagnostics = diagnostics_acc.local();
        auto& local_usage = usage_acc.local();
        VectorXd phi_k(n_topics_);
        for (int d = range.begin(); d < range.end(); ++d) {
            const uint64_t rng_stream = deterministic_rng_
                ? doc_stream(static_cast<uint64_t>(d),
                    0x13a5be1ULL ^ static_cast<uint64_t>(update_count_))
                : 0;
            // document level variational parameters.
            const auto& doc = docs[d];
            int n_ids = doc.ids.size();
            VectorXd gamma_d, exp_Elog_theta_d;
            int iter = svb_fit_one_document(gamma_d, exp_Elog_theta_d, doc, rng_stream, refineSupport,
                adaptive ? &betaSums : nullptr);
            if (verbose_ > 2) {
                gamma.row(d) = gamma_d.transpose();
            }
            local_diagnostics.iterations += iter;
            local_diagnostics.failures += iter >= max_doc_update_iter_;
            ++local_diagnostics.documents;
            if (collect_topic_usage_) {
                const double total = gamma_d.sum();
                if (total > eps_ && std::isfinite(total)) {
                    local_usage.noalias() += gamma_d / total;
                } else {
                    local_usage.array() += 1.0 / n_topics_;
                }
            }
            if (featureOwned) {
                documentTheta.col(d) = exp_Elog_theta_d;
                continue;
            }
            // update sufficient statistics.
            for (int j = 0; j < n_ids; j++) {
                int word_id = doc.ids[j];
                phi_k = exp_Elog_theta_d.array() * exp_Elog_beta_.col(word_id).array();
                phi_k /= (phi_k.sum() + eps_);
                local_ss->col(word_id) += phi_k * doc.cnts[j];
            }
        }
    });

    MatrixXd ss;
    if (featureOwned) {
        ss.resize(n_topics_, features.size());
        tbb::parallel_for(tbb::blocked_range<size_t>(0, features.size(), 16),
            [&](const tbb::blocked_range<size_t>& range) {
                VectorXd phi(n_topics_);
                for (size_t j = range.begin(); j != range.end(); ++j) {
                    const int g = features[j];
                    auto counts = ss.col(j);
                    counts.setZero();
                    for (size_t p = postingOffsets[j]; p < postingOffsets[j + 1]; ++p) {
                        const auto& obs = postings[p];
                        phi = documentTheta.col(obs.document).array() * exp_Elog_beta_.col(g).array();
                        phi /= phi.sum() + eps_;
                        counts += phi * obs.count;
                    }
                }
            });
    } else {
        ss = ss_acc.combine([](const MatrixXd& a, const MatrixXd& b) { return a + b; });
    }
    const DocumentFitDiagnostics diagnostics = diagnostics_acc.combine(
        combine_diagnostics);
    if (collect_topic_usage_) {
        const VectorXd batch_usage = usage_acc.combine(
            [](const VectorXd& left, const VectorXd& right) {
                return left + right;
            });
        update_topic_usage_estimate(batch_usage, diagnostics.documents);
    }

    if (verbose_ > 0) {
        const double average_iterations = diagnostics.documents > 0
            ? static_cast<double>(diagnostics.iterations)
                / diagnostics.documents : 0.0;
        notice("Partial fit: %d documents. Average iterations per doc: %.2f, %lld documents did not reach mean change %.1e in %d iterations.", minibatch_size, average_iterations, static_cast<long long>(diagnostics.failures), mean_change_tol_, max_doc_update_iter_);
        if (verbose_ > 2) {
            std::vector<double> scores = approx_bound(docs, gamma, false);
            scores[0] /= minibatch_size;
            scores[1] /= minibatch_size;
            notice("  Average log-likelihood: %.2f, average KL divergence to prior: %.2f", scores[0], -scores[1]);
            std::vector<double> weights;
            get_topic_abundance(weights);
            std::stringstream ss;
            ss.precision(4);
            for (const auto& w : weights) {
                ss << std::fixed << w << "\t";
            }
            notice("  Topic relative abundance: %s", ss.str().c_str());
        }
    }

    // Update the global parameters using an online learning rate.
    svb_documents_seen_ += minibatch_size;
    update_count_++;
    double rho = std::pow(learning_offset_ + update_count_, -learning_decay_);
    const double scaled_rho = rho
        * static_cast<double>(total_doc_count_) / minibatch_size;
    if (lazyUpdates) {
        update_svb_features(features, ss, rho, scaled_rho);
        return;
    }
    components_ *= 1.0 - rho;
    components_.array() += rho * eta_;
    if (!featureOwned) {
        components_.noalias() += scaled_rho * ss;
    } else {
        for (size_t j = 0; j < features.size(); ++j)
            components_.col(features[j]).noalias() += scaled_rho * ss.col(j);
    }
    exp_Elog_beta_ = dirichlet_expectation_2d(components_);
    invalidate_svb_beta_sums();
}

namespace {

// Advance a column through minibatches in which its statistic was zero.
// expm1 preserves small changes when the two timestamps are close.
template<class Column>
void catch_up_svb_column(Column values, double previous, double current, double eta) {
    if (previous == current) return;
    const double delta = current - previous;
    values.array() = std::exp(delta) * values.array() - std::expm1(delta) * eta;
}

} // namespace

void LatentDirichletAllocation::invalidate_svb_beta_sums() const {
    std::lock_guard<std::mutex> lock(beta_sums_mutex_);
    frozen_beta_sums_.reset();
}

std::shared_ptr<const LatentDirichletAllocation::FeatureBetaSums> LatentDirichletAllocation::get_svb_beta_sums() const {
    if (!adaptive_kernel_ || algo_ != InferenceType::SVB || n_topics_ < 128)
        return {};
    std::lock_guard<std::mutex> lock(beta_sums_mutex_);
    if (!frozen_beta_sums_) {
        auto sums = std::make_shared<FeatureBetaSums>();
        sums->upper = exp_Elog_beta_.colwise().sum().transpose();
        for (double& sum : sums->upper)
            sum = lda_support_bounds::upper_sum(sum, n_topics_);
        frozen_beta_sums_ = std::move(sums);
    }
    return frozen_beta_sums_;
}

void LatentDirichletAllocation::fill_svb_beta_sums(const std::vector<int>& features, VectorXd& upper) const {
    tbb::parallel_for(size_t{0}, features.size(), [&](size_t j) {
        upper[j] = lda_support_bounds::upper_sum(exp_Elog_beta_.col(features[j]).sum(), n_topics_);
    });
}

void LatentDirichletAllocation::prepare_svb_features(const std::vector<int>& features, VectorXd* upper) {
    if (!lazySvb_) lazySvb_ = std::make_unique<LazySvbState>();
    auto& state = *lazySvb_;
    if (state.values.size() == 0) {
        state.totals = components_.rowwise().sum();
        state.stamps.assign(n_features_, 0.);
        state.logDecay = 0;
        state.values = components_;
        components_.resize(0, 0);
        // The eager allocation cache already represents this initial state.
        if (upper) fill_svb_beta_sums(features, *upper);
        return;
    }
    constexpr double eps = dirichlet_expectation_epsilon;
    const VectorXd denominator = (state.totals.array() + eps * n_features_).unaryExpr([](double x){ return psi(x); });
    tbb::parallel_for(tbb::blocked_range<size_t>(0, features.size(), 16),
        [&](const tbb::blocked_range<size_t>& range) {
            for (size_t j = range.begin(); j < range.end(); ++j) {
                const int g = features[j];
                auto col = state.values.col(g);
                catch_up_svb_column(col, state.stamps[g], state.logDecay, eta_);
                state.stamps[g] = state.logDecay;
                auto beta = exp_Elog_beta_.col(g);
                beta = ((col.array() + eps).unaryExpr([](double x){ return psi(x); })
                         - denominator.array()).exp();
                if (upper) (*upper)[j] = lda_support_bounds::upper_sum(beta.sum(), n_topics_);
            }
        });
    invalidate_svb_beta_sums();
}

void LatentDirichletAllocation::update_svb_features(const std::vector<int>& features,
        const MatrixXd& stats, double rho, double scaledRho) {
    auto& state = *lazySvb_;
    const VectorXd totals = stats.rowwise().sum();
    const double keep = 1.0 - rho;
    if (rho == 1.0) {
        state.values.setConstant(eta_);
        std::fill(state.stamps.begin(), state.stamps.end(), 0.);
        state.logDecay = 0;
    } else {
        state.logDecay += std::log1p(-rho);
    }
    state.totals = keep * state.totals.array() + rho * eta_ * n_features_ + scaledRho * totals.array();
    tbb::parallel_for(tbb::blocked_range<size_t>(0, features.size(), 16),
        [&](const tbb::blocked_range<size_t>& range) {
            for (size_t j = range.begin(); j < range.end(); ++j) {
                const int g = features[j];
                auto col = state.values.col(g);
                col = keep * col.array() + rho * eta_ + scaledRho * stats.col(j).array();
                state.stamps[g] = state.logDecay;
            }
        });
    if (state.logDecay < -256.) materialize_svb();
}

void LatentDirichletAllocation::materialize_svb() const {
    if (!lazySvb_) return;
    // A freshly trained model may receive multiple simultaneous transforms.
    auto& state = *lazySvb_;
    std::lock_guard<std::mutex> lock(state.readerMutex);
    if (state.values.size() == 0) return;
    for (int g = 0; g < n_features_; ++g) {
        catch_up_svb_column(state.values.col(g), state.stamps[g], state.logDecay, eta_);
        state.stamps[g] = state.logDecay;
    }
    components_ = state.values;
    exp_Elog_beta_ = dirichlet_expectation_2d(components_);
    invalidate_svb_beta_sums();
    state.values.resize(0, 0);
}

void LatentDirichletAllocation::transform_svb_document(const Document& doc,
    uint64_t unitIndex, VectorXd& counts, VectorXd& expLogTheta,
    const VectorXd* composition) {
    if (algo_ != InferenceType::SVB || !deterministic_rng_) {
        error("Single-document probability transform requires reproducible standard SVB");
    }
    materialize_svb();
    if (composition) {
        const double total = std::accumulate(doc.cnts.begin(), doc.cnts.end(), 0.0);
        if (composition->size() != n_topics_ || !std::isfinite(total) || total < 0.0) {
            error("Invalid standard LDA warm start");
        }
        counts = total * *composition;
    } else {
        counts.resize(0);
    }
    const uint64_t stream = doc_stream(unitIndex,
        0x41f2c7d3ULL ^ static_cast<uint64_t>(update_count_), 0);
    svb_fit_one_document(counts, expLogTheta, doc, stream, true, nullptr, composition != nullptr);
}

int32_t LatentDirichletAllocation::svb_fit_one_document(
    VectorXd& gamma, VectorXd& exp_Elog_theta, const Document &doc, uint64_t rng_stream, bool refineSupport,
    const FeatureBetaSums* betaSums, bool warmStart) {
    int n_ids = doc.ids.size();
    if (gamma.size() != n_topics_) {
        gamma.resize(n_topics_);
        if (n_ids == 0) {
            std::fill(gamma.data(), gamma.data() + n_topics_, alpha_);
        } else {
            std::gamma_distribution<double> gamma_dist(100.0, 0.01);
            if (deterministic_rng_) {
                SplitMix64Engine rng(rng_stream);
                for (int k = 0; k < n_topics_; k++) {
                    gamma[k] = gamma_dist(rng);
                }
            } else {
                for (int k = 0; k < n_topics_; k++) {
                    gamma[k] = gamma_dist(random_engine_);
                }
            }
        }
    }
    if (n_ids == 0) {
        exp_Elog_theta.resize(n_topics_);
        exp_Elog_theta.setConstant(1.0 / n_topics_);
        return 0;
    }

    exp_Elog_theta = dirichlet_expectation_1d(gamma, warmStart ? alpha_ : 0); // K x 1
    // Build a submatrix for the nonzero word indices in the document.
    MatrixXd exp_Elog_beta_local(n_topics_, n_ids);
    for (int j = 0; j < n_ids; j++) {
        exp_Elog_beta_local.col(j) = exp_Elog_beta_.col(doc.ids[j]);
    }
    Eigen::Map<const Eigen::VectorXd> doc_counts(doc.cnts.data(), n_ids);
    // Iterative update for the document.
    double diff = 1.;
    int iter = 0;
    VectorXd last_gamma(n_topics_);
    VectorXd norm_phi(n_ids);
    VectorXd ratio(n_ids);
    const bool adaptive = betaSums != nullptr;
    std::vector<int> active;
    MatrixXd packed;
    VectorXd packedTheta, omittedBeta;
    double omittedTheta = 0;
    bool canExpand = refineSupport;
    auto pack = [&] {
        packed.resize(active.size(), n_ids);
        packedTheta.resize(active.size());
        for (size_t j = 0; j < active.size(); ++j) {
            packed.row(j) = exp_Elog_beta_local.row(active[j]);
            packedTheta[j] = exp_Elog_theta[active[j]];
        }
    };
    while (iter < max_doc_update_iter_) {
        last_gamma = gamma;
        // norm_phi: |ids| x 1
        if (adaptive && active.empty() && iter % 4 == (refineSupport ? 1 : 2)) {
            const double threshold = exp_Elog_theta.maxCoeff() * (refineSupport ? 1e-8 : 1e-10);
            omittedTheta = 0;
            for (int k = 0; k < n_topics_; ++k) {
                if (exp_Elog_theta[k] > threshold) active.push_back(k);
                else omittedTheta = std::max(omittedTheta, exp_Elog_theta[k]);
            }
            if (active.size() > static_cast<size_t>(n_topics_ / 4)) active.clear();
            if (!active.empty()) {
                pack();
                omittedBeta.resize(n_ids);
                for (int j = 0; j < n_ids; ++j) {
                    const double bound = lda_support_bounds::omitted_upper(
                        betaSums->upper_for(doc.ids[j]), packed.col(j).sum(), static_cast<int>(active.size()));
                    // The full nonnegative column sum also bounds the omitted mass.
                    omittedBeta[j] = std::isfinite(bound) ? bound : exp_Elog_beta_local.col(j).sum();
                }
            }
        }
        if (!active.empty()) {
            for (size_t j = 0; j < active.size(); ++j) packedTheta[j] = exp_Elog_theta[active[j]];
            norm_phi.noalias() = packed.transpose() * packedTheta;
            // Factor of two slack for summation error. Reopen the full support
            // whenever a feature can place appreciable mass outside it.
            // Earlier, narrower proposals must pass a tighter per-feature check.
            const double budget = refineSupport ? 5e-10 : 5e-5;
            if (!(omittedTheta * omittedBeta.array() <= budget * norm_phi.array()).all()) {
                // A single feature can fail the whole-column upper bound.
                // Try one targeted expansion per document before reopening K.
                if (canExpand) {
                    canExpand = false;
                    std::vector<bool> keep(n_topics_, false);
                    for (int k : active) keep[k] = true;
                    for (int g = 0; g < n_ids; ++g) {
                        if (omittedTheta * omittedBeta[g] <= budget * norm_phi[g]) continue;
                        const double perTopic = budget * norm_phi[g] / n_topics_;
                        for (int k = 0; k < n_topics_; ++k)
                            if (exp_Elog_theta[k] * exp_Elog_beta_local(k,g) > perTopic) keep[k] = true;
                    }
                    active.clear();
                    for (int k = 0; k < n_topics_; ++k)
                        if (keep[k]) active.push_back(k);
                    if (active.size() <= static_cast<size_t>(n_topics_ / 4)) {
                        pack();
                        omittedBeta.setZero();
                        omittedTheta = 0;
                        for (int k = 0; k < n_topics_; ++k) {
                            if (keep[k]) continue;
                            omittedTheta = std::max(omittedTheta, exp_Elog_theta[k]);
                            omittedBeta += exp_Elog_beta_local.row(k).transpose();
                        }
                        norm_phi.noalias() = packed.transpose() * packedTheta;
                    } else active.clear();
                }
                if (!(omittedTheta * omittedBeta.array() <= budget * norm_phi.array()).all())
                    active.clear();
            }
        }
        if (active.empty())
            norm_phi.noalias() = exp_Elog_beta_local.transpose() * exp_Elog_theta;
        norm_phi.array() += eps_;
        ratio.array() = doc_counts.array() / norm_phi.array();
        if (active.empty()) {
            gamma.noalias() = exp_Elog_beta_local * ratio;
            gamma.array() *= exp_Elog_theta.array();
        } else {
            const VectorXd counts = (packed * ratio).array() * packedTheta.array();
            gamma.setZero();
            for (size_t j = 0; j < active.size(); ++j) gamma[active[j]] = counts[j];
        }
        if (active.empty()) {
            exp_Elog_theta = dirichlet_expectation_1d(gamma, alpha_);
        } else {
            // All omitted topics have zero count and share this exact weight.
            const double normalizer = psi((gamma.array() + alpha_).sum());
            omittedTheta = std::exp(psi(alpha_) - normalizer);
            exp_Elog_theta.setConstant(omittedTheta);
            for (int k : active)
                exp_Elog_theta[k] = std::exp(psi(gamma[k] + alpha_) - normalizer);
        }
        // Check convergence via mean absolute change.
        diff = (last_gamma - gamma).cwiseAbs().sum() / n_topics_;
        iter++;
        if (diff < mean_change_tol_) {
            break;
        }
    }
    if (verbose_ > 1) {
        notice("%s: finished after %d iterations, mean change %.1e", __FUNCTION__, iter, diff);
    }
    return iter;
}

void LatentDirichletAllocation::set_svb_parameters(int32_t max_iter, double tol) {
    max_doc_update_iter_ = max_iter;
    if (tol < 0.) {
        mean_change_tol_ = 0.001 / n_topics_;
    } else {
        mean_change_tol_ = tol;
    }
}

void LatentDirichletAllocation::set_background_prior(const VectorXd& eta0, double a0, double b0, bool fixed) {
    assert(algo_ == InferenceType::SVB_DN || algo_ == InferenceType::SVB);
    assert(eta0.size() == n_features_);
    eta0_ = eta0.array().max(1e-12);
    a0_ = a0; b0_ = b0;
    a_ = 0; b_ = 0;
    lambda0_ = eta0_;
    exp_Elog_beta0_ = dirichlet_expectation_1d(lambda0_, 0);
    materialize_svb();
    algo_ = InferenceType::SVB_DN;
    fix_background_ = fixed;
}
void LatentDirichletAllocation::set_background_prior(
        const std::vector<double>& eta0, double a0, double b0, bool fixed) {
    assert(algo_ == InferenceType::SVB_DN || algo_ == InferenceType::SVB);
    assert(eta0.size() == static_cast<size_t>(n_features_));
    eta0_ = VectorXd::Zero(eta0.size());
    for (size_t j = 0; j < eta0.size(); ++j) {
        eta0_(j) = std::max(eta0[j], 1e-12);
    }
    a0_ = a0; b0_ = b0;
    a_ = 0; b_ = 0;
    lambda0_ = eta0_;
    exp_Elog_beta0_ = dirichlet_expectation_1d(lambda0_, 0);
    materialize_svb();
    algo_ = InferenceType::SVB_DN;
    fix_background_ = fixed;
}

void LatentDirichletAllocation::set_background_state(const VectorXd& eta0,
        const VectorXd& lambda0, double a0, double b0,
        double background_count, double foreground_count, bool fixed) {
    if (eta0.size() != n_features_ || lambda0.size() != n_features_
            || !(a0 > 0.0) || !(b0 > 0.0)
            || !(background_count >= 0.0) || !(foreground_count >= 0.0)
            || !eta0.allFinite() || !lambda0.allFinite()
            || (eta0.array() <= 0.0).any()
            || (lambda0.array() <= 0.0).any()) {
        throw std::invalid_argument("Invalid LDA background state");
    }
    eta0_ = eta0;
    lambda0_ = lambda0;
    a0_ = a0;
    b0_ = b0;
    a_ = background_count;
    b_ = foreground_count;
    fix_background_ = fixed;
    exp_Elog_beta0_ = dirichlet_expectation_1d(lambda0_, 0);
    materialize_svb();
    algo_ = InferenceType::SVB_DN;
}

std::vector<double> LatentDirichletAllocation::approx_bound(
    const std::vector<Document>& docs, const MatrixXd& doc_topic_distr, bool sub_sampling) {
    materialize_svb();
    const int n_docs     = static_cast<int>(docs.size());
    const int n_topics   = n_topics_;
    const int n_features = n_features_;

    // 1) Expected log likelihood
    double score1 = tbb::parallel_reduce(
        tbb::blocked_range<int>(0, n_docs), 0.0,
        [&](const tbb::blocked_range<int>& range, double local_sum) {
            for (int d = range.begin(); d != range.end(); ++d) {
                const auto& doc = docs[d];
                double sum_gamma = doc_topic_distr.row(d).sum();
                // for each word in doc
                for (size_t idx = 0; idx < doc.ids.size(); ++idx) {
                    int    word_id = doc.ids[idx];
                    double count   = doc.cnts[idx];
                    // log-sum-exp over topics
                    double max_val = -std::numeric_limits<double>::infinity();
                    std::vector<double> temp(n_topics);
                    for (int k = 0; k < n_topics; ++k) {
                        double doc_term   = psi(doc_topic_distr(d,k)) - psi(sum_gamma);
                        double row_sum    = components_.row(k).sum();
                        double topic_term = psi(components_(k,word_id)) - psi(row_sum);
                        double comb       = doc_term + topic_term;
                        temp[k] = comb;
                        if (comb > max_val) max_val = comb;
                    }
                    double sum_exp = 0.0;
                    for (int k = 0; k < n_topics; ++k)
                        sum_exp += std::exp(temp[k] - max_val);

                    double word_ll = max_val + std::log(sum_exp);
                    local_sum += count * word_ll;
                }
            }
            return local_sum;
        },
        std::plus<>()  // how to combine partial sums
    );

    // 2) Document–topic prior term
    double score2 = tbb::parallel_reduce(
        tbb::blocked_range<int>(0, n_docs), 0.0,
        [&](const tbb::blocked_range<int>& range, double local_sum) {
            for (int d = range.begin(); d != range.end(); ++d) {
                Eigen::VectorXd gamma = doc_topic_distr.row(d).transpose();
                double sum_gamma  = gamma.sum();
                double psi_sum    = psi(sum_gamma);
                double doc_score  = 0.0;
                for (int k = 0; k < n_topics; ++k) {
                    double gmk = gamma[k];
                    doc_score += (alpha_ - gmk) * (psi(gmk) - psi_sum);
                    doc_score += std::lgamma(gmk) - std::lgamma(alpha_);
                }
                doc_score += std::lgamma(alpha_*n_topics)
                            - std::lgamma(sum_gamma);
                local_sum += doc_score;
            }
            return local_sum;
        },
        std::plus<>()
    );
    // optional scaling for subsampling
    if (sub_sampling) {
        double ratio = static_cast<double>(total_doc_count_) / n_docs;
        score1 *= ratio;
        score2 *= ratio;
    }

    // 3) Topic–word prior term
    double score3 = tbb::parallel_reduce(
        tbb::blocked_range<int>(0, n_topics),
        0.0,
        [&](const tbb::blocked_range<int>& range, double local_sum) {
            for (int k = range.begin(); k != range.end(); ++k) {
                double row_sum    = components_.row(k).sum();
                double psi_row    = psi(row_sum);
                double topic_score = 0.0;

                for (int j = 0; j < n_features; ++j) {
                    double lkj = components_(k,j);
                    topic_score += (eta_ - lkj)
                                    * (psi(lkj) - psi_row);
                    topic_score += std::lgamma(lkj)
                                    - std::lgamma(eta_);
                }
                topic_score += std::lgamma(eta_*n_features)
                                - std::lgamma(row_sum);

                local_sum += topic_score;
            }
            return local_sum;
        },
        std::plus<>()
    );

    return { score1, score2, score3 };
}

double LatentDirichletAllocation::_perplexity_precomp_distr(const std::vector<Document>& docs, const MatrixXd& doc_topic_distr, bool sub_sampling) {
    std::vector<double> scores = approx_bound(docs, doc_topic_distr, sub_sampling);
    double bound = scores[0] + scores[1] + scores[2];
    double word_cnt = 0.0;
    for (const auto& doc : docs) {
        for (double cnt : doc.cnts) {
            word_cnt += cnt;
        }
    }
    if (sub_sampling) {
        word_cnt *= static_cast<double>(total_doc_count_) / docs.size();
    }
    double perword_bound = bound / word_cnt;
    return std::exp(-perword_bound);
}

LatentDirichletAllocation::SvbDnDocumentFit
LatentDirichletAllocation::svbdn_fit_one_document(
    VectorXd& gamma, VectorXd& exp_Elog_theta, const Document &doc, ArrayXd& fg_counts, uint64_t rng_stream) {
    int n_ids = doc.ids.size();
    if (gamma.size() != n_topics_) {
        gamma.resize(n_topics_);
        if (n_ids == 0) {
            std::fill(gamma.data(), gamma.data() + n_topics_, alpha_);
        } else {
            std::gamma_distribution<double> gamma_dist(100.0, 0.01);
            if (deterministic_rng_) {
                SplitMix64Engine rng(rng_stream);
                for (int k = 0; k < n_topics_; k++) {
                    gamma[k] = gamma_dist(rng);
                }
            } else {
                for (int k = 0; k < n_topics_; k++) {
                    gamma[k] = gamma_dist(random_engine_);
                }
            }
        }
    }
    if (n_ids == 0) {
        exp_Elog_theta.resize(n_topics_);
        exp_Elog_theta.setConstant(1.0 / n_topics_);
        fg_counts.resize(0);
        return {};
    }
    exp_Elog_theta = dirichlet_expectation_1d(gamma, 0); // K x 1
    // Build a submatrix for the nonzero word indices in the document.
    MatrixXd exp_Elog_beta_local(n_topics_, n_ids);
    ArrayXd exp_Elog_beta0_local(n_ids);
    for (int j = 0; j < n_ids; j++) {
        exp_Elog_beta_local.col(j) = exp_Elog_beta_.col(doc.ids[j]);
        exp_Elog_beta0_local[j] = exp_Elog_beta0_[doc.ids[j]];
    }
    Eigen::Map<const ArrayXd> doc_counts(doc.cnts.data(), n_ids);
    fg_counts.resize(n_ids);
    double cnt_sum = doc_counts.sum();
    double aj = a0_, bj = b0_;
    double Elogit_pi = psi(a0_) - psi(b0_);

    // Iterative update for the document.
    double diff = 1.;
    int iter = 0;
    double phi0_sum = 0.0;
    VectorXd last_gamma(n_topics_);
    VectorXd norm_phi(n_ids);
    VectorXd ratio(n_ids);
    ArrayXd phi0(n_ids);
    ArrayXd background_score(n_ids);
    ArrayXd responsibility_denominator(n_ids);
    while (iter < max_doc_update_iter_) {
        last_gamma = gamma;
        // norm_phi: |ids| x 1, \sum_k exp(E[log beta_km] + E[log theta_k] )
        norm_phi.noalias() = exp_Elog_beta_local.transpose() * exp_Elog_theta;
        norm_phi.array() += eps_;
        // Background level update
        if (Elogit_pi >= 0.0) {
            const double inverse_odds = std::exp(-Elogit_pi);
            background_score = exp_Elog_beta0_local;
            responsibility_denominator = background_score
                + norm_phi.array() * inverse_odds;
        } else {
            const double odds = std::exp(Elogit_pi);
            background_score = exp_Elog_beta0_local * odds;
            responsibility_denominator =
                background_score + norm_phi.array();
        }
        phi0 = background_score
            / responsibility_denominator.max(eps_);
        phi0_sum = (phi0 * doc_counts).sum();
        aj = a0_ + phi0_sum;
        bj = b0_ + cnt_sum - phi0_sum;
        Elogit_pi = psi(aj) - psi(bj);
        fg_counts = doc_counts * (1. - phi0);
        // Topic assignment update
        ratio.array() = fg_counts / norm_phi.array();
        gamma.noalias() = exp_Elog_beta_local * ratio;
        gamma.array() *= exp_Elog_theta.array();
        exp_Elog_theta = dirichlet_expectation_1d(gamma, alpha_);
        // Check convergence via mean absolute change.
        diff = (last_gamma - gamma).cwiseAbs().sum() / n_topics_;
        iter++;
        if (diff < mean_change_tol_) {
            break;
        }
    }
    if (verbose_ > 1) {
        double bg_frac = cnt_sum > 0.0 ? phi0_sum / cnt_sum : 0.0;
        notice("%s: finished after %d iterations, mean change %.1e, background fraction %.3f", __FUNCTION__, iter, diff, bg_frac);
    }
    return {iter, phi0_sum, cnt_sum - phi0_sum};
}


void LatentDirichletAllocation::svbdn_partial_fit(const std::vector<Document>& docs) {
    int minibatch_size = docs.size();

    tbb::combinable<MatrixXd> ss_acc{
        [&]{ return MatrixXd::Zero(n_topics_, n_features_); }
    };
    std::unique_ptr<tbb::combinable<VectorXd>> ss0_acc;
    if (!fix_background_) {
        ss0_acc = std::make_unique<tbb::combinable<VectorXd>>(
            [&]{ return VectorXd::Zero(n_features_); });
    }
    tbb::combinable<DocumentFitDiagnostics> diagnostics_acc;
    tbb::combinable<VectorXd> usage_acc{
        [&]{ return collect_topic_usage_
            ? VectorXd::Zero(n_topics_) : VectorXd(); }
    };
    tbb::combinable<double> phi0_acc{[]{ return 0.0; }};
    tbb::combinable<double> phi1_acc{[]{ return 0.0; }};

    tbb::parallel_for(
        tbb::blocked_range<int>(0, minibatch_size),
        [&](const tbb::blocked_range<int>& range) {
        auto& local_ss   = ss_acc.local();
        auto& local_diagnostics = diagnostics_acc.local();
        auto& local_usage = usage_acc.local();
        VectorXd* local_ss0 = ss0_acc ? &ss0_acc->local() : nullptr;
        auto& local_phi0 = phi0_acc.local();
        auto& local_phi1 = phi1_acc.local();
        VectorXd phi_k(n_topics_);
        for (int d = range.begin(); d < range.end(); ++d) {
            const uint64_t rng_stream = deterministic_rng_
                ? doc_stream(static_cast<uint64_t>(d),
                    0x77c3de5ULL ^ static_cast<uint64_t>(update_count_))
                : 0;
            // document level variational parameters.
            const auto& doc = docs[d];
            int n_ids = doc.ids.size();
            VectorXd gamma_d, exp_Elog_theta_d;
            ArrayXd fg_counts;
            const SvbDnDocumentFit fit = svbdn_fit_one_document(
                gamma_d, exp_Elog_theta_d, doc, fg_counts, rng_stream);
            local_diagnostics.iterations += fit.iterations;
            local_diagnostics.failures +=
                fit.iterations >= max_doc_update_iter_;
            ++local_diagnostics.documents;
            local_phi0 += fit.background_count;
            local_phi1 += fit.foreground_count;
            if (collect_topic_usage_) {
                const double total = gamma_d.sum();
                if (total > eps_ && std::isfinite(total)) {
                    local_usage.noalias() += gamma_d / total;
                } else {
                    local_usage.array() += 1.0 / n_topics_;
                }
            }
            // update sufficient statistics.
            for (int j = 0; j < n_ids; j++) {
                int word_id = doc.ids[j];
                phi_k = exp_Elog_theta_d.array() * exp_Elog_beta_.col(word_id).array();
                phi_k /= (phi_k.sum() + eps_);
                local_ss.col(word_id) += phi_k * fg_counts[j];
                if (local_ss0) {
                    (*local_ss0)[word_id] += doc.cnts[j] - fg_counts[j];
                }
            }
        }
    });

    // Merge thread‐local ss and niters into the global buffers
    MatrixXd ss = ss_acc.combine(
        [](const MatrixXd &A, const MatrixXd &B) {return A + B;}
    );
    VectorXd ss0;
    if (ss0_acc) {
        ss0 = ss0_acc->combine(
            [](const VectorXd &A, const VectorXd &B) {return A + B;});
    }
    const DocumentFitDiagnostics diagnostics = diagnostics_acc.combine(
        combine_diagnostics);
    if (collect_topic_usage_) {
        const VectorXd batch_usage = usage_acc.combine(
            [](const VectorXd& left, const VectorXd& right) {
                return left + right;
            });
        update_topic_usage_estimate(batch_usage, diagnostics.documents);
    }
    double phi0 = phi0_acc.combine(
        [](double a, double b) {return a + b;}
    );
    double phi1 = phi1_acc.combine(
        [](double a, double b) {return a + b;}
    );
    a_ += phi0;
    b_ += phi1;

    if (verbose_ > 0) {
        const double average_iterations = diagnostics.documents > 0
            ? static_cast<double>(diagnostics.iterations)
                / diagnostics.documents : 0.0;
        notice("Partial fit: %d documents. Average iterations per doc: %.2f, %lld documents did not reach mean change %.1e in %d iterations. Average background fraction: %.3f", minibatch_size, average_iterations, static_cast<long long>(diagnostics.failures), mean_change_tol_, max_doc_update_iter_, phi0/(phi0 + phi1));
    }

    // Update the global parameters using an online learning rate.
    update_count_++;
    double rho = std::pow(learning_offset_ + update_count_, -learning_decay_);
    double scale = static_cast<double>(total_doc_count_) / minibatch_size;
    components_ *= 1.0 - rho;
    components_.array() += rho * eta_;
    components_.noalias() += (rho * scale) * ss;
    exp_Elog_beta_ = dirichlet_expectation_2d(components_);
    invalidate_svb_beta_sums();
    if (!fix_background_) {
        lambda0_ *= 1.0 - rho;
        lambda0_.noalias() += rho * eta0_;
        lambda0_.noalias() += (rho * scale) * ss0;
        exp_Elog_beta0_ = dirichlet_expectation_1d(lambda0_, 0);
    }
}

#include "tiles2nmf.hpp"
#include <map>

#include <cmath>
#include <numeric>
#include <type_traits>
#include <cstdint>
#include <utility>
#include <unordered_map>

void PixelEM::run_em_mlr(Minibatch& batch, EMstats& stats, int max_iter, double tol, bool parallelRows, const std::function<void(uint64_t, uint64_t)>& memoryObserver) const {
    if (!mlr_initialized_) {
        error("%s: not initialized, run init_global_parameter first", __func__);
    }
    if (batch.M != M_) {
        error("%s: dimension M mismatch (%d vs %d)", __func__, batch.M, M_);
    }
    max_iter = (max_iter > 0) ? max_iter : max_iter_;
    tol = (tol > 0) ? tol : tol_;

    bool theta_init = true;
    if (batch.theta.cols() != K_) {
        batch.theta = RowMajorMatrixXf::Zero(batch.n, K_);
        theta_init = false;
    }
    RowMajorMatrixXf theta_old = batch.theta;
    RowMajorMatrixXf Xb = batch.mtx * logBeta_; // N x K
    if (memoryObserver) {
        const uint64_t live = tile_memory_bytes(static_cast<long double>(Xb.size() + theta_old.size()) * sizeof(float));
        memoryObserver(live, tile_memory_add(live, tile_memory_bytes(2.0L * batch.n * M_ * sizeof(float) +
            static_cast<long double>(batch.N) * K_ * sizeof(float))));
    }
    double meanchange_theta = tol + 1.0;
    debug("%s: Starting EM", __func__);
    int iter = 0;
    for (; iter < max_iter; iter++) {
        SparseRowMatf ymtx = batch.psi.transpose() * batch.mtx; // n x M
        batch.theta = mlr_.predict(ymtx); // n x K
        if (memoryObserver && iter < 2) {
            const uint64_t live = tile_memory_bytes(static_cast<long double>(Xb.size() + theta_old.size()) * sizeof(float) +
                static_cast<long double>(ymtx.data().allocatedSize()) * 8 + (ymtx.outerSize() + 1.0L) * sizeof(int));
            memoryObserver(live, tile_memory_add(live, tile_memory_bytes(static_cast<long double>(batch.N) * K_ * sizeof(float))));
        }
        auto updateRow = [&](int j) {
            for (SparseRowMatf::InnerIterator it1(batch.psi, j), it2(batch.wij, j); it1 && it2; ++it1, ++it2) {
                int i = it1.col();
                it1.valueRef() = Xb.row(j).dot(batch.theta.row(i)) + it2.value();
            }
        };
        if (parallelRows && batch.N >= 1024) tbb::parallel_for(0, batch.N, updateRow);
        else for (int j = 0; j < batch.N; ++j) updateRow(j);
        expitAndRowNormalize(batch.psi);

        // check convergence
        if (theta_init) {
            meanchange_theta = mean_max_row_change(theta_old, batch.theta);
        } else {
            theta_init = true;
        }
        if (meanchange_theta < tol && iter > 0) {
            break;
        }
        theta_old = batch.theta;
        debug("%s: EM iter %d, mean max change in theta: %.4e", __func__, iter, meanchange_theta);
    }
    stats.niter = iter;
    stats.last_change = meanchange_theta;
    batch.phi = batch.psi * batch.theta; // N x K
    notice("%s: Finished EM with %d iterations. Final mean max change in theta: %.4e", __func__, iter, meanchange_theta);
}

void PixelEM::run_em_pnmf(Minibatch& batch, EMstats& stats, int max_iter, double tol, std::vector<std::unordered_map<uint32_t, float>>* phi0, bool parallelRows, const std::function<void(uint64_t, uint64_t)>& memoryObserver) const {
    if (!pnmf_initialized_) {
        error("%s: not initialized, run init_global_parameter first", __func__);
    }
    if (batch.M != M_) {
        error("%s: dimension M mismatch (%d vs %d)", __func__, batch.M, M_);
    }
    max_iter = (max_iter > 0) ? max_iter : max_iter_;
    tol = (tol > 0) ? tol : tol_;
    SparseRowMatf* mtx = &(batch.mtx);
    SparseRowMatf  mtx_local;
    if (fit_background_) {
        assert(phi0 != nullptr);
        mtx_local = batch.mtx;
        for (int i = 0; i < batch.N; ++i) {
            for (SparseRowMatf::InnerIterator it(mtx_local, i); it; ++it) {
                it.valueRef() *= (1.0f - pi_);
            }
        }
        mtx = &mtx_local;
        phi0->reserve(batch.mtx.rows());
        for (int i = 0; i < batch.mtx.rows(); ++i) {
            std::unordered_map<uint32_t, float> phi0_i;
            for (SparseRowMatf::InnerIterator it(batch.mtx, i); it; ++it) {
                phi0_i[it.col()] = 0;
            }
            phi0->push_back(std::move(phi0_i));
        }
    }

    bool theta_init = true;
    if (batch.theta.cols() != K_) {
        batch.theta = RowMajorMatrixXf::Zero(batch.n, K_);
        theta_init = false;
    }
    std::vector<bool> theta_valid(batch.n, theta_init);
    RowMajorMatrixXf theta_old = batch.theta;
    double meanchange_theta = tol + 1.0;
    double avg_iters = 0.0f;
    // RowMajorMatrixXf Xb = batch.mtx * logBeta_; // N x K
    if (memoryObserver) {
        const uint64_t live = tile_memory_bytes(static_cast<long double>(theta_old.size()) * sizeof(float) +
            static_cast<long double>(mtx_local.data().allocatedSize()) * 8 +
            (fit_background_ ? static_cast<long double>(batch.mtx.nonZeros()) * 128 : 0));
        memoryObserver(live, tile_memory_add(live, tile_memory_bytes(2.0L * batch.n * M_ * sizeof(float) +
            static_cast<long double>(batch.N) * K_ * sizeof(float))));
    }
    debug("%s: Starting EM", __func__);
    int iter = 0;
    for (; iter < max_iter; iter++) {
        SparseRowMatf ymtx = batch.psi.transpose() * (*mtx); // n x M
        std::vector<int32_t> niters(batch.n, 0);
        float nkept = 0;
        MLEStats stats;
        for (int j = 0; j < batch.n; j++) { // solve for \theta_j
            float rowsum = 0.0;
            size_t nnz = ymtx.row(j).nonZeros();
            Document y;
            y.ids.reserve(nnz);
            y.cnts.reserve(nnz);
            for (SparseRowMatf::InnerIterator it(ymtx, j); it; ++it) {
                if (it.value() <= 0.f) {
                    continue;
                }
                y.ids.push_back(it.col());
                y.cnts.push_back(it.value());
                rowsum += it.value();
            }
            if (rowsum <= min_ct_) {
                batch.theta.row(j).setZero();
                theta_valid[j] = false;
                continue;
            }
            nkept += 1;
            double c = rowsum / size_factor_;
            VectorXd b; // K
            if (theta_valid[j]) {
                b = batch.theta.row(j).transpose().cast<double>();
            }
            if (exact_) {
                pois_log1p_mle_exact(beta_, y, c, mle_opts_, b, stats);
            } else {
                pois_log1p_mle(beta_, y, c, mle_opts_, b, stats);
            }
            niters[j] = stats.optim.niters;
            batch.theta.row(j) = b.transpose().cast<float>();
            if (batch.theta.row(j).minCoeff() > 1e-8)
                theta_valid[j] = true;
        }
        MatrixXf loglam = (((beta_f_ * batch.theta.transpose()).array().exp() - 1.0)).max(1e-12).log(); // M x n

        RowMajorMatrixXf theta_norm = rowNormalize(batch.theta);
        if (memoryObserver && iter < 2) {
            const uint64_t live = tile_memory_bytes(static_cast<long double>(theta_old.size() + loglam.size() + theta_norm.size()) * sizeof(float) +
                static_cast<long double>(ymtx.data().allocatedSize() + mtx_local.data().allocatedSize()) * 8 +
                (fit_background_ ? static_cast<long double>(batch.mtx.nonZeros()) * 128 : 0));
            memoryObserver(live, tile_memory_add(live, tile_memory_bytes(static_cast<long double>(batch.N) * K_ * sizeof(float))));
        }
        auto updateRow = [&](int i) {
            for (SparseRowMatf::InnerIterator it1(batch.psi, i), it2(batch.wij, i); it1 && it2; ++it1, ++it2) {
                int j = it1.col();
                it1.valueRef() = mtx->row(i).dot(loglam.col(j)) + it2.value();
                // if (!theta_valid[j]) {
                //     it1.valueRef() = -std::numeric_limits<float>::infinity();
                //     continue;
                // }
                // it1.valueRef() = Xb.row(i).dot(theta_norm.row(j)); //+ it2.value();
            }
        };
        if (parallelRows && batch.N >= 1024) tbb::parallel_for(0, batch.N, updateRow);
        else for (int i = 0; i < batch.N; ++i) updateRow(i);

        int32_t total_iters = std::accumulate(niters.begin(), niters.end(), 0);
        avg_iters = static_cast<double>(total_iters) / nkept;
        int32_t nskip = (int32_t) (batch.n - nkept);
        debug("%s: Completed %d-th EM iteration with %d anchors (skipped %d), average %.1f iterations per optim", __func__, iter, batch.n, nskip, avg_iters);

        // rowSoftmaxInPlace(batch.psi);
        expitAndRowNormalize(batch.psi);

        if (fit_background_) {
            double x1 = 0., xtot = 0.;
            loglam = loglam.array().exp();
            for (int i = 0; i < batch.N; ++i) {
                for (SparseRowMatf::InnerIterator it1(mtx_local, i), it2(batch.mtx, i); it1 && it2; ++it1, ++it2) {
                    int m = it1.col();
                    float p1 = 0.;
                    for (SparseRowMatf::InnerIterator it(batch.psi, i); it; ++it) {
                        int j = it.col();
                        p1 += it.value() * loglam(m, j) / size_factor_;
                    }
                    p1 = (1.0f - pi_) * p1;
                    float p0 = pi_ * beta0_(m);
                    p1 = (p0 + p1 > 0) ? p1 / (p0 + p1) : 1.0f;
                    it1.valueRef() = it2.value() * p1;
                    xtot += it2.value();
                    x1 += it1.value();
                    (*phi0)[i][m] = 1.0f - p1;
                }
            }
            double f0 = 1. - x1 / xtot;
            notice("%s: Average background fraction = %.4f", __func__, f0);
        }

        if (theta_init) {
            meanchange_theta = mean_max_row_change(theta_old, batch.theta);
        } else {
            theta_init = true;
        }
        if (meanchange_theta < tol && iter > 0) {
            iter += 1;
            break;
        }
        theta_old = batch.theta;
        debug("%s: EM iter %d, mean max change in theta: %.4e", __func__, iter, meanchange_theta);
    }
    stats.niter = iter;
    stats.last_avg_internal_niters = avg_iters;
    stats.last_change = meanchange_theta;
    rowNormalizeInPlace(batch.theta);
    batch.phi = batch.psi * batch.theta; // N x K
    debug("%s: Finished EM", __func__);

}

template<typename T>
Tiles2NMF<T>::Tiles2NMF(int nThreads, double supportRadius, double paddingRadius,
        const std::string& outPref, const std::string& tmpDir,
        PixelEM& empois, TileReader& tileReader, lineParserUnival& lineParser, const MinibatchIoConfig& ioConfig,
        unsigned int seed, double c, double h, double res, int32_t topk,
        int32_t verbose, int32_t debug,
        double hexSize, int32_t nMoves, bool useMemoryBuffer)
    : Tiles2MinibatchBase<T>(nThreads, paddingRadius, tileReader, outPref, &lineParser, ioConfig, &tmpDir, res, debug, useMemoryBuffer), supportRadius_(supportRadius),
        empois_(empois), lineParser_(lineParser),
        hexGrid_(hexSize), bccGrid_(hexSize), nMoves_(nMoves),
        seed_(seed), anchorMinCount_(c), verbose_(verbose)
{
    topk_ = topk;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        assert(tileReader.getCoordType() == CoordType::FLOAT && "Template type does not match TileReader coordinate type");
    } else if constexpr (std::is_same_v<T, int32_t>) {
        assert(tileReader.getCoordType() == CoordType::INTEGER && "Template type does not match TileReader coordinate type");
    } else {
        error("%s: Unsupported coordinate type", __func__);
    }
    M_ = empois_.get_M();
    K_ = empois_.get_K();
    if (M_ <= 0 || K_ <= 0)
        error("%s: Invalid beta dimensions (%d x %d)", __func__, M_, K_);
    if (h <= 0 || h >= 1)
        error("%s: invalid parameter (%.2f) for anchor distance weighting", __func__, h);
    distNu_ = std::log(0.5) / std::log(h);

    if (lineParser_.isFeatureDict) {
        if (static_cast<int32_t>(lineParser_.featureDict.size()) != M_) {
            error("%s: feature dictionary size mismatch (%zu vs %d)",
                  __func__, lineParser_.featureDict.size(), M_);
        }
        featureNames.resize(M_);
        for (const auto& entry : lineParser_.featureDict) {
            featureNames[entry.second] = entry.first;
        }
    } else if (lineParser_.weighted) {
        if (static_cast<int32_t>(lineParser_.weights.size()) != M_) {
            error("%s: feature weight size mismatch (%zu vs %d)",
                  __func__, lineParser_.weights.size(), M_);
        }
    }

    if (featureNames.empty()) {
        featureNames.resize(M_);
        for (int32_t i = 0; i < M_; ++i) {
            featureNames[i] = std::to_string(i);
        }
    }

    notice("Initialized Tiles2NMF");
}

template<typename T>
double Tiles2NMF<T>::makeMinibatch(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch) {
    double avgDegree = 0.0;
    if (Base::coordDim_ == MinibatchCoordDim::Dim3) {
        avgDegree = Base::buildMinibatchCore3D(
            tileData, anchors, minibatch,
            Base::useThin3DAnchors_ ? nullptr : &bccGrid_,
            supportRadius_, distNu_);
    } else {
        avgDegree = Base::buildMinibatchCore(
            tileData, anchors, minibatch,
            supportRadius_, distNu_);
    }
    if (avgDegree <= 0.0) {
        return avgDegree;
    }

    for (int i = 0; i < minibatch.wij.outerSize(); ++i) {
        for (typename SparseRowMatf::InnerIterator it(minibatch.wij, i); it; ++it) {
            it.valueRef() = log(it.value());
        }
    }

    return avgDegree;
}

template<typename T>
int32_t Tiles2NMF<T>::initAnchors(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch) {
    anchors.clear();
    if (Base::coordDim_ == MinibatchCoordDim::Dim3) {
        if (Base::useThin3DAnchors_) {
            std::vector<SparseObs> documents;
            Base::buildAnchorsThin3D(tileData, anchors, documents, hexGrid_, nMoves_,
                anchorMinCount_, supportRadius_, distNu_);
            minibatch.n = anchors.size();
            return anchors.size();
        }
        std::map<typename Base::AnchorKey3D, float> gridPts;
        Base::forEachAnchorCandidate3D(tileData, bccGrid_, [&](uint32_t, float ct, const typename Base::AnchorKey3D& key) {
            gridPts[key] += ct;
        });
        for (auto& kv : gridPts) {
            if (kv.second < anchorMinCount_) {
                continue;
            }
            float x, y, z;
            Base::anchorKeyToCoord3D(x, y, z, kv.first, bccGrid_);
            anchors.emplace_back(x, y, z);
        }
        minibatch.n = anchors.size();
        return anchors.size();
    }
    std::map<typename Base::AnchorKey2D, float> gridPts;
    Base::forEachAnchorCandidate2D(tileData, hexGrid_, nMoves_, [&](uint32_t, float ct, const typename Base::AnchorKey2D& key) {
        gridPts[key] += ct;
    });
    for (auto& kv : gridPts) {
        if (kv.second < anchorMinCount_) {
            continue;
        }
        float x, y;
        Base::anchorKeyToCoord2D(x, y, kv.first, hexGrid_, nMoves_);
        anchors.emplace_back(x, y);
    }
    minibatch.n = anchors.size();
    return anchors.size();
}

template<typename T>
void Tiles2NMF<T>::processTile(TileData<T>& tileData, int threadId, int ticket, vec2f_t* anchorPtr) {
    (void)anchorPtr;
    if (tileData.emptyInput()) {
        return;
    }
    std::vector<AnchorPoint> anchors;
    Minibatch minibatch;
    int32_t nAnchors = initAnchors(tileData, anchors, minibatch);
    debug("%s: Thread %d (ticket %d) initialized %d anchors", __func__, threadId, ticket, nAnchors);
    if (nAnchors <= 0) {
        return;
    }
    Base::observeJobMemory(threadId, tileData, &minibatch, &anchors);
    double avgDegree = makeMinibatch(tileData, anchors, minibatch);
    Base::observeJobMemory(threadId, tileData, &minibatch, &anchors);
    const size_t nPixels = (Base::coordDim_ == MinibatchCoordDim::Dim3)
        ? tileData.coords3d.size() : tileData.coords.size();
    debug("%s: Thread %d (ticket %d) made minibatch with %zu pixels and average degree %.2f",
        __func__, threadId, ticket, nPixels, avgDegree);
    if (nPixels < 10) {
        return;
    }
    PixelEM::EMstats stats;
    // store background probability (per pixel per feature)
    std::vector<std::unordered_map<uint32_t, float>> phi0;
    empois_.run_em(minibatch, stats, -1, -1, &phi0,
                   Base::activeJobs_.load(std::memory_order_relaxed) < Base::nThreads, Base::inferenceMemoryObserver(threadId));
    debug("%s: Thread %d (ticket %d) finished EM", __func__, threadId, ticket);

    Base::observeJobMemory(threadId, tileData, &minibatch, &anchors);
    MatrixXf topVals;
    MatrixXi topIds;
    findTopK(topVals, topIds, minibatch.phi, topk_);
    ResultBuf result = Base::formatPixelResult(tileData, topVals, topIds, ticket, &phi0);
    Base::submitPixelResult(std::move(result), threadId);
    if (Base::outputAnchor_) {
        MatrixXf anchorTopVals;
        MatrixXi anchorTopIds;
        findTopK(anchorTopVals, anchorTopIds, minibatch.theta, topk_);
        auto anchorResult = Base::formatAnchorResult(
            anchors, anchorTopVals, anchorTopIds, ticket,
            tileData.xmin, tileData.xmax, tileData.ymin, tileData.ymax);
        Base::submitAnchorResult(std::move(anchorResult), threadId);
    }

    notice("Thread %d (ticket %d) fit minibatch with %d anchors, %zu pixels, average degree %.2f, and output %zu internal pixels in %d iterations. Final mean max change in theta: %.1e (final averaged inner iterations %.1f)",
        threadId, ticket, nAnchors, nPixels, avgDegree, result.size(), stats.niter, stats.last_change, stats.last_avg_internal_niters);

}

// explicit instantiations
template class Tiles2NMF<int32_t>;
template class Tiles2NMF<float>;

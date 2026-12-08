#include "tiles2slda.hpp"
#include <algorithm>
#include <limits>

namespace {
constexpr double outputTieRatio = 0.25;
}

template<typename T>
Tiles2SLDA<T>::Tiles2SLDA(int nThreads, double supportRadius, double paddingRadius,
        const std::string& outPref, const std::string& tmpDir,
        LatentDirichletAllocation& lda,
        TileReader& tileReader, lineParserUnival& lineParser,
        const MinibatchIoConfig& ioConfig,
        unsigned int seed,
        double c, double h, double res, int32_t N, int32_t k,
        int32_t verbose, int32_t debug,
        double hexSize, int32_t nMoves, bool useMemoryBuffer)
    : Tiles2MinibatchBase<T>(nThreads, paddingRadius, tileReader, outPref, &lineParser, ioConfig, &tmpDir, res, debug, useMemoryBuffer),
      supportRadius_(supportRadius), lda_(lda), lineParser_(lineParser), hexGrid_(hexSize), bccGrid_(hexSize), nMoves_(nMoves), anchorMinCount_(c)
{
    topk_ = k;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        assert(tileReader.getCoordType() == CoordType::FLOAT && "Template type does not match with TileReader coordinate type");
    } else if constexpr (std::is_same_v<T, int32_t>) {
        assert(tileReader.getCoordType() == CoordType::INTEGER && "Template type does not match with TileReader coordinate type");
    } else {
        error("%s: Unsupported coordinate type", __func__);
    }
    M_ = lda_.get_n_features();
    if (lineParser_.isFeatureDict) {
        assert((M_ == lineParser_.featureDict.size()) && "Feature number does not match");
        featureNames.resize(M_);
        for (const auto& entry : lineParser_.featureDict) {
            featureNames[entry.second] = entry.first;
        }
    } else if (lineParser_.weighted) {
        assert(M_ == lineParser_.weights.size() && "Feature number does not match");
    }
    lda_.set_nthreads(0); // tile arena limits both tile and within-tile work
    lda_.set_deterministic_rng(true);
    K_ = lda_.get_n_topics();
    if (h <= 0 || h >= 1)
        error("%s: invalid parameter (%.2f) for anchor distance weighting", __func__, h);
    distNu_ = std::log(0.5) / std::log(h);
    if (N <= 0) {
        N = lda_.get_N_global() * 100;
    }
    pseudobulk_ = MatrixXf::Zero(M_, K_);
    ownedBackground_ = VectorXf::Zero(M_);
    confusion_ = RowMajorMatrixXf::Zero(K_, K_);
    VectorXf alpha = VectorXf::Constant(K_, 0.1/K_);
    slda_.init(K_, M_, N, seed, &alpha);
    // slda_.set_heuristic_final_hardcall();
    slda_.init_global_parameter(lda_.get_model());
    slda_.verbose_ = verbose;
    slda_.debug_ = debug;
    if (featureNames.size() == 0) {
        featureNames.resize(M_);
        for (int32_t i = 0; i < M_; ++i) {
            featureNames[i] = std::to_string(i);
        }
    }

    if (debug_ > 0) {
        std::cout << "Check model initialization\n" << std::fixed << std::setprecision(4);
        const auto& lambda = slda_.get_lambda();
        const auto& Elog_beta = slda_.get_Elog_beta(); // M x K
        for (int32_t i = 0; i < std::min(3, K_) ; ++i) {
            std::cout << "\tLambda " << i << ": ";
            for (int32_t j = 0; j < std::min(5, M_); ++j) {
                std::cout << lambda(j, i) << " ";
            }
            std::cout << "\n\tElog_beta: ";
            for (int32_t j = 0; j < std::min(5, M_); ++j) {
                std::cout << Elog_beta(j, i) << " ";
            }
            std::cout << "\n";
        }
    }

    notice("Initialized Tiles2Minibatch");
}

template<typename T>
void Tiles2SLDA<T>::setProfileEStep() {
    if (fitBackground_ && !Base::usesFeatureSpecificMode())
        error("--profile-e-step is unsupported for sparse background SLDA");
    profileStream_.open(outPref + ".estep_profile.tsv");
    if (!profileStream_) error("Cannot open E-step profile for %s", outPref.c_str());
    profileStream_ << "phase\tsource\tticket\tobservations\tanchors\tfeatures\ttopics\titerations\tparallel_rows\ttotal_ms"
        "\tsetup_ms\ttheta_ms\tphi_update_ms\tphi_normalize_ms\tpsi_update_ms\tpsi_normalize_ms"
        "\tgamma_ms\tbackground_ms\tconvergence_ms\tsufficient_stats_ms\tother_ms\tpostprocess_ms\tcompact_rows\tcompact_entries"
        "\tindexed_row_sweeps\tfirst_anchor_rows\tsecond_anchor_rows\tretry_extra_candidates\tfull_score_rows\tphi_index_probe_ms\tphi_indexed_ms\n";
    profileEStep_ = true;
}

template<typename T>
void Tiles2SLDA<T>::setSpatialPriorV1(bool enabled) {
    spatialPriorV1_ = enabled;
    slda_.set_spatial_prior_v1(enabled);
}

template<typename T>
void Tiles2SLDA<T>::setDocAlphaFrac(double f) {
    if (!(f > 0)) error("%s: --doc-alpha-frac must be positive", __func__);
    if (Base::coordDim_ == MinibatchCoordDim::Dim3) error("%s: --doc-alpha-frac supports 2D input only", __func__);
    std::vector<TileKey> tiles; Base::tileReader.getTileList(tiles);
    const double tileArea = static_cast<double>(Base::tileSize) * static_cast<double>(Base::tileSize);
    std::vector<std::pair<double, double>> dens; // (records per unit area, records)
    double total = 0;
    for (const auto& t : tiles) {
        const double n = static_cast<double>(Base::tileReader.getTileRecordCount(t));
        if (n <= 0) continue;
        dens.emplace_back(n / tileArea, n);
        total += n;
    }
    if (dens.empty() || !(tileArea > 0)) error("%s: no records in the index", __func__);
    std::sort(dens.begin(), dens.end());
    double cum = 0, density = dens.back().first;
    for (const auto& d : dens) { cum += d.second; if (cum >= 0.5 * total) { density = d.first; break; } }
    const double hexArea = 1.5 * std::sqrt(3.0) * hexGrid_.size * hexGrid_.size; // side length -> area
    const double anchorArea = hexArea / (static_cast<double>(nMoves_) * nMoves_);
    const double mass = density * anchorArea;
    const double total_s = f * mass;
    slda_.set_alpha_override(static_cast<float>(total_s / K_));
    notice("Anchor prior: symmetric Dirichlet, total pseudocount %.4g = %.3g x typical mass per anchor %.4g (density %.4g records per unit area, %.4g area per anchor; %.4g per factor)",
        total_s, f, mass, density, anchorArea, total_s / K_);
}

template<typename T>
void Tiles2SLDA<T>::initAnchorGamma(Minibatch& minibatch) {
    RowMajorMatrixXf counts;
    if (anchorInitPosterior_) {  // gamma holds expected counts: keep them, normalize for the prior below
        counts = minibatch.gamma;
        for (int i = 0; i < minibatch.gamma.rows(); ++i) {
            const float sum = minibatch.gamma.row(i).sum();
            if (sum > 0) minibatch.gamma.row(i) /= sum;
            else minibatch.gamma.row(i).setConstant(1.0f / K_);
        }
    }
    const float lower = 0.2f / static_cast<float>(K_);
    const float upper = 1.0f - lower;
    for (int i = 0; i < minibatch.gamma.rows(); ++i) {
        for (int k = 0; k < minibatch.gamma.cols(); ++k) {
            minibatch.gamma(i, k) = std::clamp(minibatch.gamma(i, k), lower, upper);
        }
        float sum = minibatch.gamma.row(i).sum();
        if (sum > 0) {
            minibatch.gamma.row(i) /= sum;
        }
    }

    if (anchorInitPosterior_) {  // prior: clipped proportions (total 1); start: LDA posterior
        minibatch.alpha = std::move(minibatch.gamma);
        const float a0 = static_cast<float>(std::max(0.0, lda_.get_doc_topic_prior()));
        minibatch.gamma = counts.array() + a0;
    }

    // for (int i = 0; i < minibatch.gamma.rows(); ++i) {
    //     float sum = minibatch.gamma.row(i).sum();
    //     if (sum > 0) {
    //         minibatch.gamma.row(i) /= sum / K_;
    //     }
    // }
}

template<typename T>
void Tiles2SLDA<T>::set_background_prior(VectorXf& eta0, double a0, double b0, bool outputExpand) {
    if (eta0.size() != M_) {
        error("%s: size of background prior (%d) does not match feature number (%d)", __func__, (int32_t)eta0.size(), M_);
    }
    if (Base::usesFeatureSpecificMode() && outputExpand) {
        error("%s: feature-row modes do not support expanded background output", __func__);
    }
    slda_.set_background_prior(eta0, a0, b0);
    fitBackground_ = true;
    if (Base::usesFeatureSpecificMode()) {
        Base::outputBackgroundProbDense_ = false;
        Base::outputBackgroundProbExpand_ = false;
    } else {
        Base::outputBackgroundProbDense_ = !outputExpand;
        Base::outputBackgroundProbExpand_ = outputExpand;
    }
    Base::configureOutputMode();
}

template<typename T>
void Tiles2SLDA<T>::set_background_prior(std::string& bgModelFile, double a0, double b0, bool outputExpand) {
    VectorXf eta0 = VectorXf::Zero(M_);
    std::ifstream fin(bgModelFile);
    if (!fin.is_open()) {
        error("%s: cannot open background model file %s", __func__, bgModelFile.c_str());
    }
    std::string line;
    std::vector<std::string> tokens;
    while (std::getline(fin, line)) {
        if (line.empty() || line[0] == '#') continue;
        split(tokens, "\t ", line, 3, true, true, true);
        if (tokens.size() < 2) continue;
        std::string& feature = tokens[0];
        auto it = lineParser_.featureDict.find(feature);
        if (it == lineParser_.featureDict.end()) {
            continue;
        }
        if (!str2float(tokens[1], eta0(it->second))) {
            error("%s: invalid value for feature %s in background model file (%s)", __func__, feature.c_str(), line.c_str());
        }
    }
    fin.close();
    if (Base::usesFeatureSpecificMode() && outputExpand) {
        error("%s: feature-row modes do not support expanded background output", __func__);
    }
    slda_.set_background_prior(eta0, a0, b0);
    fitBackground_ = true;
    if (Base::usesFeatureSpecificMode()) {
        Base::outputBackgroundProbDense_ = false;
        Base::outputBackgroundProbExpand_ = false;
    } else {
        Base::outputBackgroundProbDense_ = !outputExpand;
        Base::outputBackgroundProbExpand_ = outputExpand;
    }
    Base::configureOutputMode();
}

template<typename T>
int32_t Tiles2SLDA<T>::initAnchors(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch, uint64_t stream, LatentDirichletAllocation* lda) {
    std::vector<SparseObs> documents;
    if (Base::coordDim_ == MinibatchCoordDim::Dim3 && Base::useThin3DAnchors_) {
        Base::buildAnchorsThin3D(tileData, anchors, documents, hexGrid_, nMoves_, anchorMinCount_, supportRadius_, distNu_);
    } else if (Base::coordDim_ == MinibatchCoordDim::Dim3) {
        Base::buildAnchors3D(tileData, anchors, documents, bccGrid_, anchorMinCount_);
    } else {
        Base::buildAnchors(tileData, anchors, documents, hexGrid_, nMoves_, anchorMinCount_);
    }
    if (documents.empty()) {
        return 0;
    }

    minibatch.gamma = (lda ? *lda : lda_).transform(documents, stream, anchorInitPosterior_).template cast<float>();
    initAnchorGamma(minibatch);
    minibatch.n = documents.size();
    return anchors.size();
}

template<typename T>
double Tiles2SLDA<T>::makeMinibatch(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch) {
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

    if (minibatch.storageMode == Minibatch::StorageMode::GenericSparse) {
        for (int i = 0; i < minibatch.wij.outerSize(); ++i) {
            for (typename SparseMatrix<float, Eigen::RowMajor>::InnerIterator it(minibatch.wij, i); it; ++it) {
                it.valueRef() = spatialPriorV1_
                    ? std::log(std::max(it.value(), std::numeric_limits<float>::min()))
                    : logit(it.value());
            }
        }
    } else if (minibatch.storageMode == Minibatch::StorageMode::SingleMolecule) {
        for (float& val : minibatch.wijVal) {
            val = spatialPriorV1_
                ? std::log(std::max(val, std::numeric_limits<float>::min()))
                : logit(val);
        }
    }

    return avgDegree;
}

template<typename T>
int32_t Tiles2SLDA<T>::initAnchorsHybrid(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch, uint64_t stream, const vec2f_t* fixedAnchors, LatentDirichletAllocation* lda) {
    if (Base::coordDim_ == MinibatchCoordDim::Dim3) {
        if (fixedAnchors && !fixedAnchors->empty()) {
            warning("%s: fixed anchors are ignored in 3D mode", __func__);
        }
        return initAnchors(tileData, anchors, minibatch, stream, lda);
    }
    if ((fixedAnchors == nullptr) || fixedAnchors->empty()) {
        return initAnchors(tileData, anchors, minibatch, stream, lda);
    }
    anchors.clear();
    for (const auto& pt : *fixedAnchors) {
        anchors.emplace_back(pt[0], pt[1]);
    }
    size_t nFixed = anchors.size();
    if (nFixed == 0) {
        return initAnchors(tileData, anchors, minibatch, stream, lda);
    }

    // 1 Initialize hexagonal lattice
    vec2f_t lattice;
    double gridDist = hexGrid_.size/nMoves_;
    double buff = gridDist / 4.;
    hex_grid_cart<float>(lattice, tileData.xmin + buff, tileData.xmax - buff, tileData.ymin + buff, tileData.ymax - buff, gridDist);
    // 2 Remove lattice points too close to any fixed anchors
    KDTreeVectorOfVectorsAdaptor<vec2f_t, float> reftree(2, *fixedAnchors, 10);
    float l2radius = gridDist * gridDist / 4.;
    int32_t nRemoved = 0;
    for (const auto& pt : lattice) {
        std::vector<size_t> ret_indexes(1);
        std::vector<float> out_dists_sqr(1);
        nanoflann::KNNResultSet<float> resultSet(1);
        resultSet.init(&ret_indexes[0], &out_dists_sqr[0]);
        reftree.index->findNeighbors(resultSet, pt.data());
        if (out_dists_sqr[0] < l2radius) {
            nRemoved++;
            continue;
        }
        anchors.emplace_back(pt[0], pt[1]);
    }
    size_t nAnchors = anchors.size();
    notice("Initialized %zu fixed anchors and %zu-%d lattice points", nFixed, nAnchors, nRemoved);

    std::vector<std::unordered_map<uint32_t, float>> docAgg;

    // 3 Iterative refinement (weighted Lloyd's / K-means)
    for (int32_t t = 0; t < nLloydIter_; ++t) {
        // Build a k-d tree on the current anchor positions
        PointCloud<float> pc;
        pc.pts = anchors;
        kd_tree_f2_t kdtree(2, pc, {10});
        docAgg.assign(nAnchors, std::unordered_map<uint32_t, float>());
        std::vector<AnchorPoint> newAnchorCoords(nAnchors, AnchorPoint(0.f, 0.f, 0.f));
        std::vector<float> totalCounts(nAnchors, 0.0f);
        // E-Step: Assign each data point to its closest anchor
        auto assign_pt = [&](float x, float y, uint32_t idx, float ct) {
            float query_pt[2] = {x, y};
            // Find the single nearest anchor (k=1 search is fast)
            size_t ret_index;
            float out_dist_sqr;
            nanoflann::KNNResultSet<float> resultSet(1);
            resultSet.init(&ret_index, &out_dist_sqr);
            kdtree.findNeighbors(resultSet, query_pt);
            // Aggregate data and coordinates to the assigned anchor
            docAgg[ret_index][idx] += ct;
            newAnchorCoords[ret_index].x += x * ct;
            newAnchorCoords[ret_index].y += y * ct;
            totalCounts[ret_index] += ct;
        };
        if (useExtended_) {
            for (const auto& rec : tileData.extended2D().extPts) {
                assign_pt(static_cast<float>(rec.recBase.x), static_cast<float>(rec.recBase.y),
                    rec.recBase.idx, static_cast<float>(rec.recBase.ct));
            }
        } else if (Base::isSingleMoleculeMode()) {
            const auto& smInput = tileData.singleMolecule2D();
            for (size_t i = 0; i < smInput.coordsFloat.size(); ++i) {
                const auto& coord = smInput.coordsFloat[i];
                assign_pt(coord.first, coord.second, smInput.featureIdx[i], smInput.obsWeight[i]);
            }
        } else {
            for (const auto& rec : tileData.standard2D().pts) {
                assign_pt(static_cast<float>(rec.x), static_cast<float>(rec.y),
                    rec.idx, static_cast<float>(rec.ct));
            }
        }
        // M-Step: Recalculate centroids for non-fixed anchors
        for (size_t i = nFixed; i < nAnchors; ++i) {
            if (totalCounts[i] > 0) {
                anchors[i].x = newAnchorCoords[i].x / totalCounts[i];
                anchors[i].y = newAnchorCoords[i].y / totalCounts[i];
            }
        }
    }

    // 4 Aggregate pixels and initialize anchors
    std::vector<Document> docs;
    std::vector<AnchorPoint> finalAnchors;
    for (int32_t j = 0; j < nAnchors; ++j) {
        if (docAgg[j].empty()) continue;
        float sum = std::accumulate(docAgg[j].begin(), docAgg[j].end(), 0.0,
                                    [](float a, const auto& b) { return a + b.second; });
        if (sum < anchorMinCount_) continue;
        finalAnchors.push_back(anchors[j]);
        Document doc;
        if (lineParser_.weighted) {
            for (const auto& item : docAgg[j]) {
                doc.ids.push_back(item.first);
                doc.cnts.push_back(item.second * lineParser_.weights[item.first]);
            }
        } else {
            for (const auto& item : docAgg[j]) {
                doc.ids.push_back(item.first);
                doc.cnts.push_back(item.second);
            }
        }
        docs.push_back(std::move(doc));
    }
    if (docs.empty()) return 0;

    anchors = std::move(finalAnchors);
    minibatch.gamma = (lda ? *lda : lda_).transform(docs, stream, anchorInitPosterior_).template cast<float>();
    initAnchorGamma(minibatch);
    minibatch.n = docs.size();
    minibatch.M = M_;
    return anchors.size();
}

template<typename T>
void Tiles2SLDA<T>::processTile(TileData<T> &tileData, int threadId, int ticket, vec2f_t* anchorPtr) {
    const uint64_t stream = static_cast<uint64_t>(static_cast<uint32_t>(ticket));
    OnlineSLDA* S = &slda_;
    uint64_t usedVersion = 0;
    const bool onlineMainTile = online_ &&
        Base::workerOutputContext_[static_cast<size_t>(threadId)].kind == Base::OutputSourceKind::MainTile;
    if (online_) S = onlineWorkerModel(threadId, usedVersion);
    S->set_thread_rng_stream(stream);
    if (tileData.emptyInput()) {
        return;
    }
    std::vector<AnchorPoint> anchors;
    Minibatch minibatch;
    int32_t nAnchors = initAnchorsHybrid(tileData, anchors, minibatch, stream, anchorPtr,
        online_ ? online_->workerLda[static_cast<size_t>(threadId)].get() : nullptr);

    if (nAnchors == 0) {
        return;
    }
    const size_t nObsInput = (Base::coordDim_ == MinibatchCoordDim::Dim3)
        ? (Base::isSingleMoleculeMode() ? tileData.singleMolecule3D().coords3dFloat.size() : (Base::useExtended_ ? tileData.extended3D().extPts3d.size() : tileData.standard3D().pts3d.size()))
        : (Base::isSingleMoleculeMode() ? tileData.singleMolecule2D().coordsFloat.size() : (Base::useExtended_ ? tileData.extended2D().extPts.size() : tileData.standard2D().pts.size()));
    Base::observeJobMemory(threadId, tileData, &minibatch, &anchors);
    double avgDegree = makeMinibatch(tileData, anchors, minibatch);
    Base::observeJobMemory(threadId, tileData, &minibatch, &anchors);
    const size_t nPixels = (Base::coordDim_ == MinibatchCoordDim::Dim3)
        ? (Base::isSingleMoleculeMode() ? tileData.singleMolecule3D().coords3dFloat.size() : tileData.coords3d.size())
        : (Base::isSingleMoleculeMode() ? tileData.singleMolecule2D().coordsFloat.size() : tileData.coords.size());
    const size_t nObs = nObsInput;
    if (debug_) {
        std::cout << "Thread " << threadId << " made minibatch with " << nPixels
                  << " pixels and average degree " << avgDegree << ". ";
        int32_t nnz = (minibatch.storageMode == Minibatch::StorageMode::SingleMolecule)
            ? static_cast<int32_t>(minibatch.edgeAnchorIdx.size())
            : minibatch.wij.nonZeros();
        std::cout << nnz << " " << (float) nnz / minibatch.n << std::endl << std::flush;
        std::vector<float> colsums(minibatch.n, 0.0f);
        if (minibatch.storageMode == Minibatch::StorageMode::SingleMolecule) {
            for (int32_t i = 0; i < minibatch.N; ++i) {
                for (uint32_t e = minibatch.rowOffsets[i]; e < minibatch.rowOffsets[i + 1]; ++e) {
                    colsums[minibatch.edgeAnchorIdx[e]] += minibatch.psiVal[e];
                }
            }
        } else {
            for (int i = 0; i < minibatch.wij.outerSize(); ++i) {
                for (typename SparseMatrix<float, Eigen::RowMajor>::InnerIterator it(minibatch.wij, i); it; ++it) {
                    colsums[it.col()] += it.value();
                }
            }
        }
        std::cout << "  " << std::accumulate(colsums.begin(), colsums.end(), 0.0f) / minibatch.n << " " << std::max_element(colsums.begin(), colsums.end())[0] << std::endl << std::flush;
    }
    if (nPixels < 10) {
        return;
    }
    int32_t n_iter = 0;
    double delta = 0.0;
    float f0;
    // store background probability (per pixel per feature)
    std::vector<std::unordered_map<uint32_t, float>> phi0;
    std::vector<std::unordered_map<uint32_t, float>>* phi0_ptr = nullptr;
    const bool parallelRows = minibatch.N >= 1024 &&
        Base::activeJobs_.load(std::memory_order_relaxed) < Base::nThreads;
    EStepProfile profile;
    EStepProfile* profilePtr = profileEStep_ ? &profile : nullptr;
    if (profilePtr) profile.begin();
    if (fitBackground_) {
        f0 = slda_.do_e_step(minibatch, nullptr, &phi0, &n_iter, &delta,
                             parallelRows, profilePtr, Base::inferenceMemoryObserver(threadId));
        phi0_ptr = &phi0;
    } else {
        f0 = S->do_e_step(minibatch, nullptr, nullptr, &n_iter, &delta,
                             parallelRows, profilePtr, Base::inferenceMemoryObserver(threadId));
    }
    Base::observeJobMemory(threadId, tileData, &minibatch, &anchors);
    const double estepTotalMs = profilePtr ? profile.total() : 0.0;
    const auto postStart = profilePtr ? EStepProfile::Clock::now() : EStepProfile::Clock::time_point{};
    RowMajorMatrixXf localPseudobulk = RowMajorMatrixXf::Zero(M_, K_);
    VectorXf localBackground = VectorXf::Zero(M_);
    std::vector<uint8_t> internalRows(static_cast<size_t>(minibatch.N), 0);
    for (int32_t original : tileData.idxinternal) {
        const int32_t row = tileData.orgpts2pixel[original];
        if (row < 0) continue; // no inferred row, so no output
        internalRows[row] = 1;
        uint32_t feature;
        float count;
        if (Base::isSingleMoleculeMode()) {
            // The input arrays were compacted while constructing the minibatch.
            feature = minibatch.featureIdx[row];
            count = minibatch.featureWeight[row];
        } else if (Base::coordDim_ == MinibatchCoordDim::Dim3) {
            const auto& rec = useExtended_ ? tileData.extended3D().extPts3d[original].recBase
                                           : tileData.standard3D().pts3d[original];
            feature = rec.idx;
            count = static_cast<float>(rec.ct);
        } else {
            const auto& rec = useExtended_ ? tileData.extended2D().extPts[original].recBase
                                           : tileData.standard2D().pts[original];
            feature = rec.idx;
            count = static_cast<float>(rec.ct);
        }
        if (!Base::isSingleMoleculeMode() && lineParser_.weighted)
            count *= static_cast<float>(lineParser_.weights[feature]);
        float background = 0.0f;
        if (fitBackground_) background = phi0[row].at(feature);
        addTopicRow(localPseudobulk.row(feature), count * (1.0f - background), minibatch.phi.row(row), minibatch.support(row));
        if (fitBackground_) localBackground(feature) += count * background;
    }
    if (Base::warmupActive_) {  // warm-up pass: update the model only, no output or global statistics
        if (onlineMainTile) onlineAccumulate(localPseudobulk, threadId, ticket, usedVersion);
        return;
    }
    RowMajorMatrixXf local_cmtx = RowMajorMatrixXf::Zero(K_, K_);
    auto addConfusion = [&](RowMajorMatrixXf& part, int row) {
        const auto* support = minibatch.support(row);
        const auto phi = minibatch.phi.row(row);
        if (!support || !support->size) {
            part.noalias() += phi.transpose() * phi;
            return;
        }
        for (int j = 0; j < support->size; ++j) {
            const int k = support->ids[j];
            addTopicRow(part.row(k), phi[k], phi, support);
        }
    };
    const int confusionShards = Base::usesFeatureSpecificMode() && parallelRows
        ? std::min(static_cast<int>(tbb::this_task_arena::max_concurrency()), minibatch.N / 4096) : 0;
    if (confusionShards >= 2) {
        std::vector<RowMajorMatrixXf> parts(static_cast<size_t>(confusionShards));
        tbb::parallel_for(0, confusionShards, [&](int shard) {
            auto& part = parts[shard];
            part = RowMajorMatrixXf::Zero(K_, K_);
            const int first = static_cast<int>(static_cast<int64_t>(minibatch.N) * shard / confusionShards);
            const int last = static_cast<int>(static_cast<int64_t>(minibatch.N) * (shard + 1) / confusionShards);
            for (int row = first; row < last; ++row) {
                if (internalRows[row])
                    addConfusion(part, row);
            }
        });
        for (const auto& part : parts) local_cmtx += part;
    } else {
        for (int32_t row = 0; row < minibatch.N; ++row) {
            if (internalRows[row])
                addConfusion(local_cmtx, row);
        }
    }
    {
        std::lock_guard<std::mutex> lock(pseudobulkMutex_);
        pseudobulk_ += localPseudobulk;
        ownedBackground_ += localBackground;
        confusion_ += local_cmtx;
        // if (debug_) {
        //     std::cout << "Thread " << threadId << " updated pseudobulk.\n";
        //     std::cout << "    Current sums: ";
        //     auto colsums = pseudobulk_.colwise().sum();
        //     for (int32_t i = 0; i < K_; ++i) {
        //         std::cout << colsums(i) << " ";
        //     }
        //     std::cout << std::endl << std::flush;
        // }
    }
    if (onlineMainTile) onlineAccumulate(localPseudobulk, threadId, ticket, usedVersion);

    MatrixXf topVals;
    MatrixXi topIds;
    findTopK(topVals, topIds, minibatch.phi, topk_, outputTieRatio);
    ResultBuf result = Base::formatPixelResult(tileData, topVals, topIds, ticket, phi0_ptr);
    Base::submitPixelResult(std::move(result), threadId);
    if (profilePtr) {
        const double totalMs = estepTotalMs;
        const auto& ctx = Base::workerOutputContext_[static_cast<size_t>(threadId)];
        std::lock_guard<std::mutex> lock(profileMutex_);
        profileStream_ << (ctx.kind == Base::OutputSourceKind::MainTile ? "tile" : "boundary") << '\t';
        if (ctx.kind == Base::OutputSourceKind::MainTile)
            profileStream_ << ctx.tile.row << ',' << ctx.tile.col;
        else
            profileStream_ << static_cast<int32_t>(ctx.boundaryKey);
        profileStream_ << '\t' << ticket << '\t' << minibatch.N << '\t' << minibatch.n
            << '\t' << M_ << '\t' << K_ << '\t' << n_iter << '\t' << parallelRows
            << '\t' << totalMs;
        for (int stage = 0; stage < EStepProfile::PhiIndexProbe; ++stage)
            profileStream_ << '\t' << profile.ms[stage];
        int64_t compactRows = 0, compactEntries = 0;
        for (const auto& support : minibatch.topicSupports) {
            compactRows += support.size > 0;
            compactEntries += support.size;
        }
        profileStream_ << '\t' << std::chrono::duration<double, std::milli>(
            EStepProfile::Clock::now() - postStart).count() << '\t' << compactRows << '\t' << compactEntries << '\t' << profile.indexedRows << '\t' << profile.indexedRows - profile.retriedRows
            << '\t' << profile.retriedRows << '\t' << profile.retryCandidates << '\t' << profile.fullScoredRows
            << '\t' << profile.ms[EStepProfile::PhiIndexProbe] << '\t' << profile.ms[EStepProfile::PhiIndexed] << '\n' << std::flush;
    }
    if (Base::outputAnchor_) {
        MatrixXf prob = rowNormalize(minibatch.gamma);
        MatrixXf anchorTopVals;
        MatrixXi anchorTopIds;
        findTopK(anchorTopVals, anchorTopIds, prob, topk_, outputTieRatio);
        auto anchorResult = Base::formatAnchorResult(
            anchors, anchorTopVals, anchorTopIds, ticket,
            tileData.xmin, tileData.xmax, tileData.ymin, tileData.ymax);
        Base::submitAnchorResult(std::move(anchorResult), threadId);
    }

    char buf[256];
    int l = snprintf(buf, sizeof(buf),
        "Thread %d (ticket %d) fit minibatch with %d anchors, %zu pixels (%zu input records), average degree %.2f.\n    Output %zu internal pixels after %d iterations. Final mean max change in phi: %.1e",
        threadId, ticket, nAnchors, nPixels, nObs, avgDegree, result.size(), n_iter, delta);
    if (fitBackground_) {
        l += snprintf(buf + l, sizeof(buf) - l, " (%.3f background)", f0);
    }
    notice("%s", buf);
}

template<typename T>
void Tiles2SLDA<T>::postRun() {
    writeGlobalMatrixToTsv();
    if (online_) writeOnlineModel();
}

template<typename T>
void Tiles2SLDA<T>::writeGlobalMatrixToTsv() {
    std::string outFile = outPref + ".pseudobulk.tsv";
    std::ofstream oss(outFile, std::ios::out);
    if (!oss) error("Error opening pseudobulk output file: %s", outFile.c_str());
    oss << "Feature";
    if (fitBackground_) {oss << "\tBackground";}
    const VectorXf& bgProb = ownedBackground_;
    const auto factorNames = lda_.get_topic_names();
    for (int32_t i = 0; i < K_; ++i) oss << "\t" << factorNames[i];
    oss << "\n" << std::setprecision(probDigits) << std::fixed;
    for (int32_t i = 0; i < M_; ++i) {
        oss << featureNames[i];
        if (fitBackground_) {oss << "\t" << bgProb(i);}
        for (int32_t j = 0; j < K_; ++j) oss << "\t" << pseudobulk_(i, j);
        oss << "\n";
    }
    oss.close();
    notice("Wrote pseudobulk matrix to %s", outFile.c_str());

    outFile = outPref + ".confusion.tsv";
    write_matrix_to_file(outFile, confusion_, probDigits, true, factorNames, "K", &factorNames);
    notice("Wrote confusion matrix to %s", outFile.c_str());

    try {
        Eigen::MatrixXd B = pseudobulk_.template cast<double>(); // M x K
        Eigen::VectorXd colsums = B.colwise().sum();
        if (colsums.maxCoeff() < 1) {
            return;
        }
        colNormalizeInPlace(B);
        colsums = colsums.array() + 1e-6;
        Eigen::VectorXd w = colsums.array().sqrt();
        w = w.array() / w.sum() * K_;
        RowMajorMatrixXd C = confusion_.cast<double>();
        rowNormalizeInPlace(C);
        NonnegRidgeResult denoise = solve_nonneg_weighted_ridge(C, B, w);
        for (int32_t k = 0; k < K_; ++k) {
            denoise.A.col(k) *= colsums(k);
        }
        outFile = outPref + ".denoised_pseudobulk.tsv";
        write_matrix_to_file(outFile, denoise.A, probDigits, true, featureNames, "Feature", &factorNames);
    } catch (const std::exception& e) {
        warning("Error during non-negative weighted ridge regression: %s", e.what());
        return;
    }
}

#include "tiles2slda_online.cpp"

// explicit instantiations
template class Tiles2SLDA<int32_t>;
template class Tiles2SLDA<float>;

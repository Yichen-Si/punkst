// Exploratory online model update for Tiles2SLDA (included by tiles2slda.cpp)
#include "tiles2slda.hpp"
#include <algorithm>
#include <iomanip>
#include <limits>
#include <random>

namespace {
// Exact-mode spill files: rows, ncols (int64), column ids (int32), values (float, column-major)
void writeOnlineTileStats(const std::string& file, const std::vector<int32_t>& cols, const Eigen::MatrixXf& vals) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    const int64_t rows = vals.rows(), n = static_cast<int64_t>(cols.size());
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(cols.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
    out.write(reinterpret_cast<const char*>(vals.data()), static_cast<std::streamsize>(rows * n * sizeof(float)));
    if (!out) error("Cannot write online tile statistics to %s", file.c_str());
}
void readOnlineTileStats(const std::string& file, std::vector<int32_t>& cols, Eigen::MatrixXf& vals) {
    std::ifstream in(file, std::ios::binary);
    int64_t rows = 0, n = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (!in || rows < 0 || n < 0) error("Cannot read online tile statistics from %s", file.c_str());
    cols.resize(static_cast<size_t>(n));
    vals.resize(rows, n);
    in.read(reinterpret_cast<char*>(cols.data()), static_cast<std::streamsize>(n * sizeof(int32_t)));
    in.read(reinterpret_cast<char*>(vals.data()), static_cast<std::streamsize>(rows * n * sizeof(float)));
    if (!in) error("Cannot read online tile statistics from %s", file.c_str());
}
} // namespace

template<typename T>
void Tiles2SLDA<T>::enableOnlineUpdate(double priorScale, double minFactorCount, int passes, bool batch,
    double totalCount, uint64_t seed, double exactRamGb) {
    if (fitBackground_) error("%s: online model update does not support background mode", __func__);
    if (!(priorScale > 0 || (priorScale == 0 && batch)))
        error("%s: --online-prior-scale must be positive (0 is allowed only with --online-batch)", __func__);
    if (passes < 1) error("%s: online model update needs at least one pass", __func__);
    if (!(minFactorCount >= 0)) error("%s: --online-min-factor-count must be non-negative", __func__);
    auto o = std::make_unique<OnlineState>();
    o->batch = batch;
    o->minCount = minFactorCount;
    o->seed = seed;
    Base::warmupPasses_ = passes - 1;
    std::vector<TileKey> tiles;
    Base::tileReader.getTileList(tiles);
    double nRecords = 0;
    for (const auto& t : tiles) nRecords += static_cast<double>(Base::tileReader.getTileRecordCount(t));
    if (totalCount > 0) {
        o->N = totalCount;
        notice("Online model update: molecule total %.6g (given; %.0f records in the index)", o->N, nRecords);
    } else {  // N = records in the index (one molecule per record unless records carry counts)
        o->N = nRecords;
        notice("Online model update: molecule total N = %.0f records in the index", o->N);
    }
    if (!(o->N > 0)) error("%s: no molecules found in the input", __func__);
    // Rescale the input model: total exactly priorScale x N, factor shares unchanged.
    // (With prior scale 0, batch only, the model keeps magnitude N and the prior is empty.)
    const Eigen::MatrixXd lamIn = slda_.get_lambda().cast<double>(); // M x K
    const double sumIn = lamIn.sum();
    if (!(sumIn > 0)) error("%s: the input model is empty", __func__);
    const double magnitude = (priorScale > 0 ? priorScale : 1.0) * o->N;
    o->prior = lamIn * (priorScale * o->N / sumIn);
    const RowMajorMatrixXf lam0 = (lamIn * (magnitude / sumIn)).cast<float>();
    o->totals = lam0.cast<double>().colwise().sum();
    slda_.init_global_parameter(lam0);
    o->acc = Eigen::MatrixXd::Zero(M_, K_);
    o->accMass = Eigen::RowVectorXd::Zero(K_);
    if (batch) o->passAcc = Eigen::MatrixXd::Zero(M_, K_);
    o->lambda = std::make_shared<const RowMajorMatrixXf>(lam0);
    const size_t slots = static_cast<size_t>(std::max(1, Base::nThreads));
    o->workerSlda.resize(slots);
    o->workerLda.resize(slots);
    o->workerVersion.assign(slots, std::numeric_limits<uint64_t>::max());
    const std::string logFile = outPref + ".online_updates.tsv";
    o->log.open(logFile);
    if (!o->log) error("%s: cannot write %s", __func__, logFile.c_str());
    o->log << "finish_order\tpass\tphase\tticket\ttile_row\ttile_col\tmodel_version_used\tmodel_version_after\ttile_mass\tn_gated\trho_max\tstore\n";
    if (exactRamGb > 0 && !batch && passes >= 2) {
        if (!Base::tmpDir.enabled) error("%s: exact replacement needs a temporary directory", __func__);
        o->exact = true;
        o->exactBudget = static_cast<uint64_t>(exactRamGb * 1e9);
        for (const auto& t : tiles) o->tileStats.emplace(t, typename OnlineState::TileSlot{});
        const double fullGb = static_cast<double>(tiles.size()) * M_ * K_ * sizeof(float) / 1e9;
        notice("Online model update: exact replacement of revisited tiles; per-tile statistics up to %.3g GB if no factor is gated, at most %.3g GB kept in memory, the rest in %s",
            fullGb, exactRamGb, Base::tmpDir.path.string().c_str());
    }
    // per slot: OnlineSLDA lambda/Elog_beta (float) + LDA components/kernel and a transposed copy (double)
    const double workerGb = static_cast<double>(slots) * M_ * K_ * (2 * sizeof(float) + 3 * sizeof(double)) / 1e9;
    notice("Online model update (%s): %zu main tiles in random order, %d pass(es) (%d without output), input model rescaled from total %.6g to %.6g (prior scale %.3g x N), per-factor gate %.3g molecules; per-worker model copies up to %.2f GB, outside the --max-ram-gb estimates",
        batch ? "batch, updated at the end of each pass" : "asynchronous, updated after each main tile",
        tiles.size(), passes, passes - 1, sumIn, lam0.cast<double>().sum(), priorScale, minFactorCount, workerGb);
    online_ = std::move(o);
}

template<typename T>
void Tiles2SLDA<T>::reorderTiles(std::vector<TileKey>& tiles, int pass) {
    if (!online_) return;
    std::mt19937_64 rng(::splitmix64(online_->seed ^ ::splitmix64(static_cast<uint64_t>(pass) + 1)));
    std::shuffle(tiles.begin(), tiles.end(), rng);
}

template<typename T>
OnlineSLDA* Tiles2SLDA<T>::onlineWorkerModel(int threadId, uint64_t& usedVersion) {
    auto& o = *online_;
    const size_t slot = static_cast<size_t>(threadId);
    auto& w = o.workerSlda[slot];
    if (!w) w = slda_.clone_for_worker();
    if (o.workerVersion[slot] != o.version.load(std::memory_order_acquire)) {
        // take the most recent published model at tile start
        std::shared_ptr<const RowMajorMatrixXf> lam;
        uint64_t v;
        {
            std::lock_guard<std::mutex> lock(o.mutex);
            lam = o.lambda;
            v = o.version.load(std::memory_order_acquire);
        }
        w->init_global_parameter(*lam);
        RowMajorMatrixXd betaT = lam->transpose().template cast<double>(); // K x M
        auto& L = o.workerLda[slot];
        if (!L) L = lda_.transform_copy(betaT);
        else L->set_model_from_matrix(betaT);
        o.workerVersion[slot] = v;
    }
    usedVersion = o.workerVersion[slot];
    return w.get();
}

template<typename T>
std::shared_ptr<RowMajorMatrixXf> Tiles2SLDA<T>::onlineModel() const {
    const auto& o = *online_;
    auto next = std::make_shared<RowMajorMatrixXf>(M_, K_);
    for (int k = 0; k < K_; ++k) {  // profile_k ∝ prior_k + data_k; factor totals fixed to the input model
        const Eigen::VectorXd col = o.prior.col(k) + o.acc.col(k);
        const double s = col.sum();
        if (s > 0) next->col(k) = (col * (o.totals(k) / s)).template cast<float>();
        else next->col(k) = o.lambda->col(k); // no prior and no data: keep the published column
    }
    return next;
}

template<typename T>
uint64_t Tiles2SLDA<T>::onlinePublish() {
    online_->lambda = onlineModel();
    return online_->version.fetch_add(1, std::memory_order_acq_rel) + 1;
}

template<typename T>
typename Tiles2SLDA<T>::OnlineState::TileStats Tiles2SLDA<T>::onlineExchangeTileStats(
    const TileKey& tile, typename OnlineState::TileStats next, const char*& where) {
    auto& o = *online_;
    auto it = o.tileStats.find(tile);
    if (it == o.tileStats.end()) error("%s: tile (%d, %d) is not in the tile list", __func__, tile.row, tile.col);
    auto& slot = it->second;
    typename OnlineState::TileStats prev;
    if (slot.present) {  // take the previous statistics out of the slot
        if (slot.onDisk) {
            readOnlineTileStats(slot.file, prev.cols, prev.vals);
            o.exactDiskTiles.fetch_sub(1, std::memory_order_relaxed);
            o.exactDiskBytes.fetch_sub(prev.bytes(), std::memory_order_relaxed);
        } else {
            o.exactMemBytes.fetch_sub(slot.mem.bytes(), std::memory_order_relaxed);
            prev = std::move(slot.mem);
            slot.mem = typename OnlineState::TileStats{};
        }
    }
    // keep the new statistics in memory while within the budget, otherwise in a temporary file
    const uint64_t bytes = next.bytes();
    uint64_t used = o.exactMemBytes.load(std::memory_order_relaxed);
    bool inMemory = false;
    while (used + bytes <= o.exactBudget) {
        if (o.exactMemBytes.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed)) { inMemory = true; break; }
    }
    slot.present = true;
    slot.onDisk = !inMemory;
    if (inMemory) {
        slot.mem = std::move(next);
        where = "mem";
    } else {
        if (slot.file.empty())
            slot.file = (Base::tmpDir.path / ("online_tile_" + std::to_string(tile.row) + "_" + std::to_string(tile.col) + ".bin")).string();
        writeOnlineTileStats(slot.file, next.cols, next.vals);
        o.exactDiskTiles.fetch_add(1, std::memory_order_relaxed);
        o.exactDiskBytes.fetch_add(bytes, std::memory_order_relaxed);
        where = "disk";
    }
    return prev;
}

template<typename T>
void Tiles2SLDA<T>::onlineAccumulate(const RowMajorMatrixXf& localPseudobulk, int threadId, int ticket, uint64_t usedVersion) {
    auto& o = *online_;
    const auto& ctx = Base::workerOutputContext_[static_cast<size_t>(threadId)];
    const Eigen::RowVectorXd mass = localPseudobulk.template cast<double>().colwise().sum();
    // mass gate: a factor learns only from tiles where it has enough molecules
    std::vector<int32_t> kept;
    for (int k = 0; k < K_; ++k) if (mass(k) >= o.minCount) kept.push_back(k);
    const int nGated = K_ - static_cast<int>(kept.size());
    // exact mode: swap this tile's statistics in the store (outside the lock; the slot is ours)
    typename OnlineState::TileStats prev;
    const char* where = "-";
    if (o.exact) {
        typename OnlineState::TileStats next;
        next.cols = kept;
        next.vals.resize(M_, static_cast<Eigen::Index>(kept.size()));
        for (size_t j = 0; j < kept.size(); ++j) next.vals.col(j) = localPseudobulk.col(kept[j]);
        prev = onlineExchangeTileStats(ctx.tile, std::move(next), where);
    }
    std::lock_guard<std::mutex> lock(o.mutex);
    double rhoMax = 0;
    if (o.batch) {
        for (int k : kept) o.passAcc.col(k) += localPseudobulk.col(k).template cast<double>();
    } else if (o.exact) {
        // incremental EM: a revisited tile's previous statistics are replaced exactly
        for (size_t j = 0; j < prev.cols.size(); ++j) {
            const int k = prev.cols[j];
            const Eigen::VectorXd old = prev.vals.col(j).template cast<double>();
            const double oldMass = old.sum();
            if (o.accMass(k) > 0) rhoMax = std::max(rhoMax, oldMass / o.accMass(k));
            o.acc.col(k) = (o.acc.col(k) - old).cwiseMax(0.0); // clamp rounding residue
            o.accMass(k) = std::max(0.0, o.accMass(k) - oldMass);
        }
        for (int k : kept) {
            o.acc.col(k) += localPseudobulk.col(k).template cast<double>();
            o.accMass(k) += mass(k);
        }
    } else {
        for (int k : kept) {
            if (o.pass > 0 && mass(k) < o.accMass(k)) {
                // pass >= 2: the tile replaces its share of the statistics (|data_k| stays fixed);
                // its previous contribution is approximated by mass x the current average profile
                const double rho = mass(k) / o.accMass(k);
                o.acc.col(k) *= 1.0 - rho;
                o.accMass(k) *= 1.0 - rho;
                rhoMax = std::max(rhoMax, rho);
            }
            o.acc.col(k) += localPseudobulk.col(k).template cast<double>();
            o.accMass(k) += mass(k);
        }
    }
    const uint64_t after = o.batch ? o.version.load(std::memory_order_acquire) : onlinePublish();
    o.log << o.finished++ << '\t' << o.pass + 1 << '\t' << (Base::warmupActive_ ? "warmup" : "output") << '\t'
          << ticket << '\t' << ctx.tile.row << '\t' << ctx.tile.col << '\t' << usedVersion << '\t' << after << '\t'
          << mass.sum() << '\t' << nGated << '\t' << rhoMax << '\t' << where << '\n';
}

template<typename T>
void Tiles2SLDA<T>::onWarmupPassEnd(int pass) {
    if (!online_) return;
    auto& o = *online_;
    std::lock_guard<std::mutex> lock(o.mutex);  // no worker runs here
    o.pass = pass + 1;
    if (!o.batch) return;
    o.acc = o.passAcc;  // batch: this pass's statistics replace the previous pass's
    o.accMass = o.acc.colwise().sum();
    o.passAcc.setZero();
    const uint64_t v = onlinePublish();
    notice("Online model update (batch): model version %llu after pass %d", (unsigned long long)v, pass + 1);
}

template<typename T>
void Tiles2SLDA<T>::writeOnlineModel() {
    auto& o = *online_;
    std::shared_ptr<const RowMajorMatrixXf> lam;
    {
        std::lock_guard<std::mutex> lock(o.mutex);
        if (o.batch) {  // one more batch update from the output pass
            o.acc = o.passAcc;
            o.accMass = o.acc.colwise().sum();
            o.passAcc.setZero();
        }
        lam = onlineModel();
        o.log.close();
    }
    if (o.exact) {
        notice("Online model update: exact replacement kept %.3g GB of tile statistics in memory and %llu tiles (%.3g GB) in temporary files",
            o.exactMemBytes.load() / 1e9, (unsigned long long)o.exactDiskTiles.load(), o.exactDiskBytes.load() / 1e9);
        for (auto& kv : o.tileStats) if (kv.second.onDisk) std::remove(kv.second.file.c_str());
        o.tileStats.clear();
        o.exactMemBytes.store(0);
    }
    const std::string outFile = outPref + ".online_model.tsv";
    std::ofstream out(outFile);
    if (!out) error("Cannot write %s", outFile.c_str());
    const auto factorNames = lda_.get_topic_names();
    out << "Feature";
    for (int k = 0; k < K_; ++k) out << '\t' << factorNames[k];
    out << '\n' << std::setprecision(10);
    for (int i = 0; i < M_; ++i) {
        out << featureNames[i];
        for (int k = 0; k < K_; ++k) out << '\t' << (*lam)(i, k);
        out << '\n';
    }
    notice("Wrote online-updated model (%llu published versions) to %s",
        (unsigned long long)o.version.load(), outFile.c_str());
}

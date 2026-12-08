// Minibatch SLDA processor
#pragma once

#include "numerical_utils.hpp"
#include "tiles2minibatch.hpp"
#include "lda.hpp"
#include "slda.hpp"
#include <fstream>
#include <atomic>
#include <memory>
#include <map>

template<typename T>
class Tiles2SLDA : public Tiles2MinibatchBase<T> {

public:
    Tiles2SLDA(int nThreads, double supportRadius, double paddingRadius,
        const std::string& outPref, const std::string& tmpDir,
        LatentDirichletAllocation& lda,
        TileReader& tileReader, lineParserUnival& lineParser,
        const MinibatchIoConfig& ioConfig,
        unsigned int seed = std::random_device{}(),
        double c = 20, double h = 0.7, double res = 1,
        int32_t N = 0, int32_t k = 3,
        int32_t verbose = 0, int32_t debug = 0,
        double hexSize = 1.0, int32_t nMoves = 1,
        bool useMemoryBuffer = false);

    void setLloydIter(int32_t nIter) { nLloydIter_ = nIter; }
    void setSpatialPriorV1(bool enabled = true);
    // total pseudocount s spread evenly: symmetric Dirichlet(s/K) anchor prior
    // Exploratory: symmetric anchor prior with total pseudocount s = f x (typical data mass per anchor).
    // Typical mass = density x area per anchor; density = record-weighted median over tiles of
    // records / tile area (index only); area per anchor = hexagon area / nMoves^2. One value for all tiles.
    void setDocAlphaFrac(double f);
    // Exploratory: start each anchor at its LDA posterior (expected counts + LDA alpha) instead of the
    // clipped proportions normalized to 1; the default prior stays the clipped normalized proportions.
    void setAnchorInitPosterior(bool on = true) {
        if (on && fitBackground_) error("%s: not supported with a background model", __func__);
        anchorInitPosterior_ = on;
        if (on) notice("Anchor initialization: start from the LDA posterior; prior unchanged");
    }
    void setDocAlphaScale(double s) { slda_.set_alpha_override(static_cast<float>(s / K_)); notice("Anchor prior: symmetric Dirichlet, total pseudocount %.3g (%.4g per factor)", s, s / K_); }
    // Exploratory: model update during decoding (main tiles only; random tile order per pass).
    // The input model becomes a fixed prior of total exactly priorScale x N (N = records in the
    // index, or totalCount if > 0), keeping its factor shares; the published profile_k is
    // prior_k + data_k, rescaled to the input factor total. data_k never contains the prior.
    // Pass 1 sums the gated tile statistics (prior : data grows from s : 0 to about s : 1).
    // async: publish after every main tile; from pass 2 on, a tile with mass m in factor k
    //   replaces its share of the statistics: data_k <- (1 - m/|data_k|) data_k + stats_k.
    // batch: model fixed within a pass; each pass's statistics replace the previous pass's.
    // Passes before the last skip boundary jobs, temporary files and output.
    // exactRamGb > 0 (async, >= 2 passes): store each tile's statistics and replace them exactly
    // on revisit (incremental EM); keep up to exactRamGb in memory, the rest in temporary files.
    void enableOnlineUpdate(double priorScale, double minFactorCount, int passes, bool batch,
        double totalCount, uint64_t seed, double exactRamGb = 0);
    void setCompactTopics(bool indexed = false) {
        slda_.set_compact_width(topk_, indexed && Base::usesFeatureSpecificMode());
    }
    void setProfileEStep();
    void set_background_prior(VectorXf& eta0, double a0, double b0, bool outputExpand = false);
    void set_background_prior(std::string& bgModelFile, double a0, double b0, bool outputExpand = false);
    int32_t getFactorCount() const override { return K_; }
    std::string memoryDecoderMode() const override { return fitBackground_ ? "slda-background" : "slda"; }
    int memoryMatrixCopies() const override { return !fitBackground_ && Base::usesFeatureSpecificMode() ? 2 : 3; }
    uint64_t memoryAnchorEstimate(uint64_t rows) const override {
        if (Base::coordDim_ == MinibatchCoordDim::Dim3) return rows;
        const long double step = std::sqrt(3.0L) * hexGrid_.size / std::max(1, nMoves_);
        if (!(step > 0)) return rows;
        const long double width = Base::tileSize + 2 * Base::r;
        return std::min(rows, tile_memory_bytes((std::ceil(width / step) + 3) *
            (std::ceil(width / (step * 0.866025403784)) + 3)));
    }
    uint64_t memoryScratch(uint64_t rows, uint64_t anchors) const override {
        const uint64_t supports = slda_.topicScratch(rows, anchors, Base::usesFeatureSpecificMode());
        if (fitBackground_ || rows < 8192 || !anchors) return supports;
        const uint64_t per = tile_memory_bytes(static_cast<long double>(anchors) * K_ * sizeof(float));
        const uint64_t cap = Base::usesFeatureSpecificMode() ? 96u * 1024u * 1024u : 16u * 1024u * 1024u;
        const uint64_t shards = per ? std::min({static_cast<uint64_t>(Base::nThreads), rows / 4096,
            cap / per, Base::usesFeatureSpecificMode() ? UINT64_MAX : uint64_t(8)}) : 0;
        return tile_memory_add(supports, shards >= 2 ? per * shards : 0);
    }

    protected:
    using Base = Tiles2MinibatchBase<T>;
    using Base::debug_;
    using Base::lineParserPtr;
    using Base::useExtended_;
    using Base::topk_;
    using Base::M_;
    using Base::featureNames;
    using Base::probDigits;
    using Base::outPref;
    using Base::resultQueue;
    using Base::anchorQueue;
    using Base::pixelResolution_;
    using typename Base::ResultBuf;
    using vec2f_t = typename Base::vec2f_t;

    int32_t K_;
    LatentDirichletAllocation& lda_;
    OnlineSLDA slda_;
    lineParserUnival& lineParser_;
    HexGrid hexGrid_;
    const BCCGrid bccGrid_;
    int32_t nMoves_ = 1;
    double anchorMinCount_, supportRadius_, distNu_;
    double eps_;
    int32_t nLloydIter_ = 1;
    MatrixXf pseudobulk_; // M x K
    VectorXf ownedBackground_; // background counts from output-owned records
    RowMajorMatrixXf confusion_; // K x K
    std::mutex pseudobulkMutex_; // Protects pseudobulk
    bool fitBackground_ = false;
    bool spatialPriorV1_ = false;
    bool profileEStep_ = false;
    std::ofstream profileStream_;
    std::mutex profileMutex_;

    int32_t initAnchorsHybrid(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch, uint64_t stream, const vec2f_t* fixedAnchors = nullptr, LatentDirichletAllocation* lda = nullptr);
    int32_t initAnchors(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch, uint64_t stream, LatentDirichletAllocation* lda = nullptr);
    void initAnchorGamma(Minibatch& minibatch);
    bool anchorInitPosterior_ = false;
    double makeMinibatch(TileData<T>& tileData, std::vector<AnchorPoint>& anchors, Minibatch& minibatch);
    void processTile(TileData<T> &tileData, int threadId, int ticket, vec2f_t* anchorPtr) override;
    void onWarmupPassEnd(int pass) override;
    void postRun() override;

    void writeGlobalMatrixToTsv();

    // Exploratory online model update (see enableOnlineUpdate); implemented in tiles2slda_online.cpp.
    struct OnlineState {
        bool batch = false;
        double minCount = 50.0;  // per-factor mass gate for a tile
        double N = 0;            // molecule total
        uint64_t seed = 0;
        int pass = 0;            // 0-based; advanced only while no worker runs
        Eigen::MatrixXd prior;   // M x K, fixed, total priorScale x N
        Eigen::MatrixXd acc;     // M x K, data statistics only (never the prior)
        Eigen::RowVectorXd accMass; // column sums of acc
        Eigen::MatrixXd passAcc; // batch: statistics of the current pass
        Eigen::RowVectorXd totals; // published factor totals (input model, rescaled)
        std::mutex mutex;        // guards everything above plus lambda, log, finished
        std::shared_ptr<const RowMajorMatrixXf> lambda; // latest published model, M x K
        std::atomic<uint64_t> version{0};
        std::ofstream log;
        uint64_t finished = 0;
        // exact replacement (async, exactRamGb > 0): latest gated statistics of every tile.
        // Slots are created for all tiles up front; a slot is touched only by the job processing
        // that tile, so slot contents need no lock (passes are separated by barriers).
        struct TileStats {
            std::vector<int32_t> cols; // factors that passed the gate
            Eigen::MatrixXf vals;      // M x cols.size()
            uint64_t bytes() const { return static_cast<uint64_t>(vals.size()) * sizeof(float); }
        };
        struct TileSlot {
            bool present = false, onDisk = false;
            TileStats mem;
            std::string file;
        };
        bool exact = false;
        uint64_t exactBudget = 0;               // bytes of statistics kept in memory
        std::atomic<uint64_t> exactMemBytes{0};
        std::atomic<uint64_t> exactDiskTiles{0}, exactDiskBytes{0};
        std::map<TileKey, TileSlot> tileStats;
        // per worker slot: model copies used for anchor initialization and the E-step
        std::vector<std::unique_ptr<OnlineSLDA>> workerSlda;
        std::vector<std::unique_ptr<LatentDirichletAllocation>> workerLda;
        std::vector<uint64_t> workerVersion;
    };
    std::unique_ptr<OnlineState> online_;
    void reorderTiles(std::vector<TileKey>& tiles, int pass) override;
    OnlineSLDA* onlineWorkerModel(int threadId, uint64_t& usedVersion);
    void onlineAccumulate(const RowMajorMatrixXf& localPseudobulk, int threadId, int ticket, uint64_t usedVersion);
    // exact mode: swap in a tile's new statistics, returning the previous ones (empty if none)
    typename OnlineState::TileStats onlineExchangeTileStats(const TileKey& tile, typename OnlineState::TileStats next, const char*& where);
    std::shared_ptr<RowMajorMatrixXf> onlineModel() const; // caller holds online_->mutex
    uint64_t onlinePublish();                              // caller holds online_->mutex; returns the new version
    void writeOnlineModel();

};

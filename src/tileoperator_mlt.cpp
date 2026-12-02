#include "tileoperator.hpp"
#include "tileoperator_common.hpp"
#include "tile_work.hpp"
#include "json.hpp"
#include "mlt_utils.hpp"
#include "mvt_utils.hpp"
#include "pmtiles_utils.hpp"
#include "PMTiles/pmtiles.hpp"
#include "region_query.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <numeric>
#include <optional>
#include <thread>
#include <unordered_set>
#include <sys/stat.h>
#include <unistd.h>

namespace {

using tileoperator_detail::merge::build_merge_column_names;
using tileoperator_detail::merge::check_k2keep;
using tileoperator_detail::feature::build_feature_index_map;
using tileoperator_detail::feature::build_feature_remap_plan;
using tileoperator_detail::feature::FeatureRemapPlan;

struct ExtColumnPlan {
    size_t tokenIndex = 0;
    std::string name;
    pm_vector::ScalarType type = pm_vector::ScalarType::INT_32;
    bool nullable = false;
    std::string nullToken;
};

struct ExtColumnValue {
    bool present = true;
    int32_t intValue = 0;
    float floatValue = 0.0f;
    std::string stringValue = "";
};

struct AnnotatePackagingConfig {
    bool haveGeneBins = false;
    GeneBinInfo geneBins;
    std::vector<std::string> packagingFeatureNames;
    std::unordered_map<std::string, uint32_t> packagingFeatureIndex;
    pm_vector::GlobalStringDictionary featureDictionary;
};

struct AnnotateQueryPlan {
    std::vector<ExtColumnPlan> extColumns;
    pm_vector::FeatureTableSchema schema;
    float resXY = 0.001f;
    float resZ = 0.001f;
    uint32_t ntok = 0;
};

struct ParsedQueryCoord {
    float x = 0.0f;
    float y = 0.0f;
    int32_t ix = 0;
    int32_t iy = 0;
    int32_t countValue = 0;
};

const std::vector<ExtColumnPlan> kNoExtColumnPlans;

std::vector<pm_vector::PropertyColumn> make_extra_property_columns(
    const std::vector<ExtColumnPlan>& extColumns) {
    std::vector<pm_vector::PropertyColumn> out;
    out.reserve(extColumns.size());
    for (const auto& ext : extColumns) {
        out.emplace_back(ext.type, ext.nullable);
    }
    return out;
}

struct AccumTileData {
    bool hasZ = false;
    std::vector<int32_t> localX;
    std::vector<int32_t> localY;
    std::vector<uint32_t> featureCodes;
    std::vector<int32_t> countValues;
    std::vector<float> zValues;
    // Entries with present = false still have placeholder values
    std::vector<std::vector<int32_t>> kValues; // [k][row]
    std::vector<std::vector<bool>> kPresent;
    std::vector<std::vector<float>> pValues;
    std::vector<std::vector<bool>> pPresent;
    std::vector<pm_vector::PropertyColumn> extraColumns;

    AccumTileData() = default;
    AccumTileData(size_t kCount, bool withZ,
        const std::vector<ExtColumnPlan>& extColumnPlans = {})
        : hasZ(withZ),
          kValues(kCount),
          kPresent(kCount),
          pValues(kCount),
          pPresent(kCount),
          extraColumns(make_extra_property_columns(extColumnPlans)) {}

    size_t size() const {
        return localX.size();
    }

    void reserve(size_t rows) {
        localX.reserve(rows);
        localY.reserve(rows);
        featureCodes.reserve(rows);
        countValues.reserve(rows);
        if (hasZ) zValues.reserve(rows);
        for (size_t k = 0; k < kValues.size(); ++k) {
            kValues[k].reserve(rows);
            pValues[k].reserve(rows);
            kPresent[k].reserve(rows);
            pPresent[k].reserve(rows);
        }
        for (auto& col : extraColumns) {
            if (col.nullable) col.present.reserve(rows);
            if (col.type == pm_vector::ScalarType::INT_32) col.intValues.reserve(rows);
            else if (col.type == pm_vector::ScalarType::FLOAT) col.floatValues.reserve(rows);
            else if (col.type == pm_vector::ScalarType::STRING) col.stringValues.reserve(rows);
        }
    }

    void append(int32_t x, int32_t y, uint32_t featureCode, float z,
        int32_t countValue,
        const std::vector<int32_t>& ks, const std::vector<float>& ps,
        double encodeProbMin, double encodeProbEps,
        const std::vector<uint32_t>& probBlockSizes = {},
        const std::vector<ExtColumnValue>* extValues = nullptr) {
        if (ks.size() != kValues.size() || ps.size() != pValues.size()) {
            error("%s: top-k payload length mismatch", __func__);
        }
        if ((extValues == nullptr) != extraColumns.empty()) {
            error("%s: extra-column payload mismatch", __func__);
        }
        if (extValues != nullptr && extValues->size() != extraColumns.size()) {
            error("%s: extra-column payload length mismatch", __func__);
        }
        localX.push_back(x);
        localY.push_back(y);
        featureCodes.push_back(featureCode);
        countValues.push_back(countValue);
        if (hasZ) {
            zValues.push_back(z);
        }
        std::vector<uint32_t> defaultBlockSizes;
        const std::vector<uint32_t>* blockSizes = &probBlockSizes;
        if (blockSizes->empty()) {
            defaultBlockSizes.push_back(static_cast<uint32_t>(kValues.size()));
            blockSizes = &defaultBlockSizes;
        }
        size_t totalBlockK = 0;
        for (uint32_t blockK : *blockSizes) {
            if (blockK == 0) {
                error("%s: probability block sizes must be positive", __func__);
            }
            totalBlockK += blockK;
        }
        if (totalBlockK != kValues.size()) {
            error("%s: probability block size sum mismatch", __func__);
        }

        size_t blockIdx = 0;
        size_t blockOffset = 0;
        size_t blockLocalIdx = 0;
        bool pruneTail = false;
        for (size_t i = 0; i < kValues.size(); ++i) {
            if (i >= blockOffset + (*blockSizes)[blockIdx]) {
                blockOffset += (*blockSizes)[blockIdx];
                ++blockIdx;
                blockLocalIdx = 0;
                pruneTail = false;
            }
            bool kPresentValue = ks[i] >= 0;
            bool pPresentValue = kPresentValue;
            if (kPresentValue) {
                if (blockLocalIdx == 0 && encodeProbEps > 0.0 &&
                    static_cast<double>(ps[i]) > (1.0 - encodeProbEps)) {
                    pPresentValue = false;
                }
                if (blockLocalIdx > 0 && encodeProbMin >= 0.0 &&
                    (pruneTail || static_cast<double>(ps[i]) < encodeProbMin)) {
                    kPresentValue = false;
                    pPresentValue = false;
                    pruneTail = true;
                }
                kValues[i].push_back(ks[i]);
                pValues[i].push_back(ps[i]);
            } else {
                kValues[i].push_back(-1);
                pValues[i].push_back(0.0f);
            }
            kPresent[i].push_back(kPresentValue);
            pPresent[i].push_back(pPresentValue);
            ++blockLocalIdx;
        }
        if (extValues != nullptr) {
            for (size_t i = 0; i < extraColumns.size(); ++i) {
                auto& col = extraColumns[i];
                const auto& value = (*extValues)[i];
                if (col.nullable || !col.present.empty()) {
                    col.present.push_back(value.present);
                }
                switch (col.type) {
                case pm_vector::ScalarType::INT_32:
                    col.intValues.push_back(value.intValue);
                    break;
                case pm_vector::ScalarType::FLOAT:
                    col.floatValues.push_back(value.floatValue);
                    break;
                case pm_vector::ScalarType::STRING:
                    col.stringValues.push_back(value.stringValue);
                    break;
                default:
                    error("%s: unsupported extra-column type", __func__);
                }
            }
        }
    }

    // All fragments have already been decoded against this accumulator's
    // schema. Each task owns its destination vectors, including packed bits.
    void appendFragments(AccumTileData* fragments, size_t count, bool parallel) {
        const auto append = [](auto& dst, auto& src) {
            dst.insert(dst.end(), src.begin(), src.end());
        };
        const size_t factorStart = hasZ ? 5 : 4;
        const size_t extraStart = factorStart + kValues.size();
        const size_t groups = extraStart + extraColumns.size();
        const auto appendGroup = [&](size_t group) {
            for (size_t i = 0; i < count; ++i) {
                auto& other = fragments[i];
                switch (group) {
                case 0: append(localX, other.localX); break;
                case 1: append(localY, other.localY); break;
                case 2: append(featureCodes, other.featureCodes); break;
                case 3: append(countValues, other.countValues); break;
                default:
                    if (group < factorStart) {
                        append(zValues, other.zValues);
                    } else if (group < extraStart) {
                        const size_t k = group - factorStart;
                        append(kValues[k], other.kValues[k]);
                        append(kPresent[k], other.kPresent[k]);
                        append(pValues[k], other.pValues[k]);
                        append(pPresent[k], other.pPresent[k]);
                    } else {
                        const size_t col = group - extraStart;
                        auto& dst = extraColumns[col];
                        auto& src = other.extraColumns[col];
                        append(dst.present, src.present);
                        append(dst.intValues, src.intValues);
                        append(dst.floatValues, src.floatValues);
                        dst.stringValues.insert(dst.stringValues.end(),
                            std::make_move_iterator(src.stringValues.begin()),
                            std::make_move_iterator(src.stringValues.end()));
                    }
                }
            }
        };
        if (parallel) {
            tbb::parallel_for(size_t{0}, groups, appendGroup);
        } else {
            for (size_t group = 0; group < groups; ++group) appendGroup(group);
        }
    }
};

struct GeoTileRect {
    double xmin = 0.0;
    double ymin = 0.0;
    double xmax = 0.0;
    double ymax = 0.0;
};

struct ExportRegionFilter {
    bool hasRect = false;
    Rectangle<float> rect;
    bool hasPolygon = false;
    PreparedRegionMask2D polygon;
    bool hasZRange = false;
    double zmin = std::numeric_limits<double>::quiet_NaN();
    double zmax = std::numeric_limits<double>::quiet_NaN();
};

struct BinTileKey {
    int32_t binId = -1;
    TileKey tile{};

    bool operator==(const BinTileKey& other) const {
        return binId == other.binId && tile == other.tile;
    }

    bool operator<(const BinTileKey& other) const {
        if (binId != other.binId) {
            return binId < other.binId;
        }
        return tile < other.tile;
    }
};

struct SpillFragment {
    BinTileKey key;
    size_t shard = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t rows = 0;
};

struct SpillFragmentLess {
    bool operator()(const SpillFragment& lhs, const SpillFragment& rhs) const {
        return std::tie(lhs.key, lhs.shard, lhs.offset) < std::tie(rhs.key, rhs.shard, rhs.offset);
    }
};

struct PointEncodeJob {
    BinTileKey key;
    uint64_t first = 0;
    uint64_t fragments = 0;
    uint64_t bytes = 0;
    uint64_t rows = 0;

    bool large() const { return rows >= 65536 || bytes >= (16 << 20); }

    uint64_t peakBytes() const {
        return tile_memory_bytes(6.0L * bytes + 128.0L * rows + 8192);
    }
};

struct PointEncodeJobCostOrder {
    bool operator()(const PointEncodeJob& lhs, const PointEncodeJob& rhs) const {
        const uint64_t lhsPeak = lhs.peakBytes();
        const uint64_t rhsPeak = rhs.peakBytes();
        return lhsPeak != rhsPeak ? lhsPeak > rhsPeak : lhs.first < rhs.first;
    }
};

class PointEncodeQueue {
public:
    PointEncodeQueue(const std::vector<PointEncodeJob>& jobs, std::ifstream& input, size_t limit)
        : jobs_(jobs), input_(input), limit_(limit) {}

    void refill() {
        while (!exhausted_ && ready.size() < limit_) {
            PointEncodeJob job;
            if (input_.is_open()) {
                exhausted_ = !read_fixed_record(input_, job);
            } else {
                exhausted_ = next_ == jobs_.size();
                if (!exhausted_) job = jobs_[next_++];
            }
            if (!exhausted_) ready.push_back(job);
        }
    }

    PointEncodeJob take(size_t index) {
        const auto job = ready[index];
        ready.erase(ready.begin() + index);
        return job;
    }

    std::deque<PointEncodeJob> ready;

private:
    const std::vector<PointEncodeJob>& jobs_;
    std::ifstream& input_;
    size_t limit_;
    size_t next_ = 0;
    bool exhausted_ = false;
};

struct PointEncodeWork {
    PointEncodeJob job;
    uint64_t assemblyAllowance;
};

template<class Encode>
double run_point_encode_jobs(TileWorkScheduler& scheduler, size_t jobCount, uint64_t waveAllowance,
    PointEncodeQueue& large, PointEncodeQueue& small, Encode encode) {
    if (!jobCount) return 0;
    const size_t slots = scheduler.slots();
    const bool capped = scheduler.budget() != 0;
    using Admission = TileWorkScheduler::Admission<PointEncodeWork>;
    size_t activeLarge = 0;
    size_t smallBypasses = 0;
    bool drainForLarge = false;
    return scheduler.runSelected(std::min(jobCount, slots), "PMTiles encode", [&] {
        large.refill();
        small.refill();
        return large.ready.empty() && small.ready.empty();
    }, [&](auto fits, bool idle, uint64_t) -> std::optional<Admission> {
        if (!large.ready.empty()) {
            const auto& head = large.ready.front();
            const uint64_t peak = capped ? head.peakBytes() : 0;
            const uint64_t extra = slots > 1 && head.fragments > 1 ? waveAllowance : 0;
            const uint64_t withExtra = tile_memory_add(peak, extra);
            const bool parallelAssembly = extra && fits(withExtra);
            if (parallelAssembly || fits(peak) || idle) {
                auto job = large.take(0);
                ++activeLarge;
                drainForLarge = false;
                return Admission{{job, parallelAssembly ? extra : 0},
                    parallelAssembly ? withExtra : peak, job.first};
            }
            // Once a large job releases its reservation, stop backfilling
            // until the next large job can use the freed space.
            if (activeLarge == 0 || drainForLarge) return std::nullopt;
        }
        const size_t candidates = std::min(small.ready.size(),
            smallBypasses >= slots ? size_t{1} : small.ready.size());
        for (size_t i = 0; i < candidates; ++i) {
            const uint64_t peak = capped ? small.ready[i].peakBytes() : 0;
            if (fits(peak) || idle) {
                auto job = small.take(i);
                smallBypasses = i ? smallBypasses + 1 : 0;
                return Admission{{job, 0}, peak, job.first};
            }
        }
        return std::nullopt;
    }, [&](const PointEncodeWork& work, size_t) {
        encode(work.job, work.assemblyAllowance);
    }, [&](const PointEncodeWork& work) {
        if (work.job.large()) {
            --activeLarge;
            drainForLarge = true;
        }
    });
}

struct PointArchiveRef {
    int32_t binId = -1;
    pm_core::StoredTilePayloadRef payload;
};

struct PointArchiveRefLess {
    bool operator()(const PointArchiveRef& lhs, const PointArchiveRef& rhs) const {
        return std::tie(lhs.binId, lhs.payload.tileId) < std::tie(rhs.binId, rhs.payload.tileId);
    }
};

struct PmtilesSpillShard {
    int fd = -1;
    uint64_t offset = 0;
    std::vector<SpillFragment> fragments;
    std::mutex mutex;
    ~PmtilesSpillShard() { if (fd >= 0) ::close(fd); }
};

struct PointPmtilesResult {
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::unique_ptr<ScopedTempDir> scratch;
    std::string blobFile;
    std::map<int32_t, std::vector<pm_core::StoredTilePayloadRef>> archives;
    std::filesystem::path archiveRefsFile;
    size_t archiveCount = 1;
    uint64_t ramTarget = 0;
    uint64_t totalRecordCount = 0;
    std::map<int32_t, uint64_t> binRecordCounts;
    double geoMinX = std::numeric_limits<double>::infinity();
    double geoMinY = std::numeric_limits<double>::infinity();
    double geoMaxX = -std::numeric_limits<double>::infinity();
    double geoMaxY = -std::numeric_limits<double>::infinity();
    std::unordered_set<std::string> missingPackagingFeatures;
    std::unordered_set<std::string> missingBinFeatures;
};

struct ExportParsedKPCol {
    bool ok = false;
    bool isK = false;
    uint32_t idx = 0;
    std::string prefix;
};

struct ExportColumnPlan {
    size_t schemaIndex = 0;
    bool isZ = false;
    bool isK = false;
    bool isP = false;
    uint32_t kpIdx = 0;
    size_t pairedSchemaIndex = std::numeric_limits<size_t>::max();
};

struct ExportTextTile {
    IndexEntryF entry;
    std::string text;

    ExportTextTile() = default;
    ExportTextTile(int32_t row, int32_t col) : entry(row, col) {
        entry.n = 0;
        entry.st = 0;
        entry.ed = 0;
        entry.resetBounds();
    }
};

template<typename T>
void reorder_vector(std::vector<T>& values, const std::vector<size_t>& order) {
    std::vector<T> reordered;
    reordered.reserve(values.size());
    for (size_t idx : order) {
        reordered.push_back(std::move(values[idx]));
    }
    values.swap(reordered);
}

template<typename T>
void reorder_optional_vector(std::vector<T>& values, const std::vector<size_t>& order,
    const char* fieldName) {
    if (values.empty()) {
        return;
    }
    if (values.size() != order.size()) {
        error("%s: optional column '%s' has %zu values for %zu rows",
            __func__, fieldName, values.size(), order.size());
    }
    reorder_vector(values, order);
}

void sort_tile_rows(AccumTileData& out) {
    std::vector<size_t> order(out.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
        if (out.localY[lhs] != out.localY[rhs]) {
            return out.localY[lhs] < out.localY[rhs];
        }
        if (out.localX[lhs] != out.localX[rhs]) {
            return out.localX[lhs] < out.localX[rhs];
        }
        return out.featureCodes[lhs] < out.featureCodes[rhs];
    });

    reorder_vector(out.localX, order);
    reorder_vector(out.localY, order);
    reorder_vector(out.featureCodes, order);
    reorder_vector(out.countValues, order);
    if (out.hasZ) {
        reorder_vector(out.zValues, order);
    }
    for (size_t i = 0; i < out.kValues.size(); ++i) {
        reorder_vector(out.kValues[i], order);
        reorder_vector(out.kPresent[i], order);
        reorder_vector(out.pValues[i], order);
        reorder_vector(out.pPresent[i], order);
    }
    for (auto& col : out.extraColumns) {
        reorder_optional_vector(col.present, order, "present");
        reorder_optional_vector(col.intValues, order, "intValues");
        reorder_optional_vector(col.floatValues, order, "floatValues");
        reorder_optional_vector(col.stringValues, order, "stringValues");
    }
}

pm_vector::PointTileData build_point_tile_data(AccumTileData&& in) {
    pm_vector::PointTileData out;
    out.localX = std::move(in.localX);
    out.localY = std::move(in.localY);
    out.columns.reserve(2 + (in.hasZ ? 1 : 0) + in.kValues.size() * 2 + in.extraColumns.size());

    pm_vector::PropertyColumn featureCol(pm_vector::ScalarType::STRING, false);
    featureCol.stringCodes = std::move(in.featureCodes);
    out.columns.push_back(std::move(featureCol));

    pm_vector::PropertyColumn countCol(pm_vector::ScalarType::INT_32, false);
    countCol.intValues = std::move(in.countValues);
    out.columns.push_back(std::move(countCol));

    if (in.hasZ) {
        pm_vector::PropertyColumn zCol(pm_vector::ScalarType::FLOAT, false);
        zCol.floatValues = std::move(in.zValues);
        out.columns.push_back(std::move(zCol));
    }

    for (size_t i = 0; i < in.kValues.size(); ++i) {
        pm_vector::PropertyColumn kCol(pm_vector::ScalarType::INT_32, true);
        kCol.present = std::move(in.kPresent[i]);
        kCol.intValues = std::move(in.kValues[i]);
        out.columns.push_back(std::move(kCol));

        pm_vector::PropertyColumn pCol(pm_vector::ScalarType::FLOAT, true);
        pCol.present = std::move(in.pPresent[i]);
        pCol.floatValues = std::move(in.pValues[i]);
        out.columns.push_back(std::move(pCol));
    }
    for (auto& col : in.extraColumns) {
        out.columns.push_back(std::move(col));
    }
    return out;
}

pm_vector::FeatureTableSchema build_point_schema(const std::string& layerName,
    uint32_t extent, bool hasZ, const std::vector<std::string>& probColumnNames,
    const std::vector<bool>& probPairNullable = {},
    const std::vector<pm_vector::ColumnSchema>& extraColumns = {},
    const std::string& featureFieldName = "feature") {
    if ((probColumnNames.size() % 2) != 0) {
        error("%s: probability column names must come in K/P pairs", __func__);
    }
    if (!probPairNullable.empty() && probPairNullable.size() * 2 != probColumnNames.size()) {
        error("%s: probability nullability count mismatch", __func__);
    }
    pm_vector::FeatureTableSchema schema;
    schema.layerName = layerName;
    schema.extent = extent;
    schema.columns.push_back({featureFieldName, pm_vector::ScalarType::STRING, false});
    schema.columns.push_back({"ct", pm_vector::ScalarType::INT_32, false});
    if (hasZ) {
        schema.columns.push_back({"z", pm_vector::ScalarType::FLOAT, false});
    }
    for (size_t i = 0; i < probColumnNames.size(); i += 2) {
        const bool nullable = probPairNullable.empty() ? true : probPairNullable[i / 2];
        schema.columns.push_back({probColumnNames[i], pm_vector::ScalarType::INT_32, nullable});
        schema.columns.push_back({probColumnNames[i + 1], pm_vector::ScalarType::FLOAT, nullable});
    }
    for (const auto& col : extraColumns) {
        schema.columns.push_back(col);
    }
    return schema;
}

std::vector<bool> build_single_prob_nullable_flags(const std::vector<uint32_t>& kvec, bool annoKeepAll, double encodeProbMin, double encodeProbEps) {
    std::vector<bool> out;
    out.reserve(std::accumulate(kvec.begin(), kvec.end(), size_t(0)));
    for (uint32_t blockK : kvec) {
        for (uint32_t i = 0; i < blockK; ++i) {
            out.push_back(annoKeepAll ||
                (i == 0 && encodeProbEps > 0.0) ||
                (i > 0 && encodeProbMin > 0.0));
        }
    }
    return out;
}

std::vector<bool> build_merged_prob_nullable_flags(const std::vector<uint32_t>& k2keep, bool annoKeepAll, bool keepAllMain, bool keepAll, double encodeProbMin, double encodeProbEps) {
    std::vector<bool> out;
    out.reserve(std::accumulate(k2keep.begin(), k2keep.end(), size_t(0)));
    for (size_t srcIdx = 0; srcIdx < k2keep.size(); ++srcIdx) {
        const bool pair1Nullable = annoKeepAll || keepAll || (keepAllMain && srcIdx != 0) || (encodeProbEps > 0.0);
        for (uint32_t i = 0; i < k2keep[srcIdx]; ++i) {
            out.push_back(pair1Nullable || (i > 0 && encodeProbMin > 0.0));
        }
    }
    return out;
}

std::vector<std::string> split_ext_column_spec(const std::string& spec) {
    std::vector<std::string> tokens;
    size_t start = 0;
    for (;;) {
        const size_t pos = spec.find(':', start);
        if (pos == std::string::npos) {
            tokens.push_back(spec.substr(start));
            break;
        }
        tokens.push_back(spec.substr(start, pos - start));
        start = pos + 1;
    }
    return tokens;
}

bool has_ext_column_specs(const TileOperator::MltPmtilesOptions& mltOptions) {
    return !mltOptions.ext_col_ints.empty() ||
           !mltOptions.ext_col_floats.empty() ||
           !mltOptions.ext_col_strs.empty();
}

bool needs_query_header_names(const std::vector<std::string>& rawSpecs) {
    for (const auto& raw : rawSpecs) {
        if (split_ext_column_spec(raw).size() == 1) {
            return true;
        }
    }
    return false;
}

ExportParsedKPCol parse_export_kp_col(const std::string& key) {
    ExportParsedKPCol out;
    if (key.size() < 2) {
        return out;
    }
    size_t pos = key.size();
    while (pos > 0 && std::isdigit(static_cast<unsigned char>(key[pos - 1]))) {
        --pos;
    }
    if (pos == key.size() || pos == 0) {
        return out;
    }
    const char kp = static_cast<char>(std::toupper(static_cast<unsigned char>(key[pos - 1])));
    if (kp != 'K' && kp != 'P') {
        return out;
    }
    if (pos > 1) {
        const std::string prefix = key.substr(0, pos - 1);
        if (!prefix.empty() && prefix.back() != '_') {
            return out;
        }
        out.prefix = prefix;
    }
    uint32_t parsedIdx = 0;
    if (!str2uint32(key.substr(pos), parsedIdx) || parsedIdx == 0) {
        return out;
    }
    out.ok = true;
    out.isK = (kp == 'K');
    out.idx = parsedIdx;
    return out;
}

bool export_region_requested(const TileOperator::ExportPmtilesOptions& options) {
    const bool hasBBox = (options.xmax > options.xmin) && (options.ymax > options.ymin);
    const bool hasZRange = !std::isnan(options.zmin) || !std::isnan(options.zmax);
    return hasBBox || !options.geojsonFile.empty() || hasZRange;
}

ExportRegionFilter build_export_region_filter(
    const TileOperator::ExportPmtilesOptions& options) {
    ExportRegionFilter out;
    out.hasRect = (options.xmax > options.xmin) && (options.ymax > options.ymin);
    if (out.hasRect) {
        out.rect = Rectangle<float>(options.xmin, options.ymin, options.xmax, options.ymax);
    }
    out.hasZRange = !std::isnan(options.zmin) || !std::isnan(options.zmax);
    if (out.hasZRange) {
        if (std::isnan(options.zmin) || std::isnan(options.zmax)) {
            error("%s: z-range filtering requires both zmin and zmax", __func__);
        }
        if (!(options.zmax > options.zmin)) {
            error("%s: z-range filtering requires zmax > zmin", __func__);
        }
        out.zmin = options.zmin;
        out.zmax = options.zmax;
    }
    if (!options.geojsonFile.empty()) {
        try {
            out.polygon = loadPreparedRegionGeoJSON(
                options.geojsonFile, options.tileSize, options.geojsonScale);
        } catch (const std::exception& ex) {
            error("%s: %s", __func__, ex.what());
        }
        out.hasPolygon = true;
    }
    return out;
}

Rectangle<float> geo_tile_rect_to_coord_rect(const GeoTileRect& rect, double coordScale) {
    const double scale = (coordScale > 0.0) ? coordScale : 1.0;
    return Rectangle<float>(
        static_cast<float>(rect.xmin / scale),
        static_cast<float>(rect.ymin / scale),
        static_cast<float>(rect.xmax / scale),
        static_cast<float>(rect.ymax / scale));
}

GeoTileRect pmtiles_entry_rect_epsg3857(const pmtiles::entry_zxy& entry) {
    double x0 = 0.0;
    double y0 = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;
    pm_core::tilecoord_to_epsg3857(entry.x, entry.y, 0.0, 0.0, entry.z, x0, y0);
    pm_core::tilecoord_to_epsg3857(entry.x, entry.y, 256.0, 256.0, entry.z, x1, y1);
    GeoTileRect rect;
    rect.xmin = std::min(x0, x1);
    rect.xmax = std::max(x0, x1);
    rect.ymin = std::min(y0, y1);
    rect.ymax = std::max(y0, y1);
    return rect;
}

bool export_entry_matches_region(const Rectangle<float>& entryRect,
    const ExportRegionFilter& filter) {
    if (filter.hasRect && entryRect.intersect(filter.rect) == 0) {
        return false;
    }
    if (filter.hasPolygon && entryRect.intersect(filter.polygon.bbox_f) == 0) {
        return false;
    }
    return true;
}

bool export_row_matches_spatial_region(float x, float y,
    const TileKey& outTile,
    const ExportRegionFilter& filter) {
    if (filter.hasRect && !filter.rect.contains(x, y)) {
        return false;
    }
    if (filter.hasPolygon) {
        const RegionTileState state = filter.polygon.classifyTile(outTile);
        if (state == RegionTileState::Outside) {
            return false;
        }
        if (state == RegionTileState::Partial &&
            !filter.polygon.containsPoint(x, y, &outTile)) {
            return false;
        }
    }
    return true;
}

size_t find_schema_column_index(const pm_vector::FeatureTableSchema& schema,
    const std::string& name) {
    for (size_t i = 0; i < schema.columns.size(); ++i) {
        if (schema.columns[i].name == name) {
            return i;
        }
    }
    return schema.columns.size();
}

template<class Integer>
bool integer_z_at_least(Integer value, double bound) {
    // Compare the integer to the integral cutoff without first rounding the value to double.
    const double cutoff = std::ceil(bound);
    const double limit = std::ldexp(1.0, std::numeric_limits<Integer>::digits);
    if (cutoff >= limit) return false;
    if (cutoff <= (std::numeric_limits<Integer>::is_signed ? -limit : 0.0)) return true;
    return value >= static_cast<Integer>(cutoff);
}

bool export_z_in_range(const pm_vector::ColumnSchema& schema,
    const pm_vector::PropertyColumn& column,
    size_t row, const nlohmann::json* original, const ExportRegionFilter& filter) {
    const bool present = !schema.nullable || column.present.empty() || column.present[row];
    if (!present) {
        error("%s: z column cannot be null in exported PMTiles rows", __func__);
    }
    if (original) {
        if (original->is_number_unsigned()) {
            const auto z = original->get<uint64_t>();
            return integer_z_at_least(z, filter.zmin) && !integer_z_at_least(z, filter.zmax);
        }
        if (original->is_number_integer()) {
            const auto z = original->get<int64_t>();
            return integer_z_at_least(z, filter.zmin) && !integer_z_at_least(z, filter.zmax);
        }
        if (!original->is_number()) error("%s: z column must be numeric", __func__);
        const auto z = original->get<double>();
        return !(z < filter.zmin || z >= filter.zmax);
    }
    double z;
    switch (schema.type) {
    case pm_vector::ScalarType::FLOAT:
        z = column.floatValues[row];
        break;
    case pm_vector::ScalarType::INT_32:
        z = column.intValues[row];
        break;
    default:
        error("%s: unsupported z column type %d", __func__, static_cast<int>(schema.type));
        return false;
    }
    return !(z < filter.zmin || z >= filter.zmax);
}

double export_coord_scale_from_metadata(const nlohmann::json& metadata) {
    if (!metadata.contains("coord_scale")) {
        return 1.0;
    }
    if (!metadata["coord_scale"].is_number()) {
        error("%s: PMTiles metadata coord_scale must be numeric", __func__);
    }
    const double coordScale = metadata["coord_scale"].get<double>();
    if (!(coordScale > 0.0)) {
        error("%s: PMTiles metadata coord_scale must be positive", __func__);
    }
    return coordScale;
}

void validate_export_schema_compatible(const pm_vector::FeatureTableSchema& ref,
    const pm_vector::FeatureTableSchema& cur) {
    if (ref.extent != cur.extent || ref.columns.size() != cur.columns.size()) {
        error("%s: inconsistent MLT schemas across PMTiles tiles", __func__);
    }
    for (size_t i = 0; i < ref.columns.size(); ++i) {
        const auto& lhs = ref.columns[i];
        const auto& rhs = cur.columns[i];
        if (lhs.name != rhs.name || lhs.type != rhs.type || lhs.nullable != rhs.nullable) {
            error("%s: inconsistent MLT schema column %zu across PMTiles tiles", __func__, i);
        }
    }
}

std::vector<ExportColumnPlan> build_export_column_plan(
    const pm_vector::FeatureTableSchema& schema,
    std::vector<std::string>& headerColumns) {
    std::vector<ExportColumnPlan> out;
    headerColumns.clear();
    headerColumns.push_back("x");
    headerColumns.push_back("y");
    std::unordered_map<std::string, size_t> kColumnByPrefixIdx;

    for (size_t i = 0; i < schema.columns.size(); ++i) {
        if (schema.columns[i].name == "z") {
            out.push_back(ExportColumnPlan{i, true, false, false, 0, std::numeric_limits<size_t>::max()});
            headerColumns.push_back("z");
            break;
        }
    }
    for (size_t i = 0; i < schema.columns.size(); ++i) {
        if (schema.columns[i].name == "z") {
            continue;
        }
        const ExportParsedKPCol parsed = parse_export_kp_col(schema.columns[i].name);
        ExportColumnPlan plan;
        plan.schemaIndex = i;
        plan.isZ = false;
        plan.isK = parsed.ok && parsed.isK;
        plan.isP = parsed.ok && !parsed.isK;
        if (parsed.ok) {
            plan.kpIdx = parsed.idx;
            const std::string kpKey = parsed.prefix + "#" + std::to_string(parsed.idx);
            if (plan.isK) {
                kColumnByPrefixIdx[kpKey] = i;
            } else {
                const auto it = kColumnByPrefixIdx.find(kpKey);
                if (it != kColumnByPrefixIdx.end()) {
                    plan.pairedSchemaIndex = it->second;
                }
            }
        }
        out.push_back(std::move(plan));
        headerColumns.push_back(schema.columns[i].name);
    }
    return out;
}

std::vector<uint32_t> infer_export_kvec(const std::vector<std::string>& headerColumns) {
    struct KPColsByPrefix {
        std::unordered_map<uint32_t, uint32_t> kcols;
        std::unordered_map<uint32_t, uint32_t> pcols;
    };
    std::vector<std::string> prefixOrder;
    std::unordered_map<std::string, KPColsByPrefix> kpCols;
    for (size_t col = 0; col < headerColumns.size(); ++col) {
        const ExportParsedKPCol parsed = parse_export_kp_col(headerColumns[col]);
        if (!parsed.ok) {
            continue;
        }
        auto [it, inserted] = kpCols.emplace(parsed.prefix, KPColsByPrefix{});
        if (inserted) {
            prefixOrder.push_back(parsed.prefix);
        }
        auto& target = parsed.isK ? it->second.kcols : it->second.pcols;
        target.emplace(parsed.idx, static_cast<uint32_t>(col));
    }

    std::vector<uint32_t> out;
    for (const auto& prefix : prefixOrder) {
        const auto it = kpCols.find(prefix);
        if (it == kpCols.end()) {
            continue;
        }
        uint32_t count = 0;
        for (uint32_t idx = 1; ; ++idx) {
            const bool hasK = it->second.kcols.count(idx) > 0;
            const bool hasP = it->second.pcols.count(idx) > 0;
            if (!hasK && !hasP) {
                break;
            }
            if (!hasK || !hasP) {
                error("%s: incomplete K/P pair for exported prefix '%s' idx %u",
                    __func__, prefix.c_str(), idx);
            }
            ++count;
        }
        if (count > 0) {
            out.push_back(count);
        }
    }
    return out;
}

std::string format_prob_value(double value, int32_t digits) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*e", digits, value);
    return buf;
}

std::string format_present_export_value(const pm_vector::ColumnSchema& schema,
    const pm_vector::PropertyColumn& column, size_t row, const nlohmann::json* original,
    bool coordinate, const TileOperator::ExportPmtilesOptions& options) {
    switch (schema.type) {
    case pm_vector::ScalarType::BOOLEAN:
        return column.boolValues[row] ? "1" : "0";
    case pm_vector::ScalarType::INT_32:
        return std::to_string(column.intValues[row]);
    case pm_vector::ScalarType::FLOAT: {
        // MVT permits integers and floating-point values in the same property.
        if (original && original->is_number_integer()) return original->dump();
        const double value = original ? original->get<double>() : column.floatValues[row];
        return coordinate ? fp_to_string(value, options.coordDigits) : format_prob_value(value, options.probDigits);
    }
    case pm_vector::ScalarType::STRING:
        return column.stringValues[row];
    default:
        error("%s: unsupported export column type %d", __func__, static_cast<int>(schema.type));
        return {};
    }
}

std::string format_export_column_value(const pm_vector::ColumnSchema& schema,
    const pm_vector::PointTileData& tile,
    const pm_vector::PropertyColumn& column, size_t row,
    const ExportColumnPlan& plan, const nlohmann::json* original,
    const TileOperator::ExportPmtilesOptions& options) {
    const bool present = !schema.nullable || column.present.empty() || column.present[row];
    if (!present) {
        if (plan.isP && plan.kpIdx == 1 &&
            plan.pairedSchemaIndex < tile.columns.size()) {
            const auto& kSchema = tile.columns[plan.pairedSchemaIndex];
            const bool kPresent = kSchema.present.empty() || kSchema.present[row];
            if (kPresent) {
                return format_prob_value(1.0f, options.probDigits);
            }
        }
        if (plan.isK) {
            return "-1";
        }
        if (plan.isP) {
            return "0";
        }
        return "NA";
    }

    return format_present_export_value(schema, column, row, original, plan.isZ, options);
}

std::vector<std::string> maybe_load_query_header_columns(
    const TileOperator& queryOp, const TileOperator::MltPmtilesOptions& mltOptions) {
    if (!needs_query_header_names(mltOptions.ext_col_ints) &&
        !needs_query_header_names(mltOptions.ext_col_floats) &&
        !needs_query_header_names(mltOptions.ext_col_strs)) {
        return {};
    }
    return queryOp.getHeaderColumns();
}

void append_ext_column_plans(std::vector<ExtColumnPlan>& out,
    std::unordered_set<size_t>& usedIndices,
    std::unordered_set<std::string>& usedNames,
    const std::vector<std::string>& rawSpecs,
    pm_vector::ScalarType type,
    const std::vector<std::string>& headerColumns,
    const std::unordered_set<size_t>& reservedIndices,
    const char* optName) {
    for (const auto& raw : rawSpecs) {
        const std::vector<std::string> tokens = split_ext_column_spec(raw);
        if (tokens.empty() || tokens.size() > 3) {
            error("%s: invalid extended-column spec '%s' from %s", __func__, raw.c_str(), optName);
        }
        size_t idx = 0;
        if (!str2num<size_t>(tokens[0], idx)) {
            error("%s: invalid column index in '%s' from %s", __func__, raw.c_str(), optName);
        }
        if (reservedIndices.count(idx) > 0) {
            error("%s: column %zu from %s overlaps a reserved query column", __func__, idx, optName);
        }
        if (!usedIndices.emplace(idx).second) {
            error("%s: duplicate query column index %zu in extended-column specs", __func__, idx);
        }

        ExtColumnPlan plan;
        plan.tokenIndex = idx;
        plan.type = type;

        if (tokens.size() == 1) {
            if (idx >= headerColumns.size()) {
                error("%s: column %zu requires a header-derived name, but the query header has only %zu columns",
                    __func__, idx, headerColumns.size());
            }
            plan.name = headerColumns[idx];
        } else {
            if (tokens[1].empty()) {
                error("%s: extended-column spec '%s' must provide a non-empty name when ':' is used",
                    __func__, raw.c_str());
            }
            plan.name = tokens[1];
            if (tokens.size() == 3) {
                plan.nullable = true;
                plan.nullToken = tokens[2];
            }
        }
        if (plan.name.empty()) {
            error("%s: extended-column name cannot be empty", __func__);
        }
        if (!usedNames.emplace(plan.name).second) {
            error("%s: duplicate extended-column name '%s'", __func__, plan.name.c_str());
        }
        out.push_back(std::move(plan));
    }
}

std::vector<pm_vector::ColumnSchema> build_extra_column_schemas(
    const std::vector<ExtColumnPlan>& extColumns) {
    std::vector<pm_vector::ColumnSchema> out;
    out.reserve(extColumns.size());
    for (const auto& ext : extColumns) {
        out.push_back({ext.name, ext.type, ext.nullable});
    }
    return out;
}

std::vector<ExtColumnPlan> build_ext_column_plans(const TileOperator& queryOp,
    int32_t icol_x, int32_t icol_y, int32_t icol_z,
    int32_t icol_f, int32_t icol_count,
    const TileOperator::MltPmtilesOptions& mltOptions,
    const std::vector<std::string>& reservedNames) {
    if (!has_ext_column_specs(mltOptions)) {
        return {};
    }
    const std::vector<std::string> headerColumns =
        maybe_load_query_header_columns(queryOp, mltOptions);
    std::unordered_set<size_t> reservedIndices{
        static_cast<size_t>(icol_x),
        static_cast<size_t>(icol_y),
        static_cast<size_t>(icol_f)
    };
    if (icol_z >= 0) {
        reservedIndices.emplace(static_cast<size_t>(icol_z));
    }
    if (icol_count >= 0) {
        reservedIndices.emplace(static_cast<size_t>(icol_count));
    }
    std::unordered_set<size_t> usedIndices;
    std::unordered_set<std::string> usedNames(reservedNames.begin(), reservedNames.end());
    std::vector<ExtColumnPlan> out;
    append_ext_column_plans(out, usedIndices, usedNames, mltOptions.ext_col_ints,
        pm_vector::ScalarType::INT_32, headerColumns, reservedIndices, "--ext-col-ints");
    append_ext_column_plans(out, usedIndices, usedNames, mltOptions.ext_col_floats,
        pm_vector::ScalarType::FLOAT, headerColumns, reservedIndices, "--ext-col-floats");
    append_ext_column_plans(out, usedIndices, usedNames, mltOptions.ext_col_strs,
        pm_vector::ScalarType::STRING, headerColumns, reservedIndices, "--ext-col-strs");
    return out;
}

bool parse_ext_column_values(const std::vector<std::string>& tokens,
    const std::vector<ExtColumnPlan>& extColumns,
    std::vector<ExtColumnValue>& out,
    const std::string& nullOther,
    bool allowMissing = true) {
    out.clear();
    out.reserve(extColumns.size());
    for (const auto& ext : extColumns) {
        if (ext.tokenIndex >= tokens.size()) {
            return false;
        }
        const std::string& token = tokens[ext.tokenIndex];
        ExtColumnValue value;
        if (ext.nullable && token == ext.nullToken) {
            value.present = false;
            out.push_back(value);
            continue;
        }
        switch (ext.type) {
        case pm_vector::ScalarType::INT_32:
            if (!str2num<int32_t>(token, value.intValue) && !allowMissing) {
                return false;
            }
            break;
        case pm_vector::ScalarType::FLOAT:
            if (!str2num<float>(token, value.floatValue) && !allowMissing) {
                return false;
            }
            break;
        case pm_vector::ScalarType::STRING:
            value.stringValue = token.empty() && !nullOther.empty()
                ? nullOther : token;
            break;
        default:
            error("%s: unsupported extended-column type", __func__);
        }
        out.push_back(value);
    }
    return true;
}

uint32_t required_query_token_count(int32_t icol_x, int32_t icol_y,
    int32_t icol_z, int32_t icol_f, int32_t icol_count,
    const std::vector<ExtColumnPlan>& extColumns) {
    size_t maxIndex = static_cast<size_t>(std::max({icol_x, icol_y, icol_f, icol_count}));
    if (icol_z >= 0) {
        maxIndex = std::max(maxIndex, static_cast<size_t>(icol_z));
    }
    for (const auto& ext : extColumns) {
        maxIndex = std::max(maxIndex, ext.tokenIndex);
    }
    return static_cast<uint32_t>(maxIndex + 1);
}

std::vector<std::string> build_reserved_column_names(
    const std::vector<std::string>& probColumnNames, bool hasZ,
    const std::string& featureFieldName = "feature") {
    std::vector<std::string> out{featureFieldName, "ct"};
    if (hasZ) {
        out.push_back("z");
    }
    out.insert(out.end(), probColumnNames.begin(), probColumnNames.end());
    return out;
}

// Add one record to one tile
bool append_row_to_epsg3857_tile_map(std::map<TileKey, AccumTileData>& tileMap,
    const pm_vector::FeatureTableSchema& schema,
    double coordScale, uint8_t zoom,
    bool hasZ, size_t kCount,
    const std::vector<uint32_t>& probBlockSizes,
    float x, float y, float z, uint32_t featureIdx, int32_t countValue,
    const std::vector<int32_t>& ks, const std::vector<float>& ps,
    const std::vector<ExtColumnPlan>& extColumnPlans,
    const std::vector<ExtColumnValue>* extValues,
    double encodeProbMin, double encodeProbEps,
    double& geoMinX, double& geoMinY, double& geoMaxX, double& geoMaxY,
    uint64_t& totalRecordCount);

bool has_gene_bin_definition(const TileOperator::MltPmtilesOptions& mltOptions) {
    if (!mltOptions.gene_bin_info_file.empty()) {
        return true;
    }
    return !mltOptions.feature_count_file.empty() && mltOptions.n_gene_bins > 0;
}

GeneBinInfo build_gene_bin_info(const TileOperator::MltPmtilesOptions& mltOptions) {
    if (!mltOptions.gene_bin_info_file.empty()) {
        if (!mltOptions.feature_count_file.empty()) {
            warning("%s: both gene-bin JSON and feature-count TSV were provided; using %s",
                __func__, mltOptions.gene_bin_info_file.c_str());
        }
        return GeneBinInfo(mltOptions.gene_bin_info_file);
    }
    if (!mltOptions.feature_count_file.empty()) {
        GeneBinBuildOptions options;
        options.nGeneBins = mltOptions.n_gene_bins;
        options.targetMolecules = mltOptions.gene_bin_target_molecules;
        options.singletonRatio = mltOptions.gene_bin_singleton_ratio;
        options.mode = parse_gene_bin_mode(mltOptions.gene_bin_mode);
        return GeneBinInfo(mltOptions.feature_count_file, options);
    }
    error("%s: either gene-bin JSON or feature-count TSV is required", __func__);
    return GeneBinInfo();
}

std::vector<std::string> load_query_feature_names(
    const std::string& ptPrefix, int32_t icol_f) {
    if (icol_f < 0) {
        error("%s: icol_feature must be >= 0", __func__);
    }
    TileReader reader(ptPrefix + ".tsv", ptPrefix + ".index");
    std::vector<TileKey> tiles;
    reader.getTileList(tiles);
    std::sort(tiles.begin(), tiles.end());
    const uint32_t ntok = static_cast<uint32_t>(icol_f + 1);
    std::unordered_set<std::string> seen;
    std::vector<std::string> out;
    std::string s;
    for (const auto& tile : tiles) {
        auto it = reader.get_tile_iterator(tile.row, tile.col);
        if (!it) {
            continue;
        }
        while (it->next(s)) {
            if (s.empty() || s[0] == '#') {
                continue;
            }
            std::vector<std::string> tokens;
            split(tokens, "\t", s, ntok + 1, true, true, true);
            if (tokens.size() < ntok) {
                error("%s: invalid line: %s", __func__, s.c_str());
            }
            const std::string& featureName = tokens[icol_f];
            if (seen.emplace(featureName).second) {
                out.push_back(featureName);
            }
        }
    }
    return out;
}

// Build feature dictionary
AnnotatePackagingConfig build_annotate_packaging_config(
    const std::vector<std::string>& defaultFeatureNames,
    const TileOperator::MltPmtilesOptions& mltOptions) {
    AnnotatePackagingConfig out;
    out.haveGeneBins = has_gene_bin_definition(mltOptions);
    if (out.haveGeneBins) {
        out.geneBins = build_gene_bin_info(mltOptions);
        out.packagingFeatureNames.reserve(out.geneBins.entries.size());
        for (const auto& entry : out.geneBins.entries) {
            out.packagingFeatureNames.push_back(entry.feature);
        }
    } else {
        out.packagingFeatureNames = defaultFeatureNames;
    }
    out.packagingFeatureIndex = build_feature_index_map(out.packagingFeatureNames);
    out.featureDictionary.values = out.packagingFeatureNames;
    return out;
}

// Build FeatureTableSchema
AnnotateQueryPlan build_annotate_query_plan(const TileOperator& sourceOp,
    const std::string& ptPrefix,
    int32_t icol_x, int32_t icol_y, int32_t icol_z,
    int32_t icol_f, int32_t icol_count,
    const TileOperator::MltPmtilesOptions& mltOptions,
    const std::vector<std::string>& probColumnNames,
    const std::vector<bool>& probPairNullable,
    bool hasZ,
    const std::string& layerName) {
    TileOperator queryOp(ptPrefix + ".tsv", ptPrefix + ".index");
    AnnotateQueryPlan out;
    out.extColumns = build_ext_column_plans(queryOp,
        icol_x, icol_y, icol_z, icol_f, icol_count,
        mltOptions, build_reserved_column_names(probColumnNames, hasZ, mltOptions.feature_field_name));
    out.schema = build_point_schema(layerName, 4096, hasZ,
        probColumnNames, probPairNullable,
        build_extra_column_schemas(out.extColumns),
        mltOptions.feature_field_name);
    out.resXY = sourceOp.getPixelResolution() > 0.0f ? sourceOp.getPixelResolution() : 0.001f;
    out.resZ = hasZ ? sourceOp.getPixelResolutionZ() : 0.001f;
    out.ntok = required_query_token_count(
        icol_x, icol_y, icol_z, icol_f, icol_count, out.extColumns);
    return out;
}

// Extract coordinates from line
bool parse_query_coord(const std::vector<std::string>& tokens,
    int32_t icol_x, int32_t icol_y, int32_t icol_count,
    float resXY, ParsedQueryCoord& out) {
    if (!str2float(tokens[icol_x], out.x) ||
        !str2float(tokens[icol_y], out.y) ||
        !str2int32(tokens[icol_count], out.countValue)) {
        return false;
    }
    out.ix = static_cast<int32_t>(std::floor(out.x / resXY));
    out.iy = static_cast<int32_t>(std::floor(out.y / resXY));
    return true;
}

bool lookup_packaging_feature_index(const std::string& featureName,
    const std::unordered_map<std::string, uint32_t>& packagingFeatureIndex,
    std::unordered_set<std::string>& warnedMissingPackagingFeatures,
    uint32_t& packagingFeatureIdx) {
    const auto it = packagingFeatureIndex.find(featureName);
    if (it == packagingFeatureIndex.end()) {
        warnedMissingPackagingFeatures.emplace(featureName);
        return false;
    }
    packagingFeatureIdx = it->second;
    return true;
}

void write_pmtiles_index_tsv(const std::string& outFile,
    const std::string& outPrefix,
    uint64_t allMoleculesCount, size_t allFeaturesCount,
    const std::map<int32_t, uint64_t>& binMoleculeCounts,
    const GeneBinInfo& geneBins) {
    std::ofstream out(outFile);
    if (!out.is_open()) {
        error("%s: cannot open %s for writing", __func__, outFile.c_str());
    }
    const std::string base = basename(outPrefix);
    out << "bin_id\tmolecules_count\tfeatures_count\tpmtiles_path\n";
    out << "all\t" << allMoleculesCount << "\t" << allFeaturesCount << "\t"
        << base << "_all.pmtiles\n";
    for (const auto& kv : geneBins.featuresPerBin) {
        const uint64_t molCount = binMoleculeCounts.count(kv.first) > 0 ? binMoleculeCounts.at(kv.first) : 0;
        out << kv.first << "\t" << molCount << "\t" << kv.second << "\t"
            << base << "_bin" << kv.first << ".pmtiles\n";
    }
}

struct AnnotatePmtilesState {
    std::map<TileKey, AccumTileData> allTileMap;
    std::map<int32_t, std::map<TileKey, AccumTileData>> binTileMaps;
    uint64_t allMoleculesCount = 0;
    std::map<int32_t, uint64_t> binMoleculeCounts;
    double geoMinX = std::numeric_limits<double>::infinity();
    double geoMinY = std::numeric_limits<double>::infinity();
    double geoMaxX = -std::numeric_limits<double>::infinity();
    double geoMaxY = -std::numeric_limits<double>::infinity();
    uint64_t pendingBytes = 0;
    uint64_t batchBytes = 1 << 20;
    std::function<void(AnnotatePmtilesState&)> flush;
    std::unordered_set<std::string>* missingBinFeatures = nullptr;
};

// Add one record to the main and (optional) bin-specific tile
void append_annotated_row_to_state(AnnotatePmtilesState& state,
    const GeneBinInfo* geneBins,
    const pm_vector::FeatureTableSchema& schema,
    const TileOperator::MltPmtilesOptions& mltOptions,
    const std::vector<uint32_t>& probBlockSizes,
    const std::vector<ExtColumnPlan>& extColumnPlans,
    const std::vector<ExtColumnValue>* extValues,
    size_t kCount, const std::string& featureName, uint32_t featureIdx,
    int32_t countValue, float x, float y, float z, bool hasZ,
    const TopProbs& probs)
{
    const bool newTile = append_row_to_epsg3857_tile_map(state.allTileMap, schema,
        mltOptions.coordScale, static_cast<uint8_t>(mltOptions.zoom),
        hasZ, kCount, probBlockSizes,
        x, y, z, featureIdx, countValue,
        probs.ks, probs.ps, extColumnPlans, extValues,
        mltOptions.encode_prob_min, mltOptions.encode_prob_eps,
        state.geoMinX, state.geoMinY, state.geoMaxX, state.geoMaxY,
        state.allMoleculesCount);

    uint64_t rowBytes = 64 + (hasZ ? 4 : 0) + 10 * kCount + 40 * extColumnPlans.size();
    if (extValues != nullptr) {
        for (const auto& value : *extValues) {
            rowBytes = tile_memory_add(rowBytes, value.stringValue.size());
        }
    }
    const uint64_t tableBytes = sizeof(AccumTileData) + 64 +
        kCount * (2 * sizeof(std::vector<int32_t>) + 2 * sizeof(std::vector<bool>)) +
        extColumnPlans.size() * sizeof(pm_vector::PropertyColumn);
    state.pendingBytes = tile_memory_add(state.pendingBytes, rowBytes + (newTile ? tableBytes : 0));
    if (geneBins != nullptr) {
        const auto it = geneBins->featureToBin.find(featureName);
        if (it == geneBins->featureToBin.end()) {
            if (state.missingBinFeatures != nullptr) state.missingBinFeatures->insert(featureName);
        } else {
            auto& binTileMap = state.binTileMaps[it->second];
            const bool newBinTile = append_row_to_epsg3857_tile_map(binTileMap, schema,
                mltOptions.coordScale, static_cast<uint8_t>(mltOptions.zoom),
                hasZ, kCount, probBlockSizes,
                x, y, z, featureIdx, countValue,
                probs.ks, probs.ps, extColumnPlans, extValues,
                mltOptions.encode_prob_min, mltOptions.encode_prob_eps,
                state.geoMinX, state.geoMinY, state.geoMaxX, state.geoMaxY,
                state.binMoleculeCounts[it->second]);
            state.pendingBytes = tile_memory_add(state.pendingBytes, rowBytes + (newBinTile ? tableBytes : 0));
        }
    }
    if (state.flush && state.pendingBytes >= state.batchBytes) state.flush(state);
}

void package_annotation(AnnotatePmtilesState& state, std::unordered_set<std::string>& missing,
    const AnnotatePackagingConfig& packaging, const AnnotateQueryPlan& queryPlan,
    const TileOperator::MltPmtilesOptions& options, int32_t featureColumn, bool featureAware,
    bool use3d, const std::vector<uint32_t>& probBlocks, const std::vector<std::string>& tokens,
    float x, float y, float z, bool featureKnown, uint32_t featureCode, const TopProbs& probs,
    std::vector<ExtColumnValue>& extValues) {
    int32_t count = 0;
    const auto& name = tokens[featureColumn];
    if (!str2int32(tokens[options.icol_count], count)) {
        error("PMTiles scan: invalid count for feature '%s'", name.c_str());
    }
    if (featureAware && !packaging.haveGeneBins) {
        if (!featureKnown) return;
    } else if (!lookup_packaging_feature_index(name, packaging.packagingFeatureIndex, missing, featureCode)) {
        return;
    }
    if (!parse_ext_column_values(tokens, queryPlan.extColumns, extValues, options.null_other)) return;
    append_annotated_row_to_state(state, packaging.haveGeneBins ? &packaging.geneBins : nullptr,
        queryPlan.schema, options, probBlocks, queryPlan.extColumns,
        queryPlan.extColumns.empty() ? nullptr : &extValues, probs.ks.size(), name,
        featureCode, count, x, y, z, use3d, probs);
}

template<typename T>
void append_scalar(std::vector<char>& out, const T& value) {
    const char* ptr = reinterpret_cast<const char*>(&value);
    out.insert(out.end(), ptr, ptr + sizeof(T));
}

template<typename T>
void append_array(std::vector<char>& out, const std::vector<T>& values) {
    if (values.empty()) {
        return;
    }
    const char* ptr = reinterpret_cast<const char*>(values.data());
    out.insert(out.end(), ptr, ptr + sizeof(T) * values.size());
}

std::vector<char> serialize_accum_tile_data(const AccumTileData& tile) {
    std::vector<char> out;
    const uint32_t rowCount = static_cast<uint32_t>(tile.size());
    append_scalar(out, rowCount);
    append_array(out, tile.localX);
    append_array(out, tile.localY);
    append_array(out, tile.featureCodes);
    append_array(out, tile.countValues);
    if (tile.hasZ) {
        append_array(out, tile.zValues);
    }
    for (size_t i = 0; i < tile.kValues.size(); ++i) {
        for (bool present : tile.kPresent[i]) {
            out.push_back(present ? 1 : 0);
        }
        for (bool present : tile.pPresent[i]) {
            out.push_back(present ? 1 : 0);
        }
        append_array(out, tile.kValues[i]);
        append_array(out, tile.pValues[i]);
    }
    const uint32_t extraCount = static_cast<uint32_t>(tile.extraColumns.size());
    append_scalar(out, extraCount);
    for (const auto& col : tile.extraColumns) {
        const uint32_t typeValue = static_cast<uint32_t>(col.type);
        append_scalar(out, typeValue);
        out.push_back(col.nullable ? 1 : 0);
        if (col.nullable) {
            if (col.present.size() != rowCount) {
                error("%s: nullable extra column present bitmap length mismatch", __func__);
            }
            for (bool present : col.present) {
                out.push_back(present ? 1 : 0);
            }
        }
        switch (col.type) {
        case pm_vector::ScalarType::INT_32:
            if (col.intValues.size() != rowCount) {
                error("%s: int extra column length mismatch", __func__);
            }
            append_array(out, col.intValues);
            break;
        case pm_vector::ScalarType::FLOAT:
            if (col.floatValues.size() != rowCount) {
                error("%s: float extra column length mismatch", __func__);
            }
            append_array(out, col.floatValues);
            break;
        case pm_vector::ScalarType::STRING:
            if (col.stringValues.size() != rowCount) {
                error("%s: string extra column length mismatch", __func__);
            }
            for (const auto& value : col.stringValues) {
                const uint32_t len = static_cast<uint32_t>(value.size());
                append_scalar(out, len);
                out.insert(out.end(), value.begin(), value.end());
            }
            break;
        default:
            error("%s: unsupported spilled extra column type", __func__);
        }
    }
    return out;
}

template<typename T>
const char* read_array_into(const char* ptr, const char* end, std::vector<T>& out, size_t n, const char* funcName) {
    const size_t bytes = sizeof(T) * n;
    if (static_cast<size_t>(end - ptr) < bytes) {
        error("%s: truncated spill fragment", funcName);
    }
    out.resize(n);
    if (bytes > 0) {
        std::memcpy(out.data(), ptr, bytes);
    }
    return ptr + bytes;
}

AccumTileData deserialize_accum_tile_data(const std::vector<char>& bytes, size_t kCount, bool hasZ,
    const std::vector<ExtColumnPlan>& extColumnPlans = {}) {
    const char* ptr = bytes.data();
    const char* end = ptr + bytes.size();
    if (static_cast<size_t>(end - ptr) < sizeof(uint32_t)) {
        error("%s: truncated spill fragment", __func__);
    }
    uint32_t rowCount = 0;
    std::memcpy(&rowCount, ptr, sizeof(rowCount));
    ptr += sizeof(rowCount);

    AccumTileData out(kCount, hasZ, extColumnPlans);
    ptr = read_array_into(ptr, end, out.localX, rowCount, __func__);
    ptr = read_array_into(ptr, end, out.localY, rowCount, __func__);
    ptr = read_array_into(ptr, end, out.featureCodes, rowCount, __func__);
    ptr = read_array_into(ptr, end, out.countValues, rowCount, __func__);
    if (hasZ) {
        ptr = read_array_into(ptr, end, out.zValues, rowCount, __func__);
    }
    for (size_t i = 0; i < kCount; ++i) {
        if (static_cast<size_t>(end - ptr) < rowCount) {
            error("%s: truncated K PRESENT bytes in spill fragment", __func__);
        }
        out.kPresent[i].reserve(rowCount);
        for (uint32_t j = 0; j < rowCount; ++j) {
            out.kPresent[i].push_back(ptr[j] != 0);
        }
        ptr += rowCount;
        if (static_cast<size_t>(end - ptr) < rowCount) {
            error("%s: truncated P PRESENT bytes in spill fragment", __func__);
        }
        out.pPresent[i].reserve(rowCount);
        for (uint32_t j = 0; j < rowCount; ++j) {
            out.pPresent[i].push_back(ptr[j] != 0);
        }
        ptr += rowCount;
        ptr = read_array_into(ptr, end, out.kValues[i], rowCount, __func__);
        ptr = read_array_into(ptr, end, out.pValues[i], rowCount, __func__);
    }
    if (static_cast<size_t>(end - ptr) < sizeof(uint32_t)) {
        error("%s: truncated extra-column count in spill fragment", __func__);
    }
    uint32_t extraCount = 0;
    std::memcpy(&extraCount, ptr, sizeof(extraCount));
    ptr += sizeof(extraCount);
    if (extraCount != out.extraColumns.size()) {
        error("%s: extra-column count mismatch in spill fragment (%u != %zu)",
            __func__, extraCount, out.extraColumns.size());
    }
    for (size_t i = 0; i < out.extraColumns.size(); ++i) {
        auto& col = out.extraColumns[i];
        if (static_cast<size_t>(end - ptr) < sizeof(uint32_t) + 1) {
            error("%s: truncated extra-column header in spill fragment", __func__);
        }
        uint32_t typeValue = 0;
        std::memcpy(&typeValue, ptr, sizeof(typeValue));
        ptr += sizeof(typeValue);
        const bool nullable = (*ptr++ != 0);
        if (typeValue != static_cast<uint32_t>(col.type) || nullable != col.nullable) {
            error("%s: extra-column schema mismatch in spill fragment", __func__);
        }
        if (col.nullable) {
            if (static_cast<size_t>(end - ptr) < rowCount) {
                error("%s: truncated extra-column present bitmap in spill fragment", __func__);
            }
            col.present.reserve(rowCount);
            for (uint32_t j = 0; j < rowCount; ++j) {
                col.present.push_back(ptr[j] != 0);
            }
            ptr += rowCount;
        }
        switch (col.type) {
        case pm_vector::ScalarType::INT_32:
            ptr = read_array_into(ptr, end, col.intValues, rowCount, __func__);
            break;
        case pm_vector::ScalarType::FLOAT:
            ptr = read_array_into(ptr, end, col.floatValues, rowCount, __func__);
            break;
        case pm_vector::ScalarType::STRING:
            col.stringValues.reserve(rowCount);
            for (uint32_t j = 0; j < rowCount; ++j) {
                if (static_cast<size_t>(end - ptr) < sizeof(uint32_t)) {
                    error("%s: truncated extra-column string length in spill fragment", __func__);
                }
                uint32_t len = 0;
                std::memcpy(&len, ptr, sizeof(len));
                ptr += sizeof(len);
                if (static_cast<size_t>(end - ptr) < len) {
                    error("%s: truncated extra-column string payload in spill fragment", __func__);
                }
                col.stringValues.emplace_back(ptr, ptr + len);
                ptr += len;
            }
            break;
        default:
            error("%s: unsupported spilled extra column type", __func__);
        }
    }
    if (ptr != end) {
        error("%s: unexpected trailing bytes in spill fragment", __func__);
    }
    return out;
}

pm_core::EncodedTilePayload encode_accum_tile_payload(
    const TileKey& tileKey, uint8_t zoom,
    const pm_vector::FeatureTableSchema& schema,
    AccumTileData&& data,
    const pm_vector::GlobalStringDictionary& featureDictionary,
    bool useMvt, int gzipLevel, bool large, bool parallel) {
    std::vector<uint32_t> order;
    if (large) {
        order.resize(data.size());
        std::iota(order.begin(), order.end(), uint32_t{0});
        const auto less = [&](uint32_t lhs, uint32_t rhs) {
            return std::tie(data.localY[lhs], data.localX[lhs], data.featureCodes[lhs], lhs) <
                std::tie(data.localY[rhs], data.localX[rhs], data.featureCodes[rhs], rhs);
        };
        if (parallel) tbb::parallel_sort(order.begin(), order.end(), less);
        else std::sort(order.begin(), order.end(), less);
    } else {
        sort_tile_rows(data);
    }
    const auto tile = build_point_tile_data(std::move(data));
    std::string raw;
    if (large) {
        raw = useMvt
            ? mvt_pmtiles::encode_point_tile_subset(schema, tile, order, order.size(), &featureDictionary)
            : mlt_pmtiles::encode_point_tile_subset(schema, tile, order, order.size(), &featureDictionary);
    } else {
        raw = useMvt
            ? mvt_pmtiles::encode_point_tile(schema, tile, &featureDictionary)
            : mlt_pmtiles::encode_point_tile(schema, tile, &featureDictionary);
    }
    pm_core::EncodedTilePayload encoded;
    encoded.tileId = pmtiles::zxy_to_tileid(zoom, static_cast<uint32_t>(tileKey.col), static_cast<uint32_t>(tileKey.row));
    encoded.z = zoom;
    encoded.x = static_cast<uint32_t>(tileKey.col);
    encoded.y = static_cast<uint32_t>(tileKey.row);
    encoded.featureCount = static_cast<uint32_t>(tile.size());
    if (raw.size() > UINT32_MAX) error("PMTiles encode: uncompressed destination tile exceeds gzip size limit");
    encoded.compressedData = pm_core::gzip_compress(raw, gzipLevel);
    return encoded;
}

bool append_row_to_epsg3857_tile_map(std::map<TileKey, AccumTileData>& tileMap,
    const pm_vector::FeatureTableSchema& schema,
    double coordScale, uint8_t zoom,
    bool hasZ, size_t kCount,
    const std::vector<uint32_t>& probBlockSizes,
    float x, float y, float z, uint32_t featureIdx, int32_t countValue,
    const std::vector<int32_t>& ks, const std::vector<float>& ps,
    const std::vector<ExtColumnPlan>& extColumnPlans,
    const std::vector<ExtColumnValue>* extValues,
    double encodeProbMin, double encodeProbEps,
    double& geoMinX, double& geoMinY, double& geoMaxX, double& geoMaxY,
    uint64_t& totalRecordCount) {
    double scaledX = static_cast<double>(x);
    double scaledY = static_cast<double>(y);
    if (coordScale > 0) {
        scaledX *= coordScale;
        scaledY *= coordScale;
    }
    geoMinX = std::min(geoMinX, scaledX);
    geoMinY = std::min(geoMinY, scaledY);
    geoMaxX = std::max(geoMaxX, scaledX);
    geoMaxY = std::max(geoMaxY, scaledY);

    int64_t tx = 0;
    int64_t ty = 0;
    double tileLocalX = 0.0;
    double tileLocalY = 0.0;
    pm_core::epsg3857_to_tilecoord(scaledX, scaledY, zoom, tx, ty, tileLocalX, tileLocalY);
    if (tx < std::numeric_limits<int32_t>::min() || tx > std::numeric_limits<int32_t>::max() ||
        ty < std::numeric_limits<int32_t>::min() || ty > std::numeric_limits<int32_t>::max()) {
        error("%s: output tile coordinate is out of int32 range", __func__);
    }
    TileKey tileKey{static_cast<int32_t>(ty), static_cast<int32_t>(tx)};
    int32_t localX = static_cast<int32_t>(std::llround(tileLocalX * static_cast<double>(schema.extent) / 256.0));
    int32_t localY = static_cast<int32_t>(std::llround(tileLocalY * static_cast<double>(schema.extent) / 256.0));
    localX = std::clamp(localX, 0, static_cast<int32_t>(schema.extent) - 1);
    localY = std::clamp(localY, 0, static_cast<int32_t>(schema.extent) - 1);

    auto it = tileMap.find(tileKey);
    const bool inserted = it == tileMap.end();
    if (inserted) {
        it = tileMap.emplace(tileKey, AccumTileData(kCount, hasZ, extColumnPlans)).first;
    }
    it->second.append(localX, localY, featureIdx, z, countValue,
        ks, ps, encodeProbMin, encodeProbEps, probBlockSizes, extValues);
    ++totalRecordCount;
    return inserted;
}

nlohmann::json build_factor_model_metadata(
    const std::vector<uint32_t>& factorCounts,
    const std::vector<uint32_t>& keptPairs,
    const std::vector<std::string>& mergePrefixes) {
    if (factorCounts.empty()) {
        return nlohmann::json::object();
    }
    nlohmann::json out = nlohmann::json::object();
    nlohmann::json models = nlohmann::json::array();
    const bool onePerGroup = factorCounts.size() > 1 && keptPairs.size() == factorCounts.size();
    const bool hasPrefixes = !mergePrefixes.empty() && mergePrefixes.size() == factorCounts.size();
    if (onePerGroup || hasPrefixes) {
        for (size_t i = 0; i < factorCounts.size(); ++i) {
            if (factorCounts[i] == 0) {
                continue;
            }
            nlohmann::json model;
            if (hasPrefixes) {
                model["prefix"] = mergePrefixes[i];
            }
            model["model_index"] = i;
            model["K"] = factorCounts[i];
            if (i < keptPairs.size()) {
                model["top_k"] = keptPairs[i];
            }
            models.push_back(std::move(model));
        }
    } else {
        uint32_t totalK = 0;
        uint32_t totalTopK = 0;
        for (uint32_t k : factorCounts) {
            totalK += k;
        }
        for (uint32_t k : keptPairs) {
            totalTopK += k;
        }
        if (totalK > 0) {
            nlohmann::json model;
            model["prefix"] = "";
            model["K"] = totalK;
            if (totalTopK > 0) {
                model["top_k"] = totalTopK;
            }
            models.push_back(std::move(model));
        }
    }
    if (models.empty()) {
        return out;
    }
    out[pm_vector::PUNKST_FACTOR_MODELS_METADATA_KEY] = models;
    if (models.size() == 1 && models.front().contains("K")) {
        out["K"] = models.front()["K"];
    }
    return out;
}

std::vector<uint32_t> resolve_pmtiles_factor_counts(
    int32_t totalK,
    const std::vector<uint32_t>& keptPairs,
    const std::vector<uint32_t>& requestedFactorCounts,
    const char* context) {
    if (keptPairs.size() > 1) {
        if (requestedFactorCounts.empty()) {
            error("%s: writing PMTiles from an already merged input with %zu factor groups requires --Ks with one total factor count per group",
                  context, keptPairs.size());
        }
        if (requestedFactorCounts.size() != keptPairs.size()) {
            error("%s: --Ks expects %zu values, got %zu",
                  context, keptPairs.size(), requestedFactorCounts.size());
        }
        for (size_t i = 0; i < keptPairs.size(); ++i) {
            if (requestedFactorCounts[i] == 0) {
                error("%s: --Ks values must be positive", context);
            }
            if (requestedFactorCounts[i] < keptPairs[i]) {
                error("%s: --Ks value %u for group %zu is smaller than retained top-pair count %u",
                      context, requestedFactorCounts[i], i, keptPairs[i]);
            }
        }
        return requestedFactorCounts;
    }
    if (!requestedFactorCounts.empty()) {
        if (requestedFactorCounts.size() != 1) {
            error("%s: --Ks expects one value for single-model PMTiles output, got %zu",
                  context, requestedFactorCounts.size());
        }
        if (requestedFactorCounts.front() == 0) {
            error("%s: --Ks values must be positive", context);
        }
        return requestedFactorCounts;
    }
    return std::vector<uint32_t>{static_cast<uint32_t>(std::max(0, totalK))};
}

std::vector<uint32_t> factor_counts_from_sources(const std::vector<TileOperator*>& opPtrs) {
    std::vector<uint32_t> out;
    out.reserve(opPtrs.size());
    for (const TileOperator* op : opPtrs) {
        out.push_back(static_cast<uint32_t>(std::max(0, op->getFactorCount())));
    }
    return out;
}

std::string point_bin_layer_name(const std::string& outPrefix, int32_t bin) {
    return basename(outPrefix + "_bin" + std::to_string(bin));
}

template<class Read, class Emit>
size_t group_point_fragments(Read read, Emit emit) {
    PointEncodeJob job;
    size_t count = 0;
    SpillFragment fragment;
    for (uint64_t index = 0; read(fragment); ++index) {
        if (!job.fragments || !(job.key == fragment.key)) {
            if (job.fragments) {
                emit(job);
                ++count;
            }
            job = {fragment.key, index};
        }
        ++job.fragments;
        job.bytes = tile_memory_add(job.bytes, fragment.bytes);
        job.rows += fragment.rows;
    }
    if (job.fragments) {
        emit(job);
        ++count;
    }
    return count;
}

class PointPmtilesProgress {
public:
    PointPmtilesProgress(const char* phase, const char* unit, size_t total,
        std::optional<uint64_t> totalRows = std::nullopt, bool showJobPercentage = false)
        : phase_(phase), unit_(unit), total_(total), totalRows_(totalRows),
          showJobPercentage_(showJobPercentage) {
        if (totalRows_) {
            notice("%s: starting %zu %s (%" PRIu64 " indexed rows)", phase_, total_, unit_, *totalRows_);
        } else {
            notice("%s: starting %zu %s", phase_, total_, unit_);
        }
        reporter_ = std::thread([this] {
            std::unique_lock<std::mutex> lock(mutex_);
            while (!changed_.wait_for(lock, std::chrono::seconds(30), [this] { return stopped_; })) {
                lock.unlock();
                report(false);
                lock.lock();
            }
        });
    }

    ~PointPmtilesProgress() { stop(); }

    void startJob() {
        const std::lock_guard<std::mutex> lock(mutex_);
        ++active_;
    }

    void addScannedRows(uint64_t rows) {
        const std::lock_guard<std::mutex> lock(mutex_);
        rows_ += rows;
    }

    void completeJob() {
        const std::lock_guard<std::mutex> lock(mutex_);
        --active_;
        ++completed_;
    }

    void finish() {
        stop();
        report(true);
    }

private:
    void stop() {
        if (!reporter_.joinable()) return;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        changed_.notify_one();
        reporter_.join();
    }

    void report(bool complete) const {
        const char* status = complete ? "complete" : "progress";
        size_t completed, active;
        uint64_t rows;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            completed = completed_;
            active = active_;
            rows = rows_;
        }
        const auto duration = std::chrono::steady_clock::now() - started_;
        char elapsed[32];
        if (complete) {
            std::snprintf(elapsed, sizeof(elapsed), "%.1f s", std::chrono::duration<double>(duration).count());
        } else {
            const auto seconds = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(duration).count());
            if (seconds >= 3600) {
                std::snprintf(elapsed, sizeof(elapsed), "%" PRIu64 ":%02" PRIu64 ":%02" PRIu64,
                    seconds / 3600, seconds / 60 % 60, seconds % 60);
            } else {
                std::snprintf(elapsed, sizeof(elapsed), "%" PRIu64 ":%02" PRIu64, seconds / 60, seconds % 60);
            }
        }
        if (totalRows_ && !complete) {
            const double percent = *totalRows_ > 0 ? 100.0 * rows / *totalRows_ : 0.0;
            notice("%s: %s, %zu/%zu %s completed, %.2f%% of %.1fM rows scanned, %zu active, %s elapsed",
                phase_, status, completed, total_, unit_, percent, *totalRows_ / 1e6, active, elapsed);
        } else if (totalRows_) {
            notice("%s: %s, %zu/%zu %s completed, %" PRIu64 "/%" PRIu64
                " rows scanned, %zu active, %s elapsed",
                phase_, status, completed, total_, unit_, rows, *totalRows_, active, elapsed);
        } else if (showJobPercentage_ && !complete) {
            const double percent = total_ > 0 ? 100.0 * completed / total_ : 0.0;
            char total[32];
            if (total_ >= 1000000) {
                std::snprintf(total, sizeof(total), "%.1fM", total_ / 1e6);
            } else if (total_ >= 1000) {
                std::snprintf(total, sizeof(total), "%.1fK", total_ / 1e3);
            } else {
                std::snprintf(total, sizeof(total), "%zu", total_);
            }
            notice("%s: %s, %.2f%% of %s %s completed, %zu active, %s elapsed",
                phase_, status, percent, total, unit_, active, elapsed);
        } else {
            notice("%s: %s, %zu/%zu %s completed, %zu active, %s elapsed",
                phase_, status, completed, total_, unit_, active, elapsed);
        }
    }

    const char* phase_;
    const char* unit_;
    size_t total_;
    std::optional<uint64_t> totalRows_;
    bool showJobPercentage_;
    const std::chrono::steady_clock::time_point started_ = std::chrono::steady_clock::now();
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    bool stopped_ = false;
    size_t active_ = 0;
    size_t completed_ = 0;
    uint64_t rows_ = 0;
    std::thread reporter_;
};

uint64_t indexed_query_rows(const TileReader& reader, const std::vector<TileKey>& tiles) {
    return std::accumulate(tiles.begin(), tiles.end(), uint64_t{0},
        [&](uint64_t rows, const TileKey& tile) { return rows + reader.getTileRecordCount(tile); });
}

template<class Estimate, class Scan>
PointPmtilesResult run_point_pmtiles_pipeline(size_t count, const char* scanUnit, uint64_t indexedRows,
    int threads, uint64_t maxRamBytes,
    const std::filesystem::path& tempDir, const std::string& outPrefix, size_t kCount, bool hasZ,
    const pm_vector::FeatureTableSchema& schema,
    const pm_vector::GlobalStringDictionary& dictionary, const std::vector<ExtColumnPlan>& extColumns,
    const TileOperator::MltPmtilesOptions& options, Estimate estimate, Scan scan) {
    const auto zoom = static_cast<uint8_t>(options.zoom);
    TileWorkScheduler scheduler(threads, maxRamBytes);
    PointPmtilesResult result;
    PointPmtilesProgress scanProgress("PMTiles scan", scanUnit, count, indexedRows);
    result.scratch = std::make_unique<ScopedTempDir>(tempDir);
    result.blobFile = (result.scratch->path / "encoded.tiles").string();
    result.ramTarget = maxRamBytes;

    const auto metadataCapacity = [&](size_t recordSize) {
        return std::clamp<uint64_t>(maxRamBytes / 64 / recordSize, 1, 65536);
    };
    std::optional<FixedRecordSorter<SpillFragment, SpillFragmentLess>> fragmentSorter;
    if (maxRamBytes) {
        fragmentSorter.emplace(result.scratch->path / "fragments", metadataCapacity(sizeof(SpillFragment)),
            SpillFragmentLess{});
    }
    std::mutex fragmentMutex;

    const uint64_t batchBytes = maxRamBytes
        ? std::clamp<uint64_t>(maxRamBytes / (16 * scheduler.slots()), 64 << 10, 64 << 20)
        : (64 << 20);
    std::vector<PmtilesSpillShard> shards(std::min(count, scheduler.slots()));
    for (size_t slot = 0; slot < shards.size(); ++slot) {
        const auto path = result.scratch->path / ("rows." + std::to_string(slot));
        shards[slot].fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (shards[slot].fd < 0) error("%s: cannot open spill file %s", __func__, path.c_str());
    }
    std::mutex resultMutex;
    scheduler.run(count, "PMTiles scan", [&](size_t index) {
        return tile_memory_add(estimate(index), batchBytes * 4 * scheduler.slots());
    }, [&](size_t index, size_t slot) {
        scanProgress.startJob();
        auto& shard = shards[slot];
        const auto runBatch = [&](const auto& process) {
            AnnotatePmtilesState state;
            std::unordered_set<std::string> missingFeatures, missingBins;
            state.batchBytes = batchBytes;
            state.missingBinFeatures = &missingBins;
            state.flush = [&](AnnotatePmtilesState& batch) {
                std::vector<SpillFragment> spillRefs;
                auto writeTiles = [&](const auto& map, int32_t bin) {
                    for (const auto& kv : map) {
                        auto bytes = serialize_accum_tile_data(kv.second);
                        if (!write_all(shard.fd, bytes.data(), bytes.size())) {
                            error("PMTiles scan: cannot write spill fragment");
                        }
                        auto& refs = fragmentSorter ? spillRefs : shard.fragments;
                        refs.push_back({{bin, kv.first}, slot, shard.offset,
                            bytes.size(), static_cast<uint32_t>(kv.second.size())});
                        shard.offset += bytes.size();
                    }
                };
                {
                    const std::lock_guard<std::mutex> lock(shard.mutex);
                    writeTiles(batch.allTileMap, -1);
                    for (const auto& bin : batch.binTileMaps) writeTiles(bin.second, bin.first);
                }
                batch.allTileMap.clear();
                batch.binTileMaps.clear();
                batch.pendingBytes = 0;
                if (!spillRefs.empty()) {
                    const std::lock_guard<std::mutex> lock(fragmentMutex);
                    for (const auto& ref : spillRefs) fragmentSorter->append(ref);
                }
            };
            scanProgress.addScannedRows(process(state, missingFeatures));
            state.flush(state);
            const std::lock_guard<std::mutex> lock(resultMutex);
            result.totalRecordCount += state.allMoleculesCount;
            result.geoMinX = std::min(result.geoMinX, state.geoMinX);
            result.geoMinY = std::min(result.geoMinY, state.geoMinY);
            result.geoMaxX = std::max(result.geoMaxX, state.geoMaxX);
            result.geoMaxY = std::max(result.geoMaxY, state.geoMaxY);
            for (const auto& kv : state.binMoleculeCounts) result.binRecordCounts[kv.first] += kv.second;
            result.missingPackagingFeatures.merge(missingFeatures);
            result.missingBinFeatures.merge(missingBins);
        };
        scan(index, runBatch, result.scratch->path);
        scanProgress.completeJob();
    });
    scanProgress.finish();

    std::vector<SpillFragment> fragments;
    std::vector<PointEncodeJob> largeJobs, smallJobs;
    std::unique_ptr<RandomAccessFile> fragmentFile;
    std::ifstream largeInput, smallInput;
    std::optional<FixedRecordSorter<PointArchiveRef, PointArchiveRefLess>> archiveSorter;
    size_t nJobs;
    if (fragmentSorter) {
        const auto path = fragmentSorter->finish();
        fragmentSorter.reset();
        fragmentFile = std::make_unique<RandomAccessFile>(path);
        std::ifstream in(path, std::ios::binary);
        const auto smallJobsPath = result.scratch->path / "encode.small";
        std::ofstream out(smallJobsPath, std::ios::binary);
        if (!in || !out) error("PMTiles encode: cannot open job index files");
        FixedRecordSorter<PointEncodeJob, PointEncodeJobCostOrder> largeSorter(
            result.scratch->path / "encode.large", metadataCapacity(sizeof(PointEncodeJob)),
            PointEncodeJobCostOrder{});
        int32_t lastBin = -1;
        nJobs = group_point_fragments(
            [&](SpillFragment& fragment) { return read_fixed_record(in, fragment); },
            [&](const PointEncodeJob& job) {
                if (job.key.binId >= 0 && job.key.binId != lastBin) ++result.archiveCount;
                lastBin = job.key.binId;
                if (job.large()) largeSorter.append(job);
                else out.write(reinterpret_cast<const char*>(&job), sizeof(job));
            });
        out.close();
        if (!out) error("PMTiles encode: cannot write job index");
        largeInput.open(largeSorter.finish(), std::ios::binary);
        smallInput.open(smallJobsPath, std::ios::binary);
        if (!largeInput || !smallInput) error("PMTiles encode: cannot open job index");
        archiveSorter.emplace(result.scratch->path / "archives",
            metadataCapacity(sizeof(PointArchiveRef)), PointArchiveRefLess{});
    } else {
        size_t fragmentCount = 0;
        for (const auto& shard : shards) fragmentCount += shard.fragments.size();
        fragments.reserve(fragmentCount);
        for (auto& shard : shards) {
            fragments.insert(fragments.end(), shard.fragments.begin(), shard.fragments.end());
            std::vector<SpillFragment>().swap(shard.fragments);
        }
        std::sort(fragments.begin(), fragments.end(), SpillFragmentLess{});
        size_t next = 0;
        nJobs = group_point_fragments([&](SpillFragment& fragment) {
            if (next == fragments.size()) return false;
            fragment = fragments[next++];
            return true;
        }, [&](const PointEncodeJob& job) {
            (job.large() ? largeJobs : smallJobs).push_back(job);
        });
        std::sort(largeJobs.begin(), largeJobs.end(), PointEncodeJobCostOrder{});
    }

    const std::string encodeUnit = "zoom " + std::to_string(zoom) + " tile payloads";
    PointPmtilesProgress encodeProgress("PMTiles encode", encodeUnit.c_str(), nJobs,
        std::nullopt, /*showJobPercentage=*/true);
    std::ofstream blob(result.blobFile, std::ios::binary | std::ios::trunc);
    if (!blob) error("%s: cannot open encoded tile store %s", __func__, result.blobFile.c_str());
    uint64_t blobOffset = 0;
    const size_t waveLimit = std::min<size_t>(8, scheduler.slots());
    const uint64_t waveAllowance = maxRamBytes
        ? std::min<uint64_t>(64 << 20, maxRamBytes / 8 / scheduler.slots())
        : (64 << 20);
    const size_t stringColumns = std::count_if(extColumns.begin(), extColumns.end(),
        [](const ExtColumnPlan& col) { return col.type == pm_vector::ScalarType::STRING; });
    const auto fragmentCharge = [&](const SpillFragment& part) {
        // Charge the serialized and decoded buffers, string objects and
        // allocations, and the decoded column containers.
        return tile_memory_bytes(2.0L * part.bytes +
            static_cast<long double>(part.rows) * stringColumns * (sizeof(std::string) + 32) +
            sizeof(AccumTileData) + 256.0L * (kCount + extColumns.size()));
    };
    const auto encode = [&](const PointEncodeJob& job, uint64_t assemblyAllowance) {
        encodeProgress.startJob();
        const auto& key = job.key;
        if (job.rows > UINT32_MAX) error("PMTiles encode: too many records in destination tile");
        AccumTileData merged(kCount, hasZ, extColumns);
        merged.reserve(job.rows);
        const auto decode = [&](const SpillFragment& part, std::vector<char>& bytes) {
            bytes.resize(part.bytes);
            if (!read_exact_at(shards[part.shard].fd, part.offset, bytes.data(), bytes.size())) {
                error("PMTiles encode: cannot read spill fragment");
            }
            auto decoded = deserialize_accum_tile_data(bytes, kCount, hasZ, extColumns);
            if (decoded.size() != part.rows) error("PMTiles encode: spill fragment row count mismatch");
            return decoded;
        };
        std::vector<char> serialBytes;
        const auto appendSerial = [&](const SpillFragment& part) {
            auto decoded = decode(part, serialBytes);
            merged.appendFragments(&decoded, 1, false);
        };
        std::array<SpillFragment, 8> wave;
        size_t waveSize = 0;
        uint64_t waveBytes = 0;
        const auto flushWave = [&] {
            if (waveSize == 0) return;
            if (waveSize == 1) {
                appendSerial(wave[0]);
                std::vector<char>().swap(serialBytes);
            } else {
                std::vector<AccumTileData> decoded(waveSize);
                tbb::parallel_for(size_t{0}, waveSize, [&](size_t i) {
                    std::vector<char> bytes;
                    decoded[i] = decode(wave[i], bytes);
                });
                merged.appendFragments(decoded.data(), decoded.size(), true);
            }
            waveSize = 0;
            waveBytes = 0;
        };
        const auto append = [&](const SpillFragment& part) {
            if (assemblyAllowance == 0) {
                appendSerial(part);
                return;
            }
            const uint64_t charge = fragmentCharge(part);
            if (waveSize == waveLimit || charge > assemblyAllowance - waveBytes) flushWave();
            if (charge > assemblyAllowance) {
                appendSerial(part);
                std::vector<char>().swap(serialBytes);
            } else {
                wave[waveSize++] = part;
                waveBytes += charge;
            }
        };
        if (fragmentFile) {
            // The fragment stream is sorted by tile. Read small blocks of
            // references so even one large tile needs no in-memory index.
            std::array<SpillFragment, 128> refs;
            for (uint64_t i = 0; i < job.fragments;) {
                const size_t count = std::min<uint64_t>(refs.size(), job.fragments - i);
                fragmentFile->read_into((job.first + i) * sizeof(SpillFragment),
                    refs.data(), count * sizeof(SpillFragment));
                for (size_t j = 0; j < count; ++j) append(refs[j]);
                i += count;
            }
        } else {
            for (uint64_t i = 0; i < job.fragments; ++i) append(fragments[job.first + i]);
        }
        flushWave();
        if (merged.size() != job.rows) error("PMTiles encode: destination tile row count mismatch");
        std::vector<char>().swap(serialBytes);
        auto layer = schema;
        if (key.binId >= 0) layer.layerName = point_bin_layer_name(outPrefix, key.binId);
        auto encoded = encode_accum_tile_payload(key.tile, zoom, layer, std::move(merged), dictionary,
            options.write_mvt_pmtiles, options.gzipLevel, job.large(), scheduler.slots() > 1);
        if (encoded.compressedData.size() > UINT32_MAX) {
            error("PMTiles encode: compressed destination tile exceeds archive size limit");
        }
        const uint32_t length = static_cast<uint32_t>(encoded.compressedData.size());
        {
            const std::lock_guard<std::mutex> lock(resultMutex);
            blob.write(encoded.compressedData.data(), length);
            if (!blob) error("PMTiles encode: failed writing encoded tile store");
            const pm_core::StoredTilePayloadRef ref{encoded.tileId, encoded.z, encoded.x, encoded.y,
                encoded.featureCount, blobOffset, length};
            if (archiveSorter) archiveSorter->append({key.binId, ref});
            else result.archives[key.binId].push_back(ref);
            blobOffset += length;
        }
        encodeProgress.completeJob();
    };
    PointEncodeQueue large(largeJobs, largeInput, 2 * scheduler.slots());
    PointEncodeQueue small(smallJobs, smallInput, 2 * scheduler.slots());
    const double memoryWait = run_point_encode_jobs(scheduler, nJobs, waveAllowance, large, small, encode);
    blob.close();
    if (!blob) error("%s: failed closing encoded tile store", __func__);
    if (archiveSorter) result.archiveRefsFile = archiveSorter->finish();
    encodeProgress.finish();
    if (maxRamBytes) notice("PMTiles encode: waited %.2f s for RAM admission", memoryWait);
    return result;
}

void write_point_pmtiles_archives(PointPmtilesResult& result, const std::string& outPrefix,
    const pm_vector::FeatureTableSchema& schema, const GeneBinInfo* bins,
    const TileOperator::MltPmtilesOptions& mltOptions, size_t dictionarySize,
    const std::string& generator, const nlohmann::json& factorMetadata) {
    pm_vector::SingleLayerVectorPmtilesOptions options;
    options.schema = schema;
    options.geometryType = pm_vector::VectorGeometryType::Point;
    options.tileType = mltOptions.write_mvt_pmtiles ? pmtiles::TILETYPE_MVT : pmtiles::TILETYPE_MLT;
    options.totalRecordCount = result.totalRecordCount;
    options.coordScale = mltOptions.coordScale;
    options.featureDictionarySize = dictionarySize;
    options.outputZoom = static_cast<uint8_t>(mltOptions.zoom);
    options.geoMinX = result.geoMinX;
    options.geoMinY = result.geoMinY;
    options.geoMaxX = result.geoMaxX;
    options.geoMaxY = result.geoMaxY;
    options.generator = generator;
    options.description = mltOptions.write_mvt_pmtiles
        ? "Generated PMTiles by punkst for MVT points"
        : "Generated PMTiles by punkst for MLT points";
    options.extraMetadata = factorMetadata;
    const std::string allOutFile = outPrefix + (bins != nullptr ? "_all" : "") + ".pmtiles";
    const bool spilled = !result.archiveRefsFile.empty();
    if (!spilled) {
        result.archives.try_emplace(-1);
        result.archiveCount = bins ? result.archives.size() : 1;
    }
    PointPmtilesProgress writeProgress("PMTiles write", "archives", result.archiveCount);
    const auto writeArchive = [&](int32_t bin, std::vector<pm_core::StoredTilePayloadRef> tiles) {
        writeProgress.startJob();
        std::string filename = allOutFile;
        if (bin >= 0) {
            options.schema.layerName = point_bin_layer_name(outPrefix, bin);
            options.totalRecordCount = result.binRecordCounts.at(bin);
            filename = outPrefix + "_bin" + std::to_string(bin) + ".pmtiles";
        }
        if (mltOptions.verbose) {
            notice("PMTiles write: writing %zu tiles to %s", tiles.size(), filename.c_str());
        }
        pm_vector::write_single_layer_vector_pmtiles_archive_from_blob(filename, result.blobFile,
            std::move(tiles), options);
        writeProgress.completeJob();
    };
    if (spilled) {
        std::ifstream in(result.archiveRefsFile, std::ios::binary);
        if (!in) error("PMTiles write: cannot open archive reference index");
        const uint64_t maxIndexTiles = result.ramTarget / 256;
        PointArchiveRef ref;
        int32_t bin = -1;
        std::vector<pm_core::StoredTilePayloadRef> tiles;
        while (read_fixed_record(in, ref)) {
            if (ref.binId != bin) {
                writeArchive(bin, std::move(tiles));
                tiles.clear();
                bin = ref.binId;
            }
            if (tiles.size() == maxIndexTiles) {
                warning("PMTiles write: archive index for %s may exceed the RAM target",
                    bin < 0 ? allOutFile.c_str() : point_bin_layer_name(outPrefix, bin).c_str());
            }
            tiles.push_back(ref.payload);
        }
        writeArchive(bin, std::move(tiles));
    } else {
        for (auto& [bin, tiles] : result.archives) writeArchive(bin, std::move(tiles));
    }

    if (bins != nullptr) {
        bins->write_gene_bin_info_json(outPrefix + ".bin_counts.json");
        write_pmtiles_index_tsv(outPrefix + ".pmtiles_index.tsv", outPrefix,
            result.totalRecordCount, bins->entries.size(), result.binRecordCounts, *bins);
    }
    writeProgress.finish();
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - result.started).count();
    notice("PMTiles packaging complete in %.1f s, output prefix %s", elapsed, outPrefix.c_str());
}

} // namespace

void TileOperator::exportPMTiles(const std::string& pmtilesFile,
    const std::string& outPrefix,
    const ExportPmtilesOptions& options) {
    if (outPrefix.empty() || outPrefix == "-") {
        error("%s: PMTiles export requires a concrete output prefix", __func__);
    }
    if (!options.polygon && options.tileSize <= 0) {
        error("%s: PMTiles export requires a positive --tile-size", __func__);
    }
    const pm_core::LoadedPmtilesArchive archive =
        pm_core::load_pmtiles_archive(pmtilesFile);
    const bool isMvt = archive.header.tile_type == pmtiles::TILETYPE_MVT;
    const bool isMlt = archive.header.tile_type == pmtiles::TILETYPE_MLT;
    if (!isMvt && !isMlt) {
        error("%s: expected PMTiles tile type MLT (0x06) or MVT (0x01), got %u", __func__,
            static_cast<unsigned>(archive.header.tile_type));
    }
    if (archive.entries.empty()) {
        error("%s: PMTiles archive %s has no tile entries", __func__, pmtilesFile.c_str());
    }
    if (archive.metadata.contains("coordinate_mode")) {
        const std::string coordinateMode = archive.metadata["coordinate_mode"].get<std::string>();
        if (coordinateMode != "epsg3857") {
            error("%s: unsupported PMTiles coordinate_mode '%s'", __func__, coordinateMode.c_str());
        }
    }
    const double coordScale = export_coord_scale_from_metadata(archive.metadata);
    ExportRegionFilter regionFilter = build_export_region_filter(options);
    if (regionFilter.hasPolygon) {
        notice("Prepared PMTiles export region loaded from %s: bounding box [%.2f, %.2f, %.2f, %.2f], %lu union paths, %lu component bboxes",
            options.geojsonFile.c_str(),
            regionFilter.polygon.bbox_f.xmin, regionFilter.polygon.bbox_f.ymin,
            regionFilter.polygon.bbox_f.xmax, regionFilter.polygon.bbox_f.ymax,
            regionFilter.polygon.union_paths.size(), regionFilter.polygon.comp_bbox.size());
        if (regionFilter.polygon.empty()) {
            warning("%s: prepared export region is empty", __func__);
            return;
        }
    }

    if (options.polygon) {
        if (options.zoom > 31) {
            error("%s: --zoom must be in [0, 31]", __func__);
        }
        const uint8_t exportZoom = (options.zoom >= 0)
            ? static_cast<uint8_t>(options.zoom)
            : archive.header.max_zoom;
        const auto firstExportZoomIt = std::find_if(archive.entries.begin(), archive.entries.end(),
            [&](const pmtiles::entry_zxy& entry) {
                return entry.z == exportZoom;
            });
        if (firstExportZoomIt == archive.entries.end()) {
            error("%s: PMTiles archive %s has no entries at export zoom %u",
                __func__, pmtilesFile.c_str(), static_cast<unsigned>(exportZoom));
        }
        const std::string tsvFile = outPrefix + ".tsv";
        FILE* fp = std::fopen(tsvFile.c_str(), "w");
        if (!fp) {
            error("%s: cannot open TSV output %s", __func__, tsvFile.c_str());
        }
        bool headerWritten = false;
        size_t rowsWritten = 0;
        pm_vector::FeatureTableSchema referenceSchema;
        bool haveSchema = false;
        for (const auto& entry : archive.entries) {
            if (entry.z != exportZoom) {
                continue;
            }
            const std::string rawTile =
                pm_core::read_pmtiles_tile_payload(*archive.reader, archive.header, entry);
            mvt_pmtiles::ExportNumericProperties original;
            const pm_vector::DecodedPolygonTile decoded = isMvt
                ? mvt_pmtiles::decode_polygon_tile(rawTile, /*normalizeMixedProperties=*/true, &original)
                : mlt_pmtiles::decode_polygon_tile(rawTile);
            if (!haveSchema) {
                referenceSchema = decoded.schema;
                haveSchema = true;
            } else if (referenceSchema.columns.size() != decoded.schema.columns.size()) {
                error("%s: inconsistent polygon schema across PMTiles tiles", __func__);
            }
            if (!headerWritten) {
                std::string header = "#x\ty\tvertices";
                if (!decoded.tile.featureIds.empty()) {
                    header += "\tfeature_id";
                }
                for (const auto& col : decoded.schema.columns) {
                    header.push_back('\t');
                    header += col.name;
                }
                header.push_back('\n');
                if (std::fprintf(fp, "%s", header.c_str()) < 0) {
                    std::fclose(fp);
                    error("%s: failed writing polygon TSV header", __func__);
                }
                headerWritten = true;
            }
            const double localScale = (decoded.schema.extent > 0)
                ? (256.0 / static_cast<double>(decoded.schema.extent))
                : 1.0;
            for (size_t row = 0; row < decoded.tile.size(); ++row) {
                const uint32_t begin = decoded.tile.ringOffsets[row];
                const uint32_t end = decoded.tile.ringOffsets[row + 1u];
                if (end <= begin) {
                    continue;
                }
                std::vector<std::pair<double, double>> vertices;
                vertices.reserve(end - begin);
                double cx = 0.0;
                double cy = 0.0;
                for (uint32_t i = begin; i < end; ++i) {
                    double scaledX = 0.0;
                    double scaledY = 0.0;
                    pm_core::tilecoord_to_epsg3857(entry.x, entry.y,
                        static_cast<double>(decoded.tile.localX[i]) * localScale,
                        static_cast<double>(decoded.tile.localY[i]) * localScale,
                        entry.z, scaledX, scaledY);
                    const double x = scaledX / coordScale;
                    const double y = scaledY / coordScale;
                    vertices.emplace_back(x, y);
                    cx += x;
                    cy += y;
                }
                cx /= static_cast<double>(vertices.size());
                cy /= static_cast<double>(vertices.size());
                std::string line = fp_to_string(cx, options.coordDigits);
                line.push_back('\t');
                line += fp_to_string(cy, options.coordDigits);
                line += "\t[";
                for (size_t i = 0; i < vertices.size(); ++i) {
                    if (i > 0) {
                        line.push_back(',');
                    }
                    line += "[";
                    line += fp_to_string(vertices[i].first, options.coordDigits);
                    line.push_back(',');
                    line += fp_to_string(vertices[i].second, options.coordDigits);
                    line += "]";
                }
                line += "]";
                if (!decoded.tile.featureIds.empty()) {
                    line.push_back('\t');
                    line += std::to_string(decoded.tile.featureIds[row]);
                }
                for (size_t c = 0; c < decoded.schema.columns.size(); ++c) {
                    line.push_back('\t');
                    const auto& schema = decoded.schema.columns[c];
                    const auto& column = decoded.tile.columns[c];
                    const bool present = !schema.nullable || column.present.empty() || column.present[row];
                    line += present ? format_present_export_value(schema, column, row, original.at(c, row), false, options)
                                    : "NA";
                }
                line.push_back('\n');
                if (std::fwrite(line.data(), 1, line.size(), fp) != line.size()) {
                    std::fclose(fp);
                    error("%s: failed writing polygon TSV row", __func__);
                }
                ++rowsWritten;
            }
        }
        std::fclose(fp);
        notice("%s: exported %zu polygon rows to %s", __func__, rowsWritten, tsvFile.c_str());
        return;
    }

    bool haveSchema = false;
    bool wroteAny = false;
    pm_vector::FeatureTableSchema referenceSchema;
    std::vector<ExportColumnPlan> columnPlan;
    std::vector<std::string> headerColumns;
    std::map<TileKey, ExportTextTile> tileBuckets;
    Rectangle<float> writtenBox;
    size_t zSchemaIndex = 0;
    bool hasZColumn = false;
    size_t candidateEntryCount = 0;
    if (options.zoom > 31) {
        error("%s: --zoom must be in [0, 31]", __func__);
    }
    const uint8_t exportZoom = (options.zoom >= 0)
        ? static_cast<uint8_t>(options.zoom)
        : archive.header.max_zoom;
    const auto firstMaxZoomIt = std::find_if(archive.entries.begin(), archive.entries.end(),
        [&](const pmtiles::entry_zxy& entry) {
            return entry.z == exportZoom;
        });
    if (firstMaxZoomIt == archive.entries.end()) {
        error("%s: PMTiles archive %s has no entries at export zoom %u",
            __func__, pmtilesFile.c_str(), static_cast<unsigned>(exportZoom));
    }

    for (const auto& entry : archive.entries) {
        if (entry.z != exportZoom) {
            continue;
        }
        const Rectangle<float> entryRect =
            geo_tile_rect_to_coord_rect(pmtiles_entry_rect_epsg3857(entry), coordScale);
        if (export_region_requested(options) &&
            !export_entry_matches_region(entryRect, regionFilter)) {
            continue;
        }
        ++candidateEntryCount;
        const std::string rawTile =
            pm_core::read_pmtiles_tile_payload(*archive.reader, archive.header, entry);
        mvt_pmtiles::ExportNumericProperties original;
        const pm_vector::DecodedPointTile decoded = isMvt
            ? mvt_pmtiles::decode_point_tile(rawTile, /*normalizeMixedProperties=*/true, &original)
            : mlt_pmtiles::decode_point_tile(rawTile);
        if (!haveSchema) {
            referenceSchema = decoded.schema;
            columnPlan = build_export_column_plan(referenceSchema, headerColumns);
            zSchemaIndex = find_schema_column_index(referenceSchema, "z");
            hasZColumn = (zSchemaIndex < referenceSchema.columns.size());
            if (regionFilter.hasZRange && !hasZColumn) {
                error("%s: z-range filtering requires exported PMTiles rows with a z column", __func__);
            }
            haveSchema = true;
        } else {
            if (isMvt) {
                if (referenceSchema.columns.size() != decoded.schema.columns.size()) {
                    error("%s: inconsistent MVT schema column count across PMTiles tiles", __func__);
                }
                for (size_t i = 0; i < referenceSchema.columns.size(); ++i) {
                    if (referenceSchema.columns[i].name != decoded.schema.columns[i].name) {
                        error("%s: inconsistent MVT schema column name %zu across PMTiles tiles", __func__, i);
                    }
                }
            } else {
                validate_export_schema_compatible(referenceSchema, decoded.schema);
            }
        }

        const size_t rowCount = decoded.tile.size();
        const double localScale = (decoded.schema.extent > 0)
            ? (256.0 / static_cast<double>(decoded.schema.extent))
            : 1.0;
        for (size_t row = 0; row < rowCount; ++row) {
            double scaledX = 0.0;
            double scaledY = 0.0;
            pm_core::tilecoord_to_epsg3857(entry.x, entry.y,
                static_cast<double>(decoded.tile.localX[row]) * localScale,
                static_cast<double>(decoded.tile.localY[row]) * localScale,
                entry.z, scaledX, scaledY);
            const double x = scaledX / coordScale;
            const double y = scaledY / coordScale;
            const float xf = static_cast<float>(x);
            const float yf = static_cast<float>(y);
            const TileKey outTile = pt2tile(x, y, options.tileSize);
            if (!export_row_matches_spatial_region(xf, yf, outTile, regionFilter)) {
                continue;
            }
            if (regionFilter.hasZRange && !export_z_in_range(decoded.schema.columns[zSchemaIndex],
                decoded.tile.columns[zSchemaIndex], row, original.at(zSchemaIndex, row), regionFilter)) {
                continue;
            }
            auto [it, inserted] = tileBuckets.emplace(outTile, ExportTextTile(outTile.row, outTile.col));
            (void)inserted;
            ExportTextTile& bucket = it->second;

            std::string line = fp_to_string(x, options.coordDigits);
            line.push_back('\t');
            line += fp_to_string(y, options.coordDigits);
            for (const auto& plan : columnPlan) {
                line.push_back('\t');
                line += format_export_column_value(
                    decoded.schema.columns[plan.schemaIndex], decoded.tile,
                    decoded.tile.columns[plan.schemaIndex], row,
                    plan, original.at(plan.schemaIndex, row), options);
            }
            line.push_back('\n');
            bucket.text += line;
            ++bucket.entry.n;
            bucket.entry.extendToInclude(xf, yf);
            if (!wroteAny) {
                writtenBox = Rectangle<float>(xf, yf, xf, yf);
                wroteAny = true;
            } else {
                writtenBox.extendToInclude(xf, yf);
            }
        }
    }

    if (!haveSchema) {
        const std::string rawTile =
            pm_core::read_pmtiles_tile_payload(*archive.reader, archive.header, *firstMaxZoomIt);
        const pm_vector::DecodedPointTile decoded = isMvt
            ? mvt_pmtiles::decode_point_tile(rawTile, /*normalizeMixedProperties=*/true)
            : mlt_pmtiles::decode_point_tile(rawTile);
        referenceSchema = decoded.schema;
        columnPlan = build_export_column_plan(referenceSchema, headerColumns);
        zSchemaIndex = find_schema_column_index(referenceSchema, "z");
        hasZColumn = (zSchemaIndex < referenceSchema.columns.size());
        if (regionFilter.hasZRange && !hasZColumn) {
            error("%s: z-range filtering requires exported PMTiles rows with a z column", __func__);
        }
        haveSchema = true;
    }

    const std::string tsvFile = outPrefix + ".tsv";
    const std::string indexFile = outPrefix + ".index";
    FILE* fp = std::fopen(tsvFile.c_str(), "w");
    if (!fp) {
        error("%s: cannot open TSV output %s", __func__, tsvFile.c_str());
    }
    const int fdIndex = open(indexFile.c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
    if (fdIndex < 0) {
        std::fclose(fp);
        error("%s: cannot open index output %s", __func__, indexFile.c_str());
    }

    std::string header = "#";
    for (size_t i = 0; i < headerColumns.size(); ++i) {
        if (i > 0) {
            header.push_back('\t');
        }
        header += headerColumns[i];
    }
    header.push_back('\n');
    if (std::fprintf(fp, "%s", header.c_str()) < 0) {
        std::fclose(fp);
        close(fdIndex);
        error("%s: failed writing TSV header", __func__);
    }

    IndexHeader idxHeader;
    idxHeader.magic = PUNKST_INDEX_MAGIC;
    idxHeader.mode = 0;
    if (std::find(headerColumns.begin(), headerColumns.end(), "z") != headerColumns.end()) {
        idxHeader.mode |= 0x10u;
    }
    idxHeader.tileSize = options.tileSize;
    idxHeader.pixelResolution = -1.0f;
    idxHeader.pixelResolutionZ = -1.0f;
    idxHeader.recordSize = 0;
    idxHeader.featureCount = 0;
    idxHeader.featureNameSize = 0;
    const std::vector<uint32_t> exportKvec = infer_export_kvec(headerColumns);
    idxHeader.packKvec(exportKvec);
    if (!write_all(fdIndex, &idxHeader, sizeof(idxHeader))) {
        std::fclose(fp);
        close(fdIndex);
        error("%s: failed writing index header", __func__);
    }

    long currentOffset = std::ftell(fp);
    for (auto& kv : tileBuckets) {
        ExportTextTile& bucket = kv.second;
        bucket.entry.st = static_cast<uint64_t>(currentOffset);
        if (!bucket.text.empty()) {
            if (std::fwrite(bucket.text.data(), 1, bucket.text.size(), fp) != bucket.text.size()) {
                std::fclose(fp);
                close(fdIndex);
                error("%s: failed writing TSV tile bucket", __func__);
            }
        }
        currentOffset = std::ftell(fp);
        bucket.entry.ed = static_cast<uint64_t>(currentOffset);
        if (!write_all(fdIndex, &bucket.entry, sizeof(bucket.entry))) {
            std::fclose(fp);
            close(fdIndex);
            error("%s: failed writing index entry", __func__);
        }
    }

    if (wroteAny) {
        idxHeader.xmin = writtenBox.xmin;
        idxHeader.xmax = writtenBox.xmax;
        idxHeader.ymin = writtenBox.ymin;
        idxHeader.ymax = writtenBox.ymax;
        if (lseek(fdIndex, 0, SEEK_SET) < 0) {
            std::fclose(fp);
            close(fdIndex);
            error("%s: failed seeking index header for finalization", __func__);
        }
        if (!write_all(fdIndex, &idxHeader, sizeof(idxHeader))) {
            std::fclose(fp);
            close(fdIndex);
            error("%s: failed finalizing index header", __func__);
        }
    }

    std::fclose(fp);
    close(fdIndex);
    notice("%s: exported %zu PMTiles tiles (%zu candidate source tiles) to %s and %s",
        __func__, tileBuckets.size(), candidateEntryCount, tsvFile.c_str(), indexFile.c_str());
}

void TileOperator::writeMltPmtiles(const std::string& outPrefix,
    const MltPmtilesOptions& mltOptions,
    std::vector<uint32_t> k2keep,
    const std::vector<std::string>& mergePrefixes) {
    if (isTextInput() || !hasFeatureIndex()) {
        error("%s: direct PMTiles export requires feature-bearing binary input", __func__);
    }
    if (k_ <= 0) {
        error("%s: input does not carry top-k payloads; export requires binary decode output with factor assignments", __func__);
    }
    if (mltOptions.zoom < 0 || mltOptions.zoom > 31) {
        error("%s: EPSG:3857 mode requires a zoom in [0, 31]", __func__);
    }
    if (mltOptions.encode_prob_min > 1.0) {
        error("%s: encodeProbMin must be <= 1", __func__);
    }
    if (mltOptions.encode_prob_eps > 1.0) {
        error("%s: encodeProbEps must be <= 1", __func__);
    }
    if (k2keep.size() == 0) {
        if (!kvec_.empty()) {
            k2keep = kvec_;
        } else {
            k2keep.push_back(static_cast<uint32_t>(k_));
        }
    }

    const std::vector<std::string> featureNames = loadFeatureNames();
    pm_vector::GlobalStringDictionary featureDictionary;
    featureDictionary.values = featureNames;
    size_t dictSize = featureDictionary.values.size();
    const std::vector<std::string> probColumnNames = build_merge_column_names(k2keep, mergePrefixes);
    const std::vector<uint32_t> factorCounts = resolve_pmtiles_factor_counts(
        K_, k2keep, mltOptions.factorCounts, __func__);
    const nlohmann::json factorMetadata = build_factor_model_metadata(
        factorCounts, k2keep, mergePrefixes);
    const bool hasZ = (coord_dim_ == 3);
    const bool useMvt = mltOptions.write_mvt_pmtiles;
    const std::string generator = useMvt
        ? "punkst tile-op --write-mvt-pmtiles"
        : "punkst tile-op --write-mlt-pmtiles";
    const bool haveGeneBins = has_gene_bin_definition(mltOptions);
    const std::vector<bool> probPairNullable = build_single_prob_nullable_flags(
        kvec_, false, mltOptions.encode_prob_min, mltOptions.encode_prob_eps);
    const pm_vector::FeatureTableSchema schema = build_point_schema(
        basename(outPrefix), 4096, hasZ, probColumnNames, probPairNullable,
        {}, mltOptions.feature_field_name);
    const auto readRecord = [this, hasZ](std::ifstream& dataStream,
        float& x, float& y, float& z, uint32_t& featureIdx, std::vector<int32_t>& ks, std::vector<float>& ps)
    {
        if (hasZ) {
            PixTopProbsFeature3D<float> rec;
            if (!readBinaryRecord3D(dataStream, rec, false)) {
                error("%s: failed to read 3D feature record", __func__);
            }
            x = rec.x;
            y = rec.y;
            z = rec.z;
            featureIdx = rec.featureIdx;
            ks = std::move(rec.ks);
            ps = std::move(rec.ps);
        } else {
            PixTopProbsFeature<float> rec;
            if (!readBinaryRecord2D(dataStream, rec, false)) {
                error("%s: failed to read 2D feature record", __func__);
            }
            x = rec.x;
            y = rec.y;
            z = 0.0f;
            featureIdx = rec.featureIdx;
            ks = std::move(rec.ks);
            ps = std::move(rec.ps);
        }
    };

    GeneBinInfo geneBins;
    if (haveGeneBins) geneBins = build_gene_bin_info(mltOptions);
    const GeneBinInfo* bins = haveGeneBins ? &geneBins : nullptr;
    auto allSchema = schema;
    if (haveGeneBins) allSchema.layerName = basename(outPrefix + "_all");
    struct InputRange { uint64_t start, rows; };
    std::vector<InputRange> ranges;
    constexpr uint64_t chunkRows = 65536;
    const uint64_t recordSize = formatInfo_.recordSize;
    if (recordSize == 0) error("%s: invalid zero record size", __func__);
    for (const auto& block : blocks_) {
        const uint64_t length = block.idx.ed - block.idx.st;
        if (length % recordSize != 0) error("%s: index block is not aligned to the record size", __func__);
        for (uint64_t row = 0; row < length / recordSize; row += chunkRows) {
            ranges.push_back({block.idx.st + row * recordSize,
                std::min(chunkRows, length / recordSize - row)});
        }
    }
    const uint64_t indexedRows = std::accumulate(ranges.begin(), ranges.end(), uint64_t{0},
        [](uint64_t rows, const InputRange& range) { return rows + range.rows; });
    auto result = run_point_pmtiles_pipeline(ranges.size(), "input ranges", indexedRows,
        threads_, maxRamBytes_, tempDir_,
        outPrefix, k_, hasZ, allSchema, featureDictionary, kNoExtColumnPlans,
        mltOptions, [](size_t) { return uint64_t{0}; },
        [&](size_t index, const auto& runBatch, const auto&) {
            runBatch([&](AnnotatePmtilesState& state, auto&) {
                std::ifstream in(dataFile_, std::ios::binary);
                in.seekg(static_cast<std::streamoff>(ranges[index].start));
                if (!in) error("PMTiles scan: cannot seek binary input %s", dataFile_.c_str());
                TopProbs probs;
                for (uint64_t row = 0; row < ranges[index].rows; ++row) {
                    float x, y, z;
                    uint32_t feature;
                    readRecord(in, x, y, z, feature, probs.ks, probs.ps);
                    if (feature >= featureNames.size()) {
                        error("PMTiles scan: feature index %u is outside the dictionary", feature);
                    }
                    append_annotated_row_to_state(state, bins, allSchema, mltOptions, k2keep,
                        kNoExtColumnPlans, nullptr, k_, featureNames[feature], feature, 1, x, y, z, hasZ, probs);
                }
                return ranges[index].rows;
            });
        });
    for (const auto& feature : result.missingBinFeatures) {
        warning("%s: feature '%s' is missing from the gene-bin map", __func__, feature.c_str());
    }
    write_point_pmtiles_archives(result, outPrefix, allSchema, bins, mltOptions,
        dictSize, generator, factorMetadata);
}

void TileOperator::annotatePlainToMltPmtiles(
    const std::string& ptPrefix, const std::string& outPrefix,
    int32_t icol_x, int32_t icol_y, int32_t icol_z,
    int32_t icol_f, bool annoKeepAll,
    const std::vector<std::string>& mergePrefixes,
    const MltPmtilesOptions& mltOptions) {
    if (icol_x < 0 || icol_y < 0 || icol_f < 0 || mltOptions.icol_count < 0) {
        error("%s: icol_x, icol_y, icol_feature, and icol_count must be >= 0", __func__);
    }
    if (icol_x == icol_y || icol_f == icol_x || icol_f == icol_y ||
        mltOptions.icol_count == icol_x || mltOptions.icol_count == icol_y ||
        mltOptions.icol_count == icol_f) {
        error("%s: annotate PMTiles packaging requires distinct x/y/feature/count columns", __func__);
    }
    const bool use3d = (coord_dim_ == 3);
    if (use3d && (icol_z < 0 || icol_z == icol_x || icol_z == icol_y ||
            icol_z == icol_f || icol_z == mltOptions.icol_count)) {
        error("%s: valid icol_z distinct from x/y/feature/count is required for 3D annotation packaging", __func__);
    }
    if (!use3d && icol_z >= 0) {
        error("%s: icol_z is only valid for 3D input", __func__);
    }
    if (mltOptions.zoom < 0 || mltOptions.zoom > 31) {
        error("%s: annotate PMTiles packaging currently requires --pmtiles-zoom in [0, 31]", __func__);
    }
    if (mltOptions.encode_prob_min > 1.0) {
        error("%s: encodeProbMin must be <= 1", __func__);
    }
    if (mltOptions.encode_prob_eps > 1.0) {
        error("%s: encodeProbEps must be <= 1", __func__);
    }

    const std::vector<std::string> queryFeatureNames = has_gene_bin_definition(mltOptions)
        ? std::vector<std::string>{} : load_query_feature_names(ptPrefix, icol_f);
    const AnnotatePackagingConfig packaging =
        build_annotate_packaging_config(queryFeatureNames, mltOptions);
    const std::vector<uint32_t> headerKvec = kvec_.empty()
        ? std::vector<uint32_t>{static_cast<uint32_t>(std::max(0, k_))}
        : kvec_;
    const std::vector<uint32_t> factorCounts = resolve_pmtiles_factor_counts(
        K_, headerKvec, mltOptions.factorCounts, __func__);
    const nlohmann::json factorMetadata = build_factor_model_metadata(
        factorCounts, headerKvec, mergePrefixes);
    const size_t totalK = std::accumulate(headerKvec.begin(), headerKvec.end(), size_t(0));
    const std::vector<std::string> probColumnNames = build_merge_column_names(headerKvec, mergePrefixes);
    std::string layer_name_suff0 = packaging.haveGeneBins ? "_all" : "";
    AnnotateQueryPlan queryPlan = build_annotate_query_plan(*this,
        ptPrefix, icol_x, icol_y, icol_z, icol_f, mltOptions.icol_count,
        mltOptions, probColumnNames,
        build_single_prob_nullable_flags(
            headerKvec, annoKeepAll, mltOptions.encode_prob_min, mltOptions.encode_prob_eps),
        use3d, basename(outPrefix + layer_name_suff0));
    queryPlan.resXY = formatInfo_.pixelResolution > 0.0f ? formatInfo_.pixelResolution : 1.0f;
    queryPlan.resZ = use3d ? queryPlan.resXY : 1.0f;

    TileReader reader(ptPrefix + ".tsv", ptPrefix + ".index");
    assert(reader.getTileSize() == formatInfo_.tileSize);
    std::vector<TileKey> tiles;
    reader.getTileList(tiles);
    const GeneBinInfo* geneBinsPtr = packaging.haveGeneBins ? &packaging.geneBins : nullptr;
    std::vector<MergeSourcePlan> mergePlans(1);
    mergePlans[0].op = this;
    mergePlans[0].keepK = static_cast<uint32_t>(totalK);
    mergePlans[0].srcDim = coord_dim_;
    auto result = run_point_pmtiles_pipeline(tiles.size(), "query tiles", indexed_query_rows(reader, tiles),
        threads_, maxRamBytes_, tempDir_,
        outPrefix, totalK, use3d, queryPlan.schema, packaging.featureDictionary,
        queryPlan.extColumns, mltOptions,
        [&](size_t index) {
            uint64_t bytes = 0;
            for (const auto& plan : mergePlans) {
                bytes = tile_memory_add(bytes, plan.op->estimateLookupBytes(tiles[index]));
            }
            return maxRamBytes_ ? std::min(bytes, maxRamBytes_ / 3) : bytes;
        }, [&](size_t index, const auto& runBatch, const auto& scratch) {
            annotateTileChunks(reader, tiles[index], mergePlans, nullptr, nullptr,
                queryPlan.ntok, icol_x, icol_y, icol_z, icol_f, queryPlan.resXY, queryPlan.resZ,
                false, false, annoKeepAll, scratch, [&](size_t, const auto& process) {
                    runBatch([&](AnnotatePmtilesState& state, auto& missing) {
                        std::vector<ExtColumnValue> extValues;
                        return process([&](const auto&, const auto& tokens, float x, float y, float z,
                            bool featureKnown, uint32_t featureCode, const TopProbs& probs) {
                            package_annotation(state, missing, packaging, queryPlan, mltOptions, icol_f,
                                false, use3d, headerKvec, tokens, x, y, z, featureKnown,
                                featureCode, probs, extValues);
                        });
                    });
                });
        });
    if (!result.missingPackagingFeatures.empty()) {
        warning("%s: %zu features are not present in the feature dictionary",
            __func__, result.missingPackagingFeatures.size());
    }
    const std::string generator = mltOptions.write_mvt_pmtiles
        ? "punkst tile-op --annotate-pts --write-mvt-pmtiles"
        : "punkst tile-op --annotate-pts --write-mlt-pmtiles";
    write_point_pmtiles_archives(result, outPrefix, queryPlan.schema, geneBinsPtr, mltOptions,
        packaging.featureDictionary.values.size(), generator, factorMetadata);
}

void TileOperator::annotateMergedPlainToMltPmtiles(
    const std::vector<std::string>& otherFiles,
    const std::string& ptPrefix, const std::string& outPrefix,
    std::vector<uint32_t> k2keep, int32_t icol_x, int32_t icol_y,
    int32_t icol_z, int32_t icol_f, bool keepAllMain, bool keepAll,
    const std::vector<std::string>& mergePrefixes, bool annoKeepAll,
    const MltPmtilesOptions& mltOptions) {
    if (icol_x < 0 || icol_y < 0 || icol_f < 0 || mltOptions.icol_count < 0) {
        error("%s: icol_x, icol_y, icol_feature, and icol_count must be >= 0", __func__);
    }
    if (icol_x == icol_y || icol_f == icol_x || icol_f == icol_y ||
        mltOptions.icol_count == icol_x || mltOptions.icol_count == icol_y ||
        mltOptions.icol_count == icol_f) {
        error("%s: annotate PMTiles packaging requires distinct x/y/feature/count columns", __func__);
    }
    const bool use3d = (coord_dim_ == 3);
    if (use3d && (icol_z < 0 || icol_z == icol_x || icol_z == icol_y ||
            icol_z == icol_f || icol_z == mltOptions.icol_count)) {
        error("%s: valid icol_z distinct from x/y/feature/count is required for 3D merged annotation packaging", __func__);
    }
    if (!use3d && icol_z >= 0) {
        error("%s: icol_z is only valid for 3D input", __func__);
    }
    if (mltOptions.zoom < 0 || mltOptions.zoom > 31) {
        error("%s: annotate PMTiles packaging currently requires --pmtiles-zoom in [0, 31]", __func__);
    }
    if (mltOptions.encode_prob_min > 1.0) {
        error("%s: encodeProbMin must be <= 1", __func__);
    }
    if (mltOptions.encode_prob_eps > 1.0) {
        error("%s: encodeProbEps must be <= 1", __func__);
    }

    std::vector<std::unique_ptr<TileOperator>> ops;
    std::vector<TileOperator*> opPtrs;
    opPtrs.push_back(this);
    for (const auto& f : otherFiles) {
        const std::string idxFile = f.substr(0, f.find_last_of('.')) + ".index";
        struct stat buffer;
        if (stat(idxFile.c_str(), &buffer) != 0) {
            error("%s: index file %s not found", __func__, idxFile.c_str());
        }
        ops.push_back(std::make_unique<TileOperator>(f, idxFile));
        opPtrs.push_back(ops.back().get());
    }
    const uint32_t nSources = static_cast<uint32_t>(opPtrs.size());
    if (!mergePrefixes.empty() && mergePrefixes.size() != nSources) {
        error("%s: expected %u merge prefixes, got %zu", __func__, nSources, mergePrefixes.size());
    }
    check_k2keep(k2keep, opPtrs);
    const std::vector<MergeSourcePlan> mergePlans = validateMergeSources(opPtrs, k2keep);
    const nlohmann::json factorMetadata = build_factor_model_metadata(
        factor_counts_from_sources(opPtrs), k2keep, mergePrefixes);

    const std::vector<std::string> queryFeatureNames = has_gene_bin_definition(mltOptions)
        ? std::vector<std::string>{} : load_query_feature_names(ptPrefix, icol_f);
    const AnnotatePackagingConfig packaging =
        build_annotate_packaging_config(queryFeatureNames, mltOptions);
    const uint32_t ktotal = std::accumulate(k2keep.begin(), k2keep.end(), uint32_t(0));
    const std::vector<std::string> probColumnNames = build_merge_column_names(k2keep, mergePrefixes);
    std::string layer_name_suff0 = packaging.haveGeneBins ? "_all" : "";
    AnnotateQueryPlan queryPlan = build_annotate_query_plan(*this,
        ptPrefix,
        icol_x, icol_y, icol_z, icol_f, mltOptions.icol_count,
        mltOptions,
        probColumnNames,
        build_merged_prob_nullable_flags(
            k2keep, annoKeepAll, keepAllMain, keepAll,
            mltOptions.encode_prob_min, mltOptions.encode_prob_eps),
        use3d, basename(outPrefix + layer_name_suff0));
    queryPlan.resXY = formatInfo_.pixelResolution > 0.0f ? formatInfo_.pixelResolution : 1.0f;
    queryPlan.resZ = use3d ? queryPlan.resXY : 1.0f;

    TileReader reader(ptPrefix + ".tsv", ptPrefix + ".index");
    assert(reader.getTileSize() == formatInfo_.tileSize);
    std::vector<TileKey> tiles;
    reader.getTileList(tiles);
    const GeneBinInfo* geneBinsPtr = packaging.haveGeneBins ? &packaging.geneBins : nullptr;
    auto result = run_point_pmtiles_pipeline(tiles.size(), "query tiles", indexed_query_rows(reader, tiles),
        threads_, maxRamBytes_, tempDir_,
        outPrefix, ktotal, use3d, queryPlan.schema, packaging.featureDictionary,
        queryPlan.extColumns, mltOptions,
        [&](size_t index) {
            uint64_t bytes = 0;
            for (const auto& plan : mergePlans) {
                bytes = tile_memory_add(bytes, plan.op->estimateLookupBytes(tiles[index]));
            }
            return maxRamBytes_ ? std::min(bytes, maxRamBytes_ / 3) : bytes;
        }, [&](size_t index, const auto& runBatch, const auto& scratch) {
            annotateTileChunks(reader, tiles[index], mergePlans, nullptr, nullptr,
                queryPlan.ntok, icol_x, icol_y, icol_z, icol_f, queryPlan.resXY, queryPlan.resZ,
                keepAllMain, keepAll, annoKeepAll, scratch, [&](size_t, const auto& process) {
                    runBatch([&](AnnotatePmtilesState& state, auto& missing) {
                        std::vector<ExtColumnValue> extValues;
                        return process([&](const auto&, const auto& tokens, float x, float y, float z,
                            bool featureKnown, uint32_t featureCode, const TopProbs& probs) {
                            package_annotation(state, missing, packaging, queryPlan, mltOptions, icol_f,
                                false, use3d, k2keep, tokens, x, y, z, featureKnown,
                                featureCode, probs, extValues);
                        });
                    });
                });
        });
    if (!result.missingPackagingFeatures.empty()) {
        warning("%s: %zu features are not present in the feature dictionary",
            __func__, result.missingPackagingFeatures.size());
    }
    const std::string generator = mltOptions.write_mvt_pmtiles
        ? "punkst tile-op --annotate-pts --merge-emb --write-mvt-pmtiles"
        : "punkst tile-op --annotate-pts --merge-emb --write-mlt-pmtiles";
    write_point_pmtiles_archives(result, outPrefix, queryPlan.schema, geneBinsPtr, mltOptions,
        packaging.featureDictionary.values.size(), generator, factorMetadata);
}

void TileOperator::annotateSingleMoleculeToMltPmtiles(
    const std::string& ptPrefix, const std::string& outPrefix,
    int32_t icol_x, int32_t icol_y, int32_t icol_z,
    int32_t icol_f, bool annoKeepAll,
    const std::vector<std::string>& mergePrefixes,
    const MltPmtilesOptions& mltOptions) {
    if (icol_x < 0 || icol_y < 0 || icol_f < 0 || mltOptions.icol_count < 0) {
        error("%s: icol_x, icol_y, icol_feature, and icol_count must be >= 0", __func__);
    }
    if (icol_x == icol_y || icol_f == icol_x || icol_f == icol_y ||
        mltOptions.icol_count == icol_x || mltOptions.icol_count == icol_y ||
        mltOptions.icol_count == icol_f) {
        error("%s: annotate PMTiles packaging requires distinct x/y/feature/count columns", __func__);
    }
    const bool use3d = (coord_dim_ == 3);
    if (use3d && (icol_z < 0 || icol_z == icol_x || icol_z == icol_y ||
            icol_z == icol_f || icol_z == mltOptions.icol_count)) {
        error("%s: valid icol_z distinct from x/y/feature/count is required for 3D annotation packaging", __func__);
    }
    if (!use3d && icol_z >= 0) {
        error("%s: icol_z is only valid for 3D input", __func__);
    }
    if (mltOptions.zoom < 0 || mltOptions.zoom > 31) {
        error("%s: annotate PMTiles packaging currently requires --pmtiles-zoom in [0, 31]", __func__);
    }
    if (mltOptions.encode_prob_min > 1.0) {
        error("%s: encodeProbMin must be <= 1", __func__);
    }
    if (mltOptions.encode_prob_eps > 1.0) {
        error("%s: encodeProbEps must be <= 1", __func__);
    }

    const std::vector<std::string> annotationFeatureNames = loadFeatureNames();
    const auto annotationFeatureIndex = build_feature_index_map(annotationFeatureNames);
    const AnnotatePackagingConfig packaging =
        build_annotate_packaging_config(annotationFeatureNames, mltOptions);
    const std::vector<uint32_t> headerKvec = kvec_.empty()
        ? std::vector<uint32_t>{static_cast<uint32_t>(std::max(0, k_))}
        : kvec_;
    const std::vector<uint32_t> factorCounts = resolve_pmtiles_factor_counts(
        K_, headerKvec, mltOptions.factorCounts, __func__);
    const nlohmann::json factorMetadata = build_factor_model_metadata(
        factorCounts, headerKvec, mergePrefixes);
    const std::vector<std::string> probColumnNames = build_merge_column_names(headerKvec, mergePrefixes);
    std::string layer_name_suff0 = packaging.haveGeneBins ? "_all" : "";
    const AnnotateQueryPlan queryPlan = build_annotate_query_plan(*this,
        ptPrefix, icol_x, icol_y, icol_z, icol_f, mltOptions.icol_count,
        mltOptions, probColumnNames,
        build_single_prob_nullable_flags(
            headerKvec, annoKeepAll, mltOptions.encode_prob_min, mltOptions.encode_prob_eps),
        use3d, basename(outPrefix +  layer_name_suff0));

    TileReader reader(ptPrefix + ".tsv", ptPrefix + ".index");
    assert(reader.getTileSize() == formatInfo_.tileSize);
    std::vector<TileKey> tiles;
    reader.getTileList(tiles);
    const GeneBinInfo* geneBinsPtr = packaging.haveGeneBins ? &packaging.geneBins : nullptr;
    std::vector<MergeSourcePlan> mergePlans(1);
    mergePlans[0].op = this;
    mergePlans[0].keepK = static_cast<uint32_t>(k_);
    mergePlans[0].srcDim = coord_dim_;
    auto result = run_point_pmtiles_pipeline(tiles.size(), "query tiles", indexed_query_rows(reader, tiles),
        threads_, maxRamBytes_, tempDir_,
        outPrefix, k_, use3d, queryPlan.schema, packaging.featureDictionary,
        queryPlan.extColumns, mltOptions,
        [&](size_t index) {
            uint64_t bytes = 0;
            for (const auto& plan : mergePlans) {
                bytes = tile_memory_add(bytes, plan.op->estimateLookupBytes(tiles[index]));
            }
            return maxRamBytes_ ? std::min(bytes, maxRamBytes_ / 3) : bytes;
        }, [&](size_t index, const auto& runBatch, const auto& scratch) {
            annotateTileChunks(reader, tiles[index], mergePlans, nullptr, &annotationFeatureIndex,
                queryPlan.ntok, icol_x, icol_y, icol_z, icol_f, queryPlan.resXY, queryPlan.resZ,
                false, false, annoKeepAll, scratch, [&](size_t, const auto& process) {
                    runBatch([&](AnnotatePmtilesState& state, auto& missing) {
                        std::vector<ExtColumnValue> extValues;
                        return process([&](const auto&, const auto& tokens, float x, float y, float z,
                            bool featureKnown, uint32_t featureCode, const TopProbs& probs) {
                            package_annotation(state, missing, packaging, queryPlan, mltOptions, icol_f,
                                true, use3d, headerKvec, tokens, x, y, z, featureKnown,
                                featureCode, probs, extValues);
                        });
                    });
                });
        });
    if (!result.missingPackagingFeatures.empty()) {
        warning("%s: %zu features are not present in the feature dictionary",
            __func__, result.missingPackagingFeatures.size());
    }
    const std::string generator = mltOptions.write_mvt_pmtiles
        ? "punkst tile-op --annotate-pts --write-mvt-pmtiles"
        : "punkst tile-op --annotate-pts --write-mlt-pmtiles";
    write_point_pmtiles_archives(result, outPrefix, queryPlan.schema, geneBinsPtr, mltOptions,
        packaging.featureDictionary.values.size(), generator, factorMetadata);
}

void TileOperator::annotateMergedSingleMoleculeToMltPmtiles(
    const std::vector<std::string>& otherFiles,
    const std::string& ptPrefix, const std::string& outPrefix,
    std::vector<uint32_t> k2keep, int32_t icol_x, int32_t icol_y,
    int32_t icol_z, int32_t icol_f, bool keepAllMain, bool keepAll,
    const std::vector<std::string>& mergePrefixes, bool annoKeepAll,
    const MltPmtilesOptions& mltOptions) {
    if (icol_x < 0 || icol_y < 0 || icol_f < 0 || mltOptions.icol_count < 0) {
        error("%s: icol_x, icol_y, icol_feature, and icol_count must be >= 0", __func__);
    }
    if (icol_x == icol_y || icol_f == icol_x || icol_f == icol_y ||
        mltOptions.icol_count == icol_x || mltOptions.icol_count == icol_y ||
        mltOptions.icol_count == icol_f) {
        error("%s: annotate PMTiles packaging requires distinct x/y/feature/count columns", __func__);
    }
    const bool use3d = (coord_dim_ == 3);
    if (use3d && (icol_z < 0 || icol_z == icol_x || icol_z == icol_y ||
            icol_z == icol_f || icol_z == mltOptions.icol_count)) {
        error("%s: valid icol_z distinct from x/y/feature/count is required for 3D merged annotation packaging", __func__);
    }
    if (!use3d && icol_z >= 0) {
        error("%s: icol_z is only valid for 3D input", __func__);
    }
    if (mltOptions.zoom < 0 || mltOptions.zoom > 31) {
        error("%s: annotate PMTiles packaging currently requires --pmtiles-zoom in [0, 31]", __func__);
    }
    if (mltOptions.encode_prob_min > 1.0) {
        error("%s: encodeProbMin must be <= 1", __func__);
    }
    if (mltOptions.encode_prob_eps > 1.0) {
        error("%s: encodeProbEps must be <= 1", __func__);
    }

    std::vector<std::unique_ptr<TileOperator>> ops;
    std::vector<TileOperator*> opPtrs;
    opPtrs.push_back(this);
    for (const auto& f : otherFiles) {
        const std::string idxFile = f.substr(0, f.find_last_of('.')) + ".index";
        struct stat buffer;
        if (stat(idxFile.c_str(), &buffer) != 0) {
            error("%s: index file %s not found", __func__, idxFile.c_str());
        }
        ops.push_back(std::make_unique<TileOperator>(f, idxFile));
        opPtrs.push_back(ops.back().get());
    }
    const uint32_t nSources = static_cast<uint32_t>(opPtrs.size());
    if (!mergePrefixes.empty() && mergePrefixes.size() != nSources) {
        error("%s: expected %u merge prefixes, got %zu", __func__, nSources, mergePrefixes.size());
    }
    check_k2keep(k2keep, opPtrs);
    bool seenNonFeature = false;
    for (size_t i = 0; i < opPtrs.size(); ++i) {
        if (!opPtrs[i]->hasFeatureIndex()) {
            seenNonFeature = true;
        } else if (seenNonFeature) {
            error("%s: feature-bearing sources must come before feature-less auxiliary sources", __func__);
        }
    }

    const std::vector<MergeSourcePlan> mergePlans = validateMergeSources(opPtrs, k2keep);
    const nlohmann::json factorMetadata = build_factor_model_metadata(
        factor_counts_from_sources(opPtrs), k2keep, mergePrefixes);
    const FeatureRemapPlan featureRemap = build_feature_remap_plan(opPtrs, __func__);
    const auto canonicalFeatureIndex = build_feature_index_map(featureRemap.canonicalNames);
    const AnnotatePackagingConfig packaging =
        build_annotate_packaging_config(featureRemap.canonicalNames, mltOptions);
    const std::vector<std::string> probColumnNames = build_merge_column_names(k2keep, mergePrefixes);
    std::string layer_name_suff0 = packaging.haveGeneBins ? "_all" : "";
    const AnnotateQueryPlan queryPlan = build_annotate_query_plan(*this,
        ptPrefix,
        icol_x, icol_y, icol_z, icol_f, mltOptions.icol_count,
        mltOptions,
        probColumnNames,
        build_merged_prob_nullable_flags(
            k2keep, annoKeepAll, keepAllMain, keepAll,
            mltOptions.encode_prob_min, mltOptions.encode_prob_eps),
        use3d, basename(outPrefix +  layer_name_suff0));
    const uint32_t ktotal = std::accumulate(k2keep.begin(), k2keep.end(), 0);

    TileReader reader(ptPrefix + ".tsv", ptPrefix + ".index");
    assert(reader.getTileSize() == formatInfo_.tileSize);
    std::vector<TileKey> tiles;
    reader.getTileList(tiles);
    const GeneBinInfo* geneBinsPtr = packaging.haveGeneBins ? &packaging.geneBins : nullptr;
    auto result = run_point_pmtiles_pipeline(tiles.size(), "query tiles", indexed_query_rows(reader, tiles),
        threads_, maxRamBytes_, tempDir_,
        outPrefix, ktotal, use3d, queryPlan.schema, packaging.featureDictionary,
        queryPlan.extColumns, mltOptions,
        [&](size_t index) {
            uint64_t bytes = 0;
            for (const auto& plan : mergePlans) {
                bytes = tile_memory_add(bytes, plan.op->estimateLookupBytes(tiles[index]));
            }
            return maxRamBytes_ ? std::min(bytes, maxRamBytes_ / 3) : bytes;
        }, [&](size_t index, const auto& runBatch, const auto& scratch) {
            annotateTileChunks(reader, tiles[index], mergePlans, &featureRemap, &canonicalFeatureIndex,
                queryPlan.ntok, icol_x, icol_y, icol_z, icol_f, queryPlan.resXY, queryPlan.resZ,
                keepAllMain, keepAll, annoKeepAll, scratch, [&](size_t, const auto& process) {
                    runBatch([&](AnnotatePmtilesState& state, auto& missing) {
                        std::vector<ExtColumnValue> extValues;
                        return process([&](const auto&, const auto& tokens, float x, float y, float z,
                            bool featureKnown, uint32_t featureCode, const TopProbs& probs) {
                            package_annotation(state, missing, packaging, queryPlan, mltOptions, icol_f,
                                true, use3d, k2keep, tokens, x, y, z, featureKnown,
                                featureCode, probs, extValues);
                        });
                    });
                });
        });
    if (!result.missingPackagingFeatures.empty()) {
        warning("%s: %zu features are not present in the feature dictionary",
            __func__, result.missingPackagingFeatures.size());
    }
    const std::string generator = mltOptions.write_mvt_pmtiles
        ? "punkst tile-op --annotate-pts --merge-emb --write-mvt-pmtiles"
        : "punkst tile-op --annotate-pts --merge-emb --write-mlt-pmtiles";
    write_point_pmtiles_archives(result, outPrefix, queryPlan.schema, geneBinsPtr, mltOptions,
        packaging.featureDictionary.values.size(), generator, factorMetadata);
}

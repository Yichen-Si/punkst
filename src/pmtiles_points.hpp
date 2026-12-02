#pragma once

#include <set>
#include "commands.hpp"
#include "pmtiles_roi.hpp"

struct IndexEntryF;

namespace pm_scan {

struct PointOptions {
    std::string source, layer, gene, count, roi;
    std::vector<std::string> factors;
    std::vector<int32_t> factorCounts;
    int zoom = -1;
    size_t decodedBatchTarget = decoded_batch_target;
    bool unitCount = false;
    bool binaryExport = false;

    void add_options(ParamList& params, bool withZoom = true);
};

struct FactorPair {
    int32_t id;
    double probability;
    bool first;
    uint32_t rank = 0;
};

struct Point {
    double x = 0, y = 0, count = 1;
    double z = 0;
    bool hasZ = false;
    uint32_t tileX = 0, tileY = 0;
    std::string gene;
    std::vector<std::vector<FactorPair>> factors;
    json properties;
};

struct Region {
    std::string id;
    Paths64 paths;
    Box bounds;
};

class RegionIndex {
public:
    explicit RegionIndex(const std::vector<Region>& regions);
    void find(double x, double y, const Frame& frame, std::vector<size_t>& matches) const;

private:
    struct Node {
        Box bounds;
        size_t begin, end;
        size_t left = 0, right = 0;
    };
    size_t build(size_t begin, size_t end);
    void find_in(size_t node, double x, double y, const Frame& frame, std::vector<size_t>& matches) const;
    const std::vector<Region>& regions_;
    std::vector<size_t> ids_;
    std::vector<Node> nodes_;
};

std::string normalize_factor_prefix(std::string prefix);
std::map<std::string, int32_t> factor_model_sizes(const json& metadata);
std::string resolve_factor_prefix(const std::set<std::string>& candidates, const std::string& requested);

Frame tissue_frame(const json& metadata);
std::vector<Region> load_regions(const std::string& file, const Frame& frame,
    const std::string& idField = "title");
bool region_contains(const Region& region, double x, double y, const Frame& frame);
std::vector<Box> intersect_boxes(const std::vector<Box>& a, const std::vector<Box>& b);

class PointRegion {
public:
    PointRegion(const std::optional<Box>& rectangle, const std::string& polygonFile);
    bool contains(double x, double y) const;
    bool intersects(const IndexEntryF& block) const;
    const std::vector<Box>& candidates() const { return candidates_; }
    bool restricted() const { return rectangle_.has_value() || !regions_.empty(); }

private:
    const Frame frame_{false, 1, 1.e7};
    std::optional<Box> rectangle_;
    std::vector<Region> regions_;
    std::vector<Box> candidates_;
};
std::string scalar_name(const json& value);
std::vector<FactorPair> decode_factors(const json& properties, const std::string& prefix);
std::optional<double> decode_count(const json& properties, const PointOptions& options, bool required);

// Each job scans a tile or record range. The coordinator commits completed
// jobs in input order, independently of the order in which workers finish.
using PointVisitor = std::function<void(Point&&)>;
using PointScan = std::function<void(const PointVisitor&)>;
using PointWork = std::function<void(size_t, const PointScan&)>;
using PointCommit = std::function<void(size_t)>;
using PointJobs = std::function<void(size_t, const PointWork&, const PointCommit&)>;

class PointSource {
public:
    PointSource(const PointOptions& options, bool requireGene, bool requireCount, bool requireFactors,
        bool keepProperties = false);
    ~PointSource();
    void select(const std::vector<Box>& boxes = {}, double halo = 0);
    void select_region(const PointRegion& region);
    bool next(Point& point);
    void parallel_tiles(size_t slots, uint64_t budget, const PointWork& work, const PointCommit& commit);
    void reorder_tiles(const std::vector<size_t>& order);
    std::vector<std::pair<Tile, Box>> windows() const;
    int zoom() const { return zoom_; }
    void cache_tiles(size_t bytes);
    Box bounds() const;

    const std::map<std::string, uint32_t>& rank_widths() const { return rankWidths_; }
    const json& metadata() const { return archive_.metadata; }
    const Frame& frame() const { return frame_; }
    const std::vector<int32_t>& factor_counts() const { return options_.factorCounts; }
    const std::vector<std::string>& factors() const { return factors_; }

private:
    struct DecodeState {
        std::string layer;
        std::vector<std::string> factors;
        bool factorsResolved;
    };
    void decode_tile(const Tile& tile, const std::string& raw, DecodeState& state,
        const PointVisitor& visit, std::map<std::string, uint32_t>* rankWidths) const;
    void decode_batch();
    PointOptions options_;
    Archive archive_;
    Frame frame_;
    uint8_t zoom_;
    bool requireGene_, requireCount_, requireFactors_, keepProperties_;
    std::string layer_;
    std::vector<std::string> factors_;
    bool factorsResolved_ = false;
    std::vector<Region> regions_;
    const PointRegion* pointRegion_ = nullptr;
    std::vector<Box> exportBoxes_;
    std::vector<Tile> tiles_;
    size_t tile_ = 0, row_ = 0;
    std::vector<Point> batch_;
    double decodeSeconds_ = 0;
    bool parallelProfile_ = false;
    std::map<std::string, uint32_t> rankWidths_;
    struct DecodedTile {
        size_t bytes;
        std::vector<Point> points;
    };
    size_t cacheLimit_ = 0, cachedBytes_ = 0;
    std::map<std::pair<uint32_t, uint32_t>, DecodedTile> cache_;
    std::deque<std::pair<uint32_t, uint32_t>> cacheOrder_;
};

} // namespace pm_scan

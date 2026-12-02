#pragma once

#include "pmtiles_points.hpp"
#include "tile_probability.hpp"

class TileOperator;

namespace pm_scan {

std::vector<Region> load_vector_regions(const std::string& input, const std::string& field,
    const std::vector<Box>& boxes, const Frame& destination, const std::string& selectedLayer = {},
    bool requireDomainId = false);

bool has_paired_top_labels(const Point& point);
void accumulate_probability(const Point& point, TileProbabilitySums::Partial& partial,
    const std::vector<uint32_t>& keepRanks = {});
using NextPoint = std::function<bool(Point&)>;
void confusion(const NextPoint& next, size_t model, const std::vector<Box>& boxes, const std::string& out,
    double grid, int k, int digits, uint64_t budget, const std::filesystem::path& scratch,
    size_t threads = 1, const PointJobs& jobs = {});

void probability_summary(const PointOptions& options, const PointRegion& region,
    const std::string& out, int digits, uint64_t memory, const std::filesystem::path& scratch, size_t threads = 1,
    bool paired = false, const std::vector<uint32_t>& keepRanks = {});
void confusion(const PointOptions& options, const std::vector<Box>& boxes,
    const std::string& out, double grid, int factorCount, int digits, uint64_t budget, const std::filesystem::path& scratch, size_t threads = 1);
void cell_summary(const PointOptions& options, const std::vector<Box>& boxes,
    const std::string& out, const std::string& cellField, const std::string& componentField,
    const std::string& boundarySource, unsigned top);

std::unique_ptr<TileOperator> rasterize(const PointOptions& options, const std::vector<Box>& boxes,
    double resolution, bool pixelInput, bool blockRaster, int64_t margin, int requestedK, int threads, uint64_t budget,
    const std::string& output, const std::filesystem::path& scratch);

} // namespace pm_scan

#pragma once

#include "pmtiles_points.hpp"
#include "tile_io.hpp"

namespace weighted_tiles {

constexpr uint32_t mode_flag = 0x80;

struct Model {
    std::string name;
    int32_t count;
    uint32_t width;
};

bool is_index(const std::string& path);

class Reader {
public:
    Reader(const std::string& data, const std::string& index);
    struct Range {
        size_t tile;
        uint32_t first, size;
    };
    std::vector<Range> ranges(uint32_t chunkSize = 65536) const;
    void seek(const Range& range);
    uint64_t range_memory(const Range& range) const;
    bool next(pm_scan::Point& point);
    void select(const std::vector<pm_scan::Box>& boxes);
    const IndexEntryF& tile_entry(size_t i) const { return tiles_.at(i); }
    size_t model(const std::string& name) const;
    std::vector<Model> models;
    std::vector<std::string> features;
    int32_t tileSize = 500;
    bool hasZ = false;
private:
    void open_tile();
    std::ifstream data_;
    std::vector<IndexEntryF> tiles_;
    std::vector<size_t> selected_;
    size_t tile_ = 0;
    uint32_t row_ = 0;
    uint32_t stride_ = 0;
    std::vector<std::pair<uint32_t, uint32_t>> counts_;
    size_t count_ = 0;
    bool runs_ = false;
    std::optional<uint32_t> remaining_;
};

void export_pmtiles(pm_scan::PointOptions options, const std::string& output,
    int32_t tileSize, const std::vector<pm_scan::Box>& boxes,
    double zmin, double zmax);
void extract(Reader& input, const std::string& output, const std::vector<pm_scan::Box>& boxes,
    const std::string& roi, double zmin, double zmax);
void parallel_ranges(Reader& input, const std::string& data, const std::string& index,
    size_t slots, uint64_t budget, const pm_scan::PointWork& work, const pm_scan::PointCommit& commit);
void probability_summary(Reader& input, const std::string& data, const std::string& index,
    const pm_scan::PointRegion& region, const std::string& output, int digits, int threads,
    uint64_t budget, const std::filesystem::path& scratch, bool paired,
    const std::vector<uint32_t>& keepRanks);
void dump(Reader& input, const std::string& output, const std::vector<pm_scan::Box>& boxes,
    const std::string& roi, double zmin, double zmax, int coordDigits, int probDigits);

}

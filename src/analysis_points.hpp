#pragma once

#include "weighted_tiles.hpp"

namespace analysis_points {

struct Options {
    pm_scan::PointOptions pmtiles;
    std::string tsv, binary, index;
    std::vector<std::string> models;
    int x = -1, y = -1, feature = -1, count = -1;

    void add_options(ParamList& parameters, const char* countOption);
};

struct Grid {
    double width = 500, x = 0, y = 0;
};

using Visitor = std::function<void(pm_scan::Point&&, uint64_t count)>;
using Scan = std::function<void(const Visitor&)>;
using Work = std::function<void(size_t, const Scan&)>;

class Input {
public:
    Input(Options options, bool needFeature);
    void select(const std::vector<pm_scan::Box>& boxes);
    std::vector<pm_scan::Box> block_bounds() const;
    void scan(size_t threads, const Work& work, const pm_scan::PointCommit& commit,
        const std::vector<size_t>& order = {});
    const std::vector<std::string>& models() const { return pm_ ? pm_->factors() : names_; }
    bool uses_factors() const { return useFactors_; }
    bool indexed_tsv() const { return !options_.tsv.empty(); }
    std::array<int, 4> tsv_columns() const { return {options_.x, options_.y, options_.feature, options_.count}; }
    const Grid& grid() const { return grid_; }
    bool regularly_tiled() const { return regular_; }
    int zoom() const { return pm_ ? pm_->zoom() : -1; }

private:
    struct Model {
        std::string name;
        int32_t count = 0;
        std::vector<std::pair<int, int>> columns;
        size_t offset = 0, width = 0;
    };

    void open_local(bool needFeature);
    void select_models(const std::vector<Model>& available);
    void read_tsv(const IndexEntryF& entry, const Visitor& visit) const;
    void read_binary(const IndexEntryF& entry, const Visitor& visit) const;

    Options options_;
    bool useFactors_ = false, regular_ = false;
    Grid grid_;
    std::unique_ptr<pm_scan::PointSource> pm_;
    std::unique_ptr<weighted_tiles::Reader> weighted_;
    LoadedTileIndexData indexed_;
    std::vector<size_t> selectedBlocks_;
    std::vector<weighted_tiles::Reader::Range> ranges_;
    std::vector<Model> selectedModels_;
    std::vector<std::string> names_;
    size_t fieldCount_ = 0, storedRanks_ = 0;
};

bool contains(const std::vector<pm_scan::Box>& boxes, double x, double y);
std::unordered_map<std::string, uint32_t> feature_dictionary(const std::string& file);
} // namespace analysis_points

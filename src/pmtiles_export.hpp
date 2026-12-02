#pragma once

#include <array>
#include <limits>
#include <string>
#include <vector>

namespace pm_export {

struct Options {
    std::string geometry = "both";
    std::string polygonFormat = "jsonl";
    std::string missingValue = ".";
    std::string coordinates = "tissue";
    std::string regionFile;
    std::string idProperty;
    std::vector<std::string> layers;
    std::array<double, 4> bounds{};
    bool hasBounds = false;
    bool roiStatus = false;
    bool canonicalHexagons = false;
    bool clipToRoi = false;
    bool keepTileRecords = false;
    bool fullZoomScan = false;
    double polygonMargin = std::numeric_limits<double>::quiet_NaN();
    int zoom = -1;
    int zoomMin = -1;
    int zoomMax = -1;
};

void run(const std::string& source, const std::string& prefix, const Options& options);

} // namespace pm_export

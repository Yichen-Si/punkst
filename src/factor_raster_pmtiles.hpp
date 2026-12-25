#pragma once

#include "pmtiles_utils.hpp"

#include <array>

namespace pm_raster {

void write_factor_raster_pmtiles(const std::string& pixelPrefix,
    const std::vector<std::array<double, 3>>& colors, const std::string& outFile,
    const RasterBounds& bounds, int32_t minZoom, int32_t maxZoom, int32_t threads);

}

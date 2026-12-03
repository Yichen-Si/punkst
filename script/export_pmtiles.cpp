#include <cmath>
#include <limits>

#include "punkst.h"
#include "pmtiles_export.hpp"
#include "weighted_tiles.hpp"
#include "tileoperator.hpp"

int32_t cmdExportPmtiles(int32_t argc, char** argv) {
    std::string inPrefix;
    std::string inData;
    std::string outPrefix;
    int32_t tileSize = -1;
    bool polygon = false;
    int32_t probDigits = 4;
    int32_t coordDigits = 2;
    std::string extractRegionGeoJSON;
    int64_t extractRegionScale = 10;
    double xmin = 0.0f;
    double xmax = -1.0f;
    double ymin = 0.0f;
    double ymax = -1.0f;
    double zmin = std::numeric_limits<double>::quiet_NaN();
    double zmax = std::numeric_limits<double>::quiet_NaN();
    int32_t zoom = -1;

    TileOperator::ExportPmtilesOptions options;
    pm_export::Options genericOptions;
    bool generic = false, binary = false;
    pm_scan::PointOptions pointOptions;
    std::string polygonMargin;
    ParamList pl;
    pl.add_option("binary", "Export indexed molecule binary with count support", binary)
      .add_option("pmtiles-layer", "Point layer for binary export", pointOptions.layer)
      .add_option("pmtiles-feature-field", "Feature property for binary export", pointOptions.gene)
      .add_option("pmtiles-count-field", "Molecule count property for binary export", pointOptions.count)
      .add_option("pmtiles-factor-prefix", "Ordered model prefixes for binary export", pointOptions.factors)
      .add_option("K", "Full factor counts for binary export", pointOptions.factorCounts)
      .add_option("generic", "Export generic vector points and polygons", generic)
      .add_option("canonical-hexagons", "Emit one polygon with center per stable hexagon ID", genericOptions.canonicalHexagons)
      .add_option("geometry", "Generic geometry selection: points, polygons, both", genericOptions.geometry)
      .add_option("polygon-format", "Generic polygon output: jsonl, json, geojson", genericOptions.polygonFormat)
      .add_option("missing-value", "Missing-value marker for the generic points TSV (default: .)", genericOptions.missingValue)
      .add_option("coordinates", "Generic ROI and analysis coordinates: tissue, lonlat", genericOptions.coordinates)
      .add_option("layer", "Select generic vector layer names", genericOptions.layers)
      .add_option("zoom-min", "First zoom in an inclusive generic export range", genericOptions.zoomMin)
      .add_option("zoom-max", "Last zoom in an inclusive generic export range", genericOptions.zoomMax)
      .add_option("id-property", "Stable polygon identity property", genericOptions.idProperty)
      .add_option("roi-status", "Include polygon containment status before clipping", genericOptions.roiStatus)
      .add_option("clip-to-roi", "Clip polygons to the ROI", genericOptions.clipToRoi)
      .add_option("keep-tile-records", "Preserve polygon records from individual tiles", genericOptions.keepTileRecords)
      .add_option("full-zoom-scan", "Check every tile at the selected zooms", genericOptions.fullZoomScan)
      .add_option("polygon-margin", "Search distance in ROI coordinate units (default: one adjacent tile)", polygonMargin)
      .add_option("in", "Input PMTiles file", inPrefix)
      .add_option("in-data", "Input PMTiles file", inData)
      .add_option("out", "Output prefix", outPrefix, true)
      .add_option("polygon", "Export simple-polygon PMTiles to TSV instead of point PMTiles to TSV/index", polygon)
      .add_option("tile-size", "Tile size in the exported TileOperator index (required for point export)", tileSize)
      .add_option("prob-digits", "Number of decimal digits to output for probabilities", probDigits)
      .add_option("coord-digits", "Number of decimal digits to output for coordinates", coordDigits)
      .add_option("extract-region-geojson", "Export only rows inside a GeoJSON Polygon/MultiPolygon region", extractRegionGeoJSON)
      .add_option("extract-region-scale", "Integer scale for GeoJSON region snapping", extractRegionScale)
      .add_option("xmin", "Minimum x coordinate for export filtering", xmin)
      .add_option("xmax", "Maximum x coordinate for export filtering", xmax)
      .add_option("ymin", "Minimum y coordinate for export filtering", ymin)
      .add_option("ymax", "Maximum y coordinate for export filtering", ymax)
      .add_option("zmin", "Minimum z coordinate for 3D export filtering ([zmin, zmax))", zmin)
      .add_option("zmax", "Maximum z coordinate for 3D export filtering ([zmin, zmax))", zmax)
      .add_option("zoom", "PMTiles zoom level to export (default: archive max zoom)", zoom);

    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception& ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }

    if (!inPrefix.empty()) {
        if (!inData.empty() && inData != inPrefix) {
            error("%s: --in and --in-data refer to different inputs", __func__);
        }
        inData = inPrefix;
    }
    if (inData.empty()) {
        error("%s: either --in or --in-data must be specified", __func__);
    }

    if (binary && (generic || polygon)) error("--binary cannot be combined with --generic or --polygon");
    if (!binary) for (const char* flag : {"pmtiles-layer", "pmtiles-feature-field", "pmtiles-count-field", "pmtiles-factor-prefix", "K"}) {
        if (pl.was_provided(flag)) error("--%s requires --binary", flag);
    }
    if (generic) {
        for (const char* flag : {"polygon", "tile-size", "prob-digits", "coord-digits",
                                 "extract-region-scale", "zmin", "zmax"}) {
            if (pl.was_provided(flag)) error("--%s is a legacy export option", flag);
        }
        const int boundCount = pl.was_provided("xmin") + pl.was_provided("ymin") +
            pl.was_provided("xmax") + pl.was_provided("ymax");
        if (boundCount != 0 && boundCount != 4) error("Supply all four bounding-box coordinates");
        if (pl.was_provided("zoom-min") != pl.was_provided("zoom-max") ||
            (pl.was_provided("zoom") && pl.was_provided("zoom-min"))) {
            error("Use --zoom or both --zoom-min and --zoom-max");
        }
        if ((pl.was_provided("zoom") && zoom < 0) ||
            (pl.was_provided("zoom-min") && (genericOptions.zoomMin < 0 || genericOptions.zoomMax < 0))) {
            error("Zoom must be in [0, 31]");
        }
        if (pl.was_provided("polygon-margin")) {
            size_t consumed = 0;
            try {
                genericOptions.polygonMargin = std::stod(polygonMargin, &consumed);
            } catch (const std::exception&) {
                error("--polygon-margin must be a finite nonnegative coordinate distance");
            }
            if (consumed != polygonMargin.size() || !std::isfinite(genericOptions.polygonMargin) ||
                genericOptions.polygonMargin < 0) {
                error("--polygon-margin must be a finite nonnegative coordinate distance");
            }
        }
        genericOptions.hasBounds = boundCount != 0;
        genericOptions.bounds = {xmin, ymin, xmax, ymax};
        genericOptions.zoom = zoom;
        genericOptions.regionFile = extractRegionGeoJSON;
        pm_export::run(inData, outPrefix, genericOptions);
        return 0;
    }
    for (const char* flag : {"canonical-hexagons", "geometry", "polygon-format", "missing-value", "coordinates", "layer", "zoom-min",
                             "zoom-max", "id-property", "roi-status", "clip-to-roi",
                             "keep-tile-records", "full-zoom-scan", "polygon-margin"}) {
        if (pl.was_provided(flag)) error("--%s requires --generic", flag);
    }

    if (binary) {
        const int bounds = pl.was_provided("xmin") + pl.was_provided("xmax") +
            pl.was_provided("ymin") + pl.was_provided("ymax");
        if (bounds && (bounds != 4 || !std::isfinite(xmin) || !std::isfinite(xmax) ||
            !std::isfinite(ymin) || !std::isfinite(ymax) || xmin >= xmax || ymin >= ymax))
            error("Supply four finite rectangle bounds with increasing endpoints");
        if (pl.was_provided("zmin") != pl.was_provided("zmax") ||
            (pl.was_provided("zmin") && (!std::isfinite(zmin) || !std::isfinite(zmax) || zmin >= zmax)))
            error("Supply finite --zmin and --zmax with zmin < zmax");
        for (const char* flag : {"prob-digits", "coord-digits", "extract-region-scale"}) {
            if (pl.was_provided(flag)) error("--%s is unsupported with --binary", flag);
        }
        pointOptions.source = inData;
        pointOptions.roi = extractRegionGeoJSON;
        pointOptions.zoom = zoom;
        const std::vector<pm_scan::Box> boxes = bounds
            ? std::vector<pm_scan::Box>{{xmin, ymin, xmax, ymax}} : std::vector<pm_scan::Box>{};
        weighted_tiles::export_pmtiles(pointOptions, outPrefix, pl.was_provided("tile-size") ? tileSize : 500,
            boxes, zmin, zmax);
        return 0;
    }

    options.polygon = polygon;
    options.tileSize = tileSize;
    options.probDigits = probDigits;
    options.coordDigits = coordDigits;
    options.geojsonFile = extractRegionGeoJSON;
    options.geojsonScale = extractRegionScale;
    options.xmin = xmin;
    options.xmax = xmax;
    options.ymin = ymin;
    options.ymax = ymax;
    options.zmin = zmin;
    options.zmax = zmax;
    options.zoom = zoom;
    TileOperator::exportPMTiles(inData, outPrefix, options);
    return 0;
}

#include "weighted_tiles.hpp"
#include "pmtiles_analysis.hpp"
#include <charconv>
#include <cmath>
#include <limits>
#include <string_view>

#include "punkst.h"
#include "tileoperator.hpp"

namespace {

bool print_index_only_invocation(int32_t argc, char** argv) {
    auto takesValue = [](const std::string& opt) {
        return opt == "--in" || opt == "--in-data" || opt == "--in-index" ||
            opt == "--out" || opt == "--temp-dir";
    };
    auto isFlag = [](const std::string& opt) {
        return opt == "--binary" || opt == "--print-index";
    };

    for (int32_t i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        const size_t eq = arg.find('=');
        const std::string opt = eq == std::string::npos ? arg : arg.substr(0, eq);
        if (takesValue(opt)) {
            if (eq == std::string::npos) {
                ++i;
            }
            continue;
        }
        if (isFlag(opt)) {
            continue;
        }
        return false;
    }
    return true;
}

} // namespace

int32_t cmdManipulateTiles(int32_t argc, char** argv) {
    std::string inPrefix, inData, inIndex, outPrefix, tempDir;
    std::vector<std::string> inMergeEmbFiles;
    std::vector<std::string> mergeEmbPrefixes;
    std::string inMergePtsPrefix;
    bool mergeKeepAllMain = false;
    bool mergeKeepAll = false;
    bool annoKeepAll = false;
    int32_t tileSize = -1;
    bool binaryOut = false;
    bool isBinary = false;
    bool reorganize = false;
    bool printIndex = false;
    bool extractRegion = false;
    std::string extractRegionGeoJSON, probabilityGeoJSON;
    int64_t extractRegionScale = 10;
    bool dumpTSV = false;
    bool probDot = false;
    std::string factorModel;
    bool cellAnno = false;
    bool spatialMetrics = false;
    bool profileShellSurface = false;
    bool profileOneFactorMask = false;
    bool runSoftFactorMask = false;
    bool runHardFactorMask = false;
    std::string softMaskCompositionGeoJSON;
    std::vector<int32_t> softMaskCompositionFocal;
    bool skipSoftMaskCompositionGlobal = false;
    bool skipMaskOverlap = false;
    bool skipBoundaries = false;
    uint32_t minComponentSize = 1;
    uint32_t maskMinComponentArea = 5;
    uint32_t maskMinHoleArea = 5;
    std::vector<int32_t> maskMorphology;
    std::vector<int32_t> shellRadii;
    int32_t surfaceDmax = -1;
    uint32_t minPixPerTilePerLabel = 0;
    int32_t smoothTopLabelsRounds = 0;
    bool fillEmptyIslands = false;
    double confusionRes = -1.0;
    std::vector<uint32_t> k2keep;
    bool pairedProbDot = false;
    int32_t icol_x = -1, icol_y = -1, icol_z = -1;
    int32_t icol_f = -1;
    int32_t icol_c = -1, icol_s = -1;
    int32_t coordDigits = 2, probDigits = 4;
    int32_t kOut = 0;
    int32_t K = -1;
    int32_t focalK = -1;
    int32_t maskRadius = 0;
    float maxCellDiameter = 50;
    double maskThreshold = -1.0;
    double maskMinFrac = 0.05;
    float maskMinPixelProb = 0.01;
    double minTileFactorMass = 10.;
    double maskSimplify = 0.0;
    float pixelResOverride = -1.0f;
    float pixelResZOverride = -1.0f;
    float rasterPixelRes = -1.0f;
    std::string templateGeoJSON;
    std::string templateOutPrefix;
    std::string nullK = "-1";
    std::string nullP = "0";
    double xmin = 0.0, xmax = -1.0, ymin = 0.0, ymax = -1.0;
    float zmin = std::numeric_limits<float>::quiet_NaN();
    float zmax = std::numeric_limits<float>::quiet_NaN();
    TileOperator::MltPmtilesOptions mltOptions;
    int32_t threads = 1;
    double maxRamGb = 0;
    int32_t debug_ = 0;

    pm_scan::PointOptions pmtiles;
    std::string cellField = "cell_id", componentField, boundarySource, pmtilesPointKind = "molecule";
    ParamList pl;
    pmtiles.add_options(pl, false);
    pl.add_option("pmtiles-point-kind", "PMTiles raster source: molecule or pixel", pmtilesPointKind)
      .add_option("pmtiles-cell-field", "PMTiles cell identifier field", cellField)
      .add_option("pmtiles-component-field", "PMTiles compartment field", componentField)
      .add_option("pmtiles-cell-boundaries", "Boundary PMTiles for spatial cell assignment", boundarySource);
    // Main input/output and runtime.
    pl.add_option("in-data", "Input data file", inData)
      .add_option("in-index", "Input index file", inIndex)
      .add_option("in", "Input prefix (equal to --in-data <in>.tsv/.bin --in-index <in>.index)", inPrefix)
      .add_option("binary", "Data file is in binary format", isBinary)
      .add_option("out", "Output prefix", outPrefix)
      .add_option("binary-out", "Output in binary format (merge only)", binaryOut)
      .add_option("K", "Total number of factors per selected model", pmtiles.factorCounts)
      .add_option("tile-size", "Tile size in the original data", tileSize)
      .add_option("pixel-res-override", "Override the pixel resolution used to map raw float coordinates to integer pixels", pixelResOverride)
      .add_option("pixel-res-z-override", "Override the z pixel resolution used to map raw float 3D coordinates to integer pixels", pixelResZOverride)
      .add_option("raster-pixel-res", "Optional coarser raster resolution in original units for raster-style tile-op commands", rasterPixelRes)
      .add_option("threads", "Number of threads to use", threads)
      .add_option("max-ram-gb", "Best-effort RAM target in decimal GB (0 means no target)", maxRamGb)
      .add_option("temp-dir", "Base directory for temporary files (default: parent of --out, or current directory)", tempDir)
      .add_option("debug", "Debug", debug_);

    // Basic inspection, conversion, and region query.
    pl.add_option("factor-model", "Stored model for weighted binary confusion", factorModel)
      .add_option("print-index", "Print the index entries to stdout", printIndex)
      .add_option("dump-tsv", "Dump all records to TSV format", dumpTSV)
      .add_option("write-mlt-pmtiles", "Write MLT-backed PMTiles", mltOptions.enabled)
      .add_option("write-mvt-pmtiles", "Write MVT-backed PMTiles", mltOptions.write_mvt_pmtiles)
      .add_option("gzip-level", "Gzip level for point PMTiles tile payloads (0-9, -1 for zlib default)",
          [&](int i, int count, char** args) {
              if (i + 1 >= count || std::string_view(args[i + 1]).substr(0, 2) == "--") {
                  throw std::runtime_error("Missing value for --gzip-level");
              }
              const std::string_view value(args[i + 1]);
              const auto end = value.data() + value.size();
              const auto parsed = std::from_chars(value.data(), end, mltOptions.gzipLevel);
              if (parsed.ec != std::errc{} || parsed.ptr != end ||
                  mltOptions.gzipLevel < -1 || mltOptions.gzipLevel > 9) {
                  throw std::runtime_error("--gzip-level must be an integer from 0 to 9 or -1 for the zlib default");
              }
              return 1;
          }, [&] { return std::to_string(mltOptions.gzipLevel); })
      .add_option("verbose", "Log each point PMTiles archive path", mltOptions.verbose)
      .add_option("gene-bin-info", "JSON file with gene/count/bin rows; when provided with --write-mlt-pmtiles, gene-bin PMTiles packaging is activated", mltOptions.gene_bin_info_file)
      .add_option("feature-count-file", "Optional TSV with feature name in column 1 and total count in column 2; together with positive --n-gene-bins this activates gene-bin PMTiles packaging", mltOptions.feature_count_file)
      .add_option("n-gene-bins", "Positive maximum gene-bin count for adaptive packing; zero disables TSV-derived gene-bin packaging", mltOptions.n_gene_bins)
      .add_option("gene-bin-mode", "Gene-bin packing mode: adaptive or fixed", mltOptions.gene_bin_mode)
      .add_option("gene-bin-target-molecules", "Target molecules per adaptive gene bin", mltOptions.gene_bin_target_molecules)
      .add_option("gene-bin-singleton-ratio", "Adaptive singleton threshold as a multiple of target molecules", mltOptions.gene_bin_singleton_ratio)
      .add_option("feature-field-name", "Property name used for feature/gene names in point PMTiles output", mltOptions.feature_field_name)
      .add_option("coord-scale", "Scale factor applied to x/y before PMTiles export", mltOptions.coordScale)
      .add_option("encode-prob-min", "For PMTiles export, encode P2+ values below this threshold as null together with their K values; negative disables pruning", mltOptions.encode_prob_min)
      .add_option("encode-prob-eps", "For PMTiles export, mark P1 nullable and omit it when P1 > 1-eps; non-positive disables this rule", mltOptions.encode_prob_eps)
      .add_option("pmtiles-zoom", "Web Mercator zoom level for EPSG:3857 PMTiles export", mltOptions.zoom)
      .add_option("coord-digits", "Number of decimal digits to output for coordinates (for --dump-tsv)", coordDigits)
      .add_option("prob-digits", "Number of decimal digits to output for probabilities (for --dump-tsv)", probDigits)
      .add_option("reorganize", "Reorganize fragmented tiles", reorganize)
      .add_option("extract-region-geojson", "Extract all records inside a GeoJSON Polygon/MultiPolygon region", extractRegionGeoJSON)
      .add_option("geojson", "Filter --prob-dot records to a GeoJSON Polygon/MultiPolygon region", probabilityGeoJSON)
      .add_option("extract-region", "Extract all records within --xmin/--xmax/--ymin/--ymax and write a new indexed file pair", extractRegion)
      .add_option("extract-region-scale", "Integer scale for GeoJSON region snapping", extractRegionScale)
      .add_option("xmin", "Minimum x coordinate for --extract-region", xmin)
      .add_option("xmax", "Maximum x coordinate for --extract-region", xmax)
      .add_option("ymin", "Minimum y coordinate for --extract-region", ymin)
      .add_option("ymax", "Maximum y coordinate for --extract-region", ymax)
      .add_option("zmin", "Minimum z coordinate for 3D region extraction ([zmin, zmax))", zmin)
      .add_option("zmax", "Maximum z coordinate for 3D region extraction ([zmin, zmax))", zmax);

    // Merge, join, and aggregation operations.
    pl.add_option("merge-emb", "List of embedding files to merge", inMergeEmbFiles)
      .add_option("emb-prefix", "Optional per-source prefixes for merged K/P TSV columns", mergeEmbPrefixes)
      .add_option("merge-keep-all-main", "Keep all main-input records in --merge-emb and fill missing source slots with (-1, 0)", mergeKeepAllMain)
      .add_option("merge-keep-all", "Keep any pixel observed in at least one source when merging", mergeKeepAll)
      .add_option("k2keep", "Number of ranks to keep per model (merge or prob-dot)", k2keep)
      .add_option("Ks", "Total number of factors for each factor group when writing PMTiles from an already merged input", mltOptions.factorCounts)
      .add_option("null-k", "Placeholder printed for missing K values in TSV merge outputs", nullK)
      .add_option("null-p", "Placeholder printed for missing P values in TSV merge outputs", nullP)
      .add_option("annotate-pts", "Prefix of the data file to annotate", inMergePtsPrefix)
      .add_option("anno-keep-all", "Keep all query records in annotate outputs and use placeholders for missing annotations", annoKeepAll)
      .add_option("annotate-cell", "Annotate factor composition per cell and subcellular component", cellAnno)
      .add_option("icol-x", "X coordinate column index, 0-based", icol_x)
      .add_option("icol-y", "Y coordinate column index, 0-based", icol_y)
      .add_option("icol-z", "Z coordinate column index, 0-based", icol_z)
      .add_option("icol-feature", "Feature-name column index, 0-based (required for single-molecule annotate/pix2cell and annotate PMTiles packaging)", icol_f)
      .add_option("icol-count", "Count column for indexed TSV prob-dot or annotate PMTiles packaging", mltOptions.icol_count)
      .add_option("null-other", "Replace empty string query properties with this placeholder in PMTiles packaging", mltOptions.null_other)
      .add_option("ext-col-ints", "Additional integer query columns for PMTiles packaging, in the form of \"idx[:name[:nullval]]\"", mltOptions.ext_col_ints)
      .add_option("ext-col-floats", "Additional float query columns for PMTiles packaging, in the form of \"idx[:name[:nullval]]\"", mltOptions.ext_col_floats)
      .add_option("ext-col-strs", "Additional string query columns for PMTiles packaging, in the form of \"idx[:name[:nullval]]\"", mltOptions.ext_col_strs)
      .add_option("icol-c", "Cell ID column index, 0-based (for pix2cell)", icol_c)
      .add_option("icol-s", "Cell component column index, 0-based (for pix2cell)", icol_s)
      .add_option("k-out", "Number of top factors to output (for pix2cell)", kOut)
      .add_option("max-cell-diameter", "Maximum cell diameter in microns (for pix2cell)", maxCellDiameter);

    // Factor-distribution summaries.
    pl.add_option("prob-dot", "Compute pairwise probability dot products", probDot)
      .add_option("prob-dot-paired", "Restrict prob-dot records to those with top labels in both models and write coverage", pairedProbDot)
      .add_option("confusion", "Compute confusion matrix using r-by-r squares", confusionRes);

    // Raster-label and spatial profiling operations.
    pl.add_option("smooth-top-labels", "Per-tile island smoothing of top labels (>0 to enable)", smoothTopLabelsRounds)
      .add_option("fill-empty-islands", "Fill empty pixels surrounded by consistent neighbors (for --smooth-top-labels)", fillEmptyIslands)
      .add_option("spatial-metrics", "Compute area/perim metrics for single & pairwise channels", spatialMetrics)
      .add_option("shell-surface", "Compute shell occupancy and directional surface-distance histograms", profileShellSurface)
      .add_option("cc-min-size", "Minimum connected-component size for --shell-surface and --hard-factor-mask", minComponentSize)
      .add_option("shell-radii", "Radii list for --shell-surface (pixel units)", shellRadii)
      .add_option("surface-dmax", "Maximum distance for surface histogram in --shell-surface", surfaceDmax)
      .add_option("spatial-min-pix-per-tile-label", "Only seed a label in a tile if nPixels(label,tile) >= this threshold", minPixPerTilePerLabel);

    // Factor-mask operations
    pl.add_option("mask-radius", "Neighborhood radius in pixels for factor-mask operations", maskRadius)
      .add_option("mask-threshold", "Neighborhood mass-fraction threshold for factor-mask operations", maskThreshold)
      .add_option("mask-min-pixel-prob", "Minimum per-pixel factor probability used when constructing soft masks", maskMinPixelProb)
      .add_option("mask-morphology", "Optional post-threshold morphology steps for factor-mask operations; positive= dilation, negative= erosion, abs(value)= odd kernel size", maskMorphology)
      .add_option("mask-min-component-area", "Minimum per-tile 4-connected component cutoff retained in factor-mask operations", maskMinComponentArea)
      .add_option("skip-boundaries", "Skip GeoJSON export and write only summary tables for hard/soft factor mask commands", skipBoundaries)
      .add_option("template-geojson", "Optional template GeoJSON file used to write one additional per-factor file with replaced geometry and title", templateGeoJSON)
      .add_option("template-out-prefix", "Optional output prefix for per-factor GeoJSON files written from --template-geojson (defaults to --out)", templateOutPrefix)
      .add_option("profile-one-factor-mask", "Build a thresholded neighborhood mask for one factor and report selected pairwise overlaps", profileOneFactorMask)
      .add_option("focal-k", "Focal factor index for --profile-one-factor-mask", focalK)
      .add_option("mask-min-frac", "Minimum focal-mask mass fraction to keep a secondary factor in --profile-one-factor-mask", maskMinFrac)
      .add_option("skip-mask-overlap", "Skip computing mask overlaps with top co-localized factors (for --profile-one-factor-mask)", skipMaskOverlap)
      .add_option("soft-factor-mask", "Build per-factor soft masks, polygonize them, and export merged boundaries as GeoJSON", runSoftFactorMask)
      .add_option("soft-mask-composition", "Read the joined soft-mask GeoJSON and profile factor composition within each mask and globally", softMaskCompositionGeoJSON)
      .add_option("soft-mask-composition-focal", "Optional subset of focal factor IDs to profile from --soft-mask-composition", softMaskCompositionFocal)
      .add_option("soft-mask-composition-skip-global", "Skip the global histogram in --soft-mask-composition and process only tiles intersecting selected masks", skipSoftMaskCompositionGlobal)
      .add_option("mask-min-tile-mass", "Skip factors whose total mass in a tile is below this threshold for --soft-factor-mask", minTileFactorMass)
      .add_option("mask-min-hole-area", "Minimum hole area retained in output polygons for --soft-factor-mask", maskMinHoleArea)
      .add_option("mask-simplify", "Optional simplification tolerance applied to output polygons for --soft-factor-mask", maskSimplify)
      .add_option("hard-factor-mask", "Build per-label hard masks from the top factor and report global summaries", runHardFactorMask);

    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception &ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }

    const int suppliedBounds = int(pl.was_provided("xmin")) + int(pl.was_provided("xmax")) +
        int(pl.was_provided("ymin")) + int(pl.was_provided("ymax"));
    if (suppliedBounds && (suppliedBounds != 4 || !std::isfinite(xmin) || !std::isfinite(xmax) ||
        !std::isfinite(ymin) || !std::isfinite(ymax) || xmin >= xmax || ymin >= ymax)) {
        error("Specify all four finite rectangle bounds with xmin < xmax and ymin < ymax");
    }
    if (!pmtiles.factorCounts.empty()) K = pmtiles.factorCounts.front();
    if (pmtiles.source.empty() && pmtiles.factorCounts.size() > 1) error("Indexed input accepts one --K value");
    if (pairedProbDot && !probDot) error("--prob-dot-paired requires --prob-dot");
    if (probDot && pl.was_provided("icol-count") && mltOptions.icol_count < 0)
        error("--icol-count for prob-dot requires a nonnegative column index");
    if (pl.was_provided("geojson") && !probDot) error("--geojson requires --prob-dot");
    if (!probDot && pmtiles.source.empty() && pl.was_provided("pmtiles-roi"))
        error("--pmtiles-roi requires --pmtiles or --prob-dot");
    const int rasterOperations = int(smoothTopLabelsRounds > 0) + int(spatialMetrics) +
        int(profileShellSurface) + int(profileOneFactorMask) + int(runSoftFactorMask) +
        int(!softMaskCompositionGeoJSON.empty()) + int(runHardFactorMask);
    if (probDot) {
        if (extractRegion || dumpTSV || reorganize || confusionRes >= 0 || cellAnno || rasterOperations ||
            mltOptions.enabled || mltOptions.write_mvt_pmtiles || !inMergePtsPrefix.empty() ||
            (pmtiles.source.empty() && mltOptions.zoom > 0)) {
            error("--prob-dot cannot be combined with another operation");
        }
        if (pl.was_provided("extract-region-scale") || pl.was_provided("zmin") || pl.was_provided("zmax"))
            error("--prob-dot accepts XY bounds and a polygon ROI");
        const int polygonFlags = int(pl.was_provided("geojson")) + int(pl.was_provided("pmtiles-roi")) +
            int(pl.was_provided("extract-region-geojson"));
        if (polygonFlags > 1) error("Supply one polygon ROI option for --prob-dot");
        if (pl.was_provided("pmtiles-roi")) probabilityGeoJSON = std::move(pmtiles.roi);
        if (pl.was_provided("extract-region-geojson")) probabilityGeoJSON = std::move(extractRegionGeoJSON);
        if (polygonFlags && probabilityGeoJSON.empty()) error("Supply a GeoJSON path for --prob-dot");
        pmtiles.roi.clear();
        extractRegionGeoJSON.clear();
    }
    const auto rectangle = suppliedBounds ? std::optional<pm_scan::Box>{{xmin, ymin, xmax, ymax}} : std::nullopt;
    const pm_scan::PointRegion probabilityRegion(probDot ? rectangle : std::nullopt, probabilityGeoJSON);
    if (!pmtiles.source.empty()) {
        if (probDot && pl.was_provided("icol-count"))
            error("Use --pmtiles-count-field to select a count property for PMTiles prob-dot");
        if (!factorModel.empty()) error("Use --pmtiles-factor-prefix for PMTiles input");
        if (!inPrefix.empty() || !inData.empty() || !inIndex.empty() || isBinary || outPrefix.empty() ||
            mltOptions.enabled || mltOptions.write_mvt_pmtiles || !inMergeEmbFiles.empty() || !inMergePtsPrefix.empty()) {
            error("PMTiles analyses require --pmtiles and --out without other input files");
        }
        const int operations = int(probDot) + int(confusionRes >= 0) + int(cellAnno) + rasterOperations;
        if (operations != 1) error("Select one supported PMTiles analysis operation");
        if (!(maxRamGb >= 0 && maxRamGb < 1.e10)) error("Invalid --max-ram-gb");
        const auto budget = static_cast<uint64_t>(maxRamGb * 1.e9);
        if (budget) pmtiles.decodedBatchTarget = std::min<uint64_t>(
            pmtiles.decodedBatchTarget, std::max<uint64_t>(1, budget / 4));
        pmtiles.zoom = pl.was_provided("pmtiles-zoom") ? mltOptions.zoom : -1;
        const std::vector<pm_scan::Box> boxes = xmin < xmax && ymin < ymax
            ? std::vector<pm_scan::Box>{{xmin, ymin, xmax, ymax}} : std::vector<pm_scan::Box>{};
        auto scratch = tempDir.empty() ? std::filesystem::path(outPrefix).parent_path()
            : std::filesystem::path(tempDir);
        if (scratch.empty()) scratch = ".";
        if (rasterOperations) {
            if (pmtilesPointKind != "pixel" && pmtilesPointKind != "molecule") {
                error("--pmtiles-point-kind must be pixel or molecule");
            }
            int64_t margin = 1;
            if (smoothTopLabelsRounds > 0 && fillEmptyIslands) margin += smoothTopLabelsRounds;
            if (profileShellSurface && !shellRadii.empty()) {
                margin = std::max<int64_t>({margin + 1, *std::max_element(shellRadii.begin(), shellRadii.end()),
                    static_cast<int64_t>(surfaceDmax) + 1});
            }
            if (runSoftFactorMask || profileOneFactorMask) {
                margin += std::max(0, maskRadius);
                for (const auto step : maskMorphology) margin += std::abs(static_cast<int64_t>(step)) / 2;
            }
            ScopedTempDir rasterScratch(scratch);
            auto raster = pm_scan::rasterize(pmtiles, boxes, rasterPixelRes, pmtilesPointKind == "pixel",
                runHardFactorMask || runSoftFactorMask || spatialMetrics || profileShellSurface || smoothTopLabelsRounds > 0 ||
                    !softMaskCompositionGeoJSON.empty(),
                margin, K, threads, budget, outPrefix, rasterScratch.path);
            raster->setTempDir(rasterScratch.path);
            if (smoothTopLabelsRounds > 0) {
                raster->smoothTopLabels2D(outPrefix, smoothTopLabelsRounds, fillEmptyIslands);
            } else if (spatialMetrics) {
                raster->spatialMetricsBasic(outPrefix);
            } else if (profileShellSurface) {
                raster->profileShellAndSurface(outPrefix, shellRadii, surfaceDmax, minComponentSize, minPixPerTilePerLabel);
            } else if (profileOneFactorMask) {
                raster->profileSoftFactorMasks(outPrefix, focalK, maskRadius,
                    maskThreshold, maskMinFrac, maskMinPixelProb, maskMorphology,
                    maskMinComponentArea, skipMaskOverlap);
            } else if (runSoftFactorMask) {
                raster->softFactorMask(outPrefix, maskRadius, maskThreshold,
                    maskMinPixelProb, maskMorphology, minTileFactorMass, maskMinComponentArea,
                    maskMinHoleArea, maskSimplify, skipBoundaries, templateGeoJSON, templateOutPrefix);
            } else if (!softMaskCompositionGeoJSON.empty()) {
                raster->softMaskComposition(outPrefix, softMaskCompositionGeoJSON,
                    softMaskCompositionFocal, skipSoftMaskCompositionGlobal);
            } else {
                raster->hardFactorMask(outPrefix, minComponentSize, skipBoundaries, templateGeoJSON, templateOutPrefix);
            }
        } else if (probDot) {
            pm_scan::probability_summary(pmtiles, probabilityRegion, outPrefix, probDigits, budget, scratch,
                std::max(1, threads), pairedProbDot, k2keep);
        } else if (cellAnno) {
            pm_scan::cell_summary(pmtiles, boxes, outPrefix, cellField, componentField, boundarySource, kOut);
        } else {
            pm_scan::confusion(pmtiles, boxes, outPrefix, confusionRes, K, probDigits, budget, scratch, std::max(1, threads));
        }
        return 0;
    }

    if (!inPrefix.empty()) {
        inData = inPrefix + (isBinary ? ".bin" : ".tsv");
        inIndex = inPrefix + ".index";
    } else if (inData.empty() || inIndex.empty()) {
        error("Either --in or both --in-data and --in-index must be specified");
    }

    if (weighted_tiles::is_index(inIndex)) {
        if (probDot && pl.was_provided("icol-count"))
            error("Weighted binary prob-dot reads the stored count field");
        const bool extract = extractRegion || (!extractRegionGeoJSON.empty() && !dumpTSV);
        const int operations = int(extract) + int(dumpTSV) + int(probDot) + int(confusionRes >= 0);
        if (operations != 1) error("Weighted binary supports extraction, --dump-tsv, --prob-dot, and --confusion");
        for (const char* flag : {"merge-emb", "annotate-pts", "annotate-cell", "reorganize",
                                 "print-index", "spatial-metrics", "shell-surface", "smooth-top-labels",
                                 "hard-factor-mask", "soft-factor-mask", "profile-one-factor-mask",
                                 "soft-mask-composition", "write-mlt-pmtiles", "write-mvt-pmtiles",
                                 "pixel-res-override", "pixel-res-z-override", "raster-pixel-res", "extract-region-scale"}) {
            if (pl.was_provided(flag)) error("--%s is unsupported for weighted binary input", flag);
        }
        if (outPrefix.empty() || (outPrefix == "-" && !dumpTSV)) error("Supply a concrete --out prefix");
        if (!std::isfinite(maxRamGb) || maxRamGb < 0 || maxRamGb >= 1.e10) error("Invalid --max-ram-gb");
        const auto budget = static_cast<uint64_t>(maxRamGb * 1.e9);
        weighted_tiles::Reader input(inData, inIndex);
        if ((!factorModel.empty() || K > 0) && confusionRes < 0)
            error("--factor-model and --K are only used with weighted binary --confusion");
        const std::vector<pm_scan::Box> boxes = suppliedBounds
            ? std::vector<pm_scan::Box>{{xmin, ymin, xmax, ymax}} : std::vector<pm_scan::Box>{};
        if (!std::isnan(zmin) || !std::isnan(zmax)) {
            if (!input.hasZ || (!dumpTSV && !extract) || !std::isfinite(zmin) || !std::isfinite(zmax) || zmin >= zmax)
                error("Z bounds require 3D weighted extraction or TSV output and finite zmin < zmax");
        }
        auto scratch = tempDir.empty() ? std::filesystem::path(outPrefix).parent_path() : std::filesystem::path(tempDir);
        if (scratch.empty()) scratch = ".";
        if (extract) {
            if (boxes.empty() && extractRegionGeoJSON.empty()) error("Specify extraction bounds or an ROI");
            weighted_tiles::extract(input, outPrefix, boxes, extractRegionGeoJSON, zmin, zmax);
        } else if (dumpTSV) {
            weighted_tiles::dump(input, outPrefix, boxes, extractRegionGeoJSON, zmin, zmax, coordDigits, probDigits);
        } else {
            if (probDot) {
                weighted_tiles::probability_summary(input, inData, inIndex, probabilityRegion, outPrefix,
                    probDigits, std::max(1, threads), budget, scratch, pairedProbDot, k2keep);
            } else {
                input.select(boxes);
                const auto next = [&](pm_scan::Point& point) { return input.next(point); };
                if (input.hasZ) error("Confusion requires 2D weighted molecule data");
                const auto model = input.model(factorModel);
                const auto count = input.models[model].count;
                if (K > 0 && K != count) error("--K conflicts with the selected weighted model");
                const pm_scan::PointJobs jobs = [&](size_t slots, const pm_scan::PointWork& work,
                                                   const pm_scan::PointCommit& commit) {
                    weighted_tiles::parallel_ranges(input, inData, inIndex, slots, budget, work, commit);
                };
                pm_scan::confusion(next, model, boxes, outPrefix, confusionRes, count,
                    probDigits, budget, scratch, std::max(1, threads), jobs);
            }
        }
        return 0;
    }
    if (!factorModel.empty()) error("--factor-model requires indexed weighted binary input");

    ScopedTempDir runScratch;
    TileOperator tileOp(inData, inIndex);
    tileOp.setNullPlaceholders(nullK, nullP);
    if (pixelResZOverride > 0.0f && !(pixelResOverride > 0.0f)) {
        error("--pixel-res-z-override requires --pixel-res-override");
    }
    if (pixelResOverride > 0.0f) {
        tileOp.setPixelResolutionOverride(pixelResOverride, pixelResZOverride);
    }
    if (K > 0) {tileOp.setFactorCount(K);}
    tileOp.setThreads(threads);
    if (!std::isfinite(maxRamGb) || maxRamGb < 0 ||
        static_cast<long double>(maxRamGb) >= static_cast<long double>(std::numeric_limits<uint64_t>::max()) / 1e9L) {
        error("--max-ram-gb must be finite, nonnegative, and within the supported range");
    }
    const auto maxRamBytes = static_cast<uint64_t>(static_cast<long double>(maxRamGb) * 1e9L);
    tileOp.setMaxRamBytes(maxRamBytes);
    const bool hasFeatureIndex = tileOp.hasFeatureIndex();
    const bool hasRasterPixelResOverride = (rasterPixelRes > 0.0f);
    auto applyRasterPixelResOverride = [&]() {
        if (hasRasterPixelResOverride) {
            tileOp.setRasterPixelResolution(rasterPixelRes);
        }
    };
    const int32_t nTiles = probDot ? -1 :
        tileOp.query(float(xmin), float(xmax) - 1e-6f, float(ymin), float(ymax) - 1e-6f);
    if (nTiles >= 0) {
        notice("Operating on %d tiles within the specified range", nTiles);
    }

    if(printIndex) {
        tileOp.printIndex();
        if (print_index_only_invocation(argc, argv)) {
            return 0;
        }
    }
    if (outPrefix.empty()) {
        return 0;
    }
    const auto outParent = std::filesystem::path(outPrefix).parent_path();
    const auto scratchBase = tempDir.empty()
        ? (outParent.empty() ? std::filesystem::path(".") : outParent)
        : std::filesystem::path(tempDir);
    tileOp.setTempDir(scratchBase);
    const auto startScratch = [&](bool needed = true) {
        if (!needed) return;
        runScratch.init(scratchBase);
        tileOp.setTempDir(runScratch.path);
        const auto path = std::filesystem::absolute(runScratch.path);
        notice("Created temporary directory: %s", path.c_str());
    };
    if (debug_ > 0) { // CAUTION
        tileOp.sampleTilesToDebug(debug_);
    }
    if (hasRasterPixelResOverride &&
        !(smoothTopLabelsRounds > 0 || spatialMetrics || profileShellSurface ||
          profileOneFactorMask || runSoftFactorMask || runHardFactorMask)) {
        error("--raster-pixel-res is currently supported only with raster-style tile-op commands");
    }
    if (mltOptions.enabled && mltOptions.write_mvt_pmtiles) {
        error("--write-mlt-pmtiles and --write-mvt-pmtiles are mutually exclusive");
    }
    mltOptions.enabled = mltOptions.enabled || mltOptions.write_mvt_pmtiles || mltOptions.zoom > 0;
    if (mltOptions.enabled) {
        if (mltOptions.encode_prob_min > 1.0) {
            error("--encode-prob-min must be <= 1");
        }
        if (mltOptions.encode_prob_eps > 1.0) {
            error("--encode-prob-eps must be <= 1");
        }
        if (inMergePtsPrefix.empty() && !inMergeEmbFiles.empty()) {
            error("--write-mlt-pmtiles with --merge-emb currently requires --annotate-pts");
        }
        if (mltOptions.zoom > 31) {
            error("--pmtiles-zoom must be between 0 and 31");
        }
        if (mltOptions.feature_field_name.empty()) {
            error("--feature-field-name must not be empty");
        }
    }
    const bool hasExtractRegionZMin = !std::isnan(zmin);
    const bool hasExtractRegionZMax = !std::isnan(zmax);
    if (hasExtractRegionZMin != hasExtractRegionZMax) {
        error("Both --zmin and --zmax must be provided together");
    }
    if ((hasExtractRegionZMin || hasExtractRegionZMax) &&
        !(extractRegion || !extractRegionGeoJSON.empty() || dumpTSV)) {
        error("--zmin/--zmax are only supported with --extract-region, --extract-region-geojson, or --dump-tsv with --extract-region-geojson");
    }
    if ((extractRegion || !extractRegionGeoJSON.empty() || dumpTSV) && hasExtractRegionZMin && !(zmax > zmin)) {
        error("--zmax must be greater than --zmin");
    }
    if (dumpTSV && (hasExtractRegionZMin || hasExtractRegionZMax) && extractRegionGeoJSON.empty()) {
        error("--zmin/--zmax require --extract-region-geojson when used with --dump-tsv");
    }

    if (reorganize) {
        startScratch();
        tileOp.reorgTiles(outPrefix, tileSize);
        return 0;
    }

    if (extractRegion) {
        if (!extractRegionGeoJSON.empty()) {
            error("--extract-region and --extract-region-geojson are mutually exclusive");
        }
        startScratch();
        tileOp.extractRegion(outPrefix, float(xmin), float(xmax) - 1e-6f, float(ymin), float(ymax) - 1e-6f, zmin, zmax);
        return 0;
    }

    if (!extractRegionGeoJSON.empty() && !dumpTSV) {
        startScratch();
        tileOp.extractRegionGeoJSON(outPrefix, extractRegionGeoJSON, extractRegionScale, zmin, zmax);
        return 0;
    }

    if (dumpTSV) {
        tileOp.dumpTSV(outPrefix, probDigits, coordDigits,
            extractRegionGeoJSON, extractRegionScale, zmin, zmax, mergeEmbPrefixes);
        return 0;
    }
    if (mltOptions.enabled &&
        inMergePtsPrefix.empty() && inMergeEmbFiles.empty()) {
        startScratch();
        tileOp.writeMltPmtiles(outPrefix, mltOptions, k2keep, mergeEmbPrefixes);
        return 0;
    }

    if (confusionRes >= 0) {
        startScratch(maxRamBytes != 0);
        auto confusion = tileOp.computeConfusionMatrix(confusionRes, outPrefix.c_str(), probDigits);
        return 0;
    }

    if (probDot) {
        startScratch();
        const auto* selection = probabilityRegion.restricted() ? &probabilityRegion : nullptr;
        if (!inMergeEmbFiles.empty()) {
            tileOp.probDot_multi(inMergeEmbFiles, outPrefix, k2keep, probDigits, pairedProbDot, mltOptions.icol_count, selection);
        } else {
            tileOp.probDot(outPrefix, probDigits, pairedProbDot, k2keep, mltOptions.icol_count, selection);
        }
        return 0;
    }

    if (cellAnno) {
        if (hasFeatureIndex && icol_f < 0)
            error("valid --icol-feature is required for --annotate-cell on single-molecule input");
        tileOp.pix2cell(inMergePtsPrefix, outPrefix, icol_c, icol_x, icol_y,
            icol_s, icol_z, icol_f, kOut, maxCellDiameter);
        return 0;
    }

    if (!inMergeEmbFiles.empty() && !inMergePtsPrefix.empty()) {
        if (binaryOut) {
            error("--binary-out is not supported when using --merge-emb together with --annotate-pts");
        }
        if (hasFeatureIndex && icol_f < 0)
            error("valid --icol-feature is required for --annotate-pts on single-molecule input");
        startScratch();
        tileOp.annotateMerged(inMergeEmbFiles, inMergePtsPrefix,
            outPrefix, k2keep, icol_x, icol_y, icol_z, icol_f,
            mergeKeepAllMain, mergeKeepAll, mergeEmbPrefixes,
            annoKeepAll, mltOptions);
        return 0;
    }

    if (!inMergeEmbFiles.empty()) {
        startScratch();
        tileOp.merge(inMergeEmbFiles, outPrefix, k2keep, binaryOut, mergeKeepAllMain, mergeKeepAll, mergeEmbPrefixes);
        return 0;
    }

    if (!inMergePtsPrefix.empty()) {
        if (hasFeatureIndex && icol_f < 0)
            error("valid --icol-feature is required for --annotate-pts on single-molecule input");
        startScratch();
        tileOp.annotate(inMergePtsPrefix, outPrefix, icol_x, icol_y, icol_z,
            icol_f, annoKeepAll, mergeEmbPrefixes, mltOptions);
        return 0;
    }

    // Raster-style operations
    if (hasFeatureIndex) {
        error("Raster image based operations do not support single-molecule input");
    }
    if (smoothTopLabelsRounds > 0) {
        applyRasterPixelResOverride();
        startScratch();
        tileOp.smoothTopLabels2D(outPrefix, smoothTopLabelsRounds, fillEmptyIslands);
        return 0;
    }
    if (spatialMetrics) {
        applyRasterPixelResOverride();
        tileOp.spatialMetricsBasic(outPrefix);
        return 0;
    }
    if (profileShellSurface) {
        applyRasterPixelResOverride();
        startScratch(maxRamBytes != 0);
        tileOp.profileShellAndSurface(outPrefix, shellRadii, surfaceDmax, minComponentSize, minPixPerTilePerLabel);
        return 0;
    }
    if (profileOneFactorMask) {
        applyRasterPixelResOverride();
        startScratch(maxRamBytes != 0 && maskMinComponentArea > 1);
        tileOp.profileSoftFactorMasks(outPrefix, focalK, maskRadius,
            maskThreshold, maskMinFrac, maskMinPixelProb, maskMorphology,
            maskMinComponentArea, skipMaskOverlap);
        return 0;
    }
    if (runSoftFactorMask) {
        applyRasterPixelResOverride();
        startScratch(maxRamBytes != 0 || !skipBoundaries);
        tileOp.softFactorMask(outPrefix, maskRadius, maskThreshold,
            maskMinPixelProb, maskMorphology, minTileFactorMass, maskMinComponentArea,
            maskMinHoleArea, maskSimplify, skipBoundaries, templateGeoJSON, templateOutPrefix);
        return 0;
    }
    if (!softMaskCompositionGeoJSON.empty()) {
        tileOp.softMaskComposition(outPrefix, softMaskCompositionGeoJSON,
            softMaskCompositionFocal, skipSoftMaskCompositionGlobal);
        return 0;
    }
    if (runHardFactorMask) {
        applyRasterPixelResOverride();
        startScratch(maxRamBytes != 0 || !skipBoundaries);
        tileOp.hardFactorMask(outPrefix, minComponentSize, skipBoundaries, templateGeoJSON, templateOutPrefix);
        return 0;
    }

    return 0;
}

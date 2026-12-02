#include "preprocess_options.hpp"
#include "pmtiles_points.hpp"

namespace {

void pmtiles_bins(const pm_scan::PointOptions& input, Tiles2HexOptions& opts, double squareSize) {
    const bool square = squareSize > 0;
    if (opts.outFile.empty() || !opts.inTsv.empty() || !opts.inIndex.empty() || opts.use3D() ||
        !opts.anchorFiles.empty() || (square && (opts.hexSize > 0 || opts.hexGridDist > 0))) {
        error("PMTiles binning requires --out and one 2D grid definition");
    }
    if (!square) opts.resolveStandaloneGrid();
    const HexGrid hex = square ? HexGrid(1) : opts.makeGrid();
    pm_scan::PointSource source(input, true, true, false);
    std::vector<pm_scan::Box> boxes;
    for (const auto& r : opts.parseBoundingBoxes()) boxes.push_back({r.xmin, r.ymin, r.xmax, r.ymax});
    source.select(boxes);

    std::map<std::pair<int32_t, int32_t>, std::map<uint32_t, uint64_t>> bins;
    lineParser parser(0, 1, 2, {}, opts.dictFile, nullptr, true);
    auto& genes = parser.featureDict;
    pm_scan::Point point;
    while (source.next(point)) {
        if (point.gene.empty()) continue;
        if (!boxes.empty() && std::none_of(boxes.begin(), boxes.end(), [&](const auto& box) {
            return point.x >= box[0] && point.x < box[2] && point.y >= box[1] && point.y < box[3];
        })) continue;
        if (point.count >= std::ldexp(1., 64) || std::floor(point.count) != point.count) {
            error("Spatial binning requires positive integer molecule counts");
        }
        auto found = genes.find(point.gene);
        if (found == genes.end()) {
            if (!opts.dictFile.empty()) continue;
            found = genes.emplace(point.gene, genes.size()).first;
        }
        int32_t x, y;
        if (square) {
            const auto qx = std::floor(point.x / squareSize), qy = std::floor(point.y / squareSize);
            if (qx < INT32_MIN || qx > INT32_MAX || qy < INT32_MIN || qy > INT32_MAX) error("Square grid coordinate out of range");
            x = qx; y = qy;
        } else {
            hex.cart_to_axial(x, y, point.x, point.y);
        }
        bins[{x, y}][found->second] += static_cast<uint64_t>(point.count);
    }

    const std::string prefix = std::filesystem::path(opts.outFile).replace_extension().string();
    std::ofstream out(opts.outFile), meta(prefix + ".json"), hist(prefix + ".count_hist.tsv");
    if (!out || !meta || !hist) error("Cannot write PMTiles binning output");
    out << std::fixed << std::setprecision(4);
    const uint32_t seed = opts.seed > 0 ? opts.seed : std::random_device{}();
    std::mt19937 rng(seed);
    std::map<uint64_t, uint64_t> histogram;
    uint64_t units = 0;
    const uint64_t minimum = opts.min_counts.empty() ? 1 : std::max(opts.min_counts.front(), 0);
    for (const auto& [key, counts] : bins) {
        uint64_t total = 0;
        for (const auto& entry : counts) total += entry.second;
        if (total < minimum) continue;
        double x, y;
        if (square) {
            x = (key.first + 0.5) * squareSize;
            y = (key.second + 0.5) * squareSize;
        } else {
            hex.axial_to_cart(x, y, key.first, key.second);
        }
        out << uint32toHex(rng()) << '\t' << x << '\t' << y << '\t' << counts.size() << '\t' << total;
        for (const auto& [feature, count] : counts) out << '\t' << feature << ' ' << count;
        out << '\n';
        ++units;
        ++histogram[(total / 5) * 5];
    }
    hist << "count_min\tcount_max\tn_units\n";
    for (const auto& [count, n] : histogram) hist << count << '\t' << count + 4 << '\t' << n << '\n';
    auto metadata = nlohmann::json{{"n_modalities", 1}, {"coord_dim", 2}, {"count_hist_bin_size", 5},
        {"random_key", 0}, {"icol_x", 1}, {"icol_y", 2}, {"offset_data", 3}, {"seed", seed},
        {"header_info", {"random_key", "x", "y"}}, {"n_units", units}, {"n_features", genes.size()},
        {"dictionary", genes}};
    metadata[square ? "square_size" : "hex_size"] = square ? squareSize : hex.size;
    meta << metadata.dump(4) << '\n';
    out.close();
    if (opts.randomize_output) opts.sortOutput(true);
}

} // namespace

int32_t cmdTiles2HexTxt(int32_t argc, char** argv) {

    Tiles2HexOptions opts;
    int debug = 0, verbose = 1000000;

    pm_scan::PointOptions pmtiles;
    double squareSize = -1;
    ParamList pl;
    pmtiles.add_options(pl);
    pl.add_option("square-grid-size", "Side length of a square grid cell for PMTiles binning", squareSize);
    opts.addStandaloneOptions(pl)
        .add_option("verbose", "Verbose", verbose)
        .add_option("debug", "Debug", debug);

    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception &ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }

    if (!pmtiles.source.empty()) {
        if (pl.was_provided("square-grid-size") && (!(squareSize > 0) || !std::isfinite(squareSize))) {
            error("--square-grid-size must be positive");
        }
        pmtiles_bins(pmtiles, opts, squareSize);
        return 0;
    }
    if (pl.was_provided("square-grid-size")) error("--square-grid-size requires --pmtiles");
    opts.validateColumns();
    opts.resolveStandaloneGrid();
    HexGrid hexGrid = opts.makeGrid();
    std::vector<Rectangle<double>> rects = opts.parseBoundingBoxes();

    TileReader tileReader(opts.inTsv, opts.inIndex, &rects);
    if (!tileReader.isValid()) {
        error("Error opening input file: %s", opts.inTsv.c_str());
    }
    lineParser parser = opts.makeParser(&rects, true);

    if (opts.anchorFiles.empty()) {
        Tiles2Hex tiles2Hex(opts.nThreads, opts.tmpDir, opts.outFile, hexGrid,
            tileReader, parser, opts.min_counts, opts.seed, opts.bccSize,
            opts.featureInfoOptions);
        if (!tiles2Hex.run()) {
            return 1;
        }
        tiles2Hex.writeMetadata();
    } else {
        Tiles2UnitsByAnchor tiles2Hex(opts.nThreads, opts.tmpDir, opts.outFile,
            hexGrid, tileReader, parser, opts.anchorFiles, opts.radius,
            opts.min_counts, opts.noBackground, opts.seed, opts.featureInfoOptions);
        if (!tiles2Hex.run()) {
            return 1;
        }
        tiles2Hex.writeMetadata();
    }
    if (opts.randomize_output) {
        opts.sortOutput(false);
    }

    notice("Processing completed. Output is written to %s", opts.outFile.c_str());

    return 0;
}

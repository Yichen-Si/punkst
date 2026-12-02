#include "pmtiles_points.hpp"
#include "punkst.h"
#include "utils_sys.hpp"
#include "tileoperator.hpp"
#include "dataunits.hpp"
#include "geometry_utils.hpp"
#include "image_utils.hpp"

int32_t cmdDrawPixelFactors(int32_t argc, char** argv) {
    std::string dataFile, inPrefix, indexFile, headerFile, rangeFile, colorFile, outFile;
    std::vector<std::string> channelListStr, colorListStr;
    double scale = 1;
    float xmin = 0, xmax = -1, ymin = 0, ymax = -1;
    int32_t verbose = 1000000;
    bool filter = false;
    bool topOnly = false;
    bool isBinary = false;
    float minProb = 1e-3;
    int32_t debug_ = 0;
    int32_t islandSmooth = 0;
    bool fillEmptyIslands = false;
    int32_t resultSet = -1;
    bool suppressKpWarnings = false;

    pm_scan::PointOptions pmtiles;
    ParamList pl;
    pmtiles.add_options(pl);
    pl.add_option("K", "Full factor count for PMTiles input", pmtiles.factorCounts);
    // Input options
    pl.add_option("in-data", "Input data file (.tsv/.tsv.gz, or '-' for stdin). Lines beginning with # are ignored", dataFile)
      .add_option("index", "Index file", indexFile)
      .add_option("in", "Input prefix (equal to --in-data <in>.tsv/.bin --index <in>.index)", inPrefix)
      .add_option("binary", "Data file is in binary format", isBinary)
      .add_option("in-tsv", "Input TSV file (.tsv/.tsv.gz, or '-' for stdin). Lines beginning with # are ignored", dataFile) // backward compatible
      .add_option("header-json", "Header JSON file", headerFile) // to deprecate
      .add_option("in-color", "Input color file (RGB triples)", colorFile)
      .add_option("scale", "Scale factor: (x-xmin)/scale → pixel_x", scale)
      .add_option("range", "A file containing coordinate range (xmin ymin xmax ymax)", rangeFile)
      .add_option("xmin", "Minimum x coordinate", xmin)
      .add_option("xmax", "Maximum x coordinate", xmax)
      .add_option("ymin", "Minimum y coordinate", ymin)
      .add_option("ymax", "Maximum y coordinate", ymax)
      .add_option("filter", "Access only the queried region using the index", filter)
      .add_option("channel-list", "A list of channel IDs to draw", channelListStr)
      .add_option("color-list", "A list of colors for channels in hex code (#RRGGBB)", colorListStr)
      .add_option("min-prob", "Minimum probability to consider a pixel", minProb);
    // Output
    pl.add_option("out", "Output image file", outFile, true)
      .add_option("top-only", "Use only the top channel per pixel", topOnly)
      .add_option("island-smooth", "Remove isolated noisy pixels (only for --top-only)", islandSmooth)
      .add_option("fill-empty-islands", "Fill empty pixels surrounded by consistent neighbors (only for --island-smooth)", fillEmptyIslands)
      .add_option("result-set", "If there are multiple sets of results in the input (a merged file), specify which set to use (0-based)", resultSet)
      .add_option("suppress-kp-warnings", "Silence TSV K/P parse warnings and treat invalid entries as placeholders", suppressKpWarnings)
      .add_option("verbose", "Verbose", verbose)
      .add_option("debug", "Debug", debug_);

    try {
        pl.readArgs(argc, argv);
        pl.print_options();
    } catch (const std::exception &ex) {
        std::cerr << "Error parsing options: " << ex.what() << "\n";
        pl.print_help_noexit();
        return 1;
    }

    if (debug_ > 0) {
        logger::Logger::getInstance().setLevel(logger::LogLevel::DEBUG);
    }

    if (!checkOutputWritable(outFile))
        error("Output file is not writable: %s", outFile.c_str());

    const bool direct = !pmtiles.source.empty();
    if (direct && (!inPrefix.empty() || !dataFile.empty() || !indexFile.empty() || isBinary || !headerFile.empty())) {
        error("Use one input source for factor drawing");
    }
    if (!inPrefix.empty()) {
        dataFile = inPrefix + (isBinary ? ".bin" : ".tsv");
        indexFile = inPrefix + ".index";
    } else if (dataFile.empty() && !direct) {
        error("One of --in or --in-tsv & --in-data pair must be specified");
    }
    const bool streamingTsv = !isBinary &&
        (dataFile == "-" || dataFile == "/dev/stdin" || ends_with(dataFile, ".gz"));
    if (filter && streamingTsv) {
        error("--filter requires seekable TSV input and is not supported for stdin or .gz input");
    }
    if (!direct && filter && indexFile.empty())
        error("Index file is required when --filter is set");

    // set up reader
    std::unique_ptr<TileOperator> reader;
    std::unique_ptr<pm_scan::PointSource> source;
    int32_t k = 0, resultOffset = 0;
    if (direct) {
        if (resultSet >= 0 || pmtiles.factors.size() > 1) error("Select one PMTiles factor group with --pmtiles-factor-prefix");
        source = std::make_unique<pm_scan::PointSource>(pmtiles, false, false, true);
    } else {
        reader = std::make_unique<TileOperator>(dataFile, indexFile, headerFile);
        reader->setSuppressKpParseWarnings(suppressKpWarnings);
        k = reader->getK();
        std::vector<uint32_t> kvec = reader->getKvec();
        if (k<=0) error("No factor columns found in header");
        if (kvec.size() > 1 && resultSet < 0) {
            error("Multiple sets of results found in header; please specify which one to use with --result-set");
        }
        if (resultSet >= 0) {
            if (resultSet >= kvec.size()) {
                error("Invalid --result-set: %d (only %zu sets available)", resultSet, kvec.size());
            }
            for (int32_t s = 0; s < resultSet; ++s) {
                resultOffset += static_cast<int32_t>(kvec[s]);
            }
            k = kvec[resultSet];
        }
    }
    if (!rangeFile.empty()) {
       readCoordRange(rangeFile, xmin, xmax, ymin, ymax);
    }
    if (xmin >= xmax || ymin >= ymax) {
        if (direct) {
            const auto box = source->bounds();
            xmin = box[0]; ymin = box[1]; xmax = box[2]; ymax = box[3];
            if (!(xmin < xmax && ymin < ymax)) error("PMTiles has no usable drawing bounds");
        } else if (!indexFile.empty() && reader->getBoundingBox(xmin, xmax, ymin, ymax)) {
            notice("Using full data range from index: xmin=%.1f, xmax=%.1f, ymin=%.1f, ymax=%.1f", xmin, xmax, ymin, ymax);
        } else {
            error("Invalid range: xmin >= xmax or ymin >= ymax");
        }
    }
    if (direct) {
        source->select({{xmin, ymin, xmax, ymax}});
    } else if (filter) {
        int32_t ntiles = reader->query(xmin, xmax, ymin, ymax);
        if (ntiles <= 0)
            error("No data in the queried region");
        notice("Found %d tiles intersecting the queried region", ntiles);
    } else {
        reader->openDataStream();
    }

    bool selected = !channelListStr.empty();
    if (!selected && colorFile.empty())
        error("Either --in-color or both --channel-list and --color-list must be provided");

    std::vector<std::vector<int>> cmtx;
    std::unordered_map<int,std::vector<int32_t>> selectedMap;
    if (selected) { // parse selected channels
        if (colorListStr.empty())
            colorListStr = std::vector<std::string>{"FFEE00", "DD65E6", "00FFFF", "FF7000"};
        if (channelListStr.size()>colorListStr.size())
            error("-color-list must have at least the same number of elements as --channel-list does");
        for (size_t i=0;i<channelListStr.size();++i) {
            std::vector<int32_t> c;
            if (!set_rgb(colorListStr[i].c_str(), c))
                error("Invalid --color-list");
            selectedMap[ std::stoi(channelListStr[i]) ] = c;
        }
    } else {
        std::ifstream cs(colorFile);
        if (!cs.is_open())
            error("Error opening color file: %s", colorFile.c_str());
        std::string line;
        while (std::getline(cs,line)) {
            if (line.empty() || line[0] == '#' || line[0] == 'R') continue;
            std::istringstream iss(line);
            int r,g,b;
            if (iss>>r>>g>>b) cmtx.push_back({r,g,b});
        }
        notice("Loaded %zu colors from %s", cmtx.size(), colorFile.c_str());
    }
    int ncolor = (int) cmtx.size();

    if (scale<=0) error("--scale must be >0");

    // image dims
    int width  = int(std::floor((xmax-xmin)/scale));
    int height = int(std::floor((ymax-ymin)/scale));
    notice("Image size: %d x %d", width, height);
    if (width<=1||height<=1)
        error("Image dimensions are zero; check your bounds/scale");

    double rowWeight = 1;
    auto next = [&](PixTopProbs<float>& record) -> int32_t {
        if (!direct) return reader->next(record);
        pm_scan::Point point;
        while (source->next(point)) {
            if (point.x < xmin || point.x >= xmax || point.y < ymin || point.y >= ymax ||
                point.factors.empty() || point.factors.front().empty()) continue;
            record.x = point.x;
            record.y = point.y;
            rowWeight = point.count;
            record.ks.clear();
            record.ps.clear();
            const auto& weights = point.factors.front();
            if (topOnly) {
                const auto it = std::find_if(weights.begin(), weights.end(), [](const auto& w) { return w.first; });
                if (it == weights.end()) continue;
                record.ks.push_back(it->id);
                record.ps.push_back(it->probability);
            } else {
                for (const auto& w : weights) {
                    record.ks.push_back(w.id);
                    record.ps.push_back(w.probability);
                }
            }
            k = record.ks.size();
            return 1;
        }
        return -1;
    };
    if (topOnly && islandSmooth > 0) {
        Image2D<int32_t> topCh(height, width, -1); // store the top assignment
        PixTopProbs<float> rec;
        int32_t ret, nline=0, nskip=0, nkept=0;
        // 1) Read and record top label per pixel
        struct SmallCounts {
            uint8_t m = 0;
            int32_t lab[8];
            uint8_t cnt[8];
            inline void add(int32_t v) {
                for (uint8_t i=0; i<m; ++i) {
                    if (lab[i] == v) { ++cnt[i]; return; }
                }
                if (m < 8) { lab[m] = v; cnt[m] = 1; ++m; }
                else {
                    // unlikely; ignore further distinct labels
                }
            }
        };
        Image2D<uint8_t> cnt0(height, width, 0);
        Image2D<uint8_t> tot(height, width, 0);
        std::unordered_map<int, SmallCounts> extra; // only pixels with collisions end up here
        std::vector<int> coords;
        while ((ret = next(rec)) >= 0) {
            debug("Smooth path: read record: x=%.2f, y=%.2f", rec.x, rec.y);
            if (ret==0) {
                if (nkept>10000) {
                    warning("Stopped at invalid line %d", nline);
                    break;
                }
                error("%s: Invalid or corrupted input", __FUNCTION__);
            }
            if (++nline % verbose == 0)
                notice("Processed %d lines, skipped %d, kept %d", nline, nskip, nkept);
            int xpix = int((rec.x - xmin)/scale);
            int ypix = int((rec.y - ymin)/scale);
            if ((unsigned)xpix >= (unsigned)width || (unsigned)ypix >= (unsigned)height) continue;
            if (tot(ypix, xpix) >= 255) { ++nskip; continue; }
            // map record -> integer label
            if (resultOffset >= static_cast<int32_t>(rec.ks.size()) ||
                resultOffset >= static_cast<int32_t>(rec.ps.size())) {
                error("Invalid record: fewer fields than expected at the %d-th line", nline);
            }
            int ch = rec.ks[resultOffset];
            int lbl = -1;
            if (selected) {
                if (ch < 0) continue;
                auto it = selectedMap.find(ch);
                if (it == selectedMap.end()) continue;
                lbl = ch; // store channel id
            } else {
                if (ch < 0) continue;
                if (ch >= (int)cmtx.size()) ch = ch % ncolor;
                lbl = ch; // store color index
            }

            int idx = ypix*width + xpix;
            // first time this pixel appears
            if (topCh(ypix, xpix) == -1) {
                topCh(ypix, xpix) = lbl;
                cnt0(ypix, xpix) = 1;
                tot(ypix, xpix)  = 1;
                coords.push_back(idx);
                ++nkept;
                continue;
            }
            // subsequent hits
            ++tot(ypix, xpix);
            if (lbl == topCh(ypix, xpix)) {
                ++cnt0(ypix, xpix);
            } else {
                extra[idx].add(lbl);
            }
            ++nkept;
        }

        // --- finalize per-pixel mode (exact) ---
        for (int idx : coords) {
            int y = idx / width;
            int x = idx - y*width;
            int bestLbl = topCh(y,x);
            int bestCnt = cnt0(y,x);
            auto it = extra.find(idx);
            if (it != extra.end()) {
                const SmallCounts &sc = it->second;
                for (uint8_t i=0; i<sc.m; ++i) {
                    if (sc.cnt[i] > bestCnt) {
                        bestCnt = sc.cnt[i];
                        bestLbl = sc.lab[i];
                    }
                    // tie policy: keep existing bestLbl if equal (stable)
                }
            }
            topCh(y,x) = bestLbl; // overwrite with final mode label
        }
        notice("Finished reading input, start smoothing");

        // 2) Smooth out isolated noise
        std::vector<int32_t> smLabels(static_cast<size_t>(width) * static_cast<size_t>(height), -1);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                smLabels[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)] = topCh(y, x);
            }
        }
        island_smoothing::Options smoothOpts;
        smoothOpts.fillEmpty = fillEmptyIslands;
        smoothOpts.updateProbFromWinnerMin = false;
        island_smoothing::Result smoothRes = island_smoothing::smoothLabels8Neighborhood(
            smLabels, nullptr, static_cast<size_t>(width), static_cast<size_t>(height), islandSmooth, smoothOpts);
        if (smoothRes.converged) {
            notice("Island smoothing converged after %d rounds", smoothRes.roundsRun);
        } else {
            notice("Finished round %d of island smoothing", islandSmooth);
        }

        // 3) Render RGB from smoothed labels
        Image2D<Rgb8> out(height, width, Rgb8{0, 0, 0});

        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int lbl = smLabels[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
                if (lbl == -1) continue;

                int R=0, G=0, B=0;
                if (selected) {
                    auto it = selectedMap.find(lbl);
                    if (it == selectedMap.end()) continue; // should not happen
                    const auto &c = it->second;
                    R = c[0]; G = c[1]; B = c[2];
                } else {
                    // lbl already in [0, ncolor)
                    R = cmtx[lbl][0];
                    G = cmtx[lbl][1];
                    B = cmtx[lbl][2];
                }

                out(y, x) = Rgb8{clamp_u8(static_cast<float>(R)),
                                  clamp_u8(static_cast<float>(G)),
                                  clamp_u8(static_cast<float>(B))};
            }
        }

        notice("Writing image to %s ...", outFile.c_str());
        save_png_rgb8(outFile, out);

        return 0;
    }

    // accumulators
    Image2D<Color3f> sumImg(height, width, Color3f{0.f, 0.f, 0.f});
    Image2D<uint8_t> countImg(direct ? 0 : height, direct ? 0 : width, 0);
    Image2D<double> weights(direct ? height : 0, direct ? width : 0, 0);
    // read & accumulate
    PixTopProbs<float> rec;
    int32_t ret, nline=0, nskip=0, nkept=0;
    while ((ret = next(rec)) >= 0) {
        debug("Read record: x=%.2f, y=%.2f", rec.x, rec.y);
        if (ret==0) {
            if (nkept>10000) {
                warning("Stopped at invalid line %d", nline);
                break;
            }
            error("%s: Invalid or corrupted input", __FUNCTION__);
        }
        if (++nline % verbose == 0)
            notice("Processed %d lines, skipped %d, kept %d", nline, nskip, nkept);

        int xpix = int((rec.x - xmin)/scale);
        int ypix = int((rec.y - ymin)/scale);
        if (xpix<0||xpix>=width||ypix<0||ypix>=height) {
            debug("Skipping out-of-bounds pixel (%.1f, %.1f) → (%d, %d)", rec.x, rec.y, xpix, ypix);
            if (debug_ && nline > debug_) {
                return 0;
            }
            continue;
        }
        if (!direct && countImg(ypix, xpix)>=255) { nskip++; continue; }

        float R=0,G=0,B=0;
        if (topOnly || k==1) {
            if (resultOffset >= static_cast<int32_t>(rec.ks.size()) ||
                resultOffset >= static_cast<int32_t>(rec.ps.size())) {
                error("Invalid record: fewer fields than expected at the %d-th line", nline);
            }
            int ch = rec.ks[resultOffset];
            if (selected) {
                if (ch < 0) {
                    continue;
                }
                auto it = selectedMap.find(ch);
                if (it == selectedMap.end()) { continue; }
                auto& c = it->second;
                R = c[0];
                G = c[1];
                B = c[2];
            } else {
                if (ch < 0) {
                    continue;
                }
                if (ch >= (int)cmtx.size()) {
                    ch = ch % ncolor;
                }
                R = cmtx[ch][0];
                G = cmtx[ch][1];
                B = cmtx[ch][2];
            }
            sumImg(ypix, xpix) += Color3f(R, G, B);
            countImg(ypix, xpix) += 1;
            ++nkept;
            continue;
        }

        bool valid=false;
        double psum=0;
        for (int i = 0; i < k; ++i) {
            const int32_t idx = resultOffset + i;
            if (idx >= static_cast<int32_t>(rec.ks.size()) ||
                idx >= static_cast<int32_t>(rec.ps.size())) {
                error("Invalid record: fewer fields than expected at the %d-th line", nline);
            }
            int ch = rec.ks[idx];
            double p = rec.ps[idx];
            if (p < minProb) continue;
            if (ch < 0) continue;
            if (selected) {
                auto it = selectedMap.find(ch);
                if (it == selectedMap.end()) continue;
                auto& c = it->second;
                R += c[0]*p;
                G += c[1]*p;
                B += c[2]*p;
                valid = true;
            } else {
                if (ch >= (int)cmtx.size()) {
                    ch = ch % ncolor;
                }
                R += cmtx[ch][0]*p;
                G += cmtx[ch][1]*p;
                B += cmtx[ch][2]*p;
                valid = true;
            }
            psum += p;
        }
        if (!valid || psum < 1e-3) {
            debug("Skipping pixel with no valid channels at (%.1f, %.1f) (psum=%.1e)", rec.x, rec.y, psum);
            continue;
        }
        R /= psum; G /= psum; B /= psum;
        sumImg(ypix, xpix) += Color3f(R, G, B) * rowWeight;
        if (direct) weights(ypix, xpix) += rowWeight;
        else countImg(ypix, xpix) += 1;
        ++nkept;
    }
    notice("Finished reading input; building image");

    // finalize image
    Image2D<Rgb8> out(height, width, Rgb8{0, 0, 0});
    for (int y=0;y<height;++y) {
        for (int x=0;x<width;++x) {
            const auto weight = direct ? weights(y,x) : countImg(y,x);
            if (weight) {
                Color3f avg = sumImg(y,x) / static_cast<float>(weight);
                out(y, x) = Rgb8{clamp_u8(avg.r), clamp_u8(avg.g), clamp_u8(avg.b)};
            }
        }
    }

    notice("Writing image to %s ...", outFile.c_str());
    save_png_rgb8(outFile, out);

    return 0;
}

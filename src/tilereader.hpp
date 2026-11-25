#pragma once

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>
#include <unordered_map>
#include <stdexcept>
#include <memory>
#include <set>
#include <limits>
#include "utils.h"
#include "geometry_utils.hpp"
#include "utils_sys.hpp"
#include "dataunits.hpp"
#include "error.hpp"
#include "tile_io.hpp"

#include "Eigen/Sparse"
using Eigen::SparseMatrix;

enum class CoordType { INTEGER, FLOAT };

// Parse a line in the tsv tiled pixel file
struct lineParser {
    size_t icol_x, icol_y, icol_feature;
    size_t icol_z = std::numeric_limits<size_t>::max();
    std::vector<size_t> icol_ct;
    std::unordered_map<std::string, uint32_t> featureDict;
    size_t n_ct, n_tokens;
    bool isFeatureDict, weighted;
    std::vector<double> weights;
    std::vector<Rectangle<double>> rects;
    std::vector<uint32_t> icol_ints, icol_floats, icol_strs, str_lens;
    std::vector<std::string> name_ints, name_floats, name_strs;
    bool isExtended = false;
    bool hasZ = false;
    bool implicitCount = false;
    bool allowImplicitCount = false;

    lineParser() {isFeatureDict = false; weighted = false;}
    lineParser(size_t _ix, size_t _iy, size_t _iw, const std::vector<int32_t>& _ivals, const std::string& _dfile, std::vector<Rectangle<double>>* _rects = nullptr, bool _allowImplicitCount = false) {
        allowImplicitCount = _allowImplicitCount;
        weighted = false;
        if (_rects != nullptr && !_rects->empty()) {
            rects = *_rects;
        }
        init(_ix, _iy, _iw, _ivals, _dfile);
    }

    void init(size_t _ix, size_t _iy, size_t _iw,
              const std::vector<int32_t>& _ivals,
              const std::string& _dfile);

    bool addExtraInt(std::vector<std::string>& annoInts);
    bool addExtraFloat(std::vector<std::string>& annoFloats);
    bool addExtraStr(std::vector<std::string>& annoStrs);
    bool checkExtraColumns();

    void setFeatureDict(const std::unordered_map<std::string, uint32_t>& dict);
    void setFeatureDict(const std::vector<std::string>& featureList);
    int32_t getFeatureList(std::vector<std::string>& featureList);
    void setZ(size_t col);
    bool hasZCoord() const { return hasZ; }

    int32_t parse(PixelValues& pixel, std::string& line, bool checkBounds = false);
    int32_t parse(PixelValues3D& pixel, std::string& line, bool checkBounds = false);
    int32_t readWeights(const std::string& weightFile, double defaultWeight = 1.0, int32_t nFeatures = -1, int32_t icolWeight = 1);
};

struct lineParserUnival : public lineParser {
    size_t icol_val;
    lineParserUnival() {}
    lineParserUnival(size_t _ix, size_t _iy, size_t _iw, size_t _ival, const std::string& _dfile = "", std::vector<Rectangle<double>>* _rects = nullptr) {
        if (_rects != nullptr && !_rects->empty()) {
            rects = *_rects;
        }
        icol_val = _ival;
        std::vector<int32_t> _ivals = { (int32_t) _ival};
        init(_ix, _iy, _iw, _ivals, _dfile);
    }

    template<typename T>
    int32_t parse(RecordT<T>& rec, std::string& line, bool checkBounds = false) const;

    template<typename T>
    int32_t parse( RecordExtendedT<T>& rec, std::string &line ) const;

    template<typename T>
    int32_t parse(RecordT3D<T>& rec, std::string& line, bool checkBounds = false) const;

    template<typename T>
    int32_t parse(RecordExtendedT3D<T>& rec, std::string &line ) const;
};

class TileReaderBase {
protected:
    std::string inputFile_;
    int tileSize_;
    size_t nTiles = 0;
    size_t recordSize_ = 0;
    Rectangle<float> globalBox_;
    std::vector<std::string> featureNames_;
    std::vector<Rectangle<double>> rects;
    std::vector<TileInfo> blocks_;
    bool load_ok_ = false;
    // Map from TileKey to TileInfo.
    std::unordered_map<TileKey, TileInfo, TileKeyHash> tile_map_;
    // Helper function to load the index file.
    virtual void loadIndex(const std::string &indexFilename) = 0;
    void assignLoadedIndex(const LoadedTileIndexData& loaded);

public:
    int32_t minrow = INT32_MAX; // inclusive
    int32_t mincol = INT32_MAX;
    int32_t maxrow = INT32_MIN; // inclusive
    int32_t maxcol = INT32_MIN;
    TileReaderBase(const std::string &inputFile, const std::string &indexFilename, std::vector<Rectangle<double>>* _rects = nullptr, int32_t tileSize = -1)
        : inputFile_(inputFile), tileSize_(tileSize) {
        if (_rects != nullptr) {
            rects = *_rects;
        }
    }

    int32_t getTileSize() const {
        return tileSize_;
    }
    size_t getNumTiles() const {
        return nTiles;
    }
    size_t getNumBlocks() const {
        return blocks_.size();
    }
    bool hasGlobalBox() const {
        return globalBox_.proper();
    }
    const Rectangle<float>& getGlobalBox() const {
        return globalBox_;
    }
    const std::vector<std::string>& getFeatureNames() const {
        return featureNames_;
    }
    // if a tile (row, col) overlaps with or is fully contained in any of the rects
    template<typename T>
    bool tileIntersectsRects(int32_t row, int32_t col,
                             const std::vector<Rectangle<T>>& _rects,
                             bool* contained = nullptr) const {
        if (_rects.empty()) {
            if (contained != nullptr) {
                *contained = true;
            }
            return true;
        }

        const Rectangle<T> tileRect = tile2bound<T>(row, col, tileSize_);
        bool overlaps = false;
        bool fullyContained = false;
        for (const auto& r : _rects) {
            if (!r.proper()) {
                continue;
            }
            const int32_t code = tileRect.intersect(r);
            if (code == 0) {
                continue;
            }
            overlaps = true;
            if (code == 2) {
                fullyContained = true;
                break;
            }
        }
        if (contained != nullptr) {
            *contained = fullyContained;
        }
        return overlaps;
    }
    template<typename T>
    bool tileIntersectsRect(int32_t row, int32_t col,
                            const Rectangle<T>& rect,
                            bool* contained = nullptr) const {
        return tileIntersectsRects(row, col, std::vector<Rectangle<T>>{rect}, contained);
    }
    template<typename T>
    bool blockIntersectsRects(const IndexEntryF& entry,
                              const std::vector<Rectangle<T>>& _rects,
                              bool* contained = nullptr) const {
        if (_rects.empty()) {
            if (contained != nullptr) {
                *contained = true;
            }
            return true;
        }
        const Rectangle<T> blockRect(
            static_cast<T>(entry.xmin), static_cast<T>(entry.ymin),
            static_cast<T>(entry.xmax), static_cast<T>(entry.ymax));
        bool overlaps = false;
        bool fullyContained = false;
        for (const auto& r : _rects) {
            if (!r.proper()) {
                continue;
            }
            const int32_t code = blockRect.intersect(r);
            if (code == 0) {
                continue;
            }
            overlaps = true;
            if (code == 2) {
                fullyContained = true;
                break;
            }
        }
        if (contained != nullptr) {
            *contained = fullyContained;
        }
        return overlaps;
    }
    // given (x, y) compute the tile key and whether the tile is in the data
    template<typename T>
    bool pt2tile(T x, T y, TileKey &tile) const {
        tile.row = static_cast<int32_t>(std::floor(y / tileSize_));
        tile.col = static_cast<int32_t>(std::floor(x / tileSize_));
        return tile_map_.find(tile) != tile_map_.end();
    }

    bool isPartial(TileKey &tile) const {
        auto it = tile_map_.find(tile);
        if (it == tile_map_.end()) {
            return false;
        }
        return !(it->second.contained);
    }

    void getTileList(std::vector<TileKey> &tileList) const {
        tileList.reserve(tile_map_.size());
        tileList.clear();
        for (const auto &pair : tile_map_) {
            tileList.push_back(pair.first);
        }
    }
    uint64_t getTileInputBytes(const TileKey& tile) const {
        auto it = tile_map_.find(tile);
        return it == tile_map_.end() ? 0 : it->second.idx.ed - it->second.idx.st;
    }
    uint64_t getTileRecordCount(const TileKey& tile) const {
        auto it = tile_map_.find(tile);
        return it == tile_map_.end() ? 0 : it->second.idx.n;
    }
    const IndexEntryF* getTileEntry(const TileKey& tile) const {
        const auto found = tile_map_.find(tile);
        return found == tile_map_.end() ? nullptr : &found->second.idx;
    }
    const std::string& getInputFile() const { return inputFile_; }
    void getBlockList(std::vector<TileInfo>& blockList) const {
        blockList = blocks_;
    }

    template<typename T>
    void getTilesInBounds(const std::vector<Rectangle<T>>& _rects,
        std::unordered_map<TileKey,bool,TileKeyHash>& tileMap) const {
        for (const auto& r : _rects) {
            if (!r.proper()) continue;
            // Compute candidate tile‐row/col ranges
            int rowMin = static_cast<int>( std::floor(static_cast<double>(r.ymin) / tileSize_) );
            int rowMax = static_cast<int>( std::floor(static_cast<double>(r.ymax) / tileSize_) );
            int colMin = static_cast<int>( std::floor(static_cast<double>(r.xmin) / tileSize_) );
            int colMax = static_cast<int>( std::floor(static_cast<double>(r.xmax) / tileSize_) );

            for (int row = rowMin; row <= rowMax; ++row) {
                for (int col = colMin; col <= colMax; ++col) {
                    TileKey key{row, col};
                    if (tile_map_.find(key) == tile_map_.end()) {
                        continue;
                    }
                    bool fullyInThisRect = false;
                    if (!tileIntersectsRect(row, col, r, &fullyInThisRect)) {
                        continue;
                    }
                    auto it = tileMap.find(key);
                    if (it == tileMap.end()) {
                        tileMap.emplace(key, fullyInThisRect);
                    }
                    else if (!it->second && fullyInThisRect) {
                        // once fully-contained, always fully-contained
                        it->second = true;
                    }
                }
            }
        }
    }

    template<typename T>
    void getTileList(const std::vector<Rectangle<T>>& _rects,
                     std::vector<TileKey>&            tileList,
                     std::vector<bool>&               isContained) const {
        if (!isValid()) {
            throw std::runtime_error("TileReaderBase is not initialized");
        }
        if (tile_map_.empty() || tileSize_ <= 0) {
            throw std::runtime_error("TileReaderBase does not have regular-grid tile keys");
        }

        // Map each TileKey -> whether we've seen it _fully contained_
        std::unordered_map<TileKey,bool,TileKeyHash> tileMap;
        tileMap.reserve(tile_map_.size());
        getTilesInBounds(_rects, tileMap);

        // Flatten
        tileList.clear();
        isContained.clear();
        for (auto &kv : tileMap) {
            tileList.push_back(kv.first);
            isContained.push_back(kv.second);
        }
    }

    bool isValid() const {
        return load_ok_;
    }

    // Given a focal tile returns a vector of TileKey for adjacent tiles.
    int32_t find_adjacent_tiles(std::vector<TileKey>& adjacent, int focalRow, int focalCol) const {
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue; // skip the focal tile itself
                TileKey key {focalRow + dr, focalCol + dc};
                if (tile_map_.find(key) != tile_map_.end()) {
                    adjacent.push_back(key);
                }
            }
        }
        return adjacent.size();
    }
};

/**
 * Read a plain text file containing indexed tiles
 */
class TileReader : public TileReaderBase {
public:

    std::string headerLine;

    TileReader(const std::string &inputFile, const std::string &indexFilename, std::vector<Rectangle<double>>* _rects = nullptr, int32_t tileSize = -1, bool isInt = false)
        : TileReaderBase(inputFile, indexFilename, _rects, tileSize) {
        loadIndex(indexFilename);
        coordType = isInt ? CoordType::INTEGER : CoordType::FLOAT;
        { // Read and store header/metadata lines
            std::ifstream tsvFile(inputFile_);
            if (!tsvFile.is_open()) {
                throw std::runtime_error("Unable to open TSV file: " + inputFile_);
            }
            std::string line;
            headerLine.clear();
            while (std::getline(tsvFile, line)) {
                if (line.empty()) {
                    continue;
                }
                if (line[0] != '#') {
                    break;
                }
                headerLine += line + "\n";
            }
            if (!headerLine.empty()) {headerLine.pop_back();}
        }
    }

    // Given a tile identified by (tileRow, tileCol), returns an iterator
    // that reads the corresponding chunk (lines) from the TSV file.
    // Throws a runtime error if the tile is not found in the index.
    std::unique_ptr<BoundedReadline> get_tile_iterator(int tileRow, int tileCol) const;
    std::unique_ptr<BoundedReadline> get_block_iterator(const TileInfo& block) const;
    const Rectangle<float>& getGlobalBox() const { return globalBox_; }

    CoordType getCoordType() const { return coordType; }
private:
    CoordType coordType;
    void loadIndex(const std::string &indexFilename) override;
};

// Helper for multisample pipelien
struct dataset {
    std::string sampleId;
    std::string inTsv;
    std::string inIndex;
    std::string outPref;
    std::string anchorFile;
};

std::vector<dataset> parseSampleList(const std::string& sampleList, const std::string* outPref = nullptr);

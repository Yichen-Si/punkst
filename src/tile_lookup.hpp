#pragma once

#include "tile_io.hpp"
#include "utils_sys.hpp"

#include <array>
#include <numeric>
#include <queue>

namespace tileoperator_detail {

using LookupKey = std::array<int32_t, 4>;

// A tile index uses one allocation per column. Oversized indexes are sorted
// in runs and merged into a fixed-record file with a sparse directory.
class TileLookup {
public:
    TileLookup(size_t pairs, uint64_t rows, uint64_t memoryBytes,
        const std::filesystem::path& parent, bool parallelSort)
        : pairs_(pairs), width_(sizeof(LookupKey) + 8 * pairs),
          rowLimit_(std::min<uint64_t>(UINT32_MAX, memoryBytes
              ? std::max<uint64_t>(64, memoryBytes / (2 * (width_ + sizeof(uint32_t))))
              : UINT32_MAX)), parent_(parent), parallelSort_(parallelSort) {
        const size_t reserve = static_cast<size_t>(std::min(rows, rowLimit_));
        keys_.reserve(reserve);
        values_.reserve(reserve * pairs_ * 2);
    }

    void append(const LookupKey& key, const TopProbs& value) {
        if (value.ks.size() < pairs_ || value.ps.size() < pairs_) {
            error("Tile lookup: record has fewer factor pairs than its index");
        }
        if (keys_.size() == rowLimit_) flush();
        keys_.push_back(key);
        const size_t offset = values_.size();
        values_.resize(offset + 2 * pairs_);
        if (pairs_) {
            std::memcpy(values_.data() + offset, value.ks.data(), sizeof(int32_t) * pairs_);
            std::memcpy(values_.data() + offset + pairs_, value.ps.data(), sizeof(float) * pairs_);
        }
    }

    void finish() {
        if (runs_.empty()) {
            sortKeys();
            return;
        }
        flush();
        std::vector<LookupKey>().swap(keys_);
        std::vector<uint32_t>().swap(values_);
        merge_file_runs(runs_, [&](size_t begin, size_t end) { return merge(begin, end); });
        const auto& path = runs_.front();
        const uint64_t bytes = std::filesystem::file_size(path);
        diskRows_ = bytes / width_;
        blockRows_ = std::max<size_t>(1, (16 << 10) / width_);
        // Keep the index directory small even for very large key spaces.
        blockRows_ = std::max<uint64_t>(blockRows_, (diskRows_ + 65535) / 65536);
        file_ = std::make_unique<RandomAccessFile>(path);
        for (uint64_t row = 0; row < diskRows_; row += blockRows_) {
            LookupKey key;
            file_->read_into(row * width_, &key, sizeof(key));
            directory_.push_back(key);
        }
    }

    struct ReadCache {
        uint64_t block = UINT64_MAX;
        std::vector<uint8_t> bytes;
        const RandomAccessFile* file = nullptr;
    };

    uint64_t size() const { return file_ ? diskRows_ : order_.size(); }
    bool spilled() const { return file_ != nullptr; }

    LookupKey keyAt(uint64_t row, ReadCache& cache) const {
        if (!file_) return keys_[order_[row]];
        readBlock(row / blockRows_, cache);
        LookupKey key;
        std::memcpy(&key, cache.bytes.data() + (row % blockRows_) * width_, sizeof(key));
        return key;
    }

    bool find(const LookupKey& key, TopProbs& out, ReadCache& cache) const {
        if (!file_) {
            const auto found = std::lower_bound(order_.begin(), order_.end(), key,
                [&](uint32_t row, const LookupKey& k) { return keys_[row] < k; });
            if (found == order_.end() || keys_[*found] != key) return false;
            copyValues(pairs_ ? values_.data() + static_cast<size_t>(*found) * 2 * pairs_ : nullptr, out);
            return true;
        }
        const auto bound = std::upper_bound(directory_.begin(), directory_.end(), key);
        if (bound == directory_.begin()) return false;
        const uint64_t block = bound - directory_.begin() - 1;
        readBlock(block, cache);
        size_t lo = 0;
        size_t hi = cache.bytes.size() / width_;
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            LookupKey candidate;
            std::memcpy(&candidate, cache.bytes.data() + mid * width_, sizeof(candidate));
            if (candidate < key) lo = mid + 1;
            else if (key < candidate) hi = mid;
            else {
                copyValues(cache.bytes.data() + mid * width_ + sizeof(candidate), out);
                return true;
            }
        }
        return false;
    }

private:
    void readBlock(uint64_t block, ReadCache& cache) const {
        if (cache.file != file_.get()) {
            cache.file = file_.get();
            cache.block = UINT64_MAX;
        }
        if (cache.block != block) {
            const uint64_t first = block * blockRows_;
            const size_t n = std::min<uint64_t>(blockRows_, diskRows_ - first);
            cache.bytes.resize(n * width_);
            file_->read_into(first * width_, cache.bytes.data(), cache.bytes.size());
            cache.block = block;
        }
    }

    void copyValues(const void* from, TopProbs& out) const {
        out.ks.resize(pairs_);
        out.ps.resize(pairs_);
        if (!pairs_) return;
        std::memcpy(out.ks.data(), from, 4 * pairs_);
        std::memcpy(out.ps.data(), static_cast<const char*>(from) + 4 * pairs_, 4 * pairs_);
    }

    void sortKeys() {
        order_.resize(keys_.size());
        std::iota(order_.begin(), order_.end(), uint32_t{0});
        auto less = [&](uint32_t a, uint32_t b) {
            if (keys_[a] != keys_[b]) return keys_[a] < keys_[b];
            return a > b; // Last input record wins.
        };
        if (parallelSort_ && order_.size() >= 65536) tbb::parallel_sort(order_.begin(), order_.end(), less);
        else std::sort(order_.begin(), order_.end(), less);
        order_.erase(std::unique(order_.begin(), order_.end(),
            [&](uint32_t a, uint32_t b) { return keys_[a] == keys_[b]; }), order_.end());
    }

    std::filesystem::path nextRun() {
        if (!scratch_.enabled) scratch_.init(parent_);
        return scratch_.path / ("lookup." + std::to_string(nextRun_++));
    }

    void flush() {
        if (keys_.empty()) return;
        sortKeys();
        const auto path = nextRun();
        std::ofstream out(path, std::ios::binary);
        for (const uint32_t row : order_) {
            out.write(reinterpret_cast<const char*>(&keys_[row]), sizeof(LookupKey));
            if (pairs_) out.write(reinterpret_cast<const char*>(values_.data() + row * 2 * pairs_), 8 * pairs_);
        }
        out.close();
        if (!out) error("Tile lookup: cannot write sort run %s", path.c_str());
        runs_.push_back(path);
        keys_.clear();
        values_.clear();
        order_.clear();
    }

    std::filesystem::path merge(size_t begin, size_t end) {
        struct Reader { std::ifstream in; LookupKey key; std::vector<char> values; };
        std::vector<Reader> readers(end - begin);
        const auto read = [&](size_t i) {
            auto& reader = readers[i];
            reader.in.read(reinterpret_cast<char*>(&reader.key), sizeof(LookupKey));
            if (reader.in.gcount() == 0 && reader.in.eof()) return false;
            if (!reader.in || (pairs_ && !reader.in.read(reader.values.data(), reader.values.size()))) {
                error("Tile lookup: truncated sort run");
            }
            return true;
        };
        auto less = [&](size_t a, size_t b) {
            if (readers[a].key != readers[b].key) return readers[b].key < readers[a].key;
            return a < b; // Later runs win for the same key.
        };
        for (size_t i = 0; i < readers.size(); ++i) {
            auto& reader = readers[i];
            reader.in.open(runs_[begin+i], std::ios::binary);
            if (!reader.in) error("Tile lookup: cannot open sort run");
            reader.values.resize(8 * pairs_);
        }
        const auto path = nextRun();
        std::ofstream out(path, std::ios::binary);
        std::optional<LookupKey> previous;
        merge_sorted_records(readers.size(), read, less, [&](size_t i) {
            auto& reader = readers[i];
            if (!previous || *previous != reader.key) {
                out.write(reinterpret_cast<const char*>(&reader.key), sizeof(LookupKey));
                if (pairs_) out.write(reader.values.data(), reader.values.size());
                previous = reader.key;
            }
        });
        out.close();
        if (!out) error("Tile lookup: cannot merge sort runs");
        return path;
    }

    size_t pairs_, width_;
    uint64_t rowLimit_, diskRows_ = 0;
    size_t blockRows_ = 0;
    std::filesystem::path parent_;
    bool parallelSort_;
    ScopedTempDir scratch_;
    uint64_t nextRun_ = 0;
    std::vector<std::filesystem::path> runs_;
    std::vector<LookupKey> keys_, directory_;
    std::vector<uint32_t> values_, order_;
    std::unique_ptr<RandomAccessFile> file_;
};

} // namespace tileoperator_detail

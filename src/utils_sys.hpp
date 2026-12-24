#pragma once

#include <filesystem>
#include <random>
#include <unistd.h>
#include <sys/wait.h>
#include <cerrno>
#include <iostream>
#include <fstream>
#include <memory>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <string_view>
#include <queue>
#include <thread>
#include <algorithm>
#include <functional>
#include <optional>
#include <type_traits>

#include <tbb/parallel_pipeline.h>
#include <tbb/parallel_sort.h>
#include <tbb/concurrent_vector.h>
#include <tbb/task_arena.h>

#include "utils.h"
#include "error.hpp"

// Current process resident memory in bytes; unavailable platforms/queries return nullopt.
std::optional<uint64_t> process_rss_bytes();

bool createDirectory(const std::string& dir);

std::filesystem::path makeTempDir(const std::filesystem::path& parent, size_t maxTries = 100);
std::filesystem::path resolve_path(const std::filesystem::path& base, const std::string& value);
bool file_exists(const std::filesystem::path& path);
bool all_files_exist(const std::vector<std::filesystem::path>& paths);
std::vector<std::filesystem::path> existing_files(const std::vector<std::filesystem::path>& paths);
bool path_has_suffix_ci(const std::string& path, const std::string& suffix);
std::string infer_table_or_json_format_from_extension(const std::string& path,
    const std::string& formatOptionName = "format");
void require_file(const std::filesystem::path& path, const std::string& label);
void copy_file_checked(const std::filesystem::path& src, const std::filesystem::path& dst);
void copy_file_checked(const std::filesystem::path& src, const std::filesystem::path& dst,
    bool overwrite, const std::string& label);
std::string read_all_text(const std::filesystem::path& path);
void write_text(const std::filesystem::path& path, const std::string& text);
void write_text_checked(const std::filesystem::path& path, const std::string& text,
    bool overwrite, const std::string& label);
void write_binary(const std::filesystem::path& path, const std::string& data);

class RandomAccessFile {
public:
    explicit RandomAccessFile(std::filesystem::path path);
    ~RandomAccessFile();
    RandomAccessFile(const RandomAccessFile&) = delete;
    RandomAccessFile& operator=(const RandomAccessFile&) = delete;

    const std::filesystem::path& path() const { return path_; }
    uint64_t size() const { return size_; }

    void read_into(uint64_t off, void* data, size_t n) const;
    std::vector<uint8_t> read(uint64_t off, size_t n) const;
    uint16_t read_u16_at(uint64_t off, bool le);
    uint32_t read_u32_at(uint64_t off, bool le);
    uint64_t read_u64_at(uint64_t off, bool le);

private:
    std::filesystem::path path_;
    int fd_ = -1;
    uint64_t size_ = 0;
};

struct ScopedTempDir {
    std::filesystem::path path;
    bool enabled;

    ScopedTempDir() : enabled(false) {}
    explicit ScopedTempDir(const std::filesystem::path& parent)
      : path(makeTempDir(parent)), enabled(true) {}

    // Move constructor to allow returning from functions
    ScopedTempDir(ScopedTempDir&& other) noexcept
        : path(std::move(other.path)), enabled(true) {
        other.enabled = false; // Prevent the moved-from object from deleting the directory
    }
    // Disable copy constructor and assignment
    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    void init(const std::filesystem::path& parent) {
        path = makeTempDir(parent);
        enabled = true;
    }

    ~ScopedTempDir() {
        if (enabled) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
            if (ec) {
                // In a destructor, we shouldn't throw. We should just log the error.
                warning("Failed to remove temporary directory %s: %s", path.c_str(), ec.message().c_str());
            }
        }
    }
};

bool checkOutputWritable(const std::string& outFile, bool newFile = true);

int sys_sort(const char* infile, const char* outfile = nullptr,
             const std::vector<std::string>& flags = {});
int pipe_cat_sort(const std::vector<std::string>& in_files, const std::string& out_file, uint32_t n_threads);

// Robust write: write all bytes or return false on fatal error
bool write_all(int fd, const void* buf, size_t len);
bool read_exact_at(int fd, uint64_t offset, void* buf, size_t len);

std::vector<uint64_t> indexed_range_cuts(const std::string& filename,
    uint64_t begin, uint64_t end, size_t maxChunks, uint64_t recordBytes = 0);

template<class Record>
bool read_fixed_record(std::istream& in, Record& record) {
    static_assert(std::is_trivially_copyable_v<Record>);
    if (in.read(reinterpret_cast<char*>(&record), sizeof(record))) return true;
    if (in.eof() && in.gcount() == 0) return false;
    error("Cannot read complete record from scratch file");
    return false;
}

// Inputs are ordered from oldest to newest. The comparator decides whether
// equal keys should be consumed in that order or in reverse.
template<class ReadNext, class Less, class Consume>
void merge_sorted_records(size_t runs, ReadNext readNext, Less less, Consume consume) {
    std::priority_queue<size_t, std::vector<size_t>, Less> heap(less);
    for (size_t i = 0; i < runs; ++i) {
        if (readNext(i)) heap.push(i);
    }
    while (!heap.empty()) {
        const size_t i = heap.top();
        heap.pop();
        consume(i);
        if (readNext(i)) heap.push(i);
    }
}

template<class Merge>
void merge_file_runs(std::vector<std::filesystem::path>& runs, Merge merge) {
    constexpr size_t fanIn = 32;
    while (runs.size() > 1) {
        std::vector<std::filesystem::path> next;
        for (size_t begin = 0; begin < runs.size(); begin += fanIn) {
            const size_t end = std::min(runs.size(), begin + fanIn);
            if (end - begin == 1) {
                next.push_back(std::move(runs[begin]));
            } else {
                next.push_back(merge(begin, end));
                for (size_t i = begin; i < end; ++i) std::filesystem::remove(runs[i]);
            }
        }
        runs = std::move(next);
    }
}

// Compact completed runs in groups of 16 and merge older runs first.
class SortedRunLevels {
public:
    template<class Merge>
    void append(std::filesystem::path path, const Merge& merge) {
        for (size_t level = 0;; ++level) {
            if (level == levels_.size()) levels_.emplace_back();
            auto& runs = levels_[level];
            runs.push_back(std::move(path));
            if (runs.size() < 16) break;
            path = merge(runs, 0, runs.size());
            for (const auto& run : runs) std::filesystem::remove(run);
            runs.clear();
        }
    }

    template<class Merge, class WriteEmpty>
    std::filesystem::path finish(const Merge& merge, const WriteEmpty& writeEmpty) {
        std::vector<std::filesystem::path> runs;
        for (auto it = levels_.rbegin(); it != levels_.rend(); ++it) {
            for (auto& path : *it) runs.push_back(std::move(path));
        }
        if (runs.empty()) return writeEmpty();
        merge_file_runs(runs, [&](size_t begin, size_t end) { return merge(runs, begin, end); });
        return std::move(runs.front());
    }

private:
    std::vector<std::vector<std::filesystem::path>> levels_;
};

// External sort for fixed-size records. Compact full levels as they are
// written so the run list stays small even when the buffer holds few records.
template<class Record, class Compare>
class FixedRecordSorter {
    static_assert(std::is_trivially_copyable_v<Record>);
public:
    FixedRecordSorter(std::filesystem::path prefix, size_t capacity, Compare less)
        : prefix_(std::move(prefix)), capacity_(std::max<size_t>(capacity, 1)), less_(std::move(less)) {
        rows_.reserve(capacity_);
    }

    void append(const Record& row) {
        rows_.push_back(row);
        if (rows_.size() == capacity_) flush();
    }

    std::filesystem::path finish() {
        flush();
        return runs_.finish(
            [this](const auto& runs, size_t begin, size_t end) { return merge(runs, begin, end); },
            [this] {
                const auto path = newPath();
                std::ofstream out(path, std::ios::binary);
                close(out, path);
                return path;
            });
    }

private:
    std::filesystem::path newPath() {
        return prefix_.string() + "." + std::to_string(next_++);
    }

    static void close(std::ofstream& out, const std::filesystem::path& path) {
        out.close();
        if (!out) error("Cannot write record run %s", path.c_str());
    }

    std::filesystem::path merge(const std::vector<std::filesystem::path>& runs, size_t begin, size_t end) {
        std::vector<std::ifstream> in(end - begin);
        std::vector<Record> rows(in.size());
        for (size_t i = 0; i < in.size(); ++i) {
            in[i].open(runs[begin + i], std::ios::binary);
            if (!in[i]) error("Cannot open record run %s", runs[begin + i].c_str());
        }
        const auto path = newPath();
        std::ofstream out(path, std::ios::binary);
        merge_sorted_records(in.size(),
            [&](size_t i) { return read_fixed_record(in[i], rows[i]); },
            [&](size_t a, size_t b) {
                if (less_(rows[b], rows[a])) return true;
                if (less_(rows[a], rows[b])) return false;
                return a > b;
            },
            [&](size_t i) { out.write(reinterpret_cast<const char*>(&rows[i]), sizeof(Record)); });
        close(out, path);
        return path;
    }

    void flush() {
        if (rows_.empty()) return;
        std::sort(rows_.begin(), rows_.end(), less_);
        auto path = newPath();
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(rows_.data()), rows_.size() * sizeof(Record));
        close(out, path);
        rows_.clear();
        runs_.append(std::move(path),
            [this](const auto& runs, size_t begin, size_t end) { return merge(runs, begin, end); });
    }

    std::filesystem::path prefix_;
    size_t capacity_, next_ = 0;
    Compare less_;
    std::vector<Record> rows_;
    SortedRunLevels runs_;
};

// compute block boundaries for processing a plain text file in parallel
void computeBlocks(std::vector<std::pair<std::streampos, std::streampos>>& blocks, const std::string& inFile, int32_t nThreads, int32_t nskip = 0);

// Iterator for lines
class BoundedReadline {
public:
    BoundedReadline(const std::string &filename, uint64_t start, uint64_t end, bool strict = false)
        : file(filename, std::ios::binary), endOffset(end), currentPos(start), strict_(strict)
    {
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file: " + filename);
        }
        file.seekg(static_cast<std::streamoff>(start));
        if (strict_ && (!file || end < start)) error("Invalid indexed text range in %s", filename.c_str());
    }

    bool next(std::string &line) {
        // Check that we haven't passed the tile's end.
        if (currentPos >= endOffset) {
            return false;
        }
        if (!std::getline(file, line)) {
            if (strict_) error("Indexed text input ended before the end of its byte range");
            return false;
        }
        const uint64_t bytes = static_cast<uint64_t>(line.size()) + (file.eof() ? 0 : 1);
        if (strict_ && bytes > endOffset - currentPos) error("Indexed text range ends within a line");
        currentPos += bytes;
        return true;
    }

private:
    std::ifstream file;
    uint64_t endOffset;
    uint64_t currentPos;
    bool strict_;
};


class ExternalSorter {
public:
    using Comparator = std::function<bool(const std::string&, const std::string&)>;

    // Sorts lines by the first token as 8-character hex key
    static void sortBy1stColHex(
        const std::string& inFile, const std::string& outFile,
        size_t maxMemBytes = 512 * 1024 * 1024,
        const std::string& tempDir = "", int nThreads = 1);
    static void sortBy1stColHex_singleThread(
        const std::string& inFile, const std::string& outFile,
        size_t maxMemBytes = 512 * 1024 * 1024,
        const std::string& tempDir = "");

    // Sorts lines from inFile and writes to outFile using external merge sort
    static void sort(const std::string& inFile, const std::string& outFile,
                     Comparator comp, size_t maxMemBytes = 512 * 1024 * 1024,
                     const std::string& tempDir = "");

    static size_t parseMemoryString(const std::string& memStr, size_t defaultVal = 512 * 1024 * 1024);
    static bool firstColumnComparator(const std::string& a, const std::string& b, size_t keyLen = 0);

private:
    struct LineRec {
        std::string line;
        uint32_t key; // parsed from first 8 chars
    };
    struct KeyLess {
        bool operator()(const LineRec& a, const LineRec& b) const noexcept {
            if (a.key != b.key) return a.key < b.key;
            return a.line < b.line;
        }
    };
    struct ChunkJob {
        std::vector<LineRec> recs;
        std::string chunkPath;
    };
    struct MergeNode {
        std::string line;
        uint32_t key;
        size_t chunkIdx;
    };
    // For std::push_heap/pop_heap
    static inline bool heapComp(const MergeNode& a, const MergeNode& b) noexcept {
        if (a.key != b.key) return a.key > b.key;
        return a.line > b.line;
    }
    // Serial reader assuming first 8 chars are hex key
    struct Reader {
        std::ifstream& in;
        const std::filesystem::path& tmpPath;
        size_t perChunkBudget;
        std::atomic<size_t>& chunkIdx;
        bool hasCarry = false;
        std::string carry;

        ChunkJob operator()(tbb::flow_control& fc) {
            std::vector<LineRec> recs;
            recs.reserve(50000);

            size_t mem = 0;
            std::string line;

            auto acceptLine = [&](std::string&& s) {
                LineRec r;
                r.line = std::move(s);
                r.key = hexToUint32(r.line); // only use first 8 chars
                mem += r.line.capacity() + sizeof(LineRec);
                recs.emplace_back(std::move(r));
            };

            if (hasCarry) {
                acceptLine(std::move(carry));
                hasCarry = false;
            }

            while (true) {
                if (!std::getline(in, line)) break;
                const size_t estMem = line.capacity() + sizeof(LineRec);
                if (!recs.empty() && mem + estMem >= perChunkBudget) {
                    carry = std::move(line);
                    hasCarry = true;
                    break;
                }
                acceptLine(std::move(line));
            }

            if (recs.empty()) {
                fc.stop();
                return {};
            }

            const size_t id = chunkIdx.fetch_add(1, std::memory_order_relaxed);
            const std::string chunkPath =
                (tmpPath / ("chunk_" + std::to_string(id) + ".tmp")).string();

            return ChunkJob{std::move(recs), chunkPath};
        }
    };


};

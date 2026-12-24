#pragma once

#include "utils_sys.hpp"
#include "dataunits.hpp"

#include <array>

namespace lda_prob_dot_join {

using Eigen::VectorXd;

inline size_t memoryBytes(std::string value) {
    size_t scale = 1;
    if (!value.empty()) {
        const char suffix = static_cast<char>(std::toupper(static_cast<unsigned char>(value.back())));
        if (suffix == 'K' || suffix == 'M' || suffix == 'G') {
            scale = size_t{1} << (suffix == 'K' ? 10 : suffix == 'M' ? 20 : 30);
            value.pop_back();
        }
    }
    uint64_t bytes;
    if (!str2uint64(value, bytes) || bytes == 0 || bytes > std::numeric_limits<size_t>::max() / scale) {
        error("--results-join-memory requires a positive byte count, optionally ending in K, M, or G");
    }
    return bytes * scale;
}

struct IdRow {
    std::string key;
    uint64_t ordinal = 0;

    bool operator<(const IdRow& other) const { return key < other.key; }
};

struct TopicRow {
    VectorXd values;
    uint64_t ordinal = 0;

    bool operator<(const TopicRow& other) const { return ordinal < other.ordinal; }
};

inline void readBytes(std::istream& in, char* data, size_t bytes) {
    if (bytes && !in.read(data, bytes)) error("Truncated LDA result join scratch file");
}

inline void writeRow(std::ostream& out, const IdRow& row) {
    const uint64_t size = row.key.size();
    out.write(reinterpret_cast<const char*>(&row.ordinal), sizeof(row.ordinal));
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out.write(row.key.data(), size);
}

inline bool readRow(std::istream& in, IdRow& row) {
    if (!read_fixed_record(in, row.ordinal)) return false;
    uint64_t size;
    readBytes(in, reinterpret_cast<char*>(&size), sizeof(size));
    row.key.resize(size);
    readBytes(in, row.key.data(), size);
    return true;
}

inline void writeRow(std::ostream& out, const TopicRow& row) {
    const uint64_t size = row.values.size();
    out.write(reinterpret_cast<const char*>(&row.ordinal), sizeof(row.ordinal));
    out.write(reinterpret_cast<const char*>(&size), sizeof(size));
    out.write(reinterpret_cast<const char*>(row.values.data()), size * sizeof(double));
}

inline bool readRow(std::istream& in, TopicRow& row) {
    if (!read_fixed_record(in, row.ordinal)) return false;
    uint64_t size;
    readBytes(in, reinterpret_cast<char*>(&size), sizeof(size));
    row.values.resize(size);
    readBytes(in, reinterpret_cast<char*>(row.values.data()), size * sizeof(double));
    return true;
}

inline size_t payloadBytes(const IdRow& row) { return row.key.capacity(); }
inline size_t payloadBytes(const TopicRow& row) { return row.values.size() * sizeof(double); }

inline void checkedClose(std::ofstream& out, const std::filesystem::path& path) {
    out.close();
    if (!out) error("Cannot write LDA result join scratch file %s", path.c_str());
}

inline std::ifstream openRun(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) error("Cannot open LDA result join scratch file %s", path.c_str());
    return in;
}

// Sort variable-width rows with a byte budget and compact runs as they are
// produced. A single oversized row still fits in a run of its own.
template <class Row>
class RunSorter {
public:
    RunSorter(std::filesystem::path prefix, size_t budget)
        : prefix_(std::move(prefix)), budget_(budget) {}

    void append(Row row) {
        const size_t bytes = 2 * sizeof(Row) + payloadBytes(row);
        if (!rows_.empty() && bytes > budget_ - std::min(budget_, bytes_)) flush();
        bytes_ += bytes;
        rows_.push_back(std::move(row));
    }

    std::filesystem::path finish() {
        if (!rows_.empty()) flush();
        std::vector<Row>().swap(rows_);
        return runs_.finish(
            [this](const auto& runs, size_t begin, size_t end) { return merge(runs, begin, end); },
            [this] { return writeRun(); });
    }

private:
    std::filesystem::path nextPath() { return prefix_.string() + "." + std::to_string(next_++); }

    std::filesystem::path writeRun() {
        const auto path = nextPath();
        std::ofstream out(path, std::ios::binary);
        for (const auto& row : rows_) writeRow(out, row);
        checkedClose(out, path);
        return path;
    }

    void flush() {
        std::sort(rows_.begin(), rows_.end());
        auto path = writeRun();
        rows_.clear();
        bytes_ = 0;
        runs_.append(std::move(path),
            [this](const auto& runs, size_t begin, size_t end) { return merge(runs, begin, end); });
    }

    std::filesystem::path merge(const std::vector<std::filesystem::path>& runs,
        size_t begin, size_t end) {
        std::vector<std::ifstream> inputs;
        for (size_t i = begin; i < end; ++i) inputs.push_back(openRun(runs[i]));
        std::vector<Row> heads(inputs.size());
        const auto path = nextPath();
        std::ofstream out(path, std::ios::binary);
        merge_sorted_records(inputs.size(),
            [&](size_t i) { return readRow(inputs[i], heads[i]); },
            [&](size_t a, size_t b) { return heads[b] < heads[a]; },
            [&](size_t i) { writeRow(out, heads[i]); });
        checkedClose(out, path);
        return path;
    }

    std::filesystem::path prefix_;
    size_t budget_, bytes_ = 0, next_ = 0;
    std::vector<Row> rows_;
    SortedRunLevels runs_;
};

inline size_t idColumn(const std::vector<std::string>& header, const std::string& name,
    size_t metadataColumns, const std::string& source) {
    const auto end = header.begin() + metadataColumns;
    const auto found = std::find(header.begin(), end, name);
    if (found == end || std::find(found + 1, end, name) != end) {
        error("Expected one ID column named '%s' in %s", name.c_str(), source.c_str());
    }
    return found - header.begin();
}

inline std::string countId(const std::string& line, size_t column) {
    size_t start = 0;
    for (size_t i = 0; i < column; ++i) {
        const auto separator = line.find('\t', start);
        if (separator == std::string::npos) return {};
        start = separator + 1;
    }
    const auto end = line.find('\t', start);
    return line.substr(start, end - start);
}

inline bool nextUniqueId(std::istream& in, IdRow& row, const std::string& source) {
    std::string previous = std::move(row.key);
    if (!readRow(in, row)) return false;
    if (row.key == previous) error("Duplicate unit ID '%s' in %s", row.key.c_str(), source.c_str());
    return true;
}

inline std::filesystem::path buildCatalog(const std::filesystem::path& directory,
    size_t budget, const std::string& countPath, size_t column, const DGEReader10X* dge) {
    RunSorter<IdRow> ids(directory / "counts", budget);
    const auto append = [&](std::string key, uint64_t ordinal) {
        if (key.empty()) error("Missing input unit ID at ordinal %llu", static_cast<unsigned long long>(ordinal));
        ids.append({std::move(key), ordinal});
    };
    if (dge) {
        for (size_t i = 0; i < dge->barcodes.size(); ++i) append(dge->barcodes[i], i);
    } else {
        std::ifstream input(countPath);
        if (!input) error("Cannot open input counts: %s", countPath.c_str());
        std::string line;
        uint64_t index = 0;
        while (std::getline(input, line)) append(countId(line, column), index++);
        if (input.bad()) error("Cannot read input IDs from %s", countPath.c_str());
    }
    const auto path = ids.finish();
    auto input = openRun(path);
    IdRow row;
    while (nextUniqueId(input, row, "count input")) {}
    return path;
}

inline std::filesystem::path prepareResults(const std::filesystem::path& directory, size_t budget,
    const std::filesystem::path& catalog, const std::string& path, const std::string& idName,
    const std::vector<std::string>& topics) {
    std::filesystem::create_directory(directory);
    const auto payloadPath = directory / "probabilities.bin";
    std::filesystem::path resultIndex;
    {
        TextLineReader in(path, /*strictGzip=*/true);
        std::string line;
        while (in.getline(line) && line.empty()) {}
        const auto header = split_delimited(strip_leading_hash(line), '\t');
        if (line.empty() || !punkst::matches_dense_factor_header(header, topics)) {
            error("Expected the complete model topic block in %s", path.c_str());
        }
        const size_t start = header.size() - topics.size();
        const size_t id = idColumn(header, idName, start, path);
        RunSorter<IdRow> ids(directory / "result-ids", budget);
        std::ofstream out(payloadPath, std::ios::binary);
        if (!out) error("Cannot create LDA result join scratch file %s", payloadPath.c_str());
        VectorXd values(topics.size());
        uint64_t ordinal = 0;
        while (in.getline(line)) {
            if (line.empty()) continue;
            auto fields = split_delimited(line, '\t');
            if (fields.size() != header.size() || fields[id].empty()) {
                error("Invalid LDA result row or empty ID in %s", path.c_str());
            }
            if (!punkst::parse_dense_factor_proportions(fields, values, 1.0)) {
                error("Invalid topic proportions or no positive mass for unit '%s' in %s",
                    fields[id].c_str(), path.c_str());
            }
            out.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(double));
            ids.append({std::move(fields[id]), ordinal++});
        }
        checkedClose(out, payloadPath);
        resultIndex = ids.finish();
    }

    std::filesystem::path pairsPath;
    {
        using OrdinalPair = std::array<uint64_t, 2>;
        const uint64_t rows = std::filesystem::file_size(payloadPath) / (topics.size() * sizeof(double));
        FixedRecordSorter<OrdinalPair, std::less<OrdinalPair>> pairs(directory / "ordinals",
            std::min<uint64_t>(rows, budget / sizeof(OrdinalPair)), {});
        auto counts = openRun(catalog);
        auto results = openRun(resultIndex);
        IdRow count, result;
        bool haveCount = readRow(counts, count);
        while (nextUniqueId(results, result, path)) {
            while (haveCount && count.key < result.key) haveCount = readRow(counts, count);
            if (!haveCount || result.key != count.key) {
                error("Result unit ID '%s' from %s is absent from count input",
                    result.key.c_str(), path.c_str());
            }
            pairs.append({result.ordinal, count.ordinal});
        }
        pairsPath = pairs.finish();
    }
    std::filesystem::remove(resultIndex);

    RunSorter<TopicRow> sidecar(directory / "warm-start", budget);
    {
        auto pairs = openRun(pairsPath);
        auto payload = openRun(payloadPath);
        std::array<uint64_t, 2> pair;
        uint64_t sourceOrdinal = 0;
        while (read_fixed_record(pairs, pair)) {
            // Every result ID must match, so ordinals cover the payload in
            // order and the topic vectors can be read without seeking.
            if (pair[0] != sourceOrdinal++) error("Invalid ordinal in LDA result join scratch file");
            TopicRow row{VectorXd(topics.size()), pair[1]};
            readBytes(payload, reinterpret_cast<char*>(row.values.data()), topics.size() * sizeof(double));
            sidecar.append(std::move(row));
        }
    }
    std::filesystem::remove(pairsPath);
    std::filesystem::remove(payloadPath);
    return sidecar.finish();
}

class WarmStartStream {
public:
    explicit WarmStartStream(const std::filesystem::path& path) : input_(openRun(path)) {
        available_ = readRow(input_, next_);
    }

    VectorXd take(uint64_t ordinal) {
        while (available_ && next_.ordinal < ordinal) available_ = readRow(input_, next_);
        if (!available_ || next_.ordinal != ordinal) return {};
        VectorXd result = std::move(next_.values);
        available_ = readRow(input_, next_);
        return result;
    }

private:
    std::ifstream input_;
    TopicRow next_;
    bool available_ = false;
};

} // namespace lda_prob_dot_join

#pragma once

#include <tuple>
#include <functional>
#include <random>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <chrono>
#include <optional>
#include <charconv>
#include <locale>
#include <memory>
#include <stdexcept>
#include <vector>
#include <limits>
#include "zlib.h"
#include <Eigen/Dense>
#include "error.hpp"

// extern "C" {
//     #include "htslib/hts.h"
//     #include "htslib/bgzf.h"
//     #include "htslib/hfile.h"
// }

// // RAII wrapper for kstring_t: it ensures that the allocated buffer is freed automatically.
// struct KStringRAII {
//     kstring_t ks;
//     KStringRAII() : ks{0, 0, nullptr} {}
//     ~KStringRAII() { free(ks.s); }
// };

// void hprintf(htsFile* fp, const char * msg, ...);

struct GzCloser {
    void operator()(gzFile_s* fp) const noexcept {
        if (fp) {
            gzclose(fp);
        }
    }
};

using GzHandle = std::unique_ptr<gzFile_s, GzCloser>;

class TextLineReader {
public:
    explicit TextLineReader(const std::string& path, bool strictGzip = false);
    bool getline(std::string& out);

private:
    bool gz_ = false;
    std::ifstream stream_;
    GzHandle gzStream_ = nullptr;
    std::string strictGzipPath_;
};

// String manipulation functions
void split(std::vector<std::string>& vec, std::string_view delims, std::string_view str, uint32_t limit=UINT_MAX, bool clear=true, bool collapse=false, bool strip=false, bool keep_overflow=false);
std::string_view strip_str(std::string_view token);
std::string trim(const std::string& str);
std::string to_lower(const std::string& str);
std::string to_upper(const std::string& str);
std::string join(const std::vector<std::string>& tokens, const std::string& delim);
std::vector<std::string> split_tab(const std::string& line);
char infer_table_delimiter(const std::string& line);
std::vector<std::string> split_delimited(const std::string& line, char delim);
bool is_comment_line(const std::string& line);
std::string strip_leading_hash(std::string line);
bool read_next_data_line(TextLineReader& reader, std::string& line, uint64_t& rowNo);
bool header_has(const std::vector<std::string>& header, const std::string& name);
int32_t find_header_column(const std::vector<std::string>& header, const std::vector<std::string>& names);
int32_t find_header_column_exact(const std::vector<std::string>& header, const std::string& name);
int32_t find_header_column_ci(const std::vector<std::string>& header, const std::vector<std::string>& names);
void require_fields(const std::vector<std::string>& fields, int32_t maxCol,
                    const char* context, uint64_t rowNo);
struct TopFactorValue {
    int32_t k = -1;
    float p = 0.0f;
};
std::vector<TopFactorValue> top_factors_from_dense(const std::vector<float>& vals, int32_t topK);
std::string basename(const std::string& path, bool stripExtension = false);
static bool ends_with(const std::string &s, const std::string &suffix) {
    return s.size() >= suffix.size()
        && 0 == s.compare(s.size()-suffix.size(), suffix.size(), suffix);
}

inline bool copy_stream_range(std::istream& in, std::ostream& out, uint64_t st, uint64_t ed) {
    if (ed < st) {
        return false;
    }
    in.clear();
    in.seekg(static_cast<std::streamoff>(st));
    if (!in) {
        return false;
    }
    char buf[1 << 16];
    uint64_t remaining = ed - st;
    while (remaining > 0) {
        const uint64_t chunk64 = (remaining < sizeof(buf)) ? remaining : static_cast<uint64_t>(sizeof(buf));
        const std::streamsize chunk = static_cast<std::streamsize>(chunk64);
        in.read(buf, chunk);
        if (in.gcount() != chunk) {
            return false;
        }
        out.write(buf, chunk);
        if (!out) {
            return false;
        }
        remaining -= chunk64;
    }
    return true;
}

inline uint16_t read_u16_buf(const uint8_t* data, bool le) {
    if (le) {
        return static_cast<uint16_t>(data[0]) |
            static_cast<uint16_t>(static_cast<uint16_t>(data[1]) << 8u);
    }
    return static_cast<uint16_t>(static_cast<uint16_t>(data[0]) << 8u) |
        static_cast<uint16_t>(data[1]);
}

inline uint32_t read_u32_buf(const uint8_t* data, bool le) {
    if (le) {
        return static_cast<uint32_t>(data[0]) |
            (static_cast<uint32_t>(data[1]) << 8u) |
            (static_cast<uint32_t>(data[2]) << 16u) |
            (static_cast<uint32_t>(data[3]) << 24u);
    }
    return (static_cast<uint32_t>(data[0]) << 24u) |
        (static_cast<uint32_t>(data[1]) << 16u) |
        (static_cast<uint32_t>(data[2]) << 8u) |
        static_cast<uint32_t>(data[3]);
}

inline uint64_t read_u64_buf(const uint8_t* data, bool le) {
    uint64_t v = 0;
    if (le) {
        for (int i = 7; i >= 0; --i) {
            v = (v << 8u) | data[i];
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            v = (v << 8u) | data[i];
        }
    }
    return v;
}

inline uint16_t read_u16(const std::vector<uint8_t>& data, size_t off, bool le) {
    if (off + 2 > data.size()) {
        error("%s: truncated byte buffer while reading uint16", __func__);
    }
    return read_u16_buf(data.data() + off, le);
}

inline uint32_t read_u32(const std::vector<uint8_t>& data, size_t off, bool le) {
    if (off + 4 > data.size()) {
        error("%s: truncated byte buffer while reading uint32", __func__);
    }
    return read_u32_buf(data.data() + off, le);
}

inline uint64_t read_u64(const std::vector<uint8_t>& data, size_t off, bool le) {
    if (off + 8 > data.size()) {
        error("%s: truncated byte buffer while reading uint64", __func__);
    }
    return read_u64_buf(data.data() + off, le);
}

inline size_t checked_mul(size_t a, size_t b, const char* context) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        error("%s: size overflow", context);
    }
    return a * b;
}

// String to number conversion functions
template<typename T>
bool str2num(const std::string &str, T &value) {
    // Only arithmetic types supported
    static_assert(std::is_arithmetic_v<T>, "str2num only supports arithmetic types");

    if constexpr (std::is_integral_v<T>) {
        // integer parse via from_chars (no locale, fast, non-throwing)
        auto first = str.data(), last = str.data() + str.size();
        std::from_chars_result res = std::from_chars(first, last, value);
        // success only if no error AND entire string consumed
        return res.ec == std::errc() && res.ptr == last;
    }
    else if constexpr (std::is_floating_point_v<T>) {
        // floating-point parse via C functions (sets errno on under/overflow)
        errno = 0;
        const char* cstr = str.c_str();
        char* end = nullptr;

        // pick the right function for T
        long double tmp_ld = 0;
        if constexpr (std::is_same_v<T, float>) {
            tmp_ld = std::strtof(cstr, &end);
        }
        else if constexpr (std::is_same_v<T, double>) {
            tmp_ld = std::strtod(cstr, &end);
        }
        else { // long double
            tmp_ld = std::strtold(cstr, &end);
        }

        // no characters parsed?
        if (end == cstr)
            return false;
        // extra junk after number?
        if (*end != '\0')
            return false;

        // under/overflow?
        if (errno == ERANGE) {
            if (tmp_ld < 1e-8) {
                // underflow → treat as zero
                value = T(0);
                errno = 0;
                return true;
            }
            // overflow → fail
            return false;
        }
        // normal success
        value = static_cast<T>(tmp_ld);
        return true;
    }
    // unreachable, static_assert above will trap non-arithmetic
    return false;
}

bool str2int32(const std::string& str, int32_t& value);
bool str2int64(const std::string& str, int64_t& value);
bool str2uint32(const std::string& str, uint32_t& value);
bool str2uint64(const std::string& str, uint64_t& value);
bool str2double(const std::string& str, double& value);
bool str2float(const std::string& str, float& value);
bool str2bool(const std::string& str, bool& value);

// Float to string
template<typename FP>
std::string fp_to_string(FP x, int digits)
{
    char buf[64];
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    auto [ptr, ec] =
        std::to_chars(buf, buf + sizeof buf,
                      x, std::chars_format::fixed, digits);
    if (ec == std::errc()) return {buf, ptr};
#endif
    std::snprintf(buf, sizeof buf, "%.*f", digits, static_cast<double>(x));
    return buf;
}

inline int32_t floor_div_int32(int32_t value, int32_t divisor) {
    if (divisor <= 0) {
        error("%s: divisor must be positive", __func__);
    }
    int32_t q = value / divisor;
    int32_t r = value % divisor;
    if (r != 0 && ((r < 0) != (divisor < 0))) {
        --q;
    }
    return q;
}

// String to scalar
template <typename Scalar>
inline Scalar parse_scalar(const std::string& token) {
    std::string t = token;
    trim(t);
    if constexpr (std::numeric_limits<Scalar>::has_quiet_NaN) {
        if (t == "NA" || t == "NaN" || t == "nan") {
            return std::numeric_limits<Scalar>::quiet_NaN();
        }
    }
    if constexpr (std::is_integral<Scalar>::value) {
        size_t idx = 0;
        long long v = 0;
        try {
            v = std::stoll(t, &idx, 10);
        } catch (...) {
            throw std::runtime_error("Failed to parse integer value: '" + token + "'");
        }
        if (idx != t.size()) {
            throw std::runtime_error("Trailing characters in integer value: '" + token + "'");
        }
        return static_cast<Scalar>(v);
    } else {
        size_t idx = 0;
        double v = 0.0;
        try {
            v = std::stod(t, &idx);
        } catch (...) {
            throw std::runtime_error("Failed to parse floating value: '" + token + "'");
        }
        if (idx != t.size()) {
            throw std::runtime_error("Trailing characters in floating value: '" + token + "'");
        }
        return static_cast<Scalar>(v);
    }
}

// Write matrix to tsv
template <typename Scalar>
void write_matrix_to_file(const std::string& output,
        const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& mat,
        int digits, bool scientific,
        const std::vector<std::string>& rnames,
        const std::string& c0name,
        const std::vector<std::string>* cnames = nullptr) {
    if (mat.rows() != static_cast<Eigen::Index>(rnames.size())) {
        throw std::runtime_error("Dimension mismatch: Matrix rows and row names count differ.");
    }
    if (cnames && mat.cols() != static_cast<Eigen::Index>(cnames->size())) {
        throw std::runtime_error("Matrix cols and column names count differ.");
    }
    std::ofstream ofs(output);
    if (!ofs.is_open()) {
        throw std::runtime_error("Cannot open file for writing: " + output);
    }
    const static Eigen::IOFormat TSVFormat(Eigen::StreamPrecision, Eigen::DontAlignCols, "\t", "");
    ofs << c0name;
    if (cnames) {
        for (const auto& cname : *cnames) {
            ofs << "\t" << cname;
        }
    } else {
        for (int k = 0; k < mat.cols(); ++k) {
            ofs << "\t" << k;
        }
    }
    ofs << "\n";
    ofs << std::setprecision(digits);
    if (scientific) {
        ofs << std::scientific;
    } else {
        ofs << std::fixed;
    }
    for (int i = 0; i < mat.rows(); ++i) {
        ofs << rnames[i] << "\t" << mat.row(i).format(TSVFormat) << "\n";
    }
}

template <typename Scalar>
void read_matrix_from_file(
    const std::string& input,
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>& mat,
    std::vector<std::string>* rnames = nullptr,
    std::vector<std::string>* cnames = nullptr)
{
    std::ifstream ifs(input);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open file for reading: " + input);
    }
    std::string line;
    std::vector<std::string> tokens;
    size_t ncol, ntoken;
    size_t line_no = 0, nrow = 0;
    size_t offset = rnames ? 1 : 0;
    if (!std::getline(ifs, line)) {
        error("%s: Empty input file", __func__);
    }
    split(tokens, "\t", line, UINT_MAX, true, false, true);
    ntoken = tokens.size();
    if (ntoken < 1 + offset) {
        error("%s: First line malformed", __func__);
    }
    ncol = ntoken;
    if (rnames) {
        rnames->clear();
        rnames->reserve(1024);
        ncol -= 1;
    }
    if (cnames) {
        cnames->clear();
        cnames->reserve(tokens.size() - offset);
        for (size_t i = offset; i < tokens.size(); ++i) {
            cnames->emplace_back(tokens[i]);
        }
        if (!std::getline(ifs, line)) {
            mat.resize(0, ncol);
            return;
        }
        split(tokens, "\t", line, UINT_MAX, true, false, true);
        if (tokens.size() != ntoken) {
            error("%s: %d-th line malformed", __func__, line_no);
        }
        line_no++;
    }

    std::vector<Scalar> values_linear; // will store row-major
    values_linear.reserve(1024 * (ncol > 0 ? static_cast<size_t>(ncol) : 1));
    // First pass: read all rows into temporary storage to know nrows
    while (true) {
        if (rnames) {rnames->emplace_back(tokens[0]);}
        for (size_t j = offset; j < ntoken; ++j) {
            values_linear.emplace_back(parse_scalar<Scalar>(tokens[j]));
        }
        nrow++;
        if (!std::getline(ifs, line)) {
            break;
        }
        split(tokens, "\t", line, UINT_MAX, true, false, true);
        if (tokens.size() != ntoken) {
            error("%s: %d-th line malformed", __func__, line_no);
        }
        line_no++;
    }
    if (nrow == 0) {
        mat.resize(0, ncol);
        return;
    }
    // Allocate and fill matrix (RowMajor)
    if (values_linear.size() != nrow * ncol) {
        error("%s: Flattened values size mismatch", __func__);
    }
    mat.resize(nrow, ncol);
    // Copy in row-major order
    std::copy(values_linear.begin(), values_linear.end(), mat.data());
}

std::vector<std::string> read_lines_maybe_gz(const std::string& path);

// String search
std::vector<int> computeLPSArray(const std::string& pattern);
int32_t KMPSearch(const std::string& pattern, const std::string& text, std::vector<int>& idx, std::vector<int>& lps, int32_t n = 1);

// Align str1 (local) to str2 (global)
int LocalAlignmentEditDistance(const std::string& str1, const std::string& str2, int32_t& st1, int32_t& ed1, int32_t& st1_match);
int LocalAlignmentEditDistance(const char* str1, const char* str2, int32_t m, int32_t n, int32_t& st1, int32_t& ed1, int32_t& st1_match);

// Hex color code to integer RGB
bool set_rgb(const char *s_color, std::vector<int32_t>& rgb);
bool set_rgb(const char *s_color, std::array<int32_t, 3>& rgb);

// base16 encoding
std::string uint32toHex(uint32_t num);
static inline uint32_t hexNibble(unsigned char c) noexcept {
    if (c >= '0' && c <= '9') return uint32_t(c - '0');
    c |= 0x20; // fold to lowercase
    if (c >= 'a' && c <= 'f') return 10u + uint32_t(c - 'a');
    return 0u;
}
uint32_t hexToUint32(const std::string& hex);
// hash a tuple of integers
struct PairHash {
    std::size_t operator()(const std::pair<int32_t, int32_t>& p) const {
        uint64_t packed = (static_cast<uint64_t>(static_cast<uint32_t>(p.first)) << 32) | (static_cast<uint64_t>(static_cast<uint32_t>(p.second)));
        return std::hash<uint64_t>{}(packed);
    }
};
struct Tuple3Hash {
    size_t operator()(const std::tuple<int32_t, int32_t, int32_t>& key) const {
        // Get individual hash values for each element.
        auto h1 = std::hash<int32_t>{}(std::get<0>(key));
        auto h2 = std::hash<int32_t>{}(std::get<1>(key));
        auto h3 = std::hash<int32_t>{}(std::get<2>(key));

        // Combine them using a hash combining formula.
        size_t seed = h1;
        seed ^= h2 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        seed ^= h3 + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        return seed;
    }
};

// RNG helper
inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline double u01_from_u64(uint64_t x) {
    // [0,1) from top 53 bits
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}
inline double u01(uint64_t seed, uint64_t r, uint64_t k, uint64_t u) {
    uint64_t x = seed;
    x ^= r * 0xD2B74407B1CE6E93ULL;
    x ^= k * 0xCA5A826395121157ULL;
    x ^= u * 0x9E3779B97F4A7C15ULL;
    return u01_from_u64(splitmix64(x));
}

// compute percentiles (results are sorted)
template <typename T>
void compute_percentile(std::vector<T>& results, std::vector<T>& values, std::vector<double>& percentiles) {
    size_t n = values.size();
    size_t m = percentiles.size();
    for (size_t i = 0; i < m; ++i) {
        if (percentiles[i] < 0 || percentiles[i] > 1) {
            error("Percentile value must be between 0 and 1");
        }
    }
    results.resize(m);
    if (m > log(n)) {
        std::sort(values.begin(), values.end());
        for (size_t i = 0; i < m; ++i) {
            size_t idx = std::ceil(percentiles[i] * n);
            if (idx >= n) {
                idx = n - 1;
            }
            results[i] = values[idx];
        }
        return;
    }
    std::vector<size_t> idx(m);
    for (size_t i = 0; i < m; ++i) {
        idx[i] = std::ceil(percentiles[i] * n);
        if (idx[i] >= n) {
            idx[i] = n - 1;
        }
    }
    std::sort(idx.begin(), idx.end());
    size_t st = 0;
    for (size_t i = 0; i < m; ++i) {
        if (st > idx[i]) {
            results[i] = results[i-1];
            st = idx[i] + 1;
            continue;
        }
        std::nth_element(values.begin() + st, values.begin() + idx[i], values.end());
        results[i] = values[idx[i]];
        st = idx[i] + 1;
    }
}

uint32_t quantile_threshold_u32(std::vector<uint32_t>& values, double quantile);
uint8_t linear_adjusted_intensity_u8(uint32_t raw, uint32_t threshold);

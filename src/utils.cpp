#include "utils.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>

// void hprintf(htsFile* fp, const char * msg, ...) {
//     va_list ap;
//     va_start(ap, msg);

//     // Use RAII to manage kstring_t memory.
//     KStringRAII tmp;
//     kvsprintf(&tmp.ks, msg, ap);
//     va_end(ap);

//     int ret;
//     if (auto comp = fp->format.compression; comp != no_compression)
//         ret = bgzf_write(fp->fp.bgzf, tmp.ks.s, tmp.ks.l);
//     else
//         ret = hwrite(fp->fp.hfile, tmp.ks.s, tmp.ks.l);

//     if (ret < 0) {
//         error("[E:%s:%d %s] [E:%s:%d %s] hprintf failed. Aborting..",
//               __FILE__, __LINE__, __FUNCTION__,
//               __FILE__, __LINE__, __FUNCTION__);
//     }
// }

// String manipulation functions

TextLineReader::TextLineReader(const std::string& path, bool strictGzip) {
    gz_ = ends_with(path, ".gz");
    if (gz_) {
        if (strictGzip) strictGzipPath_ = path;
        gzStream_.reset(gzopen(path.c_str(), "rb"));
        if (!gzStream_) {
            error("%s: cannot open gzipped input %s", __func__, path.c_str());
        }
    } else {
        stream_.open(path);
        if (!stream_.is_open()) {
            error("%s: cannot open input %s", __func__, path.c_str());
        }
    }
}

bool TextLineReader::getline(std::string& out) {
    out.clear();
    if (gz_) {
        constexpr int kChunk = 1 << 15;
        char buffer[kChunk];
        while (true) {
            char* ret = gzgets(gzStream_.get(), buffer, kChunk);
            if (!strictGzipPath_.empty()) {
                int status;
                const char* message = gzerror(gzStream_.get(), &status);
                if (status != Z_OK) {
                    error("Cannot read gzip input %s: %s", strictGzipPath_.c_str(), message);
                }
            }
            if (ret == nullptr) {
                if (out.empty()) {
                    return false;
                }
                break;
            }
            out.append(buffer);
            if (!out.empty() && out.back() == '\n') {
                break;
            }
        }
    } else {
        if (!std::getline(stream_, out)) {
            return false;
        }
    }
    if (!out.empty() && out.back() == '\n') {
        out.pop_back();
    }
    if (!out.empty() && out.back() == '\r') {
        out.pop_back();
    }
    return true;
}

std::vector<std::string> split_tab(const std::string& line) {
    std::vector<std::string> out;
    split(out, "\t", line);
    return out;
}

char infer_table_delimiter(const std::string& line) {
    if (line.find('\t') != std::string::npos) {
        return '\t';
    }
    if (line.find(',') != std::string::npos) {
        return ',';
    }
    return '\t';
}

std::vector<std::string> split_delimited(const std::string& line, char delim) {
    std::vector<std::string> out;
    split(out, std::string_view(&delim, 1), line, UINT_MAX, true, false, false, false);
    return out;
}

bool is_comment_line(const std::string& line) {
    return !line.empty() && line.front() == '#';
}

std::string strip_leading_hash(std::string line) {
    if (!line.empty() && line.front() == '#') {
        line.erase(line.begin());
    }
    return line;
}

bool read_next_data_line(TextLineReader& reader, std::string& line, uint64_t& rowNo) {
    while (reader.getline(line)) {
        ++rowNo;
        if (line.empty() || is_comment_line(line)) {
            continue;
        }
        return true;
    }
    return false;
}

bool header_has(const std::vector<std::string>& header, const std::string& name) {
    return std::find(header.begin(), header.end(), name) != header.end();
}

int32_t find_header_column(const std::vector<std::string>& header, const std::vector<std::string>& names) {
    for (const std::string& name : names) {
        auto it = std::find(header.begin(), header.end(), name);
        if (it != header.end()) {
            return static_cast<int32_t>(std::distance(header.begin(), it));
        }
    }
    return -1;
}

int32_t find_header_column_exact(const std::vector<std::string>& header, const std::string& name) {
    if (name.empty()) {
        return -1;
    }
    auto it = std::find(header.begin(), header.end(), name);
    return it == header.end() ? -1 : static_cast<int32_t>(std::distance(header.begin(), it));
}

int32_t find_header_column_ci(const std::vector<std::string>& header, const std::vector<std::string>& names) {
    for (const std::string& name : names) {
        const std::string lname = to_lower(name);
        for (size_t i = 0; i < header.size(); ++i) {
            if (to_lower(header[i]) == lname) {
                return static_cast<int32_t>(i);
            }
        }
    }
    return -1;
}

void require_fields(const std::vector<std::string>& fields, int32_t maxCol,
                    const char* context, uint64_t rowNo) {
    if (maxCol < 0 || fields.size() <= static_cast<size_t>(maxCol)) {
        error("%s: malformed row %" PRIu64 " with fewer than %d columns",
            context, rowNo, maxCol + 1);
    }
}

std::vector<TopFactorValue> top_factors_from_dense(const std::vector<float>& vals, int32_t topK) {
    std::vector<std::pair<float, int32_t>> ranked;
    ranked.reserve(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        ranked.emplace_back(vals[i], static_cast<int32_t>(i));
    }
    const size_t take = std::min<size_t>(std::max(topK, 0), ranked.size());
    std::partial_sort(ranked.begin(), ranked.begin() + take, ranked.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first) {
                return a.first > b.first;
            }
            return a.second < b.second;
        });
    std::vector<TopFactorValue> out;
    out.reserve(take);
    for (size_t i = 0; i < take; ++i) {
        out.push_back({ranked[i].second, ranked[i].first});
    }
    return out;
}

// Splits a line into a vector - one or more single character delimiters
void split(std::vector<std::string>& vec, std::string_view delims, std::string_view str,
    uint32_t limit, bool clear, bool collapse, bool strip, bool keep_overflow) {
    if (clear)
        vec.clear();

    if (limit == 0) {
        if (keep_overflow && !str.empty()) {
            std::string_view token = str;
            if (strip)
                token = strip_str(token);
            if (!collapse || !token.empty())
                vec.emplace_back(token);
        }
        return;
    }

    uint32_t tokenCount = 0;
    size_t start = 0;
    while (start <= str.size() && tokenCount < limit) {
        size_t pos = str.find_first_of(delims, start);
        // Get the current token
        std::string_view token = (pos == std::string_view::npos)
            ? str.substr(start)
            : str.substr(start, pos - start);
        if (strip)
            token = strip_str(token);
        // Only add token if not collapsing empty tokens
        if (!collapse || !token.empty()) {
            vec.emplace_back(token);
            ++tokenCount;
        }
        if (pos == std::string_view::npos) {
            start = str.size();
            break;
        }
        start = pos + 1;
    }
    // Add the remaining part if any.
    if (keep_overflow && start < str.size()) {
        std::string_view token = str.substr(start);
        if (strip)
            token = strip_str(token);
        if (!collapse || !token.empty())
            vec.emplace_back(token);
    }
}

std::string_view strip_str(std::string_view str) {
    auto start = std::find_if_not(str.begin(), str.end(), [](unsigned char c) {
        return std::isspace(c);
    });
    auto end = std::find_if_not(str.rbegin(), str.rend(), [](unsigned char c) {
        return std::isspace(c);
    }).base();
    if (start >= end) {
        return {}; // Return an empty view for empty or all-whitespace strings
    }
    return {str.data() + std::distance(str.begin(), start),
            static_cast<size_t>(std::distance(start, end))};

}

std::string trim(const std::string& str) {
    return std::string(strip_str(str));
}

std::string to_lower(const std::string& str) {
    std::string result = str;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c){ return std::tolower(c); });
    return result;
}

std::string to_upper(const std::string& str) {
    std::string result = str;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c){ return std::toupper(c); });
    return result;
}

std::string join(const std::vector<std::string>& tokens, const std::string& delim) {
    if (tokens.empty()) return "";

    std::ostringstream result;
    result << tokens[0];

    for (size_t i = 1; i < tokens.size(); ++i) {
        result << delim << tokens[i];
    }

    return result.str();
}

std::string basename(const std::string& path, bool stripExtension) {
    std::string base = path;
    const size_t slash = base.find_last_of("/\\");
    if (slash != std::string::npos) {
        base = base.substr(slash + 1);
    }
    if (stripExtension) {
        const size_t dot = base.find_last_of('.');
        if (dot != std::string::npos) {
            base = base.substr(0, dot);
        }
    }
    return base;
}

// String to number conversion shortcuts
bool str2int32(const std::string& str, int32_t& value) {
    return str2num<int32_t>(str, value);
}
bool str2int64(const std::string& str, int64_t& value) {
    return str2num<int64_t>(str, value);
}
bool str2uint32(const std::string& str, uint32_t& value) {
    return str2num<uint32_t>(str, value);
}
bool str2uint64(const std::string& str, uint64_t& value) {
    return str2num<uint64_t>(str, value);
}
bool str2double(const std::string& str, double& value) {
    return str2num<double>(str, value);
}
bool str2float(const std::string& str, float& value) {
    return str2num<float>(str, value);
}

bool str2bool(const std::string& str, bool& value) {
    std::string lower = str;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c){ return std::tolower(c); });

    if (lower == "true" || lower == "yes" || lower == "1" || lower == "y" || lower == "t") {
        value = true;
        return true;
    } else if (lower == "false" || lower == "no" || lower == "0" || lower == "n" || lower == "f") {
        value = false;
        return true;
    }

    return false;
}

std::vector<std::string> read_lines_maybe_gz(const std::string& path) {
    std::vector<std::string> lines;
    if (path.empty()) {
        error("Empty path provided");
    }
    TextLineReader reader(path);
    std::string line;
    while (reader.getline(line)) {
        if (!line.empty()) {
            lines.emplace_back(std::move(line));
        }
    }
    return lines;
}

std::string uint32toHex(uint32_t num) {
    std::stringstream ss;
    ss << std::hex << std::setw(8) << std::setfill('0') << num;
    return ss.str();
}

uint32_t hexToUint32(const std::string& s) {
    uint32_t v = 0;
    v = (v << 4) | hexNibble((unsigned char)s[0]);
    v = (v << 4) | hexNibble((unsigned char)s[1]);
    v = (v << 4) | hexNibble((unsigned char)s[2]);
    v = (v << 4) | hexNibble((unsigned char)s[3]);
    v = (v << 4) | hexNibble((unsigned char)s[4]);
    v = (v << 4) | hexNibble((unsigned char)s[5]);
    v = (v << 4) | hexNibble((unsigned char)s[6]);
    v = (v << 4) | hexNibble((unsigned char)s[7]);
    return v;
}

std::vector<int> computeLPSArray(const std::string& pattern) {
    int M = pattern.size();
    std::vector<int> lps(M, 0);
    int len = 0;
    int i = 1;
    while (i < M) {
        if (pattern[i] == pattern[len]) {
            len++;
            lps[i] = len;
            i++;
        } else {
            if (len != 0) {
                len = lps[len - 1];
            } else {
                lps[i] = 0;
                i++;
            }
        }
    }
    return std::move(lps);
}

int32_t KMPSearch(const std::string& pattern, const std::string& text, std::vector<int>& idx, std::vector<int>& lps, int32_t n) {
    int M = pattern.size();
    int N = text.size();
    int c = 0;
    int i = 0;
    int j = 0;
    while (i < N) {
        if (pattern[j] == text[i]) {
            j++;
            i++;
        }
        if (j == M) {
            idx.push_back(i - j);
            j = lps[j - 1];
            c += 1;
            if (c >= n)
                return c;
        } else if (i < N && pattern[j] != text[i]) {
            if (j != 0) {
                j = lps[j - 1];
            } else {
                i = i + 1;
            }
        }
    }
    return c;
}


int LocalAlignmentEditDistance(const std::string& str1, const std::string& str2, int32_t& st1, int32_t& ed1, int32_t& st1_match) {
    int m = str1.length();
    int n = str2.length();
    return LocalAlignmentEditDistance(str1.c_str(), str2.c_str(), m, n, st1, ed1, st1_match);
}

/**
 * Simple local alignment of str1 to (the full) reference str2
*/
int LocalAlignmentEditDistance(const char* str1, const char* str2, int32_t m, int32_t n, int32_t& st1, int32_t& ed1, int32_t& st1_match) {
    std::vector<std::vector<int>> dp(m + 1, std::vector<int>(n + 1, 0));
    std::vector<std::vector<int>> bt(m + 1, std::vector<int>(n + 1, 0));
    int minEditDistance = n + m; // min of the last column in dp
    st1 = m; ed1 = 0;
    // Keep the first column zero to allow "free" start in str1
    // Populate the first row with deletion cost
    for (int j = 0; j <= n; j++) dp[0][j] = j;

    for (int i = 1; i <= m; i++) {
        for (int j = 1; j <= n; j++) {
            if (str1[i - 1] == str2[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1];
                bt[i][j] = 0;
            } else {
                int ins = dp[i-1][j] + 1; // insertion in str1, down
                int del = dp[i][j-1] + 1; // deletion in str1, right
                int sub = dp[i-1][j-1] + 1;
                dp[i][j] = std::min({del, ins, sub});
                if (dp[i][j] == sub) { // prefer substitution?
                    bt[i][j] = 1;
                } else if (dp[i][j] == ins) {
                    bt[i][j] = 2; // insertion in str1
                } else {
                    bt[i][j] = 3;
                }
            }
        }
        if (dp[i][n] < minEditDistance) {
            minEditDistance = dp[i][n];
            ed1 = i; // 0-based exclusion
        }
    }

    // backtrack to find the start position
    st1 = ed1; // 0-based inclusion
    int j = n;
    std::vector<int32_t> path;
    path.reserve(m + n);
    while(j > 0 & st1 > 0) {
        path.push_back(bt[st1][j]);
        if (bt[st1][j] == 0 || bt[st1][j] == 1) {
            st1--;
            j--;
        } else if (bt[st1][j] == 2) {
            st1--; // up
        } else if (bt[st1][j] == 3) {
            j--; // left
        }
    }
    st1_match = st1;
    std::reverse(path.begin(), path.end());
    for (int i = 0; i < path.size(); i++) {
        if (path[i] == 1) {
            st1_match++;
        } else {
            break;
        }
    }
    return minEditDistance;
}

bool set_rgb(const char *s_color, std::vector<int32_t>& rgb) {
    rgb.resize(3);
    if (s_color[0] == '#' && strlen(s_color) == 7) {
        sscanf(s_color + 1, "%02x%02x%02x", &rgb[0], &rgb[1], &rgb[2]);
        return true;
    }
    else if ( strlen(s_color) == 6 ) {
        sscanf(s_color, "%02x%02x%02x", &rgb[0], &rgb[1], &rgb[2]);
        return true;
    } else {
        std::vector<std::string> tokens;
        split(tokens, ",", s_color);
        if (tokens.size() != 3) {
            warning("Invalid color code %s", s_color);
            return false;
        }
        for (int32_t i = 0; i < 3; ++i) {
            bool valid_byte = str2int32(tokens[i], rgb[i]);
            if (!valid_byte || rgb[i] < 0 || rgb[i] > 255) {
                warning("Invalid color code %s", s_color);
                return false;
            }
        }
        return true;
    }
}

bool set_rgb(const char *s_color, std::array<int32_t, 3>& rgb) {
    if (s_color[0] == '#' && strlen(s_color) == 7) {
        sscanf(s_color + 1, "%02x%02x%02x", &rgb[0], &rgb[1], &rgb[2]);
        return true;
    }
    else if ( strlen(s_color) == 6 ) {
        sscanf(s_color, "%02x%02x%02x", &rgb[0], &rgb[1], &rgb[2]);
        return true;
    } else {
        std::vector<std::string> tokens;
        split(tokens, ",", s_color);
        if (tokens.size() != 3) {
            warning("Invalid color code %s", s_color);
            return false;
        }
        for (int32_t i = 0; i < 3; ++i) {
            bool valid_byte = str2int32(tokens[i], rgb[i]);
            if (!valid_byte || rgb[i] < 0 || rgb[i] > 255) {
                warning("Invalid color code %s", s_color);
                return false;
            }
        }
        return true;
    }
}

uint32_t quantile_threshold_u32(std::vector<uint32_t>& values, double quantile) {
    if (values.empty()) {
        return 255;
    }
    const double q = std::clamp(quantile, 0.0, 1.0);
    size_t nth = 0;
    if (q >= 1.0) {
        nth = values.size() - 1;
    } else {
        nth = static_cast<size_t>(
            std::floor(q * static_cast<double>(values.size())));
        nth = std::min(nth, values.size() - 1);
    }
    std::nth_element(values.begin(),
        values.begin() + static_cast<std::ptrdiff_t>(nth), values.end());
    return std::max<uint32_t>(1, values[nth]);
}

uint8_t linear_adjusted_intensity_u8(uint32_t raw, uint32_t threshold) {
    if (raw == 0) {
        return 0;
    }
    const uint32_t safeThreshold = std::max<uint32_t>(1, threshold);
    if (raw > safeThreshold) {
        return 255;
    }
    const uint64_t scaled = static_cast<uint64_t>(raw) * 255u / safeThreshold;
    return static_cast<uint8_t>(std::min<uint64_t>(255u, scaled));
}

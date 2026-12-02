#include "flex_io.hpp"

#include "utils.h"

#if PUNKST_ENABLE_REMOTE_IO
#include <curl/curl.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <thread>

namespace flexio {

namespace {

thread_local long http_status = 0;

struct LimitedBody {
    std::string& buffer;
    uint64_t limit;
};

size_t append_limited(void* ptr, size_t size, size_t count, void* userdata) {
    auto& body = *static_cast<LimitedBody*>(userdata);
    if (size && count > (body.limit - body.buffer.size()) / size) return 0;
    const auto length = size * count;
    body.buffer.append(static_cast<const char*>(ptr), length);
    return length;
}

bool matches_range(const std::string& headers, uint64_t offset, uint64_t length) {
    std::istringstream lines(headers);
    std::string line;
    bool matched = false;
    while (std::getline(lines, line)) {
        if (line.compare(0, 5, "HTTP/") == 0) matched = false;
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        auto name = line.substr(0, colon);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return std::tolower(c); });
        if (name != "content-range") continue;
        std::istringstream range(line.substr(colon + 1));
        std::string unit;
        uint64_t first = 0, last = 0;
        char dash = 0, slash = 0;
        matched = (range >> unit >> first >> dash >> last >> slash) && unit == "bytes" &&
            dash == '-' && slash == '/' && first == offset && last == offset + length - 1;
    }
    return matched;
}

constexpr const char* kS3Prefix = "s3://";
constexpr const char* kHttpPrefix = "http://";
constexpr const char* kHttpsPrefix = "https://";

struct CurlGlobalState {
#if PUNKST_ENABLE_REMOTE_IO
    CurlGlobalState() {
        const CURLcode rc = curl_global_init(CURL_GLOBAL_DEFAULT);
        if (rc != CURLE_OK) {
            error("%s: curl_global_init failed: %s", __func__, curl_easy_strerror(rc));
        }
    }

    ~CurlGlobalState() {
        curl_global_cleanup();
    }
#else
    CurlGlobalState() = default;
    ~CurlGlobalState() = default;
#endif
};

void ensure_curl_global_init() {
    static const CurlGlobalState state;
    (void)state;
}

thread_local std::string lastError;

void set_last_error(const std::string& message) {
    lastError = message;
}

#if PUNKST_ENABLE_REMOTE_IO
std::string env_value(const char* name) {
    const char* value = std::getenv(name);
    return (value != nullptr) ? std::string(value) : std::string();
}

bool path_exists(const std::string& path) {
    std::error_code ec;
    return !path.empty() && std::filesystem::exists(path, ec);
}

// Which certificate authorities (CA) verify https servers. libcurl itself
// reads no environment variable for this (only the curl tool does), and a
// libcurl shipped in a release tarball may have been built with the CA path
// of another Linux distribution, so the choice is made here:
//   1. CURL_CA_BUNDLE, else SSL_CERT_FILE: a PEM bundle file
//   2. SSL_CERT_DIR: a directory of hashed certificates
//   3. if neither is set and libcurl's built-in bundle file does not exist,
//      the first well-known system bundle that does
// Otherwise libcurl's own default is left alone.
struct CaChoice {
    std::string file;
    std::string dir;
    std::string source; // human-readable origin, for error messages
};

CaChoice choose_ca() {
    CaChoice choice;
    for (const char* name : {"CURL_CA_BUNDLE", "SSL_CERT_FILE"}) {
        choice.file = env_value(name);
        if (!choice.file.empty()) {
            choice.source = std::string("CA file ") + choice.file + " (from " + name + ")";
            break;
        }
    }
    choice.dir = env_value("SSL_CERT_DIR");
    if (!choice.dir.empty()) {
        if (!choice.source.empty()) {
            choice.source += ", ";
        }
        choice.source += "CA directory " + choice.dir + " (from SSL_CERT_DIR)";
    }
    if (!choice.source.empty()) {
        return choice;
    }

    const curl_version_info_data* info = curl_version_info(CURLVERSION_NOW);
    const std::string backend =
        (info != nullptr && info->ssl_version != nullptr) ? info->ssl_version : "";
    if (backend.find("SecureTransport") != std::string::npos ||
        backend.find("Schannel") != std::string::npos) {
        choice.source = "the operating system's certificate store";
        return choice;
    }
    bool defaultKnown = false;
    std::string defaultFile;
#if LIBCURL_VERSION_NUM >= 0x074600
    if (info != nullptr && info->age >= CURLVERSION_SEVENTH) {
        defaultKnown = true;
        if (info->cainfo != nullptr) {
            defaultFile = info->cainfo;
        }
    }
#endif
    if (defaultKnown && path_exists(defaultFile)) {
        choice.source = "libcurl's default CA file " + defaultFile;
        return choice;
    }
    // Either the built-in file is missing, or this libcurl is too old
    // (< 7.70) to tell us what it is.
    for (const char* candidate : {
            "/etc/ssl/certs/ca-certificates.crt",                // Debian, Ubuntu, Arch
            "/etc/pki/tls/certs/ca-bundle.crt",                  // RHEL, CentOS, Fedora
            "/etc/ssl/ca-bundle.pem",                            // openSUSE
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", // RHEL 7+
            "/etc/ssl/cert.pem"}) {                              // Alpine, macOS, BSD
        if (path_exists(candidate)) {
            choice.file = candidate;
            choice.source = std::string("system CA file ") + candidate;
            return choice;
        }
    }
    choice.source = defaultFile.empty()
        ? std::string("libcurl's default (no system CA file was found)")
        : "libcurl's default CA file " + defaultFile + " (missing; no system CA file was found)";
    return choice;
}

const CaChoice& ca_choice() {
    static const CaChoice choice = choose_ca();
    return choice;
}

bool is_certificate_error(CURLcode rc) {
    // 60 is CURLE_SSL_CACERT in old libcurl and CURLE_PEER_FAILED_VERIFICATION
    // since 7.62; 51 was CURLE_PEER_FAILED_VERIFICATION before that.
    return static_cast<int>(rc) == 60 || static_cast<int>(rc) == 51 ||
        rc == CURLE_SSL_CACERT_BADFILE;
}
#endif

bool starts_with(const std::string& value, const char* prefix) {
    return value.rfind(prefix, 0) == 0;
}

std::string to_lower_ascii(const std::string& value) {
    std::string out = value;
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return out;
}

std::optional<uint64_t> parse_content_range_total(const std::string& headers) {
    std::istringstream in(headers);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::string lower = to_lower_ascii(line);
        constexpr const char* prefix = "content-range:";
        if (lower.rfind(prefix, 0) != 0) {
            continue;
        }
        const size_t slash = line.find('/');
        if (slash == std::string::npos || slash + 1 >= line.size()) {
            continue;
        }
        uint64_t total = 0;
        if (str2uint64(trim(line.substr(slash + 1)), total)) {
            return total;
        }
    }
    return std::nullopt;
}

} // namespace

std::string normalize_uri(const std::string& uri) {
    if (!starts_with(uri, kS3Prefix)) {
        return uri;
    }

    const size_t slash = uri.find('/', std::char_traits<char>::length(kS3Prefix));
    if (slash == std::string::npos || slash + 1 >= uri.size()) {
        return uri;
    }
    const std::string bucket = uri.substr(std::char_traits<char>::length(kS3Prefix),
        slash - std::char_traits<char>::length(kS3Prefix));
    const std::string key = uri.substr(slash + 1);
    return "https://" + bucket + ".s3.amazonaws.com/" + key;
}

long last_http_status() { return http_status; }

const std::string& last_error() {
    return lastError;
}

bool is_remote_uri(const std::string& uri) {
    const std::string normalized = normalize_uri(uri);
    return starts_with(normalized, kHttpPrefix) || starts_with(normalized, kHttpsPrefix);
}

FlexFileReader::~FlexFileReader() {
    close();
}

bool FlexFileReader::open(const std::string& uri) {
    close();
    path_ = uri;
    errno = 0;
    file_.open(path_, std::ios::binary);
    if (!file_.is_open()) {
        set_last_error(errno != 0 ? std::strerror(errno) : "cannot open file");
        return false;
    }
    file_.seekg(0, std::ios::end);
    const std::streamoff end = file_.tellg();
    if (end < 0) {
        close();
        set_last_error("cannot determine the file size");
        return false;
    }
    size_ = static_cast<uint64_t>(end);
    file_.seekg(0, std::ios::beg);
    return file_.good();
}

bool FlexFileReader::read_at(uint64_t offset, uint64_t length, std::string& buffer) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_open()) {
        set_last_error("the file is not open");
        return false;
    }
    if (length == 0) {
        buffer.clear();
        return true;
    }
    if (offset > size_ || length > size_ - offset) {
        buffer.clear();
        set_last_error("requested bytes " + std::to_string(offset) + "+" + std::to_string(length) +
            " are beyond the end of the file (" + std::to_string(size_) + " bytes)");
        return false;
    }

    buffer.resize(static_cast<size_t>(length));
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!file_) {
        buffer.clear();
        set_last_error("seek to offset " + std::to_string(offset) + " failed");
        return false;
    }
    file_.read(buffer.data(), static_cast<std::streamsize>(length));
    if (static_cast<uint64_t>(file_.gcount()) != length) {
        buffer.clear();
        set_last_error("short read at offset " + std::to_string(offset));
        return false;
    }
    return true;
}

bool FlexFileReader::is_open() const {
    return file_.is_open();
}

void FlexFileReader::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_.is_open()) {
        file_.close();
    }
    size_ = 0;
}

FlexHttpReader::~FlexHttpReader() {
    close();
}

size_t FlexHttpReader::append_to_string(void* ptr, size_t size, size_t nmemb, void* userdata) {
    if (userdata == nullptr) {
        return 0;
    }
    std::string* out = static_cast<std::string*>(userdata);
    out->append(static_cast<const char*>(ptr), size * nmemb);
    return size * nmemb;
}

bool FlexHttpReader::init_handle() {
#if !PUNKST_ENABLE_REMOTE_IO
    return false;
#else
    ensure_curl_global_init();
    curl_ = static_cast<void*>(curl_easy_init());
    if (curl_ == nullptr) {
        set_last_error("curl_easy_init failed");
        return false;
    }
    configure_common_options();
    return true;
#endif
}

void FlexHttpReader::configure_common_options() {
#if PUNKST_ENABLE_REMOTE_IO
    CURL* curl = static_cast<CURL*>(curl_);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 8L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_UNRESTRICTED_AUTH, 1L);
    curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "identity");
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "punkst-flexio/1.0");
    static_assert(sizeof(errbuf_) >= CURL_ERROR_SIZE, "errbuf_ is smaller than CURL_ERROR_SIZE");
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, errbuf_);
    // Proxies are left to libcurl, which reads HTTPS_PROXY, ALL_PROXY and
    // NO_PROXY (and lower-case http_proxy) from the environment.
    const CaChoice& ca = ca_choice();
    if (!ca.file.empty()) {
        curl_easy_setopt(curl, CURLOPT_CAINFO, ca.file.c_str());
#if LIBCURL_VERSION_NUM >= 0x073400
        curl_easy_setopt(curl, CURLOPT_PROXY_CAINFO, ca.file.c_str());
#endif
    }
    if (!ca.dir.empty()) {
        curl_easy_setopt(curl, CURLOPT_CAPATH, ca.dir.c_str());
#if LIBCURL_VERSION_NUM >= 0x073400
        curl_easy_setopt(curl, CURLOPT_PROXY_CAPATH, ca.dir.c_str());
#endif
    }
#endif
}

// Turn a failed transfer into the text returned by flexio::last_error().
// curlCode is a CURLcode; with CURLE_OK the HTTP status was the problem.
void FlexHttpReader::record_failure(int curlCode, long httpCode, bool withUrl) const {
#if PUNKST_ENABLE_REMOTE_IO
    const CURLcode rc = static_cast<CURLcode>(curlCode);
    std::string message;
    if (rc != CURLE_OK) {
        const char* generic = curl_easy_strerror(rc);
        if (errbuf_[0] != '\0') {
            message = std::string(errbuf_) + " (curl error " + std::to_string(curlCode) + ": " + generic + ")";
        } else {
            message = std::string(generic) + " (curl error " + std::to_string(curlCode) + ")";
        }
        if (httpCode != 0) {
            message += ", HTTP " + std::to_string(httpCode);
        }
    } else {
        message = "HTTP status " + std::to_string(httpCode) +
            " (expected 206 for a byte-range request)";
    }
    if (withUrl) {
        message += "; URL " + url_;
    }
    if (is_certificate_error(rc)) {
        message += "; certificates were taken from " + ca_choice().source +
            ". Set SSL_CERT_FILE (or CURL_CA_BUNDLE) to a PEM file of the certificate"
            " authorities to trust, for example the one of your https proxy";
    }
    set_last_error(message);
#else
    (void)curlCode;
    (void)httpCode;
    (void)withUrl;
#endif
}

// reportUrl: name the URL in the failure text (the caller already prints the
// URI it was given, so this is only needed when s3:// was rewritten).
bool FlexHttpReader::probe_range_support(bool reportUrl) {
#if !PUNKST_ENABLE_REMOTE_IO
    (void)reportUrl;
    return false;
#else
    std::string headers;
    std::string body;
    LimitedBody limited{body, 1};
    CURL* curl = static_cast<CURL*>(curl_);
    curl_easy_setopt(curl, CURLOPT_URL, url_.c_str());
    curl_easy_setopt(curl, CURLOPT_NOBODY, 0L);
    curl_easy_setopt(curl, CURLOPT_RANGE, "0-0");
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, append_to_string);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, &headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, append_limited);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &limited);

    errbuf_[0] = '\0';
    ++requests_;
    const CURLcode rc = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    bytes_ += body.size();
    http_status = code;
    if (rc != CURLE_OK) {
        record_failure(rc, code, reportUrl);
        return false;
    }
    if (code != 206) {
        if (code == 200 && body.size() == 1) {
            size_ = 1;
            return true;
        }
        record_failure(rc, code, reportUrl);
        return false;
    }

    if (body.size() != 1 || !matches_range(headers, 0, 1)) {
        set_last_error("Invalid Content-Range for range probe");
        return false;
    }
    if (const std::optional<uint64_t> total = parse_content_range_total(headers)) {
        size_ = *total;
    }
    return true;
#endif
}

bool FlexHttpReader::probe_size_with_head() {
#if !PUNKST_ENABLE_REMOTE_IO
    return false;
#else
    CURL* curl = static_cast<CURL*>(curl_);
    curl_easy_setopt(curl, CURLOPT_URL, url_.c_str());
    curl_easy_setopt(curl, CURLOPT_RANGE, static_cast<const char*>(nullptr));
    curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, nullptr);
    curl_easy_setopt(curl, CURLOPT_HEADERDATA, nullptr);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, nullptr);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, nullptr);
    curl_easy_setopt(curl, CURLOPT_NOBODY, 1L);

    errbuf_[0] = '\0';
    ++requests_;
    const CURLcode rc = curl_easy_perform(curl);
    long code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
    curl_off_t length = -1;

#if LIBCURL_VERSION_NUM >= 0x073700
    const CURLcode lengthRc = curl_easy_getinfo(curl, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &length);
    if (lengthRc != CURLE_OK || length < 0) {
        length = -1;
    }
#else
    // Fallback compiled strictly on older machines (CentOS 7 / glibc 2.17)
    double legacyLength = -1.0;
    const CURLcode legacyRc = curl_easy_getinfo(curl, CURLINFO_CONTENT_LENGTH_DOWNLOAD, &legacyLength);
    if (legacyRc == CURLE_OK && legacyLength > 0) {
        length = static_cast<curl_off_t>(legacyLength);
    }
#endif

    curl_easy_setopt(curl, CURLOPT_NOBODY, 0L);
    if (rc != CURLE_OK || (code != 200 && code != 204 && code != 206)) {
        return false;
    }
    if (length > 0) {
        size_ = static_cast<uint64_t>(length);
    }
    return true;
#endif
}

bool FlexHttpReader::open(const std::string& uri) {
    close();
    http_status = 0;
    url_ = normalize_uri(uri);
    if (!init_handle()) {
        return false;
    }
    if (!probe_range_support(url_ != uri)) {
        close();
        return false;
    }
    probe_size_with_head();
    is_open_ = true;
    return true;
}

bool FlexHttpReader::read_at(uint64_t offset, uint64_t length, std::string& buffer) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!is_open()) {
        set_last_error("the remote source is not open");
        return false;
    }
    if (length == 0) {
        buffer.clear();
        return true;
    }

    if (length > SIZE_MAX || length - 1 > UINT64_MAX - offset) {
        set_last_error("Invalid HTTP range");
        return false;
    }
    const std::string range = std::to_string(offset) + "-" + std::to_string(offset + length - 1);
    constexpr int32_t maxAttempts = 4;
#if !PUNKST_ENABLE_REMOTE_IO
    (void)offset;
    (void)length;
    buffer.clear();
    return false;
#else
    CURL* curl = static_cast<CURL*>(curl_);
    CURLcode rc = CURLE_OK;
    long code = 0;
    LimitedBody limited{buffer, length};
    std::string headers;
    for (int32_t attempt = 0; attempt < maxAttempts; ++attempt) {
        headers.clear();
        buffer.clear();
        curl_easy_setopt(curl, CURLOPT_URL, url_.c_str());
        curl_easy_setopt(curl, CURLOPT_NOBODY, 0L);
        curl_easy_setopt(curl, CURLOPT_RANGE, range.c_str());
        curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, append_to_string);
        curl_easy_setopt(curl, CURLOPT_HEADERDATA, &headers);
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, append_limited);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &limited);

        errbuf_[0] = '\0';
        ++requests_;
        rc = curl_easy_perform(curl);
        bytes_ += buffer.size();
        code = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &code);
        if (rc == CURLE_OK) {
            if (code == 206 && buffer.size() == length && matches_range(headers, offset, length)) {
                return true;
            }
            if (code == 200 && offset == 0 && size_ == length && buffer.size() == length) {
                return true;
            }
        }
        if (code == 429 || code == 500 || code == 502 || code == 503 || code == 504) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150 << attempt));
            continue;
        }
        break;
    }
    if (rc == CURLE_OK && code == 206) {
        set_last_error("Invalid Content-Range or response length for range " + range + "; URL " + url_);
    } else {
        record_failure(rc, code);
    }
    buffer.clear();
    return false;
#endif
}

bool FlexHttpReader::is_open() const {
    return curl_ != nullptr && is_open_;
}

void FlexHttpReader::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (curl_ != nullptr) {
#if PUNKST_ENABLE_REMOTE_IO
        curl_easy_cleanup(static_cast<CURL*>(curl_));
#endif
        curl_ = nullptr;
    }
    if (requests_ && std::getenv("PUNKST_REPORT_HTTP_IO")) {
        notice("HTTP I/O %s: %llu requests, %llu buffered body bytes", url_.c_str(),
            static_cast<unsigned long long>(requests_), static_cast<unsigned long long>(bytes_));
    }
    size_ = requests_ = bytes_ = 0;
    is_open_ = false;
}

std::unique_ptr<FlexReader> FlexReaderFactory::create_reader(const std::string& uri) {
    std::unique_ptr<FlexReader> reader;
    if (is_remote_uri(uri) || starts_with(uri, kS3Prefix)) {
#if !PUNKST_ENABLE_REMOTE_IO
        error("%s: remote URI support was disabled at build time", __func__);
#else
        reader = std::make_unique<FlexHttpReader>();
#endif
    } else {
        reader = std::make_unique<FlexFileReader>();
    }
    if (!reader->open(uri)) {
        return nullptr;
    }
    return reader;
}

} // namespace flexio

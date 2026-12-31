// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <curl/curl.h>

#ifdef VSAG_OSS_LAZY_LOAD
#include <dlfcn.h>
#endif

#ifdef __APPLE__
#include <CommonCrypto/CommonHMAC.h>
#else
#include <openssl/evp.h>
#include <openssl/hmac.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <map>
#include <optional>
#include <regex>
#include <string_view>

#include "encoding.h"
#include "oss_range.h"
#include "utils/util_functions.h"
#include "vsag/person_agent.h"

namespace vsag {
namespace {

#ifdef VSAG_OSS_LAZY_LOAD
// Resolve the versioned system libraries lazily. Keep each handle for the
// lifetime of its function table, including cleanup of thread-local clients.
class Library {
public:
    explicit Library(const char* name, const char* fallback = nullptr)
        : handle_(dlopen(name, RTLD_NOW | RTLD_LOCAL)) {
        if (!handle_ && fallback != nullptr) {
            handle_.reset(dlopen(fallback, RTLD_NOW | RTLD_LOCAL));
        }
        if (!handle_) {
            const auto libraries =
                fallback == nullptr ? std::string(name) : std::string(name) + " or " + fallback;
            throw std::runtime_error("OSS requires " + libraries + ". Install the system library.");
        }
    }

    template <typename Function>
    Function
    Lookup(const char* name) const {
        auto* address = dlsym(handle_.get(), name);
        if (address == nullptr) {
            throw std::runtime_error(std::string("OSS library is missing ") + name);
        }
        return reinterpret_cast<Function>(address);
    }

private:
    struct Close {
        void
        operator()(void* handle) const noexcept {
            dlclose(handle);
        }
    };
    std::unique_ptr<void, Close> handle_;
};

#define VSAG_OSS_API(symbol) library.Lookup<decltype(&(symbol))>(#symbol)
#else
#define VSAG_OSS_API(symbol) (&(symbol))
#endif

struct CurlApi {
#ifdef VSAG_OSS_LAZY_LOAD
#ifdef __APPLE__
    Library library{"/usr/lib/libcurl.4.dylib"};
#else
    Library library{"libcurl.so.4"};
#endif
#endif
    decltype(&curl_global_init) global_init = VSAG_OSS_API(curl_global_init);
    decltype(&curl_version_info) version = VSAG_OSS_API(curl_version_info);
    decltype(&curl_easy_init) init = VSAG_OSS_API(curl_easy_init);
    decltype(&curl_easy_cleanup) cleanup = VSAG_OSS_API(curl_easy_cleanup);
    decltype(&curl_easy_reset) reset = VSAG_OSS_API(curl_easy_reset);
    decltype(&curl_slist_append) append = VSAG_OSS_API(curl_slist_append);
    decltype(&curl_slist_free_all) free_list = VSAG_OSS_API(curl_slist_free_all);
    decltype(&curl_easy_setopt) setopt = VSAG_OSS_API(curl_easy_setopt);
    decltype(&curl_easy_perform) perform = VSAG_OSS_API(curl_easy_perform);
    decltype(&curl_easy_getinfo) getinfo = VSAG_OSS_API(curl_easy_getinfo);
    decltype(&curl_easy_strerror) error = VSAG_OSS_API(curl_easy_strerror);
};

const CurlApi&
curl_api() {
    static const CurlApi api;
    return api;
}

#ifndef __APPLE__
struct CryptoApi {
#ifdef VSAG_OSS_LAZY_LOAD
    Library library{"libcrypto.so.3", "libcrypto.so.1.1"};
#endif
    decltype(&HMAC) hmac = VSAG_OSS_API(HMAC);
    decltype(&EVP_sha256) sha256 = VSAG_OSS_API(EVP_sha256);
    decltype(&EVP_md5) md5 = VSAG_OSS_API(EVP_md5);
    decltype(&EVP_Digest) digest = VSAG_OSS_API(EVP_Digest);
};

const CryptoApi&
crypto_api() {
    static const CryptoApi api;
    return api;
}

// Resolve this legacy symbol only when a V1 request needs it.
const EVP_MD*
legacy_sha1() {
#ifdef VSAG_OSS_LAZY_LOAD
    static const auto sha1 = crypto_api().library.Lookup<decltype(&EVP_sha1)>("EVP_sha1");
    return sha1();
#else
    return EVP_sha1();
#endif
}
#endif
#undef VSAG_OSS_API

std::string
credential(const char* name, bool required = true) {
    const auto* value = std::getenv(name);
    std::string result = value == nullptr ? "" : value;
    if ((required && result.empty()) || result.find_first_of("\r\n") != std::string::npos) {
        throw std::invalid_argument(std::string("Invalid or missing ") + name);
    }
    return result;
}

void
check_path(std::string_view path) {
    for (;;) {
        const auto end = path.find('/');
        const auto part = path.substr(0, end);
        const auto first = part.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos || part.find('\\') != std::string_view::npos) {
            throw std::invalid_argument("Invalid OSS path");
        }
        const auto trimmed = part.substr(first, part.find_last_not_of(" \t\r\n") - first + 1);
        if (trimmed == "." || trimmed == "..") {
            throw std::invalid_argument("Invalid OSS path");
        }
        if (end == std::string_view::npos) {
            return;
        }
        path.remove_prefix(end + 1);
    }
}

// OSS V4 signs the bucket-qualified URI, even for virtual-hosted requests.
std::string
encode_path(std::string_view path) {
    constexpr char digits[] = "0123456789ABCDEF";
    std::string result;
    for (unsigned char c : path) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '/' || c == '_' || c == '-' || c == '.' || c == '~') {
            result.push_back(static_cast<char>(c));
        } else {
            result.push_back('%');
            result.push_back(digits[c >> 4]);
            result.push_back(digits[c & 15]);
        }
    }
    return result;
}

enum class Signature { V4, V1 };

Signature
signature_version() {
    const auto version = credential("OSS_SIGNATURE_VERSION", false);
    if (version.empty() || version == "v4") {
        return Signature::V4;
    }
    if (version == "v1") {
        return Signature::V1;
    }
    throw std::invalid_argument("Expected OSS_SIGNATURE_VERSION v4 or v1");
}

std::string
sign_hmac(const std::string& key, const std::string& input, Signature version = Signature::V4) {
    const bool legacy = version == Signature::V1;
    std::string bytes(legacy ? 20 : 32, '\0');
#ifdef __APPLE__
    CCHmac(legacy ? kCCHmacAlgSHA1 : kCCHmacAlgSHA256,
           key.data(),
           key.size(),
           input.data(),
           input.size(),
           bytes.data());
#else
    const auto& crypto = crypto_api();
    if (key.size() > std::numeric_limits<int>::max() ||
        crypto.hmac(legacy ? legacy_sha1() : crypto.sha256(),
                    key.data(),
                    static_cast<int>(key.size()),
                    reinterpret_cast<const unsigned char*>(input.data()),
                    input.size(),
                    reinterpret_cast<unsigned char*>(bytes.data()),
                    nullptr) == nullptr) {
        throw std::runtime_error("OSS signing failed");
    }
#endif
    return bytes;
}

// OSS V4 requires UNSIGNED-PAYLOAD. Sign Content-MD5 so the service checks the bytes.
std::string
content_md5(const std::string& body) {
#ifdef __APPLE__
    return base64_encode(agent::oss_md5(body));
#else
    const auto& crypto = crypto_api();
    std::string digest(16, '\0');
    unsigned int length = 0;
    if (crypto.digest(body.data(),
                      body.size(),
                      reinterpret_cast<unsigned char*>(digest.data()),
                      &length,
                      crypto.md5(),
                      nullptr) != 1 ||
        length != digest.size()) {
        throw std::runtime_error("OSS upload checksum failed");
    }
    return base64_encode(digest);
#endif
}

using Headers = std::map<std::string, std::string>;

std::tm
utc_now() {
    const auto now = std::time(nullptr);
    std::tm utc{};
    if (gmtime_r(&now, &utc) == nullptr) {
        throw std::runtime_error("OSS timestamp failed");
    }
    return utc;
}

// HTTP dates always use English weekday and month names, regardless of LC_TIME.
std::string
http_date() {
    static constexpr std::array weekdays{"Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"};
    static constexpr std::array months{
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    const auto utc = utc_now();
    char date[30];
    if (std::snprintf(date,
                      sizeof(date),
                      "%s, %02d %s %04d %02d:%02d:%02d GMT",
                      weekdays.at(utc.tm_wday),
                      utc.tm_mday,
                      months.at(utc.tm_mon),
                      utc.tm_year + 1900,
                      utc.tm_hour,
                      utc.tm_min,
                      utc.tm_sec) != sizeof(date) - 1) {
        throw std::runtime_error("OSS timestamp failed");
    }
    return date;
}

// Some private endpoints only accept V1. Never downgrade on an authentication error.
void
sign_v1(Headers& headers, const std::string& method, const std::string& resource) {
    headers["Date"] = http_date();
    auto canonical = method + "\n";
    for (const auto* field : {"content-md5", "content-type", "Date"}) {
        const auto it = headers.find(field);
        if (it != headers.end()) {
            canonical += it->second;
        }
        canonical += '\n';
    }
    for (const auto& [name, value] : headers) {
        if (name.starts_with("x-oss-")) {
            canonical.append(name).append(":").append(value).append("\n");
        }
    }
    const auto mac =
        sign_hmac(credential("OSS_ACCESS_KEY_SECRET"), canonical + resource, Signature::V1);
    headers["Authorization"] = "OSS " + credential("OSS_ACCESS_KEY_ID") + ":" + base64_encode(mac);
}

void
sign_v4(Headers& headers, const std::string& region, std::string canonical) {
    const auto utc = utc_now();
    char timestamp[17];
    if (std::strftime(timestamp, sizeof(timestamp), "%Y%m%dT%H%M%SZ", &utc) == 0) {
        throw std::runtime_error("OSS timestamp failed");
    }
    const std::string day(timestamp, 8);
    const std::string scope = day + "/" + region + "/oss/aliyun_v4_request";
    headers["x-oss-content-sha256"] = "UNSIGNED-PAYLOAD";
    headers["x-oss-date"] = timestamp;
    for (const auto& [name, value] : headers) {
        canonical.append(name).append(":").append(value).append("\n");
    }
    canonical += "\n\nUNSIGNED-PAYLOAD";
    const auto message = std::string("OSS4-HMAC-SHA256\n") + timestamp + "\n" + scope + "\n" +
                         agent::hex_encode(agent::sha256(canonical));
    auto key = sign_hmac("aliyun_v4" + credential("OSS_ACCESS_KEY_SECRET"), day);
    key = sign_hmac(key, region);
    key = sign_hmac(key, "oss");
    key = sign_hmac(key, "aliyun_v4_request");
    headers["Authorization"] = "OSS4-HMAC-SHA256 Credential=" + credential("OSS_ACCESS_KEY_ID") +
                               "/" + scope +
                               ",Signature=" + agent::hex_encode(sign_hmac(key, message));
}

uint64_t
number(std::string_view value) {
    uint64_t result = 0;
    const auto* start = value.data();
    const auto* end = start + value.size();
    const auto parsed = std::from_chars(start, end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::runtime_error("Invalid OSS response header");
    }
    return result;
}

struct Response {
    long status{0};
    curl_off_t length{-1};
    std::string body;
    std::string range;
    std::string next;
    std::string etag;
    uint64_t limit{std::numeric_limits<uint64_t>::max()};

    [[nodiscard]] bool
    Missing() const {
        return status == 404 && body.find("<Code>NoSuchKey</Code>") != std::string::npos;
    }

    void
    Require(long expected) const {
        if (status != expected) {
            throw std::runtime_error("Unexpected OSS HTTP status " + std::to_string(status));
        }
    }
};

size_t
receive_body(char* data, size_t size, size_t count, void* target) noexcept {
    try {
        auto& response = *static_cast<Response*>(target);
        // Enforce the budget even for chunked replies or servers that ignore Range.
        if (size != 0 && count > (response.limit - response.body.size()) / size) {
            return 0;
        }
        response.body.append(data, size * count);
        return size * count;
    } catch (...) {
        return 0;
    }
}

size_t
receive_header(char* data, size_t size, size_t count, void* target) noexcept {
    try {
        auto& response = *static_cast<Response*>(target);
        std::string_view line(data, size * count);
        const auto colon = line.find(':');
        if (colon != std::string_view::npos) {
            std::string name(line.substr(0, colon));
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (name == "content-range" || name == "x-oss-next-append-position" || name == "etag") {
                auto& value = name == "content-range" ? response.range
                              : name == "etag"        ? response.etag
                                                      : response.next;
                const auto start = line.find_first_not_of(" \t\r\n", colon + 1);
                if (!value.empty() || start == std::string_view::npos) {
                    return 0;
                }
                value = line.substr(start, line.find_last_not_of(" \t\r\n") - start + 1);
            }
        }
        return size * count;
    } catch (...) {
        return 0;
    }
}

void
check_curl(CURLcode result) {
    if (result != CURLE_OK) {
        throw std::runtime_error(std::string("OSS request failed: ") + curl_api().error(result));
    }
}

void
initialize_transport() {
    const auto& curl = curl_api();
    static const auto status = curl.global_init(CURL_GLOBAL_DEFAULT);
    check_curl(status);
    static const auto* version = curl.version(CURLVERSION_FIRST);
    if (version == nullptr || version->version_num < 0x073700 ||
        (version->features & CURL_VERSION_SSL) == 0) {
        throw std::runtime_error("OSS requires libcurl 7.55 or later with TLS support");
    }
#ifndef __APPLE__
    static_cast<void>(crypto_api());
#endif
}

Response
send(const std::string& url,
     const std::string& method,
     const Headers& headers,
     const std::string* body,
     bool loopback,
     uint64_t response_limit) {
    // Reuse connections on each thread without sharing a curl handle with the worker.
    const auto& curl = curl_api();
    thread_local std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> handle(curl.init(),
                                                                            curl.cleanup);
    CURL* client = handle.get();
    if (client == nullptr) {
        throw std::runtime_error("OSS HTTP initialization failed");
    }
    curl.reset(client);
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> list(nullptr, curl.free_list);
    for (const auto& [name, value] : headers) {
        std::string line = name;
        line.append(": ").append(value);
        auto* next = curl.append(list.get(), line.c_str());
        if (next == nullptr) {
            throw std::bad_alloc();
        }
        if (!list) {
            list.reset(next);
        }
    }
    Response response;
    response.limit = response_limit;
    check_curl(curl.setopt(client, CURLOPT_URL, url.c_str()));
    check_curl(curl.setopt(client, CURLOPT_CUSTOMREQUEST, method.c_str()));
    check_curl(curl.setopt(client, CURLOPT_HTTPHEADER, list.get()));
    check_curl(curl.setopt(client, CURLOPT_NOSIGNAL, 1L));
    check_curl(curl.setopt(client, CURLOPT_SSL_VERIFYPEER, 1L));
    check_curl(curl.setopt(client, CURLOPT_SSL_VERIFYHOST, 2L));
    check_curl(curl.setopt(client, CURLOPT_FOLLOWLOCATION, 0L));
    check_curl(curl.setopt(client, CURLOPT_CONNECTTIMEOUT, 10L));
    check_curl(curl.setopt(client, CURLOPT_TIMEOUT, 120L));
    check_curl(curl.setopt(client, CURLOPT_WRITEFUNCTION, receive_body));
    check_curl(curl.setopt(client, CURLOPT_WRITEDATA, &response));
    check_curl(curl.setopt(client, CURLOPT_HEADERFUNCTION, receive_header));
    check_curl(curl.setopt(client, CURLOPT_HEADERDATA, &response));
    if (loopback) {
        check_curl(curl.setopt(client, CURLOPT_PROXY, ""));
    }
    if (method == "HEAD") {
        check_curl(curl.setopt(client, CURLOPT_NOBODY, 1L));
    } else if (body != nullptr) {
        check_curl(curl.setopt(
            client, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body->size())));
        check_curl(curl.setopt(client, CURLOPT_POSTFIELDS, body->data()));
    }
    const auto result = curl.perform(client);
    check_curl(curl.getinfo(client, CURLINFO_RESPONSE_CODE, &response.status));
    // An error body may be longer than a small requested range. Report a failed
    // condition even if the body callback stopped that response early.
    if (response.status == 412 && headers.contains("If-Match")) {
        throw std::runtime_error("OSS shard ETag changed during read (HTTP 412)");
    }
    check_curl(result);
    check_curl(curl.getinfo(client, CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &response.length));
    return response;
}

struct RequestOptions {
    std::optional<uint64_t> append_position;
    const std::string* body{nullptr};
    std::string range;
    std::string if_match;
    uint64_t response_limit{std::numeric_limits<uint64_t>::max()};
    bool create_only{false};
};
}  // namespace

namespace agent {
class OSSStore final : public AgentStore {
public:
    explicit OSSStore(const OSSConfig& config) : bucket_(config.bucket), region_(config.region) {
        if (!std::regex_match(bucket_, std::regex("[a-z0-9][a-z0-9-]{1,61}[a-z0-9]")) ||
            !std::regex_match(region_, std::regex("[a-z0-9-]{1,63}"))) {
            throw std::invalid_argument("Invalid OSS bucket or region");
        }
        const auto prefix = config.prefix.substr(0, config.prefix.find_last_not_of('/') + 1);
        check_path(prefix);
        prefix_ = "/" + prefix + "/";
        const auto endpoint =
            config.endpoint.empty() ? "oss-" + region_ + ".aliyuncs.com" : config.endpoint;
        std::smatch parts;
        if (endpoint.size() > 270 ||
            !std::regex_match(
                endpoint, parts, std::regex(R"((https?://)?([A-Za-z0-9.-]+)(:[0-9]{1,5})?/?)"))) {
            throw std::invalid_argument("Invalid OSS endpoint");
        }
        loopback_ = parts[2] == "127.0.0.1" || parts[2] == "localhost";
        const bool http = parts[1] == "http://";
        if (http && !loopback_) {
            throw std::invalid_argument("OSS requires HTTPS outside loopback");
        }
        if (loopback_) {
            base_ = std::string(http ? "http://" : "https://") + "127.0.0.1" + parts[3].str() +
                    "/" + bucket_;
        } else {
            base_ = "https://" + bucket_ + "." + parts[2].str() + parts[3].str();
        }
        credential("OSS_ACCESS_KEY_ID");
        credential("OSS_ACCESS_KEY_SECRET");
        initialize_transport();
    }

    std::optional<uint64_t>
    Size(const std::string& key) override {
        const auto response = request("HEAD", key);
        if (response.status == 404) {
            // HEAD omits the OSS error code. Distinguish NoSuchKey from NoSuchBucket.
            const auto data = Get(key, 0);
            if (!data) {
                return std::nullopt;
            }
            return data->size();
        }
        response.Require(200);
        if (response.length < 0) {
            throw std::runtime_error("Missing OSS object size");
        }
        return static_cast<uint64_t>(response.length);
    }

    std::optional<std::string>
    Get(const std::string& key, uint64_t offset) override {
        RequestOptions options;
        if (offset != 0) {
            options.range = "bytes=" + std::to_string(offset) + "-";
        }
        auto response = request("GET", key, options);
        if (response.Missing()) {
            return std::nullopt;
        }
        if (offset != 0 && response.status == 416) {
            throw AgentInvalidOffset("OSS offset is no longer readable");
        }
        if (offset != 0) {
            verify_range(response, offset, 0);
        } else {
            response.Require(200);
        }
        return std::move(response.body);
    }

    std::optional<std::pair<std::string, uint64_t>>
    Tail(const std::string& key, uint64_t length) override {
        if (length == 0) {
            throw std::invalid_argument("OSS suffix length must be positive");
        }
        RequestOptions options;
        options.range = "bytes=-" + std::to_string(length);
        auto response = request("GET", key, options);
        if (response.Missing()) {
            return std::nullopt;
        }
        const auto total = verify_range(response, 0, length);
        return std::make_pair(std::move(response.body), total);
    }

    void
    Append(const std::string& key, uint64_t position, const std::string& data) override {
        if (data.size() > std::numeric_limits<uint64_t>::max() - position) {
            throw std::invalid_argument("OSS append would overflow position");
        }
        RequestOptions options;
        options.append_position = position;
        options.body = &data;
        const auto response = request("POST", key, options);
        if (response.status == 409 &&
            (response.body.find("<Code>PositionNotEqualToLength</Code>") != std::string::npos ||
             response.body.find("<Code>ObjectNotAppendable</Code>") != std::string::npos)) {
            throw AgentAppendConflict("OSS append position or object type changed");
        }
        response.Require(200);
        if (number(response.next) != position + data.size()) {
            throw std::runtime_error("Incorrect OSS append position");
        }
    }

    void
    Put(const std::string& key, const std::string& data) override {
        RequestOptions options;
        options.body = &data;
        request("PUT", key, options).Require(200);
    }

    void
    Delete(const std::string& key) override {
        const auto response = request("DELETE", key);
        if (!response.Missing()) {
            response.Require(204);
        }
    }

private:
    friend class OSSRangeReader;

    static uint64_t
    verify_range(const Response& response, uint64_t offset, uint64_t suffix) {
        response.Require(206);
        const auto total =
            number(std::string_view(response.range).substr(response.range.find('/') + 1));
        const auto start = suffix != 0 && suffix <= total ? total - suffix : offset;
        if (total < suffix || start >= total || response.body.size() != total - start ||
            response.range != "bytes " + std::to_string(start) + "-" + std::to_string(total - 1) +
                                  "/" + std::to_string(total)) {
            throw std::runtime_error("Invalid OSS content range");
        }
        return total;
    }

    [[nodiscard]] Response
    request(const std::string& method,
            const std::string& key,
            const RequestOptions& options = {}) const {
        check_path(key);
        const auto path = encode_path(prefix_ + key);
        Headers headers;
        const auto token = credential("OSS_SESSION_TOKEN", false);
        if (!token.empty()) {
            headers["x-oss-security-token"] = token;
        }
        if (options.body != nullptr) {
            headers["content-type"] = "application/octet-stream";
            headers["content-md5"] = content_md5(*options.body);
        }
        if (!options.range.empty()) {
            headers["x-oss-range-behavior"] = "standard";
        }
        if (options.create_only) {
            headers["x-oss-forbid-overwrite"] = "true";
        }
        // The only query we send is AppendObject. Both "append" and "position"
        // are signed V1 subresources, already in canonical order.
        const auto query = options.append_position
                               ? "append&position=" + std::to_string(*options.append_position)
                               : "";
        const auto suffix = query.empty() ? "" : "?" + query;
        if (version_ == Signature::V1) {
            sign_v1(headers, method, "/" + bucket_ + prefix_ + key + suffix);
        } else {
            sign_v4(headers, region_, method + "\n/" + bucket_ + path + "\n" + query + "\n");
        }
        if (!options.range.empty()) {
            headers["Range"] = options.range;
        }
        if (!options.if_match.empty()) {
            headers["If-Match"] = options.if_match;
        }
        return send(base_ + path + suffix,
                    method,
                    headers,
                    options.body,
                    loopback_,
                    options.response_limit);
    }

    const Signature version_{signature_version()};
    std::string bucket_;
    std::string region_;
    std::string prefix_;
    std::string base_;
    bool loopback_;
};

OSSRangeReader::OSSRangeReader(const OSSConfig& config)
    : store_(std::make_shared<OSSStore>(config)) {
}

uint64_t
OSSRangeReader::Open(const std::string& key) {
    // A failed Open must not leave the previous shard readable.
    etag_.clear();
    auto response = store_->request("HEAD", key);
    response.Require(200);
    const auto& tag = response.etag;
    if (response.length < 0 || tag.size() < 3 || tag.front() != '"' || tag.back() != '"' ||
        std::any_of(
            tag.begin() + 1,
            tag.end() - 1,
            [](unsigned char c) { return c <= 0x20 || c == '"' || c == 0x7f; })) {
        throw std::runtime_error("Missing OSS shard size or invalid ETag");
    }
    key_ = key;
    etag_ = std::move(response.etag);
    size_ = static_cast<uint64_t>(response.length);
    return size_;
}

std::string
OSSRangeReader::Read(uint64_t offset, uint64_t length) const {
    if (etag_.empty()) {
        throw std::logic_error("Open an OSS shard before reading");
    }
    if (offset > size_ || length > size_ - offset) {
        throw std::invalid_argument("OSS read exceeds shard size");
    }
    if (length == 0) {
        return {};
    }
    const auto span = std::to_string(offset) + "-" + std::to_string(offset + length - 1);
    RequestOptions options;
    options.range = "bytes=" + span;
    options.if_match = etag_;
    options.response_limit = length;
    auto response = store_->request("GET", key_, options);
    response.Require(206);
    if (response.etag != etag_ || response.body.size() != length ||
        response.range != "bytes " + span + "/" + std::to_string(size_)) {
        throw std::runtime_error("Invalid OSS shard range or changed ETag");
    }
    return std::move(response.body);
}

void
OSSRangeReader::Put(const std::string& key, const std::string& data) const {
    const auto previous = store_->request("HEAD", key);
    if (previous.status == 200) {
        throw std::runtime_error("OSS output key already exists");
    }
    previous.Require(404);
    RequestOptions options;
    options.body = &data;
    options.create_only = true;
    store_->request("PUT", key, options).Require(200);
}

}  // namespace agent

std::shared_ptr<AgentStore>
CreateOSSStore(const OSSConfig& config) {
    return std::make_shared<agent::OSSStore>(config);
}

PersonAgent::PersonAgent(const OSSConfig& oss, PersonAgentOptions options)
    : PersonAgent(CreateOSSStore(oss), std::move(options)) {
}

}  // namespace vsag

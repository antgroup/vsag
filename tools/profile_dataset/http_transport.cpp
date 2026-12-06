// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// cpp-httplib's TLS code calls its own deprecated helpers; keep -Werror for our code only.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <httplib.h>
#pragma GCC diagnostic pop

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <sstream>

#include "ai_analysis.h"

namespace vsag::dataset_profile {

namespace {

std::string
lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

/// "[::1]" -> "::1"; other hosts are returned unchanged.
std::string
unbracketed(const std::string& host) {
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
        return host.substr(1, host.size() - 2);
    }
    return host;
}

struct EnvironmentValue {
    const char* name{nullptr};
    const char* value{nullptr};
};

/// The first of the two variables that is set and not empty.
EnvironmentValue
environment(const char* upper, const char* lower) {
    for (const char* name : {upper, lower}) {
        const char* value = std::getenv(name);
        if (value != nullptr && *value != '\0') {
            return {name, value};
        }
    }
    return {};
}

/// Applies HTTPS_PROXY or HTTP_PROXY to a request for `endpoint`. Returns an error for a
/// variable that is not an http:// proxy URL; the message names the variable but never quotes
/// its value, which can carry credentials.
std::string
configure_proxy(httplib::Client& client, const HttpUrl& endpoint) {
    if (bypasses_proxy(endpoint.host)) {
        return "";
    }
    const EnvironmentValue proxy = endpoint.scheme == "https"
                                       ? environment("HTTPS_PROXY", "https_proxy")
                                       : environment("HTTP_PROXY", "http_proxy");
    if (proxy.value == nullptr) {
        return "";
    }
    const std::string variable = std::string("the ") + proxy.name + " environment variable ";
    std::string url = proxy.value;
    auto scheme_end = url.find("://");
    if (scheme_end == std::string::npos) {
        url.insert(0, "http://");
        scheme_end = 4;
    }
    if (lower_ascii(url.substr(0, scheme_end)) != "http") {
        return variable +
               "must be an http:// proxy URL (https:// and SOCKS proxies are not supported)";
    }
    // The user information ends at the last '@' of the authority, so a password may contain '@'.
    const auto authority_begin = scheme_end + 3;
    const auto at = url.rfind('@', url.find_first_of("/?#", authority_begin));
    std::string credentials;
    if (at != std::string::npos && at >= authority_begin) {
        credentials = url.substr(authority_begin, at - authority_begin);
        url.erase(authority_begin, at + 1 - authority_begin);
    }
    HttpUrl proxy_url;
    std::string error;
    if (!parse_http_url(url, proxy_url, error)) {
        return variable + error;
    }
    client.set_proxy(unbracketed(proxy_url.host), proxy_url.port);
    if (!credentials.empty()) {
        const auto colon = credentials.find(':');
        client.set_proxy_basic_auth(
            credentials.substr(0, colon),
            colon == std::string::npos ? "" : credentials.substr(colon + 1));
    }
    return "";
}

class HttplibTransport : public HttpTransport {
public:
    HttpResponse
    Post(const HttpRequest& request) override {
        HttpResponse response;
        HttpUrl endpoint;
        std::string problem;
        if (!parse_http_url(request.url, endpoint, problem)) {
            response.error = "the request URL " + problem;
            response.configuration_error = true;
            return response;
        }
        if (endpoint.scheme == "https" && !transport_supports_https()) {
            response.error =
                "this profile_dataset build has no TLS support (OpenSSL 3 was not found at build "
                "time); use "
                "an http:// endpoint such as a local gateway, or rebuild with OpenSSL";
            response.configuration_error = true;
            return response;
        }
        try {
            httplib::Client client(endpoint.scheme + "://" + endpoint.host + ":" +
                                   std::to_string(endpoint.port));
            double limit = request.timeout_seconds;
            if (!(limit >= 0.001)) {
                limit = 0.001;
            }
            limit = std::min(limit, MAX_AI_TIMEOUT_SECONDS);
            const auto seconds = static_cast<time_t>(limit);
            const auto microseconds =
                static_cast<time_t>((limit - static_cast<double>(seconds)) * 1e6);
            client.set_connection_timeout(seconds, microseconds);
            client.set_read_timeout(seconds, microseconds);
            client.set_write_timeout(seconds, microseconds);
            // The timeouts above restart whenever a byte arrives, so a server that trickles its
            // reply could keep them from firing; this limit covers the whole exchange.
            client.set_max_timeout(static_cast<time_t>(std::ceil(limit * 1000.0)));
            problem = configure_proxy(client, endpoint);
            if (!problem.empty()) {
                response.error =
                    problem + "; fix or unset it, or list the provider host in NO_PROXY";
                response.configuration_error = true;
                return response;
            }
            httplib::Headers headers;
            std::string content_type = "application/json";
            for (const auto& [name, value] : request.headers) {
                if (name == "Content-Type") {
                    content_type = value;
                } else {
                    headers.emplace(name, value);
                }
            }
            const auto start = std::chrono::steady_clock::now();
            const auto deadline =
                start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                            std::chrono::duration<double>(limit));
            std::string body;
            bool late = false;
            // The body is capped while it arrives, so an oversized reply is never buffered.
            auto result = client.Post(endpoint.target,
                                      headers,
                                      request.body,
                                      content_type,
                                      [&](const char* data, size_t length) {
                                          if (length > request.max_response_bytes - body.size()) {
                                              response.too_large = true;
                                              return false;
                                          }
                                          if (std::chrono::steady_clock::now() > deadline) {
                                              late = true;
                                              return false;
                                          }
                                          body.append(data, length);
                                          return true;
                                      });
            if (response.too_large) {
                response.error = "response body exceeds " +
                                 std::to_string(request.max_response_bytes) +
                                 " bytes; the transfer was stopped";
                return response;
            }
            if (!result) {
                if (late || std::chrono::steady_clock::now() >= deadline) {
                    std::ostringstream message;
                    message << "no complete response within " << limit << " s";
                    response.error = message.str();
                } else {
                    response.error = httplib::to_string(result.error());
                }
                return response;
            }
            response.status = result->status;
            response.body = std::move(body);
        } catch (const std::exception& error) {
            response.error = error.what();
        }
        return response;
    }
};

}  // namespace

bool
parse_http_url(const std::string& url, HttpUrl& parsed, std::string& error) {
    const auto scheme_end = url.find("://");
    const std::string scheme =
        scheme_end == std::string::npos ? "" : lower_ascii(url.substr(0, scheme_end));
    if (scheme != "http" && scheme != "https") {
        error = "must start with http:// or https://";
        return false;
    }
    const auto authority_begin = scheme_end + 3;
    const auto authority_end = url.find_first_of("/?#", authority_begin);
    const std::string authority = url.substr(
        authority_begin,
        authority_end == std::string::npos ? std::string::npos : authority_end - authority_begin);
    std::string target = authority_end == std::string::npos ? "" : url.substr(authority_end);
    target = target.substr(0, target.find('#'));  // a fragment is never sent
    if (target.empty() || target.front() != '/') {
        target.insert(0, "/");
    }
    if (authority.find('@') != std::string::npos) {
        error = "must not contain user information";
        return false;
    }
    std::string host = authority;
    std::string port_text;
    bool has_port = false;
    if (authority.starts_with('[')) {
        // cpp-httplib accepts IPv6 literals made of hexadecimal digits and colons only.
        const auto close = authority.find(']');
        if (close == std::string::npos) {
            error = "has an IPv6 address without a closing bracket";
            return false;
        }
        const std::string address = authority.substr(1, close - 1);
        if (address.find(':') == std::string::npos ||
            address.find_first_not_of("0123456789abcdefABCDEF:") != std::string::npos) {
            error =
                "has an unsupported IPv6 address (hexadecimal digits and colons only, without a "
                "zone index or an embedded IPv4 address)";
            return false;
        }
        host = authority.substr(0, close + 1);
        const std::string rest = authority.substr(close + 1);
        if (!rest.empty()) {
            if (rest.front() != ':') {
                error = "has unexpected characters after the IPv6 address";
                return false;
            }
            has_port = true;
            port_text = rest.substr(1);
        }
    } else {
        if (authority.find_first_of("[]") != std::string::npos) {
            error = "has a malformed host";
            return false;
        }
        const auto colon = authority.find(':');
        if (colon != std::string::npos) {
            if (authority.find(':', colon + 1) != std::string::npos) {
                error =
                    "has more than one ':' outside brackets (IPv6 addresses must be enclosed in "
                    "brackets)";
                return false;
            }
            host = authority.substr(0, colon);
            has_port = true;
            port_text = authority.substr(colon + 1);
        }
    }
    if (host.empty()) {
        error = "has no host";
        return false;
    }
    int port = scheme == "https" ? 443 : 80;
    if (has_port) {
        // Only one to five digits reach std::stoi, so it cannot throw or overflow.
        const bool digits = !port_text.empty() && port_text.size() <= 5 &&
                            port_text.find_first_not_of("0123456789") == std::string::npos;
        port = digits ? std::stoi(port_text) : 0;
        if (port < 1 || port > 65535) {
            error = "has a malformed port (expected a number from 1 to 65535)";
            return false;
        }
    }
    parsed = HttpUrl{scheme, host, port, target};
    return true;
}

bool
bypasses_proxy(const std::string& host) {
    // Local providers (Ollama, vLLM, test servers) are never reached through a proxy. IPv6
    // literals are compared without their brackets, so NO_PROXY may list ::1 or [::1].
    const std::string bare = unbracketed(host);
    if (bare == "localhost" || bare.starts_with("127.") || bare == "::1") {
        return true;
    }
    const char* no_proxy = environment("NO_PROXY", "no_proxy").value;
    if (no_proxy == nullptr) {
        return false;
    }
    std::stringstream entries(no_proxy);
    std::string entry;
    while (std::getline(entries, entry, ',')) {
        while (!entry.empty() && entry.front() == ' ') {
            entry.erase(entry.begin());
        }
        while (!entry.empty() && entry.back() == ' ') {
            entry.pop_back();
        }
        if (!entry.empty() && entry.front() == '.') {
            entry.erase(entry.begin());
        }
        entry = unbracketed(entry);
        if (entry.empty()) {
            continue;
        }
        if (entry == "*" || bare == entry ||
            (bare.size() > entry.size() && bare.ends_with(entry) &&
             bare[bare.size() - entry.size() - 1] == '.')) {
            return true;
        }
    }
    return false;
}

bool
transport_supports_https() {
#ifdef CPPHTTPLIB_OPENSSL_SUPPORT
    return true;
#else
    return false;
#endif
}

std::unique_ptr<HttpTransport>
make_http_transport() {
    return std::make_unique<HttplibTransport>();
}

}  // namespace vsag::dataset_profile

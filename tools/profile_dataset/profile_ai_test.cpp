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

// AI layer: privacy of the request, validation of replies, provider failures, and an
// end-to-end run against a local mock provider.

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <httplib.h>
#pragma GCC diagnostic pop

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

#include "ai_analysis.h"
#include "dataset_profiler.h"
#include "html_report.h"
#include "profile_cli.h"
#include "profile_dataset_test_utils.h"

using namespace vsag::dataset_profile;
using namespace vsag::dataset_profile::testing;
using Catch::Matchers::ContainsSubstring;

namespace {

constexpr const char* TEST_KEY = "sk-test-0123456789abcdef";
constexpr const char* TEST_KEY_ENV = "VSAG_PROFILE_TEST_API_KEY";

/// Sets (or, with nullptr, unsets) an environment variable for the lifetime of the object and
/// then restores its previous state, so proxy settings of the host survive the tests.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* previous = std::getenv(name); previous != nullptr) {
            previous_ = previous;
            had_previous_ = true;
        }
        if (value != nullptr) {
            setenv(name, value, 1);
        } else {
            unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (had_previous_) {
            setenv(name_, previous_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv&
    operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    std::string previous_;
    bool had_previous_{false};
};

class MockTransport : public HttpTransport {
public:
    std::vector<HttpRequest> requests;
    std::vector<HttpResponse> responses;

    HttpResponse
    Post(const HttpRequest& request) override {
        requests.push_back(request);
        if (responses.empty()) {
            return HttpResponse{0, "", "no scripted response"};
        }
        HttpResponse response = responses.front();
        if (responses.size() > 1) {
            responses.erase(responses.begin());
        }
        return response;
    }
};

/// Spends each attempt's whole time limit, as a provider that never answers would.
class TimeoutTransport : public HttpTransport {
public:
    std::vector<double> timeouts;

    HttpResponse
    Post(const HttpRequest& request) override {
        timeouts.push_back(request.timeout_seconds);
        std::this_thread::sleep_for(std::chrono::duration<double>(request.timeout_seconds));
        return HttpResponse{0, "", "timed out"};
    }
};

const JsonType&
dense_report() {
    static TempDir dir;
    static const JsonType report = [] {
        const auto path = dir.File("secret_customer_vectors.hdf5");
        make_dense_fixture(path);
        ProfileOptions options;
        options.data_path = path;
        options.sample_size = 800;
        options.knn_queries = 100;
        options.pair_count = 3000;
        options.quantization_base = 500;
        options.quantization_queries = 40;
        return profile_dataset(options, nullptr);
    }();
    return report;
}

std::string
valid_reply(const std::string& evidence_key,
            const std::string& summary = "The data has invalid rows.") {
    return JsonType{
        {"summary", summary},
        {"findings",
         JsonType::array({JsonType{{"title", "Invalid values"},
                                   {"severity", "critical"},
                                   {"detail", "Three rows contain NaN or infinity."},
                                   {"evidence", JsonType::array({evidence_key})}}})},
        {"recommendations",
         JsonType::array(
             {JsonType{{"title", "Drop invalid rows"},
                       {"category", "data_quality"},
                       {"hypothesis", "Removing the rows avoids undefined distances."},
                       {"rationale", "The profile counts invalid values."},
                       {"validation", "Rebuild and compare recall with eval_performance."},
                       {"confidence", "high"},
                       {"evidence", JsonType::array({evidence_key})}}})},
        {"uncertainties", JsonType::array({"Sampled metrics have sampling error."})},
        {"additional_measurements", JsonType::array({"Benchmark recall at the target ef_search."})}}
        .dump();
}

std::string
openai_envelope(const std::string& content) {
    return JsonType{{"choices",
                     JsonType::array({JsonType{
                         {"message", JsonType{{"role", "assistant"}, {"content", content}}}}})}}
        .dump();
}

AiOptions
openai_options() {
    AiOptions options;
    options.provider = "openai";
    options.model = "mock-model";
    options.endpoint = "https://llm.example.com/v1";
    options.api_key_env = TEST_KEY_ENV;
    options.retry_delay_seconds = 0.0;
    return options;
}

void
check_private(const std::string& body) {
    CHECK(body.find(TEST_KEY) == std::string::npos);
    CHECK(body.find("secret_customer_vectors") == std::string::npos);
    for (const char* forbidden :
         {"per_dimension", "\"points\"", "examples", "top_terms", "histogram"}) {
        INFO(forbidden);
        CHECK(body.find(forbidden) == std::string::npos);
    }
    for (uint64_t d = 0; d < 16; ++d) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.6g", static_cast<double>(canary_value(d)));
        INFO(text);
        CHECK(body.find(text) == std::string::npos);
    }
}

std::string
read_text(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

int
cli(const std::vector<std::string>& arguments,
    std::string& out,
    std::string& err,
    HttpTransport* transport = nullptr) {
    std::vector<std::string> storage = {"profile_dataset"};
    storage.insert(storage.end(), arguments.begin(), arguments.end());
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (auto& argument : storage) {
        argv.push_back(argument.data());
    }
    std::ostringstream out_stream;
    std::ostringstream err_stream;
    const int code =
        run_cli(static_cast<int>(argv.size()), argv.data(), out_stream, err_stream, transport);
    out = out_stream.str();
    err = err_stream.str();
    return code;
}

/// Answers like a provider and records which output files existed when the request was sent,
/// and whether a JSON report among them already held an AI analysis.
class ObservingTransport : public HttpTransport {
public:
    std::vector<std::string> paths;
    std::vector<bool> existed;
    bool json_had_analysis{false};

    HttpResponse
    Post(const HttpRequest& /*request*/) override {
        existed.clear();
        for (const auto& path : paths) {
            existed.push_back(std::filesystem::exists(path));
            if (existed.back() && path.ends_with(".json")) {
                json_had_analysis =
                    json_had_analysis || JsonType::parse(read_text(path)).contains("ai_analysis");
            }
        }
        return HttpResponse{
            200, openai_envelope(valid_reply("splits.train.invalid_values.total")), ""};
    }
};

}  // namespace

TEST_CASE("Evidence contains only allow-listed aggregate metrics", "[profile][ai]") {
    const JsonType& report = dense_report();
    const JsonType evidence = build_evidence(report, false);
    REQUIRE(evidence.is_object());
    CHECK(evidence.contains("splits.train.norms.summary.p50"));
    CHECK(evidence.contains("splits.train.invalid_values.total"));
    CHECK(evidence.contains("config.metric"));
    CHECK(evidence.contains("signals.0.id"));
    CHECK_FALSE(evidence.contains("input.file_name"));
    for (const auto& item : evidence.items()) {
        INFO(item.key());
        CHECK_FALSE(item.value().is_object());
        CHECK_FALSE(item.value().is_array());
        for (const char* denied : {"per_dimension",
                                   "histogram",
                                   "points",
                                   "examples",
                                   "top_terms",
                                   "rule",
                                   "evidence",
                                   "run.",
                                   "determinism",
                                   "min_label",
                                   "max_label"}) {
            CHECK(item.key().find(denied) == std::string::npos);
        }
    }
    check_private(evidence.dump());
    CHECK(evidence.dump().size() < 48ULL * 1024ULL);
    CHECK(build_evidence(report, true).contains("input.file_name"));
    // Evidence size does not grow with the row count: only aggregates are included.
    CHECK(evidence.size() < 1500);

    // Fields that the profiler never writes stay local even inside known sections, as a saved
    // profile passed to --from-profile may contain anything.
    JsonType tampered = report;
    tampered["splits"]["train"]["raw_vectors"] =
        JsonType::array({JsonType::array({7.654321, 7.655321}), JsonType::array({1.5, 2.5})});
    tampered["splits"]["train"]["norms"]["leak"] = 7.654321;
    tampered["splits"]["train"]["norms"]["summary"]["rows"] = JsonType::array({7.654321});
    tampered["splits"]["train"]["values"]["first_rows"] = "7.654321,7.655321";
    tampered["cross_split"]["notes"] = "private notes";
    tampered["ground_truth"]["neighbors"] = JsonType::array({1, 2, 3});
    const JsonType filtered = build_evidence(tampered, false);
    CHECK(filtered == evidence);
    CHECK(filtered.dump().find("7.65432") == std::string::npos);
    CHECK(filtered.dump().find("private notes") == std::string::npos);
}

TEST_CASE("Keys hidden behind JSON escapes are redacted once decoded", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    std::ostringstream warnings;
    // The reply spells the key's first character as s, so the raw body never contains it.
    std::string reply = valid_reply("splits.train.invalid_values.total", "KEYMARK was echoed");
    reply.replace(reply.find("KEYMARK"), 7, std::string("\\u0073") + (TEST_KEY + 1));
    MockTransport echo;
    echo.responses = {HttpResponse{200, openai_envelope(reply), ""}};
    REQUIRE(echo.responses.front().body.find(TEST_KEY) == std::string::npos);
    const JsonType section = run_ai_analysis(dense_report(), openai_options(), echo, warnings);
    REQUIRE(section["status"] == "ok");
    CHECK(section.dump().find(TEST_KEY) == std::string::npos);
    CHECK_THAT(section["analysis"]["summary"].get<std::string>(), ContainsSubstring("[REDACTED]"));
    // Rejected items keep the model's raw item; they are redacted as well.
    JsonType rejected = JsonType::parse(valid_reply("splits.train.invalid_values.total"));
    rejected["findings"].push_back(JsonType{{"title", "Echo"},
                                            {"severity", "unknown"},
                                            {"detail", "KEYMARK"},
                                            {"evidence", JsonType::array()}});
    std::string rejected_text = rejected.dump();
    rejected_text.replace(
        rejected_text.find("KEYMARK"), 7, std::string("\\u0073") + (TEST_KEY + 1));
    MockTransport echo_rejected;
    echo_rejected.responses = {HttpResponse{200, openai_envelope(rejected_text), ""}};
    const JsonType with_rejected =
        run_ai_analysis(dense_report(), openai_options(), echo_rejected, warnings);
    CHECK(with_rejected["rejected_items"].size() == 1);
    CHECK(with_rejected.dump().find(TEST_KEY) == std::string::npos);
    // A member name of a rejected item can carry the key as well once the reply is decoded.
    JsonType named = JsonType::parse(valid_reply("splits.train.invalid_values.total"));
    named["findings"].push_back(JsonType{{"title", "Named"},
                                         {"severity", "notice"},
                                         {"detail", "No evidence."},
                                         {"evidence", JsonType::array()},
                                         {"KEYNAME", 1}});
    std::string named_text = named.dump();
    // The JSON escape of 's', built from the backslash's code (92).
    const std::string escaped_s = std::string(1, static_cast<char>(92)) + "u0073";
    named_text.replace(named_text.find("KEYNAME"), 7, escaped_s + (TEST_KEY + 1));
    MockTransport echo_named;
    echo_named.responses = {HttpResponse{200, openai_envelope(named_text), ""}};
    REQUIRE(echo_named.responses.front().body.find(TEST_KEY) == std::string::npos);
    const JsonType with_named =
        run_ai_analysis(dense_report(), openai_options(), echo_named, warnings);
    REQUIRE(with_named["rejected_items"].size() == 1);
    CHECK(with_named.dump().find(TEST_KEY) == std::string::npos);
    CHECK(with_named["rejected_items"][0]["item"].contains("[REDACTED]"));
}

TEST_CASE("Model text and provider errors are shortened at UTF-8 boundaries", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    std::ostringstream warnings;
    std::string chinese;
    for (int i = 0; i < 667; ++i) {
        chinese += "\xe4\xb8\xad";  // 2001 bytes, one more than the 2000-byte limit
    }
    JsonType reply = JsonType::parse(valid_reply("splits.train.invalid_values.total"));
    reply["uncertainties"] = JsonType::array({chinese});
    MockTransport transport;
    transport.responses = {HttpResponse{200, openai_envelope(reply.dump()), ""}};
    const JsonType section = run_ai_analysis(dense_report(), openai_options(), transport, warnings);
    REQUIRE(section["status"] == "ok");
    const std::string kept = section["analysis"]["uncertainties"][0].get<std::string>();
    CHECK(kept == chinese.substr(0, 1998) + "...");
    CHECK_NOTHROW(section.dump());

    AiOptions options = openai_options();
    options.max_retries = 0;
    MockTransport cut;
    cut.responses = {HttpResponse{500, std::string(299, 'x') + "\xe4\xb8\xad\xe4\xb8\xad", ""}};
    const JsonType failed = run_ai_analysis(dense_report(), options, cut, warnings);
    CHECK(failed["status"] == "failed");
    CHECK_NOTHROW(failed.dump());
    // Bytes that are not UTF-8 at all are replaced rather than breaking the report.
    MockTransport binary;
    binary.responses = {HttpResponse{502, std::string("\xff\xfe gateway"), ""}};
    const JsonType replaced = run_ai_analysis(dense_report(), options, binary, warnings);
    CHECK_NOTHROW(replaced.dump());
    CHECK_THAT(replaced["message"].get<std::string>(), ContainsSubstring("\xef\xbf\xbd"));
}

TEST_CASE("Prompt carries rules, schema and language", "[profile][ai]") {
    const JsonType evidence = build_evidence(dense_report(), false);
    const JsonType prompt = build_prompt(evidence, "en");
    CHECK_THAT(prompt["system"].get<std::string>(), ContainsSubstring("hypotheses"));
    CHECK_THAT(prompt["system"].get<std::string>(), ContainsSubstring("RESPONSE_SCHEMA"));
    CHECK_THAT(prompt["user"].get<std::string>(),
               ContainsSubstring("splits.train.norms.summary.p50"));
    CHECK_THAT(build_prompt(evidence, "zh")["system"].get<std::string>(),
               ContainsSubstring("Simplified Chinese"));
}

TEST_CASE("Replies are validated against the schema and the evidence keys", "[profile][ai]") {
    const JsonType evidence = build_evidence(dense_report(), false);
    const std::string key = "splits.train.invalid_values.total";
    AiValidation valid = validate_ai_response(valid_reply(key), evidence);
    REQUIRE(valid.ok);
    CHECK(valid.analysis["findings"].size() == 1);
    CHECK(valid.analysis["recommendations"].size() == 1);
    CHECK(valid.rejected.empty());
    CHECK(validate_ai_response("```json\n" + valid_reply(key) + "\n```", evidence).ok);
    CHECK(validate_ai_response("Here is the analysis:\n" + valid_reply(key) + "\nThanks.", evidence)
              .ok);

    CHECK_FALSE(validate_ai_response("{not json", evidence).ok);
    CHECK_FALSE(validate_ai_response("[1, 2, 3]", evidence).ok);
    CHECK_FALSE(validate_ai_response("", evidence).ok);
    CHECK_FALSE(
        validate_ai_response(std::string(300ULL * 1024ULL, ' ') + valid_reply(key), evidence).ok);
    JsonType reply = JsonType::parse(valid_reply(key));
    reply.erase("summary");
    CHECK_FALSE(validate_ai_response(reply.dump(), evidence).ok);
    reply = JsonType::parse(valid_reply(key));
    reply.erase("uncertainties");
    CHECK_FALSE(validate_ai_response(reply.dump(), evidence).ok);

    reply = JsonType::parse(valid_reply(key));
    reply["findings"][0]["evidence"] = JsonType::array({"splits.train.made_up_metric"});
    reply["recommendations"][0]["evidence"] = JsonType::array({key, "splits.train.made_up_metric"});
    AiValidation partial = validate_ai_response(reply.dump(), evidence);
    REQUIRE(partial.ok);
    CHECK(partial.analysis["findings"].empty());
    CHECK(partial.analysis["recommendations"][0]["evidence"] == JsonType::array({key}));
    REQUIRE(partial.rejected.size() == 1);
    CHECK_THAT(partial.rejected[0]["reason"].get<std::string>(), ContainsSubstring("unknown"));

    reply = JsonType::parse(valid_reply(key));
    reply["recommendations"][0]["hypothesis"] = "HGraph with sq8 is guaranteed to be optimal.";
    reply["findings"][0].erase("evidence");
    AiValidation rejected = validate_ai_response(reply.dump(), evidence);
    CHECK_FALSE(rejected.ok);
    REQUIRE(rejected.rejected.size() == 2);
    CHECK_THAT(rejected.rejected.dump(), ContainsSubstring("missing evidence"));
    CHECK_THAT(rejected.rejected.dump(), ContainsSubstring("guarantee"));

    reply = JsonType::parse(valid_reply(key));
    reply["recommendations"][0].erase("validation");
    reply["findings"][0]["severity"] = "catastrophic";
    reply["recommendations"].push_back(reply["recommendations"][0]);
    reply["recommendations"][1]["validation"] = "Compare with eval_performance.";
    reply["recommendations"][1]["category"] = "magic";
    AiValidation malformed = validate_ai_response(reply.dump(), evidence);
    CHECK_FALSE(malformed.ok);
    CHECK(malformed.rejected.size() == 3);
}

TEST_CASE("Requests carry no vectors or credentials and replies are validated", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    MockTransport transport;
    transport.responses = {
        HttpResponse{200, openai_envelope(valid_reply("splits.train.invalid_values.total")), ""}};
    std::ostringstream warnings;
    const JsonType section = run_ai_analysis(dense_report(), openai_options(), transport, warnings);
    REQUIRE(section["status"] == "ok");
    CHECK(warnings.str().empty());
    REQUIRE(transport.requests.size() == 1);
    const HttpRequest& request = transport.requests[0];
    CHECK(request.url == "https://llm.example.com/v1/chat/completions");
    bool authorized = false;
    for (const auto& [name, value] : request.headers) {
        authorized =
            authorized || (name == "Authorization" && value == std::string("Bearer ") + TEST_KEY);
    }
    CHECK(authorized);
    check_private(request.body);
    const JsonType body = JsonType::parse(request.body);
    CHECK(body["model"] == "mock-model");
    CHECK(body["messages"].size() == 2);
    CHECK(section["request_sha256"].get<std::string>().size() == 64);
    CHECK(section["raw_vectors_sent"] == false);
    CHECK(section.dump().find(TEST_KEY) == std::string::npos);

    // Untrusted text from the model is escaped in the HTML report.
    MockTransport hostile;
    hostile.responses = {
        HttpResponse{200,
                     openai_envelope(valid_reply("splits.train.invalid_values.total",
                                                 "<img src=x onerror=alert(1)>")),
                     ""}};
    JsonType report = dense_report();
    report["ai_analysis"] = run_ai_analysis(report, openai_options(), hostile, warnings);
    const std::string html = render_html_report(report);
    CHECK(html.find("<img src=x") == std::string::npos);
    CHECK_THAT(html, ContainsSubstring("&lt;img src=x onerror=alert(1)&gt;"));
    CHECK_THAT(html, ContainsSubstring("Recommendations to validate"));
}

TEST_CASE("Anthropic provider uses the Messages API", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    MockTransport transport;
    const JsonType envelope = JsonType{
        {"content",
         JsonType::array({JsonType{{"type", "text"},
                                   {"text", valid_reply("splits.train.norms.summary.p50")}}})}};
    transport.responses = {HttpResponse{200, envelope.dump(), ""}};
    AiOptions options = openai_options();
    options.provider = "anthropic";
    options.endpoint = "";
    std::ostringstream warnings;
    const JsonType section = run_ai_analysis(dense_report(), options, transport, warnings);
    CHECK(section["status"] == "ok");
    REQUIRE(transport.requests.size() == 1);
    CHECK(transport.requests[0].url == "https://api.anthropic.com/v1/messages");
    bool has_key = false;
    bool has_version = false;
    for (const auto& [name, value] : transport.requests[0].headers) {
        has_key = has_key || (name == "x-api-key" && value == TEST_KEY);
        has_version = has_version || name == "anthropic-version";
    }
    CHECK(has_key);
    CHECK(has_version);
    check_private(transport.requests[0].body);
}

TEST_CASE("Requests use the fields that current models accept", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    struct Case {
        std::string provider;
        std::string endpoint;  ///< empty: the provider's own API
        std::string limit_field;
    };
    const std::vector<Case> cases = {
        {"openai", "", "max_completion_tokens"},
        {"openai", "https://API.OpenAI.com/v1", "max_completion_tokens"},
        {"openai", "https://eu.api.openai.com/v1", "max_completion_tokens"},
        {"openai", "https://unit.openai.azure.com/openai/v1", "max_completion_tokens"},
        {"openai", "https://api.openai.com.example.com/v1", "max_tokens"},
        {"openai", "https://llm.example.com/v1", "max_tokens"},
        {"openai", "http://127.0.0.1:11434/v1", "max_tokens"},
        {"anthropic", "", "max_tokens"},
    };
    for (const auto& expected : cases) {
        CAPTURE(expected.provider, expected.endpoint);
        MockTransport transport;
        transport.responses = {HttpResponse{400, "{}", ""}};
        AiOptions options = openai_options();
        options.provider = expected.provider;
        options.endpoint = expected.endpoint;
        options.max_output_tokens = 1234;
        std::ostringstream warnings;
        run_ai_analysis(dense_report(), options, transport, warnings);
        REQUIRE(transport.requests.size() == 1);
        const JsonType body = JsonType::parse(transport.requests[0].body);
        REQUIRE(body.contains(expected.limit_field));
        CHECK(body[expected.limit_field] == 1234);
        CHECK(body.contains("max_tokens") != body.contains("max_completion_tokens"));
        CHECK_FALSE(body.contains("temperature"));
    }
}

TEST_CASE("Replies without a complete answer say why", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    const std::string reply = valid_reply("splits.train.norms.summary.p50");
    const std::string half = reply.substr(0, reply.size() / 2);
    const auto openai = [](const JsonType& content, const JsonType& reason) {
        return JsonType{{"choices",
                         JsonType::array({JsonType{{"message", JsonType{{"content", content}}},
                                                   {"finish_reason", reason}}})}};
    };
    const auto anthropic = [](const JsonType& blocks, const JsonType& reason) {
        return JsonType{{"content", blocks}, {"stop_reason", reason}};
    };
    const auto text = [](const std::string& value) {
        return JsonType{{"type", "text"}, {"text", value}};
    };
    const JsonType thinking = JsonType{{"type", "thinking"}, {"thinking", "..."}};
    const auto run = [](const std::string& provider, const JsonType& envelope) {
        MockTransport transport;
        transport.responses = {HttpResponse{200, envelope.dump(), ""}};
        AiOptions options = openai_options();
        options.provider = provider;
        options.max_output_tokens = 1234;
        std::ostringstream warnings;
        return run_ai_analysis(dense_report(), options, transport, warnings);
    };
    const auto message = [](const JsonType& section) {
        CHECK(section["status"] == "invalid_response");
        return section["message"].get<std::string>();
    };

    const std::string limit = "output limit of 1234 tokens; raise --ai-max-tokens";
    CHECK_THAT(message(run("openai", openai(half, "length"))), ContainsSubstring(limit));
    // The whole limit went into thinking: no text at all.
    CHECK_THAT(message(run("openai", openai(nullptr, "length"))), ContainsSubstring(limit));
    CHECK_THAT(
        message(run("anthropic", anthropic(JsonType::array({thinking, text(half)}), "max_tokens"))),
        ContainsSubstring(limit));
    CHECK_THAT(message(run("anthropic", anthropic(JsonType::array({thinking}), "max_tokens"))),
               ContainsSubstring(limit));

    const std::string declined = "the model declined the request";
    JsonType refusal = openai(nullptr, "stop");
    refusal["choices"][0]["message"]["refusal"] = "I cannot help with that.";
    CHECK(message(run("openai", refusal)) == declined);
    CHECK(message(run("anthropic", anthropic(JsonType::array(), "refusal"))) == declined);

    // Other incomplete replies blame neither, and complete ones still pass.
    for (const JsonType& envelope : {openai(half, nullptr), openai(nullptr, "stop")}) {
        const std::string other = message(run("openai", envelope));
        CHECK(other.find("--ai-max-tokens") == std::string::npos);
        CHECK(other.find(declined) == std::string::npos);
    }
    JsonType complete = openai(reply, "stop");
    complete["choices"][0]["message"]["refusal"] = nullptr;
    CHECK(run("openai", complete)["status"] == "ok");
    CHECK(run("anthropic",
              anthropic(JsonType::array({thinking, text(reply)}), "end_turn"))["status"] == "ok");
}

TEST_CASE("Provider failures degrade to warnings and never leak the key", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    std::ostringstream warnings;
    MockTransport unreachable;
    unreachable.responses = {
        HttpResponse{0, "", std::string("connection refused while sending ") + TEST_KEY}};
    AiOptions options = openai_options();
    options.max_retries = 2;
    JsonType section = run_ai_analysis(dense_report(), options, unreachable, warnings);
    CHECK(section["status"] == "failed");
    CHECK(unreachable.requests.size() == 3);
    CHECK_THAT(warnings.str(), ContainsSubstring("AI analysis failed"));
    CHECK_THAT(warnings.str(), ContainsSubstring("deterministic JSON and HTML reports"));
    CHECK(warnings.str().find(TEST_KEY) == std::string::npos);
    CHECK(section.dump().find(TEST_KEY) == std::string::npos);
    CHECK_THAT(section["message"].get<std::string>(), ContainsSubstring("[REDACTED]"));

    MockTransport flaky;
    flaky.responses = {
        HttpResponse{503, "busy", ""},
        HttpResponse{429, "slow down", ""},
        HttpResponse{200, openai_envelope(valid_reply("splits.train.invalid_values.total")), ""}};
    section = run_ai_analysis(dense_report(), options, flaky, warnings);
    CHECK(section["status"] == "ok");
    CHECK(section["attempts"] == 3);

    MockTransport unauthorized;
    unauthorized.responses = {
        HttpResponse{401, std::string(R"({"error": "bad key )") + TEST_KEY + "\"}", ""}};
    section = run_ai_analysis(dense_report(), options, unauthorized, warnings);
    CHECK(section["status"] == "failed");
    CHECK(unauthorized.requests.size() == 1);
    CHECK_THAT(section["message"].get<std::string>(), ContainsSubstring("HTTP 401"));
    CHECK(section.dump().find(TEST_KEY) == std::string::npos);

    // A key echoed across the 300-byte truncation boundary must not survive in part either.
    const std::string key_prefix = std::string(TEST_KEY).substr(0, 12);
    MockTransport cut_body;
    cut_body.responses = {HttpResponse{401, std::string(280, 'x') + TEST_KEY, ""}};
    section = run_ai_analysis(dense_report(), options, cut_body, warnings);
    CHECK(section["status"] == "failed");
    CHECK(section.dump().find(key_prefix) == std::string::npos);
    CHECK_THAT(section["message"].get<std::string>(), ContainsSubstring("[REDACTED]"));
    MockTransport cut_error;
    cut_error.responses = {HttpResponse{0, "", std::string(280, 'y') + TEST_KEY}};
    section = run_ai_analysis(dense_report(), options, cut_error, warnings);
    CHECK(section["status"] == "failed");
    CHECK(section.dump().find(key_prefix) == std::string::npos);
    CHECK(warnings.str().find(key_prefix) == std::string::npos);

    MockTransport garbage;
    garbage.responses = {HttpResponse{200, "<html>gateway</html>", ""}};
    CHECK(run_ai_analysis(dense_report(), options, garbage, warnings)["status"] ==
          "invalid_response");

    MockTransport unsupported;
    unsupported.responses = {
        HttpResponse{200,
                     openai_envelope(R"({"summary": "x", "findings": [], "recommendations": [],
        "uncertainties": [], "additional_measurements": []})"),
                     ""}};
    CHECK(run_ai_analysis(dense_report(), options, unsupported, warnings)["status"] ==
          "invalid_response");

    MockTransport unused;
    options.model = "";
    CHECK_THAT(
        run_ai_analysis(dense_report(), options, unused, warnings)["message"].get<std::string>(),
        ContainsSubstring("--ai-model"));
    options.model = "mock-model";
    options.endpoint = "https://user:password@llm.example.com/v1";
    CHECK_THAT(
        run_ai_analysis(dense_report(), options, unused, warnings)["message"].get<std::string>(),
        ContainsSubstring("credentials"));
    CHECK(unused.requests.empty());
    CHECK(redact("a sk-1 b sk-1", "sk-1") == "a [REDACTED] b [REDACTED]");
    CHECK(redact("unchanged", "") == "unchanged");
}

TEST_CASE("Oversized replies and silent providers are bounded", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    std::ostringstream warnings;
    AiOptions options = openai_options();
    options.max_retries = 2;

    // A body cut off by the transport is not retried: another attempt would be as large.
    MockTransport oversized;
    oversized.responses = {
        HttpResponse{0, "", "response body exceeds 1048576 bytes; the transfer was stopped", true}};
    JsonType section = run_ai_analysis(dense_report(), options, oversized, warnings);
    CHECK(section["status"] == "failed");
    REQUIRE(oversized.requests.size() == 1);
    CHECK(oversized.requests[0].max_response_bytes == 1048576);
    CHECK_THAT(section["message"].get<std::string>(), ContainsSubstring("exceeds 1048576 bytes"));
    // A transport that ignores the limit is caught as well.
    MockTransport unbounded;
    unbounded.responses = {HttpResponse{200, std::string(2ULL << 20U, ' '), ""}};
    section = run_ai_analysis(dense_report(), options, unbounded, warnings);
    CHECK(section["status"] == "failed");
    CHECK_THAT(section["message"].get<std::string>(), ContainsSubstring("exceeds 1048576 bytes"));

    // Attempts and the delays between them share (retries + 1) x timeout = 0.6 s. After two
    // 0.2 s attempts and a 0.1 s delay, a third attempt would follow a 0.2 s delay and end
    // past that budget, so it is not made.
    options.timeout_seconds = 0.2;
    options.retry_delay_seconds = 0.1;
    TimeoutTransport silent;
    section = run_ai_analysis(dense_report(), options, silent, warnings);
    CHECK(section["status"] == "failed");
    CHECK(silent.timeouts.size() == 2);
    for (const double timeout : silent.timeouts) {
        CHECK(timeout > 0.0);
        CHECK(timeout <= 0.2);
    }

    // Limits that cannot be honored are rejected.
    AiOptions bad = openai_options();
    for (const double timeout : {0.0,
                                 -1.0,
                                 3601.0,
                                 std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()}) {
        bad.timeout_seconds = timeout;
        CHECK_THROWS_WITH(validate_ai_options(bad),
                          ContainsSubstring("--ai-timeout must be in (0, 3600]"));
    }
    bad.timeout_seconds = 60.0;
    bad.max_retries = 11;
    CHECK_THROWS_WITH(validate_ai_options(bad),
                      ContainsSubstring("--ai-retries must be at most 10"));
}

TEST_CASE("Evidence stays within 48 KiB even when only top-priority keys remain", "[profile][ai]") {
    JsonType report = dense_report();
    // 8^4 nested known keys (about 190 KB) under a section that dense splits do not have: none
    // is a percentile, sample or spectrum key, so the priority tiers cannot remove them, and all
    // are nested deeper than the profiler's own keys.
    const std::vector<std::string> keys = {
        "mean", "max", "min", "std", "count", "total", "ratio", "value"};
    for (const auto& a : keys) {
        for (const auto& b : keys) {
            for (const auto& c : keys) {
                for (const auto& d : keys) {
                    report["splits"]["train"]["terms"][a][b][c][d] = 0.5;
                }
            }
        }
    }
    uint64_t dropped = 0;
    const JsonType evidence = build_evidence(report, false, &dropped);
    CHECK(evidence.dump().size() <= 48ULL * 1024ULL);
    CHECK(dropped >= keys.size() * keys.size() * keys.size() * keys.size() / 2);
    // The least nested keys are kept first.
    for (const char* kept : {"config.metric", "input.vector_type", "splits.train.rows"}) {
        INFO(kept);
        CHECK(evidence.contains(kept));
    }

    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    AiOptions options = openai_options();
    options.dry_run = true;
    MockTransport unused;
    std::ostringstream warnings;
    const JsonType section = run_ai_analysis(report, options, unused, warnings);
    CHECK(section["status"] == "dry_run");
    CHECK(section["evidence_key_count"] == evidence.size());
    CHECK(section["evidence_dropped_keys"] == dropped);
}

TEST_CASE("Dry runs build and save the request without sending it", "[profile][ai]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    TempDir dir;
    MockTransport transport;
    AiOptions options = openai_options();
    options.dry_run = true;
    options.model = "";
    options.request_output = dir.File("request.json");
    std::ostringstream warnings;
    const JsonType section = run_ai_analysis(dense_report(), options, transport, warnings);
    CHECK(section["status"] == "dry_run");
    CHECK(transport.requests.empty());
    const std::string saved = read_text(options.request_output);
    CHECK_THAT(saved, ContainsSubstring("messages"));
    check_private(saved);
}

TEST_CASE("End to end: a local OpenAI-compatible provider, then an unavailable one",
          "[profile][ai][cli]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    TempDir dir;
    const auto data = dir.File("secret_customer_vectors.hdf5");
    make_dense_fixture(data);
    std::mutex mutex;
    std::string captured_body;
    std::string captured_authorization;
    httplib::Server server;
    server.Post(
        "/v1/chat/completions", [&](const httplib::Request& request, httplib::Response& response) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                captured_body = request.body;
                captured_authorization = request.get_header_value("Authorization");
            }
            response.set_content(openai_envelope(valid_reply("splits.train.invalid_values.total")),
                                 "application/json");
        });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&server] { server.listen_after_bind(); });
    server.wait_until_ready();

    const auto json = dir.File("report.json");
    const auto html = dir.File("report.html");
    const std::vector<std::string> common = {"-d",
                                             data,
                                             "-o",
                                             json,
                                             "--html",
                                             html,
                                             "--sample-size",
                                             "500",
                                             "--knn-queries",
                                             "60",
                                             "--ai-provider",
                                             "openai",
                                             "--ai-model",
                                             "mock-model",
                                             "--ai-api-key-env",
                                             TEST_KEY_ENV,
                                             "--ai-timeout",
                                             "5",
                                             "--ai-endpoint",
                                             "http://127.0.0.1:" + std::to_string(port) + "/v1"};
    std::string out;
    std::string err;
    REQUIRE(cli(common, out, err) == EXIT_OK);
    server.stop();
    worker.join();
    {
        std::lock_guard<std::mutex> lock(mutex);
        CHECK(captured_authorization == std::string("Bearer ") + TEST_KEY);
        check_private(captured_body);
    }
    JsonType report = JsonType::parse(read_text(json));
    CHECK(report["ai_analysis"]["status"] == "ok");
    CHECK(report["ai_analysis"]["analysis"]["recommendations"].size() == 1);
    CHECK_THAT(out, ContainsSubstring("AI analysis: ok"));
    for (const std::string& text : {read_text(json), read_text(html), out, err}) {
        CHECK(text.find(TEST_KEY) == std::string::npos);
    }
    // The digest covers the deterministic sections only, so it ignores the AI section.
    CHECK(metrics_digest(report) == report["determinism"]["metrics_sha256"].get<std::string>());

    std::remove(json.c_str());
    std::remove(html.c_str());
    REQUIRE(cli(common, out, err) == EXIT_OK);
    CHECK_THAT(err, ContainsSubstring("warning: AI analysis failed"));
    report = JsonType::parse(read_text(json));
    CHECK(report["ai_analysis"]["status"] == "failed");
    CHECK(report.contains("splits"));
    CHECK_THAT(read_text(html), ContainsSubstring("Status: failed"));
    std::vector<std::string> required = common;
    required.emplace_back("--ai-required");
    CHECK(cli(required, out, err) == EXIT_AI_REQUIRED_FAILED);
    CHECK(JsonType::parse(read_text(json)).contains("splits"));
}

TEST_CASE("The HTTP transport caps the body as it arrives and bounds the exchange in time",
          "[profile][ai]") {
    httplib::Server server;
    server.Post("/ok", [](const httplib::Request&, httplib::Response& response) {
        response.set_content(R"({"ok": true})", "application/json");
    });
    server.Post("/big", [](const httplib::Request&, httplib::Response& response) {
        response.set_content(std::string(2ULL << 20U, 'x'), "application/json");
    });
    server.Post("/slow", [](const httplib::Request&, httplib::Response& response) {
        // One byte every 20 ms for up to 5 s: every byte restarts a per-read timeout.
        response.set_chunked_content_provider(
            "application/json", [](size_t offset, httplib::DataSink& sink) {
                if (offset >= 250) {
                    sink.done();
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                return sink.write(" ", 1);
            });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    REQUIRE(port > 0);
    std::thread worker([&server] { server.listen_after_bind(); });
    server.wait_until_ready();
    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    const auto transport = make_http_transport();

    HttpRequest request;
    request.body = "{}";
    request.timeout_seconds = 5.0;
    request.max_response_bytes = 1ULL << 20U;
    request.url = base + "/ok";
    HttpResponse response = transport->Post(request);
    CHECK(response.error.empty());
    CHECK(response.status == 200);
    CHECK(response.body == R"({"ok": true})");

    request.url = base + "/big";
    response = transport->Post(request);
    CHECK(response.too_large);
    CHECK(response.body.empty());
    CHECK_THAT(response.error, ContainsSubstring("exceeds 1048576 bytes"));

    request.url = base + "/slow";
    request.timeout_seconds = 0.3;
    const auto start = std::chrono::steady_clock::now();
    response = transport->Post(request);
    const double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    CHECK_THAT(response.error, ContainsSubstring("no complete response within 0.3 s"));
    CHECK(elapsed < 2.5);
    server.stop();
    worker.join();
}

TEST_CASE("URLs are split the same way for the endpoint check and the transport", "[profile][ai]") {
    struct Expected {
        const char* url;
        const char* scheme;
        const char* host;
        int port;
        const char* target;
    };
    for (const Expected& expected : {
             Expected{"http://[::1]:8080/v1/chat", "http", "[::1]", 8080, "/v1/chat"},
             Expected{"http://[::1]/v1", "http", "[::1]", 80, "/v1"},
             Expected{"HTTPS://LLM.example.com:8443", "https", "LLM.example.com", 8443, "/"},
             Expected{"https://llm.example.com?api-version=1",
                      "https",
                      "llm.example.com",
                      443,
                      "/?api-version=1"},
             Expected{"http://127.0.0.1:65535/v1#notes", "http", "127.0.0.1", 65535, "/v1"},
         }) {
        INFO(expected.url);
        HttpUrl parsed;
        std::string error;
        REQUIRE(parse_http_url(expected.url, parsed, error));
        CHECK(parsed.scheme == expected.scheme);
        CHECK(parsed.host == expected.host);
        CHECK(parsed.port == expected.port);
        CHECK(parsed.target == expected.target);
    }
    // The reasons never quote the URL: proxy URLs can carry credentials.
    for (const auto& [url, reason] : std::vector<std::pair<std::string, std::string>>{
             {"api.example.com:8080/v1", "must start with http:// or https://"},
             {"ftp://api.example.com/v1", "must start with http:// or https://"},
             {"http://api.example.com:8080abc/v1", "malformed port"},
             {"http://api.example.com:99999/v1", "malformed port"},
             {"http://api.example.com:0/v1", "malformed port"},
             {"http://api.example.com:-80/v1", "malformed port"},
             {"http://api.example.com:/v1", "malformed port"},
             {"https:///v1/chat", "has no host"},
             {"http://:8080/v1", "has no host"},
             {"http://::1:8080/v1", "IPv6 addresses must be enclosed in brackets"},
             {"http://[::1:8080/v1", "without a closing bracket"},
             {"http://[::1]8080/v1", "unexpected characters after the IPv6 address"},
             {"http://[fe80::1%25eth0]:8080/v1", "unsupported IPv6 address"},
             {"http://[::ffff:192.0.2.1]/v1", "unsupported IPv6 address"},
             {"http://api]example.com/v1", "malformed host"},
             {"http://user:s3cr3t@api.example.com/v1", "user information"},
             {"http://user:s3cr3t/v1", "malformed port"},
         }) {
        INFO(url);
        HttpUrl parsed;
        std::string error;
        CHECK_FALSE(parse_http_url(url, parsed, error));
        CHECK_THAT(error, ContainsSubstring(reason));
        CHECK(error.find("s3cr3t") == std::string::npos);
        CHECK(error.find("example") == std::string::npos);
    }
}

TEST_CASE("The AI endpoint is checked with the options, before any profiling",
          "[profile][ai][cli]") {
    AiOptions options = openai_options();
    for (const auto& [endpoint, reason] : std::vector<std::pair<std::string, std::string>>{
             {"http://:8080/v1", "AI endpoint has no host"},
             {"http://api.example.com:8080abc/v1", "AI endpoint has a malformed port"},
             {"http://[::1]:99999/v1", "AI endpoint has a malformed port"},
             {"http://::1:8080/v1", "AI endpoint has more than one ':'"},
             {"https://user:password@llm.example.com/v1", "credentials in the AI endpoint URL"},
         }) {
        INFO(endpoint);
        options.endpoint = endpoint;
        CHECK_THROWS_WITH(validate_ai_options(options), ContainsSubstring(reason));
    }
    options.endpoint = "http://[::1]:8080/v1";
    CHECK_NOTHROW(validate_ai_options(options));
    options.provider = "none";
    options.endpoint = "http://:8080/v1";
    CHECK_NOTHROW(validate_ai_options(options));

    // The CLI stops on the endpoint before it opens the (missing) dataset.
    TempDir dir;
    std::string out;
    std::string err;
    CHECK(cli({"-d",
               dir.File("missing.hdf5"),
               "--ai-provider",
               "openai",
               "--ai-model",
               "mock-model",
               "--ai-endpoint",
               "http://:8080/v1"},
              out,
              err) == EXIT_FAILURE_INPUT);
    CHECK_THAT(err, ContainsSubstring("AI endpoint has no host"));
}

TEST_CASE("Loopback and NO_PROXY hosts skip the proxy; invalid proxy settings stop the request",
          "[profile][ai]") {
    ScopedEnv no_proxy("NO_PROXY", nullptr);
    ScopedEnv no_proxy_lower("no_proxy", nullptr);
    ScopedEnv http_proxy_lower("http_proxy", nullptr);
    for (const char* host : {"localhost", "127.0.0.1", "[::1]"}) {
        CHECK(bypasses_proxy(host));
    }
    CHECK_FALSE(bypasses_proxy("llm.example.com"));
    {
        ScopedEnv list("NO_PROXY", " .example.com, fd00::1 ,[fd00::2],, 10.1.2.3");
        CHECK(bypasses_proxy("llm.example.com"));
        CHECK(bypasses_proxy("example.com"));
        CHECK_FALSE(bypasses_proxy("badexample.com"));
        CHECK(bypasses_proxy("[fd00::1]"));
        CHECK(bypasses_proxy("[fd00::2]"));
        CHECK_FALSE(bypasses_proxy("[fd00::3]"));
        CHECK(bypasses_proxy("10.1.2.3"));
    }

    // A proxy variable that cannot be used is reported instead of falling back to a direct
    // connection, without quoting the value. The user information ends at the last '@', so the
    // '@' inside the password below still leaves only the port to complain about.
    const auto transport = make_http_transport();
    HttpRequest request;
    request.body = "{}";
    request.timeout_seconds = 5.0;
    request.url = "http://llm.example.invalid/v1/chat/completions";
    for (const auto& [proxy, reason] : std::vector<std::pair<std::string, std::string>>{
             {"http://proxy.example.invalid:80x", "has a malformed port"},
             {"http://user:s3cr3t@proxy.example.invalid:99999", "has a malformed port"},
             {"http://user:s3cr3t@x@proxy.example.invalid:80x", "has a malformed port"},
             {"user:s3cr3t@:3128", "has no host"},
             {"https://proxy.example.invalid:443", "must be an http:// proxy URL"},
             {"socks5://proxy.example.invalid:1080", "must be an http:// proxy URL"},
         }) {
        INFO(proxy);
        ScopedEnv http_proxy("HTTP_PROXY", proxy.c_str());
        const HttpResponse response = transport->Post(request);
        CHECK(response.configuration_error);
        CHECK(response.status == 0);
        CHECK_THAT(response.error, ContainsSubstring("the HTTP_PROXY environment variable"));
        CHECK_THAT(response.error, ContainsSubstring(reason));
        CHECK(response.error.find("s3cr3t") == std::string::npos);
    }
    for (const auto& [url, reason] : std::vector<std::pair<std::string, std::string>>{
             {"http://[::1]:8080x/v1", "the request URL has a malformed port"},
             {"http://:8080/v1", "the request URL has no host"},
         }) {
        INFO(url);
        request.url = url;
        const HttpResponse response = transport->Post(request);
        CHECK(response.configuration_error);
        CHECK_THAT(response.error, ContainsSubstring(reason));
    }

    // Retrying cannot fix a configuration error, so the analysis makes one attempt.
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    ScopedEnv http_proxy("HTTP_PROXY", "http://proxy.example.invalid:80x");
    AiOptions options = openai_options();
    options.endpoint = "http://llm.example.invalid/v1";
    options.max_retries = 3;
    std::ostringstream warnings;
    const JsonType section = run_ai_analysis(dense_report(), options, *transport, warnings);
    CHECK(section["status"] == "failed");
    CHECK(section["attempts"] == 1);
    CHECK_THAT(section["message"].get<std::string>(),
               ContainsSubstring("AI request not sent: the HTTP_PROXY environment variable has a "
                                 "malformed port"));
}

TEST_CASE("A bracketed IPv6 endpoint keeps its port and is not sent through the proxy",
          "[profile][ai]") {
    std::mutex mutex;
    std::string path;
    httplib::Server server;
    server.Post("/v1/chat", [&](const httplib::Request& request, httplib::Response& response) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            path = request.path;
        }
        response.set_content(R"({"ok": true})", "application/json");
    });
    const int port = server.bind_to_any_port("::1");
    if (port <= 0) {
        SKIP("this host has no IPv6 loopback");
    }
    std::thread worker([&server] { server.listen_after_bind(); });
    server.wait_until_ready();
    // Nothing listens on port 9, so the request only succeeds if it skips this proxy.
    ScopedEnv no_proxy("NO_PROXY", nullptr);
    ScopedEnv no_proxy_lower("no_proxy", nullptr);
    ScopedEnv http_proxy("HTTP_PROXY", "http://127.0.0.1:9");
    HttpRequest request;
    request.body = "{}";
    request.timeout_seconds = 5.0;
    request.url = "http://[::1]:" + std::to_string(port) + "/v1/chat";
    const HttpResponse response = make_http_transport()->Post(request);
    server.stop();
    worker.join();
    CHECK(response.error.empty());
    CHECK(response.status == 200);
    CHECK(response.body == R"({"ok": true})");
    const std::lock_guard<std::mutex> lock(mutex);
    CHECK(path == "/v1/chat");
}

TEST_CASE("Reports are on disk before the AI request, also for saved profiles",
          "[profile][ai][cli]") {
    ScopedEnv key(TEST_KEY_ENV, TEST_KEY);
    TempDir dir;
    const auto data = dir.File("data.hdf5");
    make_dense_fixture(data);
    const std::vector<std::string> ai = {"--ai-provider",
                                         "openai",
                                         "--ai-model",
                                         "mock-model",
                                         "--ai-api-key-env",
                                         TEST_KEY_ENV,
                                         "-q"};
    auto with_ai = [&ai](std::vector<std::string> arguments) {
        arguments.insert(arguments.end(), ai.begin(), ai.end());
        return arguments;
    };
    std::string out;
    std::string err;

    const auto json = dir.File("report.json");
    const auto html = dir.File("report.html");
    ObservingTransport profiling;
    profiling.paths = {json, html};
    REQUIRE(cli(with_ai({"-d", data, "-o", json, "--html", html, "--sample-size", "300"}),
                out,
                err,
                &profiling) == EXIT_OK);
    CHECK(profiling.existed == std::vector<bool>{true, true});
    CHECK_FALSE(profiling.json_had_analysis);

    // A saved profile with explicit outputs: both are written, without the new analysis,
    // before the request, then rewritten with it.
    const auto copy = dir.File("copy.json");
    const auto again = dir.File("again.html");
    ObservingTransport saved;
    saved.paths = {copy, again};
    REQUIRE(cli(with_ai({"--from-profile", json, "-o", copy, "--html", again}), out, err, &saved) ==
            EXIT_OK);
    CHECK(saved.existed == std::vector<bool>{true, true});
    CHECK_FALSE(saved.json_had_analysis);
    CHECK(JsonType::parse(read_text(copy))["ai_analysis"]["status"] == "ok");
    CHECK_THAT(read_text(again), ContainsSubstring("Drop invalid rows"));

    // Without --output only the HTML is written first; the saved profile gets the analysis.
    const auto in_place_html = dir.File("in_place.html");
    ObservingTransport in_place;
    in_place.paths = {in_place_html};
    REQUIRE(cli(with_ai({"--from-profile", copy, "--html", in_place_html}), out, err, &in_place) ==
            EXIT_OK);
    CHECK(in_place.existed == std::vector<bool>{true});
    CHECK(JsonType::parse(read_text(copy))["ai_analysis"]["status"] == "ok");
    CHECK_THAT(read_text(in_place_html), ContainsSubstring("Drop invalid rows"));
}

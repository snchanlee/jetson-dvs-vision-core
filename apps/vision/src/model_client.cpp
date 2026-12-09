#include "vision/model_client.hpp"
#include "vision/sparse_image.hpp"
#include <algorithm>
#include <curl/curl.h>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace vision {
namespace {
using Curl = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;
Curl connection() {
    Curl handle(curl_easy_init(), curl_easy_cleanup);
    if (!handle)
        throw std::runtime_error("Cannot create model HTTP connection");
    curl_easy_setopt(handle.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(handle.get(), CURLOPT_CONNECTTIMEOUT_MS, 1000L);
    curl_easy_setopt(handle.get(), CURLOPT_TCP_NODELAY, 1L);
    return handle;
}
size_t discard(char*, size_t size, size_t count, void*) {
    return size * count;
}

// This C callback must not unwind through libcurl. Save an exception, abort the
// transfer, then rethrow from normal C++ code after curl_easy_perform returns.
struct StreamContext {
    SseParser parser;
    std::exception_ptr error;
    bool cancelled = false;
};
size_t receive(char* bytes, size_t size, size_t count, void* user) {
    auto& context = *static_cast<StreamContext*>(user);
    try {
        if (!context.parser.feed(bytes, size * count)) {
            context.cancelled = true;
            return 0;
        }
        return size * count;
    } catch (...) {
        context.error = std::current_exception();
        return 0;
    }
}
std::string limit_utf8(const std::string& text, size_t characters) {
    size_t offset = 0, count = 0;
    for (; offset < text.size(); ++offset) {
        if ((static_cast<unsigned char>(text[offset]) & 0xc0) != 0x80 && count++ == characters)
            break;
    }
    return text.substr(0, offset);
}
} // namespace

SseParser::SseParser(std::function<bool(const Json&)> on_chunk) : on_chunk_(std::move(on_chunk)) {}
bool SseParser::feed(const char* bytes, size_t length) {
    pending_.append(bytes, length);
    if (pending_.size() > 256 * 1024)
        throw std::runtime_error("Model SSE line is too large");
    size_t end;
    while ((end = pending_.find('\n')) != std::string::npos) {
        auto line = pending_.substr(0, end);
        pending_.erase(0, end + 1);
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.rfind("data: ", 0) != 0)
            continue;
        auto data = line.substr(6);
        if (data == "[DONE]")
            continue;
        if (!on_chunk_(Json::parse(data)))
            return false;
    }
    return true;
}
ModelClient::ModelClient(fs::path root, std::string default_model)
    : root_(std::move(root)), default_model_(std::move(default_model)) {
    health_thread_ = std::thread(&ModelClient::watch_health, this);
}
ModelClient::~ModelClient() {
    stop_ = true;
    if (health_thread_.joinable())
        health_thread_.join();
}
void ModelClient::watch_health() {
    while (!stop_) {
        try {
            auto handle = connection();
            curl_easy_setopt(handle.get(), CURLOPT_URL, "http://127.0.0.1:8080/health");
            curl_easy_setopt(handle.get(), CURLOPT_TIMEOUT_MS, 500L);
            curl_easy_setopt(handle.get(), CURLOPT_WRITEFUNCTION, discard);
            auto code = curl_easy_perform(handle.get());
            long status = 0;
            curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &status);
            auto flag = root_ / "model-ready.flag", start = root_ / "model-start.flag";
            ready_ = code == CURLE_OK && status == 200 && fs::exists(flag) && fs::exists(start) &&
                     fs::last_write_time(flag) >= fs::last_write_time(start);
        } catch (...) {
            ready_ = false;
        }
        // Cache health outside request threads instead of connecting on every status poll.
        for (int i = 0; i < 10 && !stop_; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
Json ModelClient::prepare(const Frame& frame, const Json& request, ImageEncoder encoder, Json* input_geometry) const {
    auto sampling = request.value("match_full_scale", false) ? SamplingScale::full_frame : SamplingScale::region;
    auto input = prepare_sparse_image(frame.bgr, request.value("roi", Json(nullptr)),
                                      request.value("overview_long_edge", 0), sampling);
    if (input_geometry) {
        const auto& box = input.source_region;
        *input_geometry = {{"source_xywh", {box.x, box.y, box.width, box.height}},
                           {"frame_wh", {frame.bgr.cols, frame.bgr.rows}},
                           {"input_wh", {input.pixels.cols, input.pixels.rows}}};
    }
    auto prompt = request.value("prompt", std::string());
    if (prompt.empty())
        prompt = "지금 보이는 주요 사물과 배치를 한국어로 두 문장으로 설명해 줘. 보이지 않는 "
                 "내용은 추측하지 마.";
    return {
        {"model", request.value("model", default_model_)},
        {"messages",
         Json::array({{{"role", "user"},
                       {"content",
                        Json::array({{{"type", "image_url"},
                                      {"image_url",
                                       {{"url", transport_.image_url(input.pixels, encoder)}}}},
                                     {{"type", "text"}, {"text", limit_utf8(prompt, 1200)}}})}}})},
        {"temperature", 0.1},
        {"max_tokens", std::clamp(request.value("max_tokens", 96), 32, 256)},
        {"stream", true},
        {"stream_options", {{"include_usage", true}}},
        {"cache_prompt", false},
        {"chat_template_kwargs", {{"enable_thinking", false}}}};
}
void ModelClient::warm_image_encoder(int width, int height) {
    const auto encoder = configured_encoder();
    if (encoder == ImageEncoder::automatic || encoder == ImageEncoder::cuda)
        transport_.image_url(cv::Mat::zeros(height, width, CV_8UC3), encoder);
}
Json ModelClient::generate(const Json& payload, Clock::time_point started, double frame_time,
                           const EventSink& sink) const {
    std::string text, served_model;
    double first_token = -1;
    Json usage = Json::object(), timings = Json::object();
    if (!sink({{"type", "start"}, {"frame_time", frame_time}}))
        return {};
    StreamContext context{SseParser([&](const Json& chunk) {
                              if (chunk.contains("model")) served_model = chunk.at("model").get<std::string>();
                              if (chunk.contains("usage") && !chunk["usage"].is_null())
                                  usage = chunk["usage"];
                              if (chunk.contains("timings"))
                                  timings = chunk["timings"];
                              for (const auto& choice : chunk.value("choices", Json::array())) {
                                  const auto delta = choice.value("delta", Json::object());
                                  if (!delta.contains("content") || delta["content"].is_null())
                                      continue;
                                  auto token = delta["content"].get<std::string>();
                                  if (token.empty())
                                      continue;
                                  if (first_token < 0)
                                      first_token = elapsed_ms(started) / 1000;
                                  text += token;
                                  if (!sink({{"type", "text"}, {"text", token}}))
                                      return false;
                              }
                              return true;
                          }),
                          {},
                          false};
    auto handle = connection();
    auto body = payload.dump();
    curl_slist* raw_headers = curl_slist_append(nullptr, "Content-Type: application/json");
    std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> headers(raw_headers,
                                                                        curl_slist_free_all);
    curl_easy_setopt(handle.get(), CURLOPT_URL, "http://127.0.0.1:8080/v1/chat/completions");
    curl_easy_setopt(handle.get(), CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(handle.get(), CURLOPT_POSTFIELDSIZE, long(body.size()));
    curl_easy_setopt(handle.get(), CURLOPT_HTTPHEADER, headers.get());
    curl_easy_setopt(handle.get(), CURLOPT_TIMEOUT, 180L);
    curl_easy_setopt(handle.get(), CURLOPT_WRITEFUNCTION, receive);
    curl_easy_setopt(handle.get(), CURLOPT_WRITEDATA, &context);
    auto code = curl_easy_perform(handle.get());
    if (context.error)
        std::rethrow_exception(context.error);
    if (context.cancelled)
        return {}; // Client disconnected: cancel upstream too.
    long status = 0;
    curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &status);
    if (code != CURLE_OK || status != 200)
        throw std::runtime_error("Model request failed: " + std::string(curl_easy_strerror(code)) +
                                 " HTTP " + std::to_string(status));
    if (text.empty())
        throw std::runtime_error("Model returned no text");
    Json result = {{"type", "done"},
                   {"model", served_model},
                   {"seconds", elapsed_ms(started) / 1000},
                   {"first_token_seconds", first_token < 0 ? Json(nullptr) : Json(first_token)},
                   {"usage", usage},
                   {"timings", timings},
                   {"text", text}};
    sink(result);
    return result;
}
void ModelClient::record(const Json& result) const {
    if (result.is_null() || result.empty())
        return;
    std::ofstream(root_ / "last-result.json") << result.dump(2);
    Json metadata = {{"time", unix_seconds()},
                     {"model", result["model"]},
                     {"seconds", result["seconds"]},
                     {"ttft", result["first_token_seconds"]},
                     {"usage", result["usage"]},
                     {"timings", result["timings"]}};
    std::ofstream(root_ / "requests.jsonl", std::ios::app) << metadata.dump() << '\n';
}
} // namespace vision

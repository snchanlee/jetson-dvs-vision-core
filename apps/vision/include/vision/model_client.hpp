#pragma once
#include "vision/camera.hpp"
#include "vision/image_transport.hpp"
#include <functional>

namespace vision {
using EventSink = std::function<bool(const Json&)>;

// SSE transport can split a JSON line or a UTF-8 character anywhere between chunks.
// This parser retains bytes until a complete line arrives.
class SseParser {
  public:
    explicit SseParser(std::function<bool(const Json&)> on_chunk);
    bool feed(const char* bytes, size_t length);

  private:
    std::string pending_;
    std::function<bool(const Json&)> on_chunk_;
};

class ModelClient {
  public:
    explicit ModelClient(fs::path root, std::string default_model = "Qwen3.5-4B");
    ~ModelClient();
    bool ready() const {
        return ready_;
    }
    Json prepare(const Frame& frame, const Json& request,
                 ImageEncoder encoder = configured_encoder(), Json* input_geometry = nullptr) const;
    Json generate(const Json& payload, Clock::time_point started, double frame_time,
                  const EventSink& sink) const;
    void record(const Json& result) const;
    std::atomic<bool> busy{false};
    const char* last_image_encoder() const { return transport_.last_encoder(); }
    void warm_image_encoder(int width, int height);

  private:
    void watch_health();
    fs::path root_;
    std::string default_model_;
    mutable ImageTransport transport_;
    std::atomic<bool> ready_{false}, stop_{false};
    std::thread health_thread_;
};
} // namespace vision

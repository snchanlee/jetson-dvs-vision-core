#pragma once
#include "vision/camera.hpp"
#include "vision/detector.h"
#include <deque>
#include <memory>

namespace vision {
struct Preview {
    std::shared_ptr<const std::vector<unsigned char>> jpeg;
    uint64_t sequence = 0;
};

class Pipeline {
  public:
    Pipeline(fs::path root, std::atomic<bool>& describing, CameraConfig camera = {});
    ~Pipeline();
    void start();
    void stop();
    void set_confidence(float confidence);
    Json state() const;
    Preview preview(uint64_t after = 0);
    Camera& camera() {
        return camera_;
    }

  private:
    void detect_frames();
    void encode_preview();
    void add_event(const std::string& text, const char* kind, double now);
    fs::path root_;
    std::atomic<bool>& describing_;
    Camera camera_;
    std::atomic<bool> stop_{true};
    std::atomic<float> confidence_{0.35f};
    std::mutex lifecycle_;
    mutable std::mutex state_mutex_;
    std::thread detection_thread_, preview_thread_;
    std::vector<Detection> detections_;
    std::deque<Json> events_;
    Json statistics_ = Json::object();
    bool ready_ = false;
    std::string error_;
    uint64_t scene_version_ = 0;
    double last_detection_ = 0;
    std::mutex preview_mutex_;
    std::condition_variable preview_changed_;
    Preview preview_;
};
} // namespace vision

#pragma once
#include "vision/camera_config.hpp"
#include "vision/common.hpp"
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <thread>

namespace vision {
struct Frame {
    cv::Mat bgr;
    uint64_t sequence = 0;
    double timestamp = 0;
    // Retains a mapped GStreamer sample. Keep Frame alive while using its external cv::Mat.
    std::shared_ptr<void> storage;
};

// Frames become immutable after publication. cv::Mat reference counting keeps the pixels
// alive across capture, detection and preview threads without cloning on each snapshot.
class Camera {
  public:
    explicit Camera(CameraConfig config = {});
    ~Camera();
    void start();
    void stop();
    bool active() const;
    Frame snapshot() const;
    Frame wait_next(uint64_t sequence, std::chrono::milliseconds timeout);
    Json info() const;

  private:
    void capture();
    CameraConfig config_;
    mutable std::mutex mutex_;
    std::mutex lifecycle_;
    std::condition_variable changed_;
    std::thread thread_;
    std::atomic<bool> stop_{true};
    Frame latest_;
    std::string error_;
};
} // namespace vision

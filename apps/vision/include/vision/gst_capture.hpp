#pragma once
#include "vision/camera.hpp"
#include <memory>

namespace vision {
// Native appsink implementation; independent of OpenCV's optional GStreamer backend.
class GstCapture {
  public:
    explicit GstCapture(const CameraConfig& config);
    ~GstCapture();
    Frame next(std::chrono::milliseconds timeout);

  private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace vision

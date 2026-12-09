#pragma once
#include "vision/common.hpp"

namespace vision {
// Backend choice is explicit: a failed CSI sensor never silently falls back to USB.
struct CameraConfig {
    std::string backend = "usb";
    std::string device = "/dev/video0";
    std::string fourcc = "MJPG";
    int sensor_id = 0;
    int sensor_mode = -1;
    int capture_width = 640;
    int capture_height = 480;
    int output_width = 640;
    int output_height = 480;
    int fps = 30;
    int flip_method = 0;

    static CameraConfig load(const fs::path& path, bool required = false);
    void validate() const;
    Json describe() const;
    std::string gstreamer_pipeline() const;
};
} // namespace vision

#include "vision/camera_config.hpp"
#include <stdexcept>

namespace vision {
CameraConfig CameraConfig::load(const fs::path& path, bool required) {
    CameraConfig config;
    if (!fs::exists(path)) {
        if (required)
            throw std::runtime_error("Camera configuration missing: " + path.string());
        return config;
    }
    const auto data = Json::parse(read_file(path));
    if (!data.is_object())
        throw std::runtime_error("Camera configuration must be an object");
    for (const auto& [key, value] : data.items()) {
        if (key == "backend")
            config.backend = value.get<std::string>();
        else if (key == "device")
            config.device = value.get<std::string>();
        else if (key == "fourcc")
            config.fourcc = value.get<std::string>();
        else if (key == "sensor_id")
            config.sensor_id = value.get<int>();
        else if (key == "sensor_mode")
            config.sensor_mode = value.get<int>();
        else if (key == "capture_width")
            config.capture_width = value.get<int>();
        else if (key == "capture_height")
            config.capture_height = value.get<int>();
        else if (key == "output_width")
            config.output_width = value.get<int>();
        else if (key == "output_height")
            config.output_height = value.get<int>();
        else if (key == "fps")
            config.fps = value.get<int>();
        else if (key == "flip_method")
            config.flip_method = value.get<int>();
        else
            throw std::runtime_error("Unknown camera option: " + key);
    }
    config.validate();
    return config;
}
void CameraConfig::validate() const {
    if (backend != "usb" && backend != "v4l2" && backend != "csi" && backend != "test")
        throw std::runtime_error("Camera backend must be usb, v4l2, csi or test");
    if (fps < 1 || fps > 120 || capture_width < 16 || capture_height < 16 || capture_width > 8192 ||
        capture_height > 8192 || output_width < 16 || output_height < 16 || output_width > 1920 ||
        output_height > 1080)
        throw std::runtime_error("Camera dimensions or FPS exceed supported limits");
    if (sensor_id < 0 || sensor_id > 255 || sensor_mode < -1 || sensor_mode > 255 ||
        flip_method < 0 || flip_method > 7 || fourcc.size() != 4)
        throw std::runtime_error("Invalid sensor, orientation or FourCC configuration");
    if ((backend == "usb" || backend == "v4l2") && device.rfind("/dev/", 0) != 0)
        throw std::runtime_error("V4L2 capture requires a /dev/ video device");
}
Json CameraConfig::describe() const {
    return {{"backend", backend},
            {"device", device},
            {"sensor_id", sensor_id},
            {"sensor_mode", sensor_mode},
            {"capture_width", capture_width},
            {"capture_height", capture_height},
            {"output_width", output_width},
            {"output_height", output_height},
            {"fps", fps},
            {"flip_method", flip_method}};
}
std::string CameraConfig::gstreamer_pipeline() const {
    validate();
    std::string pipeline;
    if (backend == "csi") {
        // Argus drives the Bayer sensor + ISP. NVMM stays in the NVIDIA path until
        // nvvidconv scales/converts to CPU-visible BGRx for the existing BGR pipeline.
        pipeline = "nvarguscamerasrc sensor-id=" + std::to_string(sensor_id);
        if (sensor_mode >= 0)
            pipeline += " sensor-mode=" + std::to_string(sensor_mode);
        pipeline +=
            " ! video/x-raw(memory:NVMM),format=NV12,width=" + std::to_string(capture_width) +
            ",height=" + std::to_string(capture_height) + ",framerate=" + std::to_string(fps) +
            "/1 ! nvvidconv flip-method=" + std::to_string(flip_method) +
            " ! video/x-raw,format=BGRx,width=" + std::to_string(output_width) +
            ",height=" + std::to_string(output_height) + " ! videoconvert";
    } else if (backend == "test") {
        pipeline = "videotestsrc is-live=true pattern=smpte";
    } else {
        throw std::runtime_error("USB uses the V4L2 backend, not this GStreamer pipeline");
    }
    // A single pending frame bounds latency. Never accept arbitrary pipeline text from HTTP.
    return pipeline + " ! video/x-raw,format=BGR,width=" + std::to_string(output_width) +
           ",height=" + std::to_string(output_height) + ",framerate=" + std::to_string(fps) +
           "/1 ! appsink name=framesink max-buffers=1 drop=true sync=false";
}
} // namespace vision

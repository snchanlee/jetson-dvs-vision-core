#include "vision/camera.hpp"
#include "vision/gst_capture.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <stdexcept>

namespace vision {
Camera::Camera(CameraConfig config) : config_(std::move(config)) {
    config_.validate();
}
Camera::~Camera() {
    stop();
}
void Camera::start() {
    std::lock_guard lifecycle(lifecycle_);
    if (thread_.joinable() && !stop_)
        return;
    if (thread_.joinable())
        thread_.join();
    {
        std::lock_guard lock(mutex_);
        error_.clear();
        latest_ = {};
    }
    stop_ = false;
    thread_ = std::thread(&Camera::capture, this);
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, std::chrono::seconds(12),
                      [this] { return latest_.sequence != 0 || !error_.empty(); });
    if (!error_.empty() || !latest_.sequence) {
        auto message = error_.empty() ? "카메라 응답 시간이 초과되었습니다." : error_;
        stop_ = true;
        lock.unlock();
        changed_.notify_all();
        if (thread_.joinable())
            thread_.join();
        throw std::runtime_error(message);
    }
}
void Camera::stop() {
    std::lock_guard lifecycle(lifecycle_);
    stop_ = true;
    changed_.notify_all();
    if (thread_.joinable())
        thread_.join();
    std::lock_guard lock(mutex_);
    latest_ = {};
}
bool Camera::active() const {
    std::lock_guard lock(mutex_);
    return !stop_ && !latest_.bgr.empty();
}
Frame Camera::snapshot() const {
    std::lock_guard lock(mutex_);
    if (latest_.bgr.empty())
        throw std::runtime_error("먼저 카메라를 시작해 주세요.");
    if (unix_seconds() - latest_.timestamp > 3)
        throw std::runtime_error("카메라 영상이 멈췄습니다. 카메라를 다시 시작해 주세요.");
    return latest_;
}
Frame Camera::wait_next(uint64_t sequence, std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    changed_.wait_for(lock, timeout, [&] { return stop_ || latest_.sequence != sequence; });
    return stop_ ? Frame{} : latest_;
}
Json Camera::info() const {
    std::lock_guard lock(mutex_);
    auto data = config_.describe();
    data["width"] = latest_.bgr.empty() ? config_.output_width : latest_.bgr.cols;
    data["height"] = latest_.bgr.empty() ? config_.output_height : latest_.bgr.rows;
    data["error"] = error_;
    return data;
}
void Camera::capture() {
    try {
        cv::VideoCapture capture;
        std::unique_ptr<GstCapture> gst;
        if (config_.backend == "usb" || config_.backend == "v4l2") {
            capture.open(config_.device, cv::CAP_V4L2);
            const auto& code = config_.fourcc;
            capture.set(cv::CAP_PROP_FOURCC,
                        cv::VideoWriter::fourcc(code[0], code[1], code[2], code[3]));
            capture.set(cv::CAP_PROP_FRAME_WIDTH, config_.capture_width);
            capture.set(cv::CAP_PROP_FRAME_HEIGHT, config_.capture_height);
            capture.set(cv::CAP_PROP_FPS, config_.fps);
            capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
            if (!capture.isOpened())
                throw std::runtime_error("웹캠을 열 수 없습니다.");
        } else {
            gst = std::make_unique<GstCapture>(config_);
        }
        uint64_t sequence = 0;
        while (!stop_) {
            Frame frame;
            if (gst) {
                frame = gst->next(std::chrono::milliseconds(250));
                if (frame.bgr.empty())
                    continue;
            } else {
                // Fresh storage per USB frame: never overwrite pixels already published.
                if (!capture.read(frame.bgr))
                    throw std::runtime_error("웹캠 프레임을 읽지 못했습니다.");
                if (frame.bgr.cols != config_.output_width ||
                    frame.bgr.rows != config_.output_height) {
                    cv::Mat resized;
                    cv::resize(frame.bgr, resized, {config_.output_width, config_.output_height});
                    frame.bgr = std::move(resized);
                }
                frame.timestamp = unix_seconds();
            }
            if (frame.bgr.type() != CV_8UC3)
                throw std::runtime_error("Camera must output 8-bit BGR. Raw Bayer sensors require "
                                         "the CSI/Argus ISP path.");
            frame.sequence = ++sequence;
            {
                std::lock_guard lock(mutex_);
                latest_ = std::move(frame);
            }
            changed_.notify_all();
        }
    } catch (const std::exception& error) {
        std::lock_guard lock(mutex_);
        error_ = error.what();
    }
    stop_ = true;
    changed_.notify_all();
}
} // namespace vision

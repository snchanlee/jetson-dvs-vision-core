#include "vision/pipeline.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <map>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace vision {
Pipeline::Pipeline(fs::path root, std::atomic<bool>& describing, CameraConfig camera)
    : root_(std::move(root)), describing_(describing), camera_(std::move(camera)) {}
Pipeline::~Pipeline() {
    stop();
}

void Pipeline::start() {
    std::lock_guard lifecycle(lifecycle_);
    if (!stop_)
        return;
    camera_.start();
    {
        std::lock_guard lock(state_mutex_);
        error_.clear();
    }
    stop_ = false;
    detection_thread_ = std::thread(&Pipeline::detect_frames, this);
    preview_thread_ = std::thread(&Pipeline::encode_preview, this);
}
void Pipeline::stop() {
    std::lock_guard lifecycle(lifecycle_);
    stop_ = true;
    camera_.stop();
    preview_changed_.notify_all();
    if (detection_thread_.joinable())
        detection_thread_.join();
    if (preview_thread_.joinable())
        preview_thread_.join();
    {
        std::lock_guard lock(state_mutex_);
        ready_ = false;
        detections_.clear();
        statistics_ = Json::object();
    }
    {
        std::lock_guard lock(preview_mutex_);
        preview_ = {};
    }
}
void Pipeline::set_confidence(float value) {
    if (!std::isfinite(value))
        throw std::runtime_error("Confidence must be finite");
    confidence_ = std::clamp(value, 0.15f, 0.9f);
}
void Pipeline::add_event(const std::string& text, const char* kind, double now) {
    events_.push_front({{"time", now}, {"text", text}, {"kind", kind}});
    if (events_.size() > 60)
        events_.pop_back();
}
Json Pipeline::state() const {
    std::lock_guard lock(state_mutex_);
    Json objects = Json::array();
    for (const auto& detection : detections_) {
        const auto& name = class_names().at(detection.label);
        objects.push_back({{"box", {detection.x1, detection.y1, detection.x2, detection.y2}},
                           {"confidence", detection.score},
                           {"class_id", detection.label},
                           {"name", name},
                           {"label", korean_label(name)}});
    }
    return {{"detector_ready", ready_},
            {"detector_error", error_},
            {"detections", objects},
            {"statistics", statistics_},
            {"events", events_},
            {"scene_version", scene_version_},
            {"confidence", confidence_.load()},
            {"frame_time", last_detection_}};
}
void Pipeline::detect_frames() {
    try {
        if (std::getenv("VISION_CAMERA_ONLY")) {
            std::lock_guard lock(state_mutex_);
            ready_ = false;
            error_.clear();
            detections_.clear();
            return;
        }
        // Optional external detector lets one inference process serve the camera
        // UI without loading a second YOLO and CUDA context in this process.
        if (const char* path = std::getenv("VISION_EXTERNAL_DETECTIONS")) {
            while (!stop_) {
                try {
                    std::ifstream file(path);
                    Json data = Json::parse(file);
                    const double now = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
                    if (data.value("state", "") != "running" ||
                        now - data.value("monotonic", 0.0) > 1.0 ||
                        now < data.value("monotonic", 0.0))
                        throw std::runtime_error("External detector is stale");
                    std::vector<Detection> fresh;
                    for (const auto& item : data.at("latest").at("detections")) {
                        const int label = item.at("label").get<int>();
                        const auto& box = item.at("box");
                        if (label < 0 || label >= int(class_names().size()) || box.size() != 4)
                            continue;
                        fresh.push_back({box.at(0).get<float>(), box.at(1).get<float>(),
                                         box.at(2).get<float>(), box.at(3).get<float>(),
                                         item.at("score").get<float>(), label});
                    }
                    std::lock_guard lock(state_mutex_);
                    detections_ = std::move(fresh);
                    ready_ = true;
                    error_.clear();
                    last_detection_ = unix_seconds();
                    statistics_["external_mode"] = data["latest"].value("mode", "unknown");
                    statistics_["native_total_ms"] = data["latest"].value("wall_ms", 0.0);
                } catch (const std::exception&) {
                    std::lock_guard lock(state_mutex_);
                    ready_ = false;
                    error_ = "External detector unavailable or stale";
                    detections_.clear();
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return;
        }
        char error[2048] = {};
        auto path = (root_ / "models/yolo26s-fp16.engine").string();
        std::unique_ptr<void, decltype(&vision_destroy)> detector(
            vision_create(path.c_str(), error, sizeof(error)), vision_destroy);
        if (!detector)
            throw std::runtime_error(error);
        {
            std::lock_guard lock(state_mutex_);
            ready_ = true;
            ++scene_version_;
        }
        uint64_t sequence = 0;
        cv::Mat previous;
        std::map<std::string, int> stable, candidate;
        int candidate_frames = 0;
        double last_scene_event = 0, previous_detection = 0, fps = 0;
        while (!stop_) {
            auto frame = camera_.wait_next(sequence, std::chrono::milliseconds(200));
            if (!frame.sequence || frame.sequence == sequence)
                continue;
            sequence = frame.sequence;
            auto begin = Clock::now();
            Detection output[300];
            float timings[3] = {};
            int count = vision_detect(detector.get(), frame.bgr.data, frame.bgr.cols,
                                      frame.bgr.rows, int(frame.bgr.step), confidence_, output, 300,
                                      timings, 1, error, sizeof(error));
            if (count < 0)
                throw std::runtime_error(error);
            std::map<std::string, int> counts;
            for (int i = 0; i < count; ++i)
                ++counts[class_names().at(output[i].label)];
            if (candidate == counts)
                ++candidate_frames;
            else {
                candidate = counts;
                candidate_frames = 1;
            }
            cv::Mat gray, small;
            cv::cvtColor(frame.bgr, gray, cv::COLOR_BGR2GRAY);
            cv::resize(gray, small, {64, 48});
            double change = 0;
            if (!previous.empty()) {
                cv::Mat difference;
                cv::absdiff(small, previous, difference);
                change = cv::mean(difference)[0];
            }
            previous = small;
            const double now = unix_seconds();
            const double instant =
                previous_detection ? std::min(60.0, 1 / (now - previous_detection)) : 15;
            fps = fps == 0 ? instant : 0.8 * fps + 0.2 * instant;
            previous_detection = now;
            {
                std::lock_guard lock(state_mutex_);
                if (candidate_frames == 3 && stable != counts) {
                    stable = counts;
                    std::string summary;
                    for (const auto& [name, total] : counts) {
                        if (!summary.empty())
                            summary += " · ";
                        summary += korean_label(name) + " " + std::to_string(total);
                    }
                    add_event(summary.empty() ? "탐지된 객체 없음" : summary, "objects", now);
                    if (now - last_scene_event > 2) {
                        ++scene_version_;
                        last_scene_event = now;
                    }
                }
                if (change > 6 && now - last_scene_event > 3) {
                    ++scene_version_;
                    last_scene_event = now;
                    add_event("카메라 장면이 바뀌었습니다", "scene", now);
                }
                detections_.assign(output, output + count);
                last_detection_ = now;
                statistics_["preprocess_ms"] = timings[0];
                statistics_["inference_ms"] = timings[1];
                statistics_["native_total_ms"] = timings[2];
                statistics_["capacity_fps"] = 1000 / std::max(elapsed_ms(begin), 0.001);
                statistics_["fps"] = fps;
                statistics_["scene_change"] = change;
            }
            // Leave GPU time for the VLM. No queue: the next iteration takes the newest frame.
            auto interval = std::chrono::duration<double>(describing_ ? 0.1 : 1.0 / 30);
            std::this_thread::sleep_until(begin + interval);
        }
    } catch (const std::exception& error) {
        std::lock_guard lock(state_mutex_);
        error_ = error.what();
        ready_ = false;
    }
}

void Pipeline::encode_preview() {
    uint64_t sequence = 0;
    try {
        while (!stop_) {
            auto frame = camera_.wait_next(sequence, std::chrono::milliseconds(200));
            if (!frame.sequence || frame.sequence == sequence)
                continue;
            sequence = frame.sequence;
            auto begin = Clock::now();
            std::vector<Detection> detections;
            {
                std::lock_guard lock(state_mutex_);
                if (unix_seconds() - last_detection_ < 1)
                    detections = detections_;
            }
            cv::Mat overlay = frame.bgr.clone(); // Only the preview may modify pixels.
            for (const auto& detection : detections) {
                cv::Scalar color =
                    detection.label == 0 ? cv::Scalar(100, 190, 255) : cv::Scalar(130, 225, 170);
                cv::rectangle(overlay, {int(detection.x1), int(detection.y1)},
                              {int(detection.x2), int(detection.y2)}, color, 2);
                auto text = class_names()[detection.label] + " " +
                            std::to_string(int(std::round(detection.score * 100))) + "%";
                int baseline = 0;
                auto size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.45, 1, &baseline);
                int x = int(detection.x1), y = std::max(size.height + 5, int(detection.y1));
                cv::rectangle(overlay, {x, y - size.height - 5}, {x + size.width + 6, y + 1},
                              {18, 31, 29}, -1);
                cv::putText(overlay, text, {x + 3, y - 3}, cv::FONT_HERSHEY_SIMPLEX, 0.45, color, 1,
                            cv::LINE_AA);
            }
            auto jpeg = std::make_shared<std::vector<unsigned char>>();
            if (!cv::imencode(".jpg", overlay, *jpeg, {cv::IMWRITE_JPEG_QUALITY, 82}))
                throw std::runtime_error("Preview JPEG encoding failed");
            {
                std::lock_guard lock(state_mutex_);
                statistics_["jpeg_encode_ms"] = elapsed_ms(begin);
            }
            {
                std::lock_guard lock(preview_mutex_);
                preview_ = {jpeg, sequence};
            }
            preview_changed_.notify_all();
        }
    } catch (const std::exception& error) {
        std::lock_guard lock(state_mutex_);
        error_ = error.what();
    }
}
Preview Pipeline::preview(uint64_t after) {
    std::unique_lock lock(preview_mutex_);
    preview_changed_.wait_for(lock, std::chrono::seconds(2), [&] {
        return stop_ || (preview_.jpeg && preview_.sequence != after);
    });
    return stop_ ? Preview{} : preview_;
}
} // namespace vision

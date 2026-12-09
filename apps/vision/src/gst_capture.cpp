#include "vision/gst_capture.hpp"
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <mutex>
#include <stdexcept>

namespace vision {
namespace {
struct MappedSample {
    GstSample* sample;
    GstVideoFrame video{};
    bool mapped = false;
    explicit MappedSample(GstSample* input) : sample(input) {
        GstVideoInfo info;
        gst_video_info_init(&info);
        if (!gst_video_info_from_caps(&info, gst_sample_get_caps(sample)) ||
            GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_BGR)
            throw std::runtime_error("appsink did not negotiate BGR video");
        mapped = gst_video_frame_map(&video, &info, gst_sample_get_buffer(sample), GST_MAP_READ);
        if (!mapped)
            throw std::runtime_error("Cannot map appsink video frame");
    }
    ~MappedSample() {
        if (mapped)
            gst_video_frame_unmap(&video);
        gst_sample_unref(sample);
    }
};
} // namespace
class GstCapture::Impl {
  public:
    GstElement* pipeline = nullptr;
    GstElement* sink = nullptr;
    GstBus* bus = nullptr;
    explicit Impl(const CameraConfig& config) {
        static std::once_flag initialized;
        std::call_once(initialized, [] { gst_init(nullptr, nullptr); });
        try {
            GError* error = nullptr;
            const auto description = config.gstreamer_pipeline();
            pipeline = gst_parse_launch(description.c_str(), &error);
            if (error) {
                std::string message = error->message;
                g_error_free(error);
                throw std::runtime_error("GStreamer pipeline: " + message);
            }
            if (!pipeline)
                throw std::runtime_error("Cannot construct camera pipeline");
            sink = gst_bin_get_by_name(GST_BIN(pipeline), "framesink");
            if (!sink || !GST_IS_APP_SINK(sink))
                throw std::runtime_error("Camera appsink missing");
            bus = gst_element_get_bus(pipeline);
            if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
                check_bus();
                throw std::runtime_error("Cannot start camera pipeline");
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() {
        release();
    }
    void release() noexcept {
        if (pipeline)
            gst_element_set_state(pipeline, GST_STATE_NULL);
        if (bus)
            gst_object_unref(bus);
        if (sink)
            gst_object_unref(sink);
        if (pipeline)
            gst_object_unref(pipeline);
    }
    void check_bus() {
        auto message =
            gst_bus_pop_filtered(bus, GstMessageType(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
        if (!message)
            return;
        std::string text = "Camera stream ended";
        if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
            GError* error = nullptr;
            gchar* debug = nullptr;
            gst_message_parse_error(message, &error, &debug);
            text = error ? error->message : "Unknown camera pipeline error";
            if (error)
                g_error_free(error);
            if (debug)
                g_free(debug);
        }
        gst_message_unref(message);
        throw std::runtime_error(text);
    }
};
GstCapture::GstCapture(const CameraConfig& config) : impl_(std::make_unique<Impl>(config)) {}
GstCapture::~GstCapture() = default;
Frame GstCapture::next(std::chrono::milliseconds timeout) {
    impl_->check_bus();
    auto sample =
        gst_app_sink_try_pull_sample(GST_APP_SINK(impl_->sink), timeout.count() * GST_MSECOND);
    if (!sample) {
        impl_->check_bus();
        return {};
    }
    std::shared_ptr<MappedSample> owner;
    try {
        owner = std::make_shared<MappedSample>(sample);
    } catch (...) {
        gst_sample_unref(sample);
        throw;
    }
    const auto& video = owner->video;
    Frame frame;
    frame.bgr =
        cv::Mat(GST_VIDEO_FRAME_HEIGHT(&video), GST_VIDEO_FRAME_WIDTH(&video), CV_8UC3,
                GST_VIDEO_FRAME_PLANE_DATA(&video, 0), GST_VIDEO_FRAME_PLANE_STRIDE(&video, 0));
    frame.timestamp = unix_seconds();
    // Keep both GstSample and its read mapping alive until every consumer releases Frame.
    // No extra appsink->cv::Mat pixel copy; NVMM->system BGR conversion still exists upstream.
    frame.storage = std::move(owner);
    return frame;
}
} // namespace vision

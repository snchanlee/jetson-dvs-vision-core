#include "vision/sparse_image.hpp"
#include "vision/model_client.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class Function> void must_throw(Function function) {
    bool threw = false;
    try {
        function();
    } catch (const std::exception&) {
        threw = true;
    }
    require(threw, "Expected invalid input to fail");
}
} // namespace
int main() {
    try {
        using namespace vision;
        CameraConfig csi;
        csi.backend = "csi";
        csi.capture_width = 1920;
        csi.capture_height = 1080;
        csi.output_width = 640;
        csi.output_height = 360;
        auto pipeline = csi.gstreamer_pipeline();
        require(pipeline.find("nvarguscamerasrc sensor-id=0") != std::string::npos,
                "CSI pipeline missing Argus source");
        require(pipeline.find("max-buffers=1 drop=true") != std::string::npos,
                "Camera pipeline must bound queued frames");
        csi.sensor_id = -1;
        must_throw([&] { csi.validate(); });
        csi.sensor_id = 0;
        csi.output_width = 4096;
        must_throw([&] { csi.validate(); });
        must_throw([&] { CameraConfig::load("/tmp/no-such-vision-camera.json", true); });
        require(base64(reinterpret_cast<const unsigned char*>("f"), 1) == "Zg==",
                "Base64 padding 2");
        require(base64(reinterpret_cast<const unsigned char*>("fo"), 2) == "Zm8=",
                "Base64 padding 1");
        require(base64(reinterpret_cast<const unsigned char*>("foo"), 3) == "Zm9v",
                "Base64 full block");
        // Include every tail size, unaligned input and all possible byte values.
        std::vector<unsigned char> binary(260);
        for (size_t i = 0; i < binary.size(); ++i) binary[i] = static_cast<unsigned char>(i * 71);
        for (size_t n = 0; n < binary.size(); ++n) {
            auto expected = base64(binary.data() + 1, n);
            std::string encoded(expected.size(), '?');
            vision_base64_neon(binary.data() + 1, n, encoded.data());
            require(encoded == expected, "NEON encoding changed the payload");
        }
        Json received;
        SseParser parser([&](const Json& chunk) {
            received = chunk;
            return true;
        });
        std::string wire =
            "data: {\"choices\":[{\"delta\":{\"content\":\"안녕하세요\"}}]}\r\n\r\ndata: [DONE]\n";
        for (char byte : wire)
            require(parser.feed(&byte, 1), "Fragmented SSE rejected");
        require(received["choices"][0]["delta"]["content"] == "안녕하세요",
                "UTF-8 fragments corrupted");
        SseParser cancelled([](const Json&) { return false; });
        require(!cancelled.feed("data: {}\n", 9), "Cancellation ignored");
        SseParser broken([](const Json&) { return true; });
        must_throw([&] { broken.feed("data: invalid\n", 14); });
        ModelClient model("/tmp/no-vision-flags");
        cv::Mat camera_image = cv::Mat::zeros(480, 640, CV_8UC3);
        auto patch = prepare_sparse_image(camera_image, {0.25,0.25,0.75,0.75}, 320);
        require(patch.source_region == cv::Rect(160,120,320,240) &&
                patch.pixels.data == camera_image.ptr(120) + 160*3, "Patch mapping or shared storage changed");
        auto overview = prepare_sparse_image(camera_image, nullptr, 320);
        auto matched = prepare_sparse_image(camera_image, {0.25,0.25,0.75,0.75}, 320, SamplingScale::full_frame);
        require(matched.pixels.size() == cv::Size(160,120) && matched.source_region == patch.source_region,
                "Matched-density crop must keep the full-frame pixel scale");
        require(overview.source_region == cv::Rect(0,0,640,480) &&
                overview.pixels.size() == cv::Size(320,240), "Full-view fallback changed");
        Frame frame{cv::Mat(48, 64, CV_8UC3, cv::Scalar(12, 34, 56)), 1, unix_seconds()};
        auto payload = model.prepare(frame, {{"max_tokens", 999}});
        require(payload["max_tokens"] == 256, "Output cap changed");
        require(payload["cache_prompt"] == false, "Prompt cache protection changed");
        require(payload["messages"][0]["content"][0]["image_url"]["url"].get<std::string>().rfind(
                    "data:image/jpeg;base64,", 0) == 0,
                "Image payload missing");
        must_throw([&] { model.prepare(frame, {{"roi", {0.5, 0.5, 0.1, 0.1}}}); });
        must_throw([&] { model.prepare(frame, {{"roi", {0, 0, 0.01, 0.01}}}); });
        must_throw([&] { model.prepare(frame, {{"roi", {0, 1}}}); });
        must_throw([&] { model.prepare(frame, {{"overview_long_edge", 128}}); });
        model.prepare(frame, {{"roi", {-1, -1, 2, 2}}}); // Full-image clamping remains valid.
        std::cout << "PASS: fragmented UTF-8 SSE, cancellation, base64, ROI and memory-related "
                     "request limits\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}

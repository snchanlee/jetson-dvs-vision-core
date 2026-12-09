#include "vision/image_transport.hpp"
#include "vision/common.hpp"
#include <iostream>
#include <cstdlib>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
#include <string_view>

namespace vision {
ImageEncoder configured_encoder() {
    const char* value = std::getenv("VISION_IMAGE_ENCODER");
    if (!value || std::string_view(value) == "auto") return ImageEncoder::automatic;
    if (std::string_view(value) == "neon") return ImageEncoder::neon;
    if (std::string_view(value) == "reference") return ImageEncoder::reference;
    if (std::string_view(value) == "cuda") return ImageEncoder::cuda;
    throw std::runtime_error("Unknown VISION_IMAGE_ENCODER");
}

std::string ImageTransport::image_url(const cv::Mat& bgr, ImageEncoder encoder) {
    if (bgr.empty() || bgr.type() != CV_8UC3) throw std::runtime_error("Expected BGR8 frame");
    std::vector<unsigned char> jpeg;
    if (encoder == ImageEncoder::cuda) {
        cuda_jpeg(bgr.data, bgr.step, bgr.cols, bgr.rows, jpeg);
    } else if (encoder == ImageEncoder::automatic && !cpu_fallback_) {
        try {
            cuda_jpeg(bgr.data, bgr.step, bgr.cols, bgr.rows, jpeg);
        } catch (const std::exception& error) {
            cpu_fallback_ = true;
            jpeg.clear();
            std::cerr << "Using CPU image encoding: " << error.what() << '\n';
        }
    }
    const bool gpu_encoded = !jpeg.empty();
    if (!gpu_encoded && !cv::imencode(".jpg", bgr, jpeg, {cv::IMWRITE_JPEG_QUALITY, 88})) {
        throw std::runtime_error("VLM JPEG encoding failed");
    }
    std::string url = "data:image/jpeg;base64,";
    if (encoder == ImageEncoder::reference) {
        last_encoder_ = "reference";
        return url + base64(jpeg.data(), jpeg.size());
    }
    last_encoder_ = gpu_encoded ? "cuda+neon" : "neon";
    const size_t prefix = url.size();
    url.resize(prefix + 4 * ((jpeg.size() + 2) / 3));
    vision_base64_neon(jpeg.data(), jpeg.size(), url.data() + prefix);
    return url;
}
} // namespace vision

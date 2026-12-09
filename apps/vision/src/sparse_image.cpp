#include "vision/sparse_image.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/imgproc.hpp>

namespace vision {
SparseImage prepare_sparse_image(const cv::Mat& bgr, const Json& roi, int limit, SamplingScale sampling) {
    cv::Mat image = bgr;
    cv::Rect source(0, 0, bgr.cols, bgr.rows);
    if (!roi.is_null()) {
        if (!roi.is_array() || roi.size() != 4)
            throw std::runtime_error("선택 영역 형식이 올바르지 않습니다.");
        int pixels[4];
        for (int i = 0; i < 4; ++i) {
            double value = roi[i].get<double>();
            if (!std::isfinite(value))
                throw std::runtime_error("선택 영역 좌표가 올바르지 않습니다.");
            pixels[i] = int(std::clamp(value, 0.0, 1.0) * (i % 2 == 0 ? image.cols : image.rows));
        }
        if (pixels[2] - pixels[0] < 16 || pixels[3] - pixels[1] < 16)
            throw std::runtime_error("선택 영역을 조금 더 크게 지정해 주세요.");
        source = cv::Rect(pixels[0], pixels[1], pixels[2] - pixels[0], pixels[3] - pixels[1]);
        image = bgr(source);
    }
    // Keep the full field of view when the selector falls back. Only the
    // overview request opts into downsampling; detailed queries use native pixels.
    const auto& reference = sampling == SamplingScale::full_frame ? bgr : image;
    const int long_edge = std::max(reference.cols, reference.rows);
    if (limit != 0 && limit < 256) throw std::runtime_error("Invalid overview size");
    if (limit > 0 && long_edge > limit) {
        const double scale = static_cast<double>(limit) / long_edge;
        const cv::Size dimensions(std::max(1, cvRound(image.cols * scale)),
                                  std::max(1, cvRound(image.rows * scale)));
        cv::Mat overview;
        cv::resize(image, overview, dimensions, 0, 0, cv::INTER_AREA);
        image = std::move(overview);
    }
    return {image, source};
}
} // namespace vision

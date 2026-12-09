#pragma once
#include "vision/common.hpp"
#include <opencv2/core.hpp>

namespace vision {
struct SparseImage {
    cv::Mat pixels;
    cv::Rect source_region; // Original-frame coordinates, before any resize.
};

// Normalized [left, top, right, bottom], or null for full-frame fallback.
// Pixels share the input allocation when no downsampling is required.
enum class SamplingScale { region, full_frame };
SparseImage prepare_sparse_image(const cv::Mat& bgr, const Json& roi, int long_edge = 0,
                                 SamplingScale scale = SamplingScale::region);
} // namespace vision

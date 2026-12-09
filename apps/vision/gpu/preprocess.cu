#include "preprocess.cuh"

// Each thread owns one output pixel and writes all three RGB planes.
// Round the bilinear result to match OpenCV uint8 interpolation within one level.
__global__ void letterbox_rgb(const unsigned char* input_bgr, float* output_rgb, int source_width,
                              int source_height, int resized_width, int resized_height,
                              int padding_left, int padding_top, int target_size) {
    int pixel_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel_index >= target_size * target_size)
        return;
    int output_x = pixel_index % target_size, output_y = pixel_index / target_size;
    // 1. 여백은 학습/기본 라이브러리와 동일한 114로 채웁니다.
    float blue = 114.f, green = 114.f, red = 114.f;
    if (output_x >= padding_left && output_x < padding_left + resized_width &&
        output_y >= padding_top && output_y < padding_top + resized_height) {
        // 2. 출력 픽셀 중심을 원본 좌표로 되돌려 네 이웃을 보간합니다.
        float source_x = (output_x - padding_left + .5f) * source_width / resized_width - .5f;
        float source_y = (output_y - padding_top + .5f) * source_height / resized_height - .5f;
        int source_x0 = (int)floorf(source_x), source_y0 = (int)floorf(source_y);
        float weight_x = source_x - source_x0, weight_y = source_y - source_y0;
        int clamped_x0 = max(0, min(source_width - 1, source_x0)),
            clamped_x1 = max(0, min(source_width - 1, source_x0 + 1));
        int clamped_y0 = max(0, min(source_height - 1, source_y0)),
            clamped_y1 = max(0, min(source_height - 1, source_y0 + 1));
        float sample_bgr[3];
#pragma unroll
        for (int channel = 0; channel < 3; ++channel) {
            float top_value =
                input_bgr[(clamped_y0 * source_width + clamped_x0) * 3 + channel] * (1 - weight_x) +
                input_bgr[(clamped_y0 * source_width + clamped_x1) * 3 + channel] * weight_x;
            float bottom_value =
                input_bgr[(clamped_y1 * source_width + clamped_x0) * 3 + channel] * (1 - weight_x) +
                input_bgr[(clamped_y1 * source_width + clamped_x1) * 3 + channel] * weight_x;
            sample_bgr[channel] =
                floorf(top_value * (1 - weight_y) + bottom_value * weight_y + .5f);
        }
        blue = sample_bgr[0];
        green = sample_bgr[1];
        red = sample_bgr[2];
    }
    // 3. BGR을 RGB로 바꾸며 HWC uint8 -> CHW float32 정규화를 함께 수행합니다.
    output_rgb[pixel_index] = red / 255.f;
    output_rgb[target_size * target_size + pixel_index] = green / 255.f;
    output_rgb[2 * target_size * target_size + pixel_index] = blue / 255.f;
}

void launch_letterbox_rgb(const unsigned char* input, float* output, int width, int height,
                          int resized_width, int resized_height, int left, int top, int size,
                          cudaStream_t stream) {
    constexpr int threads_per_block = 256;
    const int blocks = (size * size + threads_per_block - 1) / threads_per_block;
    letterbox_rgb<<<blocks, threads_per_block, 0, stream>>>(
        input, output, width, height, resized_width, resized_height, left, top, size);
}

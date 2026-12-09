#pragma once
#include <cuda_runtime.h>

// Input: tightly packed BGR bytes in GPU-visible mapped host memory.
// Output: float32 RGB planes [1, 3, size, size] in device memory.
// The caller owns both buffers and keeps them alive until the stream completes.
void launch_letterbox_rgb(const unsigned char* input, float* output, int width, int height,
                          int resized_width, int resized_height, int left, int top, int size,
                          cudaStream_t stream);

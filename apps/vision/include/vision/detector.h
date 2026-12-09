#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// C ABI: the C++ service calls this directly; Python benchmarks can use the same library.
typedef struct Detection {
    float x1, y1, x2, y2; // Coordinates in the original camera image, not the 640x640 input.
    float score;
    int label; // COCO class index in [0, 79].
} Detection;

enum VisionTimingIndex { VISION_PREPROCESS_MS = 0, VISION_INFERENCE_MS = 1, VISION_TOTAL_MS = 2 };

void* vision_create(const char* engine_path, char* error, int error_size);
int vision_detect(void* handle, const unsigned char* bgr, int width, int height, int stride,
                  float confidence, Detection* output, int capacity, float timings_ms[3],
                  int use_graph, char* error, int error_size);
int vision_preprocess_copy(void* handle, float* output);
void vision_destroy(void* handle);

#ifdef __cplusplus
}
#endif

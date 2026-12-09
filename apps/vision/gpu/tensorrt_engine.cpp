#include "preprocess.cuh"
#include "vision/detector.h"
#include <NvInfer.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check_impl(cudaError_t e, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error("CUDA line " + std::to_string(line) + ": " +
                                 cudaGetErrorString(e));
}
#define check(e) check_impl((e), __LINE__)
class Logger : public nvinfer1::ILogger {
  public:
    std::string last;
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kERROR)
            last = msg;
    }
};

class Engine {
  public:
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;
    cudaEvent_t begin = nullptr, pre = nullptr, end = nullptr;
    // Captured graph holds buffer addresses: buffers must not move until destruction.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    // 소유권: raw/output은 pinned host 할당이며 cudaFreeHost로 해제합니다.
    // mapped_*는 같은 메모리의 GPU 주소이므로 따로 해제하지 않습니다.
    unsigned char* raw = nullptr;        // CPU writes BGR bytes here.
    unsigned char* mapped_raw = nullptr; // CUDA reads the same bytes through this alias.
    float* input = nullptr;              // Device-owned RGB/CHW tensor: cudaFree.
    float* output = nullptr;             // CPU reads detections after stream synchronization.
    float* mapped_output = nullptr;      // TensorRT writes through this GPU alias.
    std::string input_name, output_name;
    int size = 640, rows = 0, last_w = 0, last_h = 0;
    static constexpr size_t capacity = 1920 * 1080 * 3;

    Engine(const char* path) {
        try {
            check(cudaSetDevice(0));
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file)
                throw std::runtime_error("Cannot open TensorRT engine");
            size_t bytes = file.tellg();
            file.seekg(0);
            std::vector<char> blob(bytes);
            file.read(blob.data(), bytes);
            runtime.reset(nvinfer1::createInferRuntime(logger));
            if (!runtime)
                throw std::runtime_error("Cannot create TensorRT runtime");
            engine.reset(runtime->deserializeCudaEngine(blob.data(), bytes));
            if (!engine)
                throw std::runtime_error("Engine load failed: " + logger.last);
            context.reset(engine->createExecutionContext());
            if (!context)
                throw std::runtime_error("Cannot create inference context");
            for (int i = 0; i < engine->getNbIOTensors(); ++i) {
                const char* name = engine->getIOTensorName(i);
                if (engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
                    input_name = name;
                else
                    output_name = name;
            }
            auto in_shape = engine->getTensorShape(input_name.c_str());
            auto out_shape = engine->getTensorShape(output_name.c_str());
            if (in_shape.nbDims != 4 || in_shape.d[0] != 1 || in_shape.d[1] != 3 ||
                in_shape.d[2] != in_shape.d[3])
                throw std::runtime_error("Expected fixed 1x3xSxS input");
            size = in_shape.d[2];
            if (out_shape.nbDims != 3 || out_shape.d[0] != 1 || out_shape.d[2] != 6)
                throw std::runtime_error("Expected end-to-end YOLO output 1xNx6");
            if (engine->getTensorDataType(input_name.c_str()) != nvinfer1::DataType::kFLOAT ||
                engine->getTensorDataType(output_name.c_str()) != nvinfer1::DataType::kFLOAT)
                throw std::runtime_error("Expected float32 I/O bindings");
            rows = out_shape.d[1];
            int least = 0, greatest = 0;
            check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
            check(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, least));
            check(cudaEventCreate(&begin));
            check(cudaEventCreate(&pre));
            check(cudaEventCreate(&end));
            check(cudaHostAlloc((void**)&raw, capacity, cudaHostAllocMapped));
            check(cudaHostGetDevicePointer((void**)&mapped_raw, raw, 0));
            check(cudaMalloc((void**)&input, 3 * size * size * sizeof(float)));
            check(cudaHostAlloc((void**)&output, rows * 6 * sizeof(float), cudaHostAllocMapped));
            check(cudaHostGetDevicePointer((void**)&mapped_output, output, 0));
            if (!context->setTensorAddress(input_name.c_str(), input) ||
                !context->setTensorAddress(output_name.c_str(), mapped_output))
                throw std::runtime_error("Cannot bind engine buffers");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Engine() {
        release();
    }

    // Also called on partial construction failure; every CUDA handle starts null.
    void release() noexcept {
        if (stream)
            cudaStreamSynchronize(stream);
        if (executable)
            cudaGraphExecDestroy(executable);
        if (graph)
            cudaGraphDestroy(graph);
        context.reset();
        engine.reset();
        runtime.reset();
        if (input)
            cudaFree(input);
        if (raw)
            cudaFreeHost(raw);
        if (output)
            cudaFreeHost(output);
        if (begin)
            cudaEventDestroy(begin);
        if (pre)
            cudaEventDestroy(pre);
        if (end)
            cudaEventDestroy(end);
        if (stream)
            cudaStreamDestroy(stream);
    }

    void enqueue(int w, int h, bool capturing = false) {
        float ratio = std::min(float(size) / w, float(size) / h);
        int nw = (int)std::round(w * ratio), nh = (int)std::round(h * ratio);
        int left = (int)std::round((size - nw) * .5f - .1f);
        int top = (int)std::round((size - nh) * .5f - .1f);
        // External event nodes retain timing information when the graph is replayed.
        unsigned int flags = capturing ? cudaEventRecordExternal : cudaEventRecordDefault;
        check(cudaEventRecordWithFlags(begin, stream, flags));
        launch_letterbox_rgb(mapped_raw, input, w, h, nw, nh, left, top, size, stream);
        check(cudaGetLastError());
        check(cudaEventRecordWithFlags(pre, stream, flags));
        if (!context->enqueueV3(stream))
            throw std::runtime_error("TensorRT enqueue failed: " + logger.last);
        check(cudaEventRecordWithFlags(end, stream, flags));
    }

    int detect(const unsigned char* src, int w, int h, int stride, float conf, Detection* dst,
               int max_detections, float* timings, bool use_graph) {
        check(cudaSetDevice(0));
        if (w <= 0 || h <= 0 || stride < w * 3 || size_t(w) * h * 3 > capacity)
            throw std::runtime_error("Invalid camera dimensions");
        auto start = std::chrono::steady_clock::now();
        // One CPU copy remains. Mapped memory removes a separate cudaMemcpy H2D.
        if (stride == w * 3) {
            std::memcpy(raw, src, size_t(w) * h * 3);
        } else {
            for (int y = 0; y < h; ++y)
                std::memcpy(raw + y * w * 3, src + y * stride, w * 3);
        }
        if (use_graph) {
            if (!executable || last_w != w || last_h != h) {
                if (executable) {
                    check(cudaGraphExecDestroy(executable));
                    executable = nullptr;
                }
                if (graph) {
                    check(cudaGraphDestroy(graph));
                    graph = nullptr;
                }
                enqueue(w, h);
                check(cudaStreamSynchronize(stream));
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                enqueue(w, h, true);
                check(cudaStreamEndCapture(stream, &graph));
                check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
                last_w = w;
                last_h = h;
            }
            check(cudaGraphLaunch(executable, stream));
        } else
            enqueue(w, h);
        // The CPU may read mapped_output only after the GPU has finished writing it.
        check(cudaStreamSynchronize(stream));
        check(cudaEventElapsedTime(&timings[0], begin, pre));
        check(cudaEventElapsedTime(&timings[1], pre, end));
        std::vector<Detection> found;
        float ratio = std::min(float(size) / w, float(size) / h);
        int nw = (int)std::round(w * ratio), nh = (int)std::round(h * ratio);
        float left = std::round((size - nw) * .5f - .1f), top = std::round((size - nh) * .5f - .1f);
        for (int i = 0; i < rows; ++i) {
            const float* r = output + i * 6;
            if (!std::isfinite(r[4]) || r[4] < conf || r[5] < 0 || r[5] >= 80)
                continue;
            found.push_back({std::clamp((r[0] - left) / ratio, 0.f, float(w)),
                             std::clamp((r[1] - top) / ratio, 0.f, float(h)),
                             std::clamp((r[2] - left) / ratio, 0.f, float(w)),
                             std::clamp((r[3] - top) / ratio, 0.f, float(h)), r[4], (int)r[5]});
        }
        std::sort(found.begin(), found.end(),
                  [](const Detection& a, const Detection& b) { return a.score > b.score; });
        int count = std::min((int)found.size(), max_detections);
        std::copy_n(found.begin(), count, dst);
        timings[2] =
            std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        return count;
    }
};

extern "C" {
void* vision_create(const char* path, char* error, int error_size) {
    try {
        return new Engine(path);
    } catch (const std::exception& e) {
        std::snprintf(error, error_size, "%s", e.what());
        return nullptr;
    }
}
int vision_detect(void* handle, const unsigned char* src, int w, int h, int stride, float conf,
                  Detection* dst, int max_det, float* timings, int graph, char* error,
                  int error_size) {
    try {
        return ((Engine*)handle)
            ->detect(src, w, h, stride, conf, dst, max_det, timings, graph != 0);
    } catch (const std::exception& e) {
        std::snprintf(error, error_size, "%s", e.what());
        return -1;
    }
}
int vision_preprocess_copy(void* handle, float* dst) {
    auto e = (Engine*)handle;
    return (int)cudaMemcpy(dst, e->input, 3 * e->size * e->size * sizeof(float),
                           cudaMemcpyDeviceToHost);
}
void vision_destroy(void* handle) {
    delete (Engine*)handle;
}
}

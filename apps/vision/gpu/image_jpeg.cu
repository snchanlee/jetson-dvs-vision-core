#include "vision/image_transport.hpp"
#include <cuda_runtime.h>
#include <nvjpeg.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

namespace vision {
namespace {
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void check(nvjpegStatus_t status) {
    if (status != NVJPEG_STATUS_SUCCESS)
        throw std::runtime_error("nvJPEG status " + std::to_string(static_cast<int>(status)));
}

__device__ unsigned char sample(int value) {
    return static_cast<unsigned char>(min(255, max(0, value)));
}

// One thread owns a 2x2 group. Replicate the last column/row for odd-sized crops.
__global__ void bgr_to_yuv420(const unsigned char* bgr, int width, int height,
                              unsigned char* luma, unsigned char* cb, unsigned char* cr) {
    const int cx = blockIdx.x * blockDim.x + threadIdx.x;
    const int cy = blockIdx.y * blockDim.y + threadIdx.y;
    if (2 * cx >= width || 2 * cy >= height) return;
    int red = 0, green = 0, blue = 0;
    for (int dy = 0; dy < 2; dy++) {
        for (int dx = 0; dx < 2; dx++) {
            const int x = min(2 * cx + dx, width - 1);
            const int y = min(2 * cy + dy, height - 1);
            const auto* pixel = bgr + 3 * (y * width + x);
            const int b = pixel[0], g = pixel[1], r = pixel[2];
            if (2 * cx + dx < width && 2 * cy + dy < height)
                luma[y * width + x] = (77 * r + 150 * g + 29 * b + 128) >> 8;
            red += r; green += g; blue += b;
        }
    }
    const int index = cy * ((width + 1) / 2) + cx;
    cb[index] = sample(128 + ((-43 * red - 85 * green + 128 * blue + 512) >> 10));
    cr[index] = sample(128 + ((128 * red - 107 * green - 21 * blue + 512) >> 10));
}

} // namespace

struct ImageTransport::Encoder {
    cudaStream_t stream{};
    nvjpegHandle_t library{};
    nvjpegEncoderState_t state{};
    nvjpegEncoderParams_t params{};
    unsigned char* storage{};
    size_t capacity{};

    void open() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(nvjpegCreateSimple(&library));
        check(nvjpegEncoderStateCreate(library, &state, stream));
        check(nvjpegEncoderParamsCreate(library, &params, stream));
        check(nvjpegEncoderParamsSetQuality(params, 88, stream));
        check(nvjpegEncoderParamsSetSamplingFactors(params, NVJPEG_CSS_420, stream));
    }

    void encode(const unsigned char* source, size_t stride, int width, int height,
                std::vector<unsigned char>& output) {
        const size_t pixels = size_t(width) * height;
        const int chroma_width = (width + 1) / 2, chroma_height = (height + 1) / 2;
        const size_t chroma_size = size_t(chroma_width) * chroma_height;
        const size_t needed = 4 * pixels + 2 * chroma_size;
        if (needed > capacity) {
            unsigned char* next{};
            check(cudaMalloc(&next, needed));
            cudaFree(storage);
            storage = next;
            capacity = needed;
        }
        // Transfer only the selected rectangle, respecting the parent frame's stride.
        check(cudaMemcpy2DAsync(storage, 3 * width, source, stride, 3 * width, height,
                                cudaMemcpyHostToDevice, stream));
        nvjpegImage_t planes{};
        planes.channel[0] = storage + 3 * pixels;
        planes.channel[1] = planes.channel[0] + pixels;
        planes.channel[2] = planes.channel[1] + chroma_size;
        planes.pitch[0] = width;
        planes.pitch[1] = planes.pitch[2] = chroma_width;
        const dim3 block(32, 8);
        const dim3 grid((chroma_width + 31) / 32, (chroma_height + 7) / 8);
        bgr_to_yuv420<<<grid, block, 0, stream>>>(storage, width, height, planes.channel[0],
                                                 planes.channel[1], planes.channel[2]);
        check(cudaGetLastError());
        check(nvjpegEncodeYUV(library, state, params, &planes, NVJPEG_CSS_420, width, height, stream));
        size_t bytes{};
        check(nvjpegEncodeRetrieveBitstream(library, state, nullptr, &bytes, stream));
        check(cudaStreamSynchronize(stream));
        output.resize(bytes);
        check(nvjpegEncodeRetrieveBitstream(library, state, output.data(), &bytes, stream));
        check(cudaStreamSynchronize(stream));
        output.resize(bytes);
    }

    ~Encoder() {
        if (stream) cudaStreamSynchronize(stream);
        if (params) nvjpegEncoderParamsDestroy(params);
        if (state) nvjpegEncoderStateDestroy(state);
        if (library) nvjpegDestroy(library);
        if (storage) cudaFree(storage);
        if (stream) cudaStreamDestroy(stream);
    }
};
ImageTransport::ImageTransport() = default;
ImageTransport::~ImageTransport() = default;

void ImageTransport::cuda_jpeg(const unsigned char* pixels, size_t stride, int width, int height,
               std::vector<unsigned char>& output) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!gpu_) {
        auto next = std::make_unique<Encoder>();
        next->open();
        gpu_ = std::move(next);
    }
    try {
        gpu_->encode(pixels, stride, width, height, output);
    } catch (...) {
        gpu_.reset();
        throw;
    }
}
} // namespace vision

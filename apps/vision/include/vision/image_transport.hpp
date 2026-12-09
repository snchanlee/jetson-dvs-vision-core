#pragma once
#include <cstddef>
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cv { class Mat; }

extern "C" void vision_base64_neon(const unsigned char* input, size_t length, char* output);

namespace vision {
enum class ImageEncoder { reference, neon, cuda, automatic };
class ImageTransport {
  public:
    ImageTransport();
    ~ImageTransport();
    std::string image_url(const cv::Mat& bgr, ImageEncoder encoder);
    const char* last_encoder() const { return last_encoder_.load(); }
    void cuda_jpeg(const unsigned char* pixels, size_t stride, int width, int height,
                   std::vector<unsigned char>& output);
  private:
    struct Encoder;
    std::mutex mutex_;
    std::unique_ptr<Encoder> gpu_;
    std::atomic<bool> cpu_fallback_{false};
    std::atomic<const char*> last_encoder_{"idle"};
};
ImageEncoder configured_encoder();
} // namespace vision

// One-shot DVS preview -> existing TensorRT detector adapter.
// The snapshot is a display accumulation, not an intensity image or raw event stream.
#include "vision/detector.h"
#include <nlohmann/json.hpp>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

constexpr int kWidth = 960, kHeight = 720;
constexpr std::size_t kPixels = kWidth * kHeight, kPacked = kPixels / 4;

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("Usage: dvs-yolo SNAPSHOT ENGINE");
        std::ifstream file(argv[1], std::ios::binary);
        if (!file) throw std::runtime_error("Cannot open snapshot");
        std::vector<std::uint8_t> data((std::istreambuf_iterator<char>(file)), {});
        if (data.size() < 4) throw std::runtime_error("Short snapshot header");
        const auto size = (std::uint32_t(data[0]) << 24) | (std::uint32_t(data[1]) << 16) |
                          (std::uint32_t(data[2]) << 8) | std::uint32_t(data[3]);
        if (size > 65536 || data.size() != 4 + size + kPacked)
            throw std::runtime_error("Invalid snapshot length");
        const auto metadata = nlohmann::json::parse(data.begin() + 4, data.begin() + 4 + size);
        if (!metadata.value("has_frame", false)) throw std::runtime_error("Snapshot has no frame");
        constexpr std::array<std::uint8_t, 4> gray{128, 255, 0, 128};
        std::vector<std::uint8_t> bgr(kPixels * 3);
        const auto* packed = data.data() + 4 + size;
        for (std::size_t i = 0; i < kPixels; ++i) {
            auto value = gray[(packed[i / 4] >> (2 * (i % 4))) & 3];
            bgr[3 * i] = bgr[3 * i + 1] = bgr[3 * i + 2] = value;
        }
        char error[1024]{};
        using Engine = std::unique_ptr<void, decltype(&vision_destroy)>;
        Engine engine(vision_create(argv[2], error, sizeof(error)), vision_destroy);
        if (!engine) throw std::runtime_error(error);
        std::array<Detection, 300> detections{};
        float timings[3]{};
        int count = vision_detect(engine.get(), bgr.data(), kWidth, kHeight, kWidth * 3, 0.35f,
                                  detections.data(), detections.size(), timings, 1, error, sizeof(error));
        if (count < 0) throw std::runtime_error(error);
        nlohmann::json out = {{"source", "dvs_preview"}, {"snapshot_id", metadata.value("snapshot_id", 0)},
                              {"display_timestamp_us", metadata.value("display_timestamp_us", 0ULL)},
                              {"timing_ms", {{"preprocess", timings[0]}, {"inference", timings[1]},
                                             {"total", timings[2]}}}, {"detections", nlohmann::json::array()}};
        for (int i = 0; i < count && i < int(detections.size()); ++i) {
            const auto& d = detections[i];
            out["detections"].push_back({{"box", {d.x1, d.y1, d.x2, d.y2}}, {"score", d.score}, {"label", d.label}});
        }
        std::cout << out.dump() << '\n';
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}

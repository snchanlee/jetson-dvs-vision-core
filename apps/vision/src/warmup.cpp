#include "vision/server.hpp"
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

namespace vision {
int warmup_model(const fs::path& root) {
    ModelClient model(root);
    // Health readiness here must not require model-ready.flag: this command creates it.
    for (int i = 0; i < 180; ++i) {
        try {
            Frame frame;
            frame.bgr = cv::imread((root / "test-frame.jpg").string());
            frame.timestamp = unix_seconds();
            if (frame.bgr.empty())
                throw std::runtime_error("Missing warmup image");
            // The service's encoder is already resident. Keep this temporary
            // startup process off the GPU while the model loads its weights.
            auto payload = model.prepare(frame, {{"max_tokens", 24}}, ImageEncoder::neon);
            payload["temperature"] = 0;
            auto result = model.generate(payload, Clock::now(), frame.timestamp,
                                         [](const Json&) { return true; });
            std::ofstream(root / "warmup.json") << result.dump(2);
            std::ofstream(root / "model-ready.flag") << "ready\n";
            std::cout << "Vision and CUDA graph warmup complete" << std::endl;
            return 0;
        } catch (const std::exception&) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    }
    throw std::runtime_error("Model warmup timed out");
}
} // namespace vision

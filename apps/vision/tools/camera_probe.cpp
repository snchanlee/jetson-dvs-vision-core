#include "vision/camera.hpp"
#include <iostream>

// A hardware-independent reader/lifetime test also used for a real USB/CSI camera.
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Usage: camera-probe CONFIG.json");
        auto config = vision::CameraConfig::load(argv[1], true);
        vision::Camera camera(config);
        vision::Json report = {{"requested", config.describe()}};
        for (int restart = 0; restart < 3; ++restart) {
            camera.start();
            auto frame = camera.snapshot();
            const auto first = frame.bgr.at<cv::Vec3b>(0, 0);
            uint64_t sequence = frame.sequence;
            for (int i = 0; i < 10; ++i) {
                auto next = camera.wait_next(sequence, std::chrono::milliseconds(1500));
                if (next.sequence == sequence || next.bgr.empty())
                    throw std::runtime_error("No fresh frames");
                sequence = next.sequence;
                if (next.bgr.cols != config.output_width || next.bgr.rows != config.output_height)
                    throw std::runtime_error("Unexpected output geometry");
            }
            report["actual"] = camera.info();
            camera.stop();
            // The camera and GstPipeline have stopped. A retained Frame must remain readable.
            if (frame.bgr.at<cv::Vec3b>(0, 0) != first)
                throw std::runtime_error("Retained frame was overwritten");
        }
        report["passed"] = true;
        report["restarts"] = 3;
        std::cout << report.dump(2) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

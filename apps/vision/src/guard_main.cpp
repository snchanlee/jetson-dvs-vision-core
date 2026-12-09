#include "vision/supervisor.hpp"
#include <iostream>
#include <cstdlib>

// Keep this binary independent of CUDA, OpenCV, TensorRT and HTTP libraries.
// A memory watchdog should not load the GPU stack it is supervising.
int main(int argc, char** argv) {
    try {
        const char* home = std::getenv("HOME");
        vision::fs::path root = vision::fs::path(home ? home : ".") / "vlm-webcam";
        int index = argc > 1 && std::string(argv[1]) == "guard" ? 2 : 1;
        while (index < argc) {
            std::string option = argv[index++];
            if (option != "--root" || index == argc)
                throw std::runtime_error("Usage: vision-guard --root MODEL_DIRECTORY");
            root = argv[index++];
        }
        return vision::guard_model(root);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

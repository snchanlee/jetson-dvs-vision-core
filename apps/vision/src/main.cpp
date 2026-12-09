#include "vision/server.hpp"
#include <curl/curl.h>
#include <iostream>
#include <cstdlib>
#include <opencv2/core.hpp>
#include <string>

int main(int argc, char** argv) {
    try {
        std::string command = "serve", host = "127.0.0.1";
        const char* home = std::getenv("HOME");
        vision::fs::path root = vision::fs::path(home ? home : ".") / "vlm-webcam", web, camera_config;
        int port = 8090;
        int index = 1;
        if (index < argc && argv[index][0] != '-')
            command = argv[index++];
        while (index < argc) {
            std::string key = argv[index++];
            if (index == argc)
                throw std::runtime_error("Missing value for " + key);
            std::string value = argv[index++];
            if (key == "--root")
                root = value;
            else if (key == "--web-root")
                web = value;
            else if (key == "--host")
                host = value;
            else if (key == "--port")
                port = std::stoi(value);
            else if (key == "--camera-config")
                camera_config = value;
            else
                throw std::runtime_error("Unknown option " + key);
        }
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK)
            throw std::runtime_error("Cannot initialize libcurl");
        cv::setNumThreads(1);
        int result;
        if (command == "warmup")
            result = vision::warmup_model(root);
        else if (command == "serve") {
            if (web.empty())
                web = root / "vision-cpp/web";
            auto camera = vision::CameraConfig::load(camera_config.empty() ? root / "camera.json"
                                                                           : camera_config,
                                                     !camera_config.empty());
            result = vision::serve(root, web, host, port, camera);
        } else
            throw std::runtime_error("Expected serve or warmup");
        curl_global_cleanup();
        return result;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

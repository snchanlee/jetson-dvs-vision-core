#pragma once
#include "vision/model_client.hpp"
#include "vision/pipeline.hpp"

namespace vision {
int serve(const fs::path& root, const fs::path& web_root, const std::string& host, int port,
          const CameraConfig& camera = {});
int warmup_model(const fs::path& root);
} // namespace vision

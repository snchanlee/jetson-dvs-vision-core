#pragma once
#include <chrono>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace vision {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

double unix_seconds();
double elapsed_ms(Clock::time_point begin);
long available_mib();
std::string read_file(const fs::path& path);
std::string base64(const unsigned char* data, size_t size);
const std::vector<std::string>& class_names();
std::string korean_label(const std::string& name);
} // namespace vision

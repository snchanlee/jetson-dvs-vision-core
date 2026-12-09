#include "vision/model_client.hpp"
#include <array>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

using namespace vision;

static Json describe(ModelClient& model, const Frame& frame, const Json& roi, bool fixed_length,
                     bool marker_location = false, const std::string& prompt = "", bool audit_text = false,
                     int overview_long_edge = 0, bool match_full_scale = false) {
    Json request = Json::object();
    if (!prompt.empty()) request["prompt"] = prompt;
    if (fixed_length) request["prompt"] = "가장 눈에 띄는 물체 하나를 한국어로 답하세요.";
    if (marker_location)
        request["prompt"] = "Where is the center of the printed black square marker on the paper? "
                            "Divide this image into three equal vertical bands. Answer only LEFT, "
                            "CENTER, RIGHT, or NONE if no marker is visible.";
    if (!roi.is_null()) request["roi"] = roi;
    if (overview_long_edge) request["overview_long_edge"] = overview_long_edge;
    if (match_full_scale) request["match_full_scale"] = true;
    const auto start = Clock::now();
    Json geometry;
    auto payload = model.prepare(frame, request, configured_encoder(), &geometry);
    if (fixed_length) {
        payload["temperature"] = 0;
        payload["seed"] = 42;
        payload["max_tokens"] = 8;
        payload["ignore_eos"] = true;
    }
    if (marker_location) {
        payload["temperature"] = 0;
        payload["max_tokens"] = 5;
    }
    auto result = model.generate(payload, start, frame.timestamp, [](const Json&) { return true; });
    const auto& usage = result.at("usage");
    if ((fixed_length && usage.at("completion_tokens") != 8) ||
        usage.at("prompt_tokens_details").at("cached_tokens") != 0)
        throw std::runtime_error("Unexpected decode length or cached input");
    Json metrics = {{"ttft_ms", result.at("first_token_seconds").get<double>() * 1000},
            {"model", result.at("model")},
            {"input", geometry},
            {"total_ms", result.at("seconds").get<double>() * 1000},
            {"prompt_tokens", usage.at("prompt_tokens")}, {"output_tokens", usage.at("completion_tokens")}};
    if (marker_location) metrics["answer"] = result.at("text");
    if (audit_text) metrics["description"] = result.at("text");
    return metrics;
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("Expected a frame manifest");
        bool fixed_length = true, directional = false, marker_location = false;
        std::string candidate_prompt, shared_prompt, trial;
        std::string model_id = "Qwen3.5-4B", selector = "adaptive";
        std::array<int,3> overview_sizes = {0,448,384};
        for (int i = 2; i < argc; ++i) {
            const std::string flag(argv[i]);
            if (flag == "--natural") fixed_length = false;
            else if (flag == "--model" && i+1 < argc) model_id = argv[++i];
            else if ((flag == "--sparse" || flag == "--density-ablation") && i+1 < argc) {
                trial = flag;
                selector = argv[++i];
                if (selector != "adaptive" && selector != "continuous" && selector != "directional" && selector != "grid")
                    throw std::runtime_error("Unknown ROI selector: "+selector);
            }
            else if (flag == "--directional-baseline") directional = true;
            else if (flag == "--grid-policy" || flag == "--grid-sizes" ||
                     flag == "--adaptive" || flag == "--crop-ablation") trial = flag;
            else if (flag == "--overview-sizes" && i+2 < argc) {
                overview_sizes[1] = std::stoi(argv[++i]);
                overview_sizes[2] = std::stoi(argv[++i]);
                if (std::min(overview_sizes[1],overview_sizes[2]) < 256 || overview_sizes[1] == overview_sizes[2])
                    throw std::runtime_error("Expected two distinct overview sizes of at least 256 pixels");
                trial = "--adaptive";
            }
            else if (flag == "--prompt" && i+1 < argc) {
                shared_prompt = argv[++i];
                fixed_length = false;
            }
            else if (flag == "--marker-location") { marker_location = true; fixed_length = false; }
            else if (flag == "--compare-prompts" && i+1 < argc) {
                candidate_prompt = argv[++i];
                fixed_length = false;
            }
            else throw std::runtime_error("Unknown option: " + flag);
        }
        const fs::path manifest(argv[1]);
        std::ifstream input(manifest);
        if (!input) throw std::runtime_error("Missing manifest");
        cv::setNumThreads(1);
        ModelClient model("/nonexistent", model_id);
        std::string line;
        int pairs = 0;
        while (std::getline(input, line)) {
            const Json sample = Json::parse(line);
            if (!sample.contains("image")) continue;
            if (marker_location && !sample.value("marker_seen", false)) continue;
            const fs::path filename = sample.at("image").get<std::string>();
            if (filename != filename.filename()) throw std::runtime_error("Invalid image name");
            Frame frame{cv::imread((manifest.parent_path() / filename).string()), 1, unix_seconds()};
            if (frame.bgr.empty()) throw std::runtime_error("Missing paired image");
            if (!pairs) {
                describe(model, frame, nullptr, fixed_length, marker_location);
                describe(model, frame, Json::array({0.2, 0.2, 0.8667, 0.8667}), fixed_length, marker_location);
            }
            Json result{{"image", filename.string()}, {"tick", sample.at("tick")}, {"roi", sample.at("roi")}};
            if (!trial.empty()) {
                std::vector<std::string> names;
                std::vector<Json> regions;
                std::vector<int> limits(3,0);
                if (trial == "--density-ablation") {
                    limits = {320, 320, 320};
                    names = {"full320", "sparse320", "matched320"};
                    regions = {nullptr, sample.at(selector), sample.at(selector)};
                    result["roi"] = regions[1];
                    result["selector"] = selector;
                } else if (trial == "--sparse") {
                    limits = {0, 0, 320, 320};
                    names = {"full_native", "sparse_native", "full320", "sparse320"};
                    regions = {nullptr, sample.at(selector), nullptr, sample.at(selector)};
                    result["roi"] = regions[1];
                    result["selector"] = selector;
                } else if (trial == "--crop-ablation") {
                    limits = {320, 320, 320};
                    names = {"full320", "continuous320", "adaptive320"};
                    regions = {nullptr, sample.at("continuous"), sample.at("adaptive")};
                } else if (trial == "--adaptive") {
                    limits.assign(overview_sizes.begin(), overview_sizes.end());
                    names = {"baseline", "overview"+std::to_string(limits[1]), "overview"+std::to_string(limits[2])};
                    regions = {sample.at("continuous"), sample.at("adaptive"), sample.at("adaptive")};
                } else if (trial == "--grid-sizes") {
                    names = {"full", "one", "two"};
                    regions = {nullptr, Json::array({1./3,1./3,2./3,2./3}), Json::array({0.,1./3,2./3,2./3})};
                } else {
                    names = {"full", "continuous", "grid"};
                    regions = {nullptr, sample.at("continuous"), sample.at("grid")};
                }
                // Rotate the starting arm, then reverse the order on the next block.
                const int arms = static_cast<int>(names.size());
                const int step = (pairs/arms % 2) ? arms-1 : 1;
                for (int position = 0; position < arms; ++position) {
                    int index = (pairs + step*position) % arms;
                    const bool audit_text = (trial == "--adaptive" || trial == "--sparse" || trial == "--density-ablation") &&
                                            !fixed_length && !marker_location;
                    result[names[index]] = describe(model, frame, regions[index], fixed_length,
                                                    marker_location, shared_prompt, audit_text, limits[index],
                                                    names[index] == "matched320");
                }
                std::cout << result.dump() << std::endl;
                ++pairs;
                continue;
            }
            Json baseline = directional ? sample.at("directional") : Json(nullptr);
            if (!candidate_prompt.empty()) baseline = sample.at("roi");
            // Alternate order even when both requests use the full frame.
            for (int position = 0; position < 2; position++) {
                const bool use_policy = (pairs + position) % 2;
                const char* name = "full";
                if (directional) name = "directional";
                if (!candidate_prompt.empty()) name = "previous_prompt";
                if (use_policy) name = "policy";
                result[name] = describe(model, frame, use_policy ? sample.at("roi") : baseline,
                                        fixed_length, marker_location, use_policy && !candidate_prompt.empty() ? candidate_prompt : shared_prompt,
                                        !candidate_prompt.empty());
            }
            std::cout << result.dump() << std::endl;
            pairs++;
        }
        if (!pairs) throw std::runtime_error("No paired requests");
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}

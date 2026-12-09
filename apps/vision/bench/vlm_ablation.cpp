#include "vision/model_client.hpp"
#include <array>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>

using namespace vision;
namespace {
constexpr std::array<ImageEncoder, 3> encoders{
    ImageEncoder::reference, ImageEncoder::neon, ImageEncoder::cuda};
constexpr std::array<const char*, 3> names{"reference", "c_neon", "c_neon_cuda"};
const Json region = {1.0 / 3, 1.0 / 3, 1.0, 1.0};

// A Williams design balances both position and the preceding treatment over six rounds.
int treatment(int round, int position) {
    constexpr int order[] = {0, 1, 5, 2, 4, 3};
    return (order[position] + round) % 6;
}

void check_image(ImageTransport& transport, const cv::Mat& bgr, const char* label) {
    if (transport.image_url(bgr, encoders[0]) != transport.image_url(bgr, encoders[1]))
        throw std::runtime_error("C encoding changed the model input");
    std::vector<unsigned char> reference, cuda;
    cv::imencode(".jpg", bgr, reference, {cv::IMWRITE_JPEG_QUALITY, 88});
    transport.cuda_jpeg(bgr.data, bgr.step, bgr.cols, bgr.rows, cuda);
    auto expected = cv::imdecode(reference, cv::IMREAD_COLOR);
    auto actual = cv::imdecode(cuda, cv::IMREAD_COLOR);
    if (actual.size() != bgr.size()) throw std::runtime_error("CUDA JPEG dimensions differ");
    std::cout << Json{{"quality", label}, {"c_identical", true}, {"width", bgr.cols},
                      {"height", bgr.rows}, {"cuda_vs_reference_psnr_db", cv::PSNR(expected, actual)},
                      {"reference_vs_frame_psnr_db", cv::PSNR(bgr, expected)},
                      {"cuda_vs_frame_psnr_db", cv::PSNR(bgr, actual)}}.dump() << std::endl;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Usage: vlm-ablation CAMERA_FRAME.jpg");
        Frame frame{cv::imread(argv[1]), 1, unix_seconds()};
        if (frame.bgr.cols < 64 || frame.bgr.rows < 64) throw std::runtime_error("Invalid frame");
        int x = static_cast<int>(frame.bgr.cols / 3.0), y = static_cast<int>(frame.bgr.rows / 3.0);
        const std::array<cv::Mat, 2> images{frame.bgr, frame.bgr(cv::Range(y, frame.bgr.rows),
                                                               cv::Range(x, frame.bgr.cols))};
        ImageTransport transport;
        check_image(transport, images[0], "full");
        check_image(transport, images[1], "patch");
        check_image(transport, frame.bgr(cv::Rect(1, 1, 61, 53)), "odd_strided");
        ModelClient model("/nonexistent");
        // Warmed wall time includes CPU staging, transfers, stream sync, JPEG and Base64.
        for (int round = 0; round < 66; round++) {
            for (int pos = 0; pos < 6; pos++) {
                const int id = treatment(round, pos);
                const auto start = Clock::now();
                const auto url = transport.image_url(images[id / 3], encoders[id % 3]);
                const auto ms = elapsed_ms(start);
                if (round >= 6)
                    std::cout << Json{{"stage", "transport"}, {"id", id}, {"encoder", names[id % 3]},
                                      {"patch", id >= 3}, {"ms", ms}, {"bytes", url.size()}}.dump() << '\n';
            }
        }
        std::array<std::string, 2> reference_answers;
        for (int round = -1; round < 6; round++) {
            for (int pos = 0; pos < 6; pos++) {
                const int id = treatment(round + 6, pos);
                Json body{{"prompt", "가장 눈에 띄는 물체 하나를 한국어로 답하세요."}};
                if (id >= 3) body["roi"] = region;
                const auto start = Clock::now();
                auto payload = model.prepare(frame, body, encoders[id % 3]);
                payload["temperature"] = 0;
                payload["seed"] = 42;
                payload["max_tokens"] = 8;
                payload["ignore_eos"] = true;
                auto result = model.generate(payload, start, frame.timestamp, [](const Json&){return true;});
                if (result.at("usage").at("completion_tokens") != 8)
                    throw std::runtime_error("Decode length changed");
                if (round == -1 && id % 3 == 0)
                    reference_answers[id / 3] = result.at("text").get<std::string>();
                const auto& usage = result.at("usage");
                std::cout << Json{{"stage", "vlm"}, {"round", round}, {"pos", pos},
                                  {"id", id}, {"encoder", names[id % 3]}, {"patch", id >= 3},
                                  {"ttft_ms", result.at("first_token_seconds").get<double>() * 1000},
                                  {"total_ms", result.at("seconds").get<double>() * 1000},
                                  {"same_answer_as_reference", result.at("text") == reference_answers[id / 3]},
                                  {"usage", usage}}.dump() << std::endl;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}

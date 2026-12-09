#include "vision/common.hpp"
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace vision {
double unix_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}
double elapsed_ms(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
long available_mib() {
    std::ifstream input("/proc/meminfo");
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("MemAvailable:", 0) == 0)
            return std::stol(line.substr(13)) / 1024;
    }
    throw std::runtime_error("Cannot read MemAvailable");
}
std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw std::runtime_error("Cannot open " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}
std::string base64(const unsigned char* data, size_t size) {
    static constexpr char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string result;
    result.reserve((size + 2) / 3 * 4);
    for (size_t i = 0; i < size; i += 3) {
        unsigned value = unsigned(data[i]) << 16;
        if (i + 1 < size)
            value |= unsigned(data[i + 1]) << 8;
        if (i + 2 < size)
            value |= data[i + 2];
        result += alphabet[value >> 18];
        result += alphabet[(value >> 12) & 63];
        result += i + 1 < size ? alphabet[(value >> 6) & 63] : '=';
        result += i + 2 < size ? alphabet[value & 63] : '=';
    }
    return result;
}
const std::vector<std::string>& class_names() {
    static const std::vector<std::string> names = {
        "person",        "bicycle",      "car",
        "motorcycle",    "airplane",     "bus",
        "train",         "truck",        "boat",
        "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench",        "bird",
        "cat",           "dog",          "horse",
        "sheep",         "cow",          "elephant",
        "bear",          "zebra",        "giraffe",
        "backpack",      "umbrella",     "handbag",
        "tie",           "suitcase",     "frisbee",
        "skis",          "snowboard",    "sports ball",
        "kite",          "baseball bat", "baseball glove",
        "skateboard",    "surfboard",    "tennis racket",
        "bottle",        "wine glass",   "cup",
        "fork",          "knife",        "spoon",
        "bowl",          "banana",       "apple",
        "sandwich",      "orange",       "broccoli",
        "carrot",        "hot dog",      "pizza",
        "donut",         "cake",         "chair",
        "couch",         "potted plant", "bed",
        "dining table",  "toilet",       "tv",
        "laptop",        "mouse",        "remote",
        "keyboard",      "cell phone",   "microwave",
        "oven",          "toaster",      "sink",
        "refrigerator",  "book",         "clock",
        "vase",          "scissors",     "teddy bear",
        "hair drier",    "toothbrush"};
    return names;
}
std::string korean_label(const std::string& name) {
    static const std::map<std::string, std::string> labels = {{"person", "사람"},
                                                              {"car", "자동차"},
                                                              {"bicycle", "자전거"},
                                                              {"motorcycle", "오토바이"},
                                                              {"bus", "버스"},
                                                              {"truck", "트럭"},
                                                              {"cat", "고양이"},
                                                              {"dog", "개"},
                                                              {"bird", "새"},
                                                              {"bottle", "병"},
                                                              {"cup", "컵"},
                                                              {"chair", "의자"},
                                                              {"couch", "소파"},
                                                              {"tv", "모니터·TV"},
                                                              {"laptop", "노트북"},
                                                              {"mouse", "마우스"},
                                                              {"keyboard", "키보드"},
                                                              {"cell phone", "휴대전화"},
                                                              {"book", "책"},
                                                              {"clock", "시계"},
                                                              {"potted plant", "화분"},
                                                              {"dining table", "테이블"},
                                                              {"teddy bear", "인형"},
                                                              {"backpack", "가방"},
                                                              {"scissors", "가위"}};
    auto found = labels.find(name);
    return found == labels.end() ? name : found->second;
}
} // namespace vision

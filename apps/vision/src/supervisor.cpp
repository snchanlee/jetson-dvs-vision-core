#include "vision/supervisor.hpp"
#include <csignal>
#include <fstream>
#include <iostream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace vision {
namespace {
volatile std::sig_atomic_t stopping = 0;
void handle_stop(int) {
    stopping = 1;
}
} // namespace
int guard_model(const fs::path& root) {
    const auto script = (fs::absolute(root) / "run-model.sh").string();
    if (!fs::exists(script))
        throw std::runtime_error("Missing run-model.sh");
    long reserve = 768;
    if (const char* value = std::getenv("VLM_MIN_AVAILABLE_MIB"))
        reserve = std::stol(value);
    auto child = fork();
    if (child < 0)
        throw std::runtime_error("Cannot fork model process");
    if (child == 0) {
        setsid(); // A private process group: never signal unrelated GPU applications.
        execl("/bin/bash", "bash", script.c_str(), nullptr);
        _exit(127);
    }
    std::signal(SIGTERM, handle_stop);
    std::signal(SIGINT, handle_stop);
    auto low_since = Clock::time_point{}, stop_since = Clock::time_point{};
    bool sent_term = false, low_memory = false;
    int status = 0;
    while (waitpid(child, &status, WNOHANG) == 0) {
        try {
            if (available_mib() < reserve) {
                if (low_since == Clock::time_point{})
                    low_since = Clock::now();
                if (elapsed_ms(low_since) > 500)
                    low_memory = true;
            } else
                low_since = {};
        } catch (...) {
            low_memory = true;
        } // Fail closed if memory cannot be monitored.
        if ((stopping || low_memory) && !sent_term) {
            std::cerr << (low_memory ? "Low memory: stopping model" : "Stopping model")
                      << std::endl;
            kill(-child, SIGTERM);
            stop_since = Clock::now();
            sent_term = true;
        }
        if (sent_term && elapsed_ms(stop_since) > 3000)
            kill(-child, SIGKILL);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
    }
    if (low_memory)
        return 75; // systemd RestartPreventExitStatus=75 prevents a restart loop.
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
} // namespace vision

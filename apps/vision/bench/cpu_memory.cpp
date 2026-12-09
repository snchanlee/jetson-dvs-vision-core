// AArch64 CPU-only ceilings. No CUDA/TensorRT dependency.
// MAC/FMA counts as two arithmetic operations. Register tests exclude data loading.
#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using Json = nlohmann::json;
constexpr uint64_t kIterations = 10000000;
constexpr uint64_t kInstructionsPerIteration = 64;

#define ZERO(V) "movi v" #V ".16b, #0\n"
#define DOT(V) "sdot v" #V ".4s, v16.16b, v17.16b\n"
#define FMA(V) "fmla v" #V ".4s, v16.4s, v17.4s\n"
#define SIXTEEN(OP)                                                                                \
    OP(0)                                                                                          \
    OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14)       \
        OP(15)
#define REGISTERS                                                                                  \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", \
        "v15", "v16", "v17", "cc", "memory"

__attribute__((noinline)) uint64_t dot_registers(uint64_t loops) {
    alignas(16) uint32_t lanes[4];
    asm volatile(
        SIXTEEN(ZERO) "movi v16.16b, #1\n movi v17.16b, #2\n"
                      "1:\n .rept 4\n" SIXTEEN(
                          DOT) ".endr\n"
                               "subs %[loops], %[loops], #1\n b.ne 1b\n str q0, [%[output]]\n"
        : [loops] "+&r"(loops)
        : [output] "r"(lanes)
        : REGISTERS);
    return lanes[0];
}
__attribute__((noinline)) uint64_t fma_registers(uint64_t loops) {
    // Throughput only: repeated FP32 sums eventually stop changing due to mantissa precision.
    // The checksum makes the result observable; it is not a numerical accuracy test.
    alignas(16) float lanes[4];
    asm volatile(
        SIXTEEN(ZERO) "fmov v16.4s, #1.0\n fmov v17.4s, #0.5\n"
                      "1:\n .rept 4\n" SIXTEEN(
                          FMA) ".endr\n"
                               "subs %[loops], %[loops], #1\n b.ne 1b\n str q0, [%[output]]\n"
        : [loops] "+&r"(loops)
        : [output] "r"(lanes)
        : REGISTERS);
    return static_cast<uint64_t>(lanes[0]);
}
void pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask))
        throw std::runtime_error("CPU affinity failed");
}
struct Run {
    double seconds;
    std::vector<uint64_t> checksums;
};
Run parallel(int threads, const std::function<uint64_t(int)>& work) {
    std::mutex mutex;
    std::condition_variable ready;
    bool go = false;
    int waiting = 0;
    std::vector<uint64_t> checksums(threads);
    std::vector<std::exception_ptr> errors(threads);
    std::vector<std::thread> workers;
    for (int id = 0; id < threads; ++id)
        workers.emplace_back([&, id] {
            try {
                pin_cpu(id);
            } catch (...) {
                errors[id] = std::current_exception();
            }
            {
                std::unique_lock lock(mutex);
                ++waiting;
                ready.notify_all();
                ready.wait(lock, [&] { return go; });
            }
            if (!errors[id]) {
                try {
                    checksums[id] = work(id);
                } catch (...) {
                    errors[id] = std::current_exception();
                }
            }
        });
    std::unique_lock lock(mutex);
    ready.wait(lock, [&] { return waiting == threads; });
    auto begin = Clock::now();
    go = true;
    lock.unlock();
    ready.notify_all();
    for (auto& worker : workers)
        worker.join();
    auto seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    for (auto error : errors)
        if (error)
            std::rethrow_exception(error);
    return {seconds, checksums};
}
struct AlignedBuffer {
    unsigned char* data = nullptr;
    explicit AlignedBuffer(size_t bytes) {
        if (posix_memalign(reinterpret_cast<void**>(&data), 4096, bytes))
            throw std::bad_alloc();
        std::memset(data, 0x11, bytes);
    }
    ~AlignedBuffer() {
        free(data);
    }
};
__attribute__((noinline)) uint64_t memory_pass(const std::string& kind, unsigned char* source,
                                               unsigned char* target, size_t bytes, int repeats) {
    uint64x2_t sum0 = vdupq_n_u64(0), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    const auto value = vdupq_n_u64(0x2222222222222222ULL);
    for (int repeat = 0; repeat < repeats; ++repeat) {
        if (kind == "copy")
            std::memcpy(target, source, bytes);
        else if (kind == "write") {
            for (size_t i = 0; i < bytes; i += 64) {
                vst1q_u64(reinterpret_cast<uint64_t*>(target + i), value);
                vst1q_u64(reinterpret_cast<uint64_t*>(target + i + 16), value);
                vst1q_u64(reinterpret_cast<uint64_t*>(target + i + 32), value);
                vst1q_u64(reinterpret_cast<uint64_t*>(target + i + 48), value);
            }
        } else {
            for (size_t i = 0; i < bytes; i += 64) {
                sum0 = vaddq_u64(sum0, vld1q_u64(reinterpret_cast<uint64_t*>(source + i)));
                sum1 = vaddq_u64(sum1, vld1q_u64(reinterpret_cast<uint64_t*>(source + i + 16)));
                sum2 = vaddq_u64(sum2, vld1q_u64(reinterpret_cast<uint64_t*>(source + i + 32)));
                sum3 = vaddq_u64(sum3, vld1q_u64(reinterpret_cast<uint64_t*>(source + i + 48)));
            }
        }
        asm volatile("dmb ish" ::: "memory");
    }
    return vaddvq_u64(vaddq_u64(vaddq_u64(sum0, sum1), vaddq_u64(sum2, sum3))) + target[bytes - 1];
}
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Usage: cpu-memory OUTPUT.json");
        const int cores = int(std::thread::hardware_concurrency());
        Json report = {{"cores", cores},
                       {"cpu_registers", Json::array()},
                       {"memory", Json::array()},
                       {"mac_counts_as_operations", 2},
                       {"memory_array_bytes", 256 * 1024 * 1024}};
        for (const auto& mode : {std::string("int8_sdot"), std::string("fp32_fmla")}) {
            auto kernel = mode == "int8_sdot" ? dot_registers : fma_registers;
            for (int threads : {1, cores}) {
                parallel(threads, [&](int) { return kernel(kIterations / 10); });
                Json runs = Json::array();
                for (int repeat = 0; repeat < 3; ++repeat) {
                    auto run = parallel(threads, [&](int) { return kernel(kIterations); });
                    if (mode == "int8_sdot")
                        for (auto check : run.checksums)
                            if (check != kIterations * 4 * 8)
                                throw std::runtime_error("SDOT checksum mismatch");
                    double operations = double(kIterations) * kInstructionsPerIteration *
                                        (mode == "int8_sdot" ? 32 : 8) * threads;
                    runs.push_back({{"seconds", run.seconds},
                                    {"giga_ops_per_second", operations / run.seconds / 1e9},
                                    {"tera_ops_per_second", operations / run.seconds / 1e12},
                                    {"checksums", run.checksums}});
                }
                report["cpu_registers"].push_back(
                    {{"kind", mode}, {"threads", threads}, {"runs", runs}});
                std::cerr << mode << " threads=" << threads << " done\n";
            }
        }
        constexpr size_t bytes = 256 * 1024 * 1024;
        AlignedBuffer source(bytes), target(bytes);
        for (const auto& mode : {std::string("read"), std::string("write"), std::string("copy")}) {
            for (int threads : {1, cores}) {
                const size_t chunk = (bytes / threads) & ~size_t(63);
                const auto work = [&](int id) {
                    return memory_pass(mode, source.data + id * chunk, target.data + id * chunk,
                                       chunk, 32);
                };
                parallel(threads, work);
                Json runs = Json::array();
                for (int repeat = 0; repeat < 3; ++repeat) {
                    auto run = parallel(threads, work);
                    double logical_bytes = double(chunk) * threads * 32 * (mode == "copy" ? 2 : 1);
                    runs.push_back(
                        {{"seconds", run.seconds},
                         {"logical_gbytes_per_second", logical_bytes / run.seconds / 1e9},
                         {"checksums", run.checksums}});
                }
                report["memory"].push_back({{"kind", mode}, {"threads", threads}, {"runs", runs}});
                std::cerr << "memory " << mode << " threads=" << threads << " done\n";
            }
        }
        std::ofstream(argv[1]) << report.dump(2);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

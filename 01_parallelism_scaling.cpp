#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <vector>

static void pin_thread(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id % 4, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

// 1. Pure compute-bound workload (stays in registers, zero shared memory)
static double run_compute(int num_threads, uint64_t total_iters) {
    std::vector<std::thread> threads;
    std::vector<uint64_t> sinks(num_threads, 0);
    uint64_t iters_per_thread = total_iters / num_threads;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            pin_thread(t);
            uint64_t x = 0x9e3779b97f4a7c15ULL + t;
            for (uint64_t i = 0; i < iters_per_thread; ++i) {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
            }
            sinks[t] = x;
        });
    }
    for (auto& th : threads) th.join();
    auto t1 = std::chrono::steady_clock::now();

    // Prevent dead-code elimination
    volatile uint64_t guard = 0;
    for (auto s : sinks) guard ^= s;

    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// 2. Memory-bandwidth-bound workload (streams 64 MB >> 2 MB L2)
static double run_memory(int num_threads, const std::vector<uint64_t>& data) {
    std::vector<std::thread> threads;
    std::vector<uint64_t> sums(num_threads, 0);
    size_t chunk = data.size() / num_threads;

    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            pin_thread(t);
            size_t start = t * chunk;
            size_t end = (t == num_threads - 1) ? data.size() : start + chunk;
            uint64_t local_sum = 0;
            for (size_t i = start; i < end; ++i) {
                local_sum += data[i];
            }
            sums[t] = local_sum;
        });
    }
    for (auto& th : threads) th.join();
    auto t1 = std::chrono::steady_clock::now();

    volatile uint64_t guard = 0;
    for (auto s : sums) guard += s;

    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main() {
    constexpr uint64_t COMPUTE_ITERS = 400'000'000ULL;
    constexpr size_t MEM_ELEMENTS = (64 * 1024 * 1024) / sizeof(uint64_t); // 64 MB

    std::vector<uint64_t> data(MEM_ELEMENTS, 1);
    const int thread_counts[] = {1, 2, 4, 8};

    std::cout << "=== Compute-Bound Scaling (400M xorshift iters) ===\n";
    double base_compute = 0.0;
    for (int n : thread_counts) {
        double ms = run_compute(n, COMPUTE_ITERS);
        if (n == 1) base_compute = ms;
        std::cout << "Threads: " << std::setw(2) << n
                  << " | Time: " << std::fixed << std::setprecision(2) << std::setw(8) << ms << " ms"
                  << " | Speedup: " << std::setprecision(2) << (base_compute / ms) << "x\n";
    }

    std::cout << "\n=== Memory-Bound Scaling (64 MB streaming read) ===\n";
    double base_mem = 0.0;
    for (int n : thread_counts) {
        // Run 5 passes to smooth out timer noise
        double ms = 0.0;
        for (int pass = 0; pass < 5; ++pass) ms += run_memory(n, data);
        ms /= 5.0;
        if (n == 1) base_mem = ms;
        double gb_s = (64.0 / 1024.0) / (ms / 1000.0);
        std::cout << "Threads: " << std::setw(2) << n
                  << " | Time: " << std::fixed << std::setprecision(2) << std::setw(8) << ms << " ms"
                  << " | Speedup: " << std::setprecision(2) << (base_mem / ms) << "x"
                  << " | BW: " << std::setprecision(2) << gb_s << " GB/s\n";
    }
    return 0;
}

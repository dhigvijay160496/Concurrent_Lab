#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <pthread.h>
#include <sched.h>
#include <string>
#include <thread>
#include <vector>

static constexpr int NUM_THREADS = 4;
static constexpr uint64_t ITERS_PER_THREAD = 50'000'000ULL;

static void pin_thread(int core_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id % 4, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

struct PackedVolatile  { volatile uint64_t value = 0; };
struct alignas(64) AlignedVolatile { volatile uint64_t value = 0; };

struct PackedAtomic    { std::atomic<uint64_t> value{0}; };
struct alignas(64) AlignedAtomic   { std::atomic<uint64_t> value{0}; };

template <typename T>
static double run_volatile(const std::string& label) {
    T counters[NUM_THREADS];
    std::vector<std::thread> threads;
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < NUM_THREADS; ++t) {
        threads.emplace_back([&, t]() {
            pin_thread(t);
            for (uint64_t i = 0; i < ITERS_PER_THREAD; ++i)
                counters[t].value = counters[t].value + 1;
        });
    }
    for (auto& th : threads) th.join();
    auto t1 = std::chrono::steady_clock::now();

    uint64_t total = 0;
    for (int t = 0; t < NUM_THREADS; ++t) total += counters[t].value;
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << std::left << std::setw(16) << label
              << " | Time: " << std::right << std::fixed << std::setprecision(2)
              << std::setw(8) << ms << " ms | Total: " << total
              << " | sizeof: " << sizeof(T) << " B\n";
    return ms;
}

template <typename T>
static double run_atomic(const std::string& label) {
    T counters[NUM_THREADS];
    std::vector<std::thread> threads;
    auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < NUM_THREADS; ++t) {
        threads.emplace_back([&, t]() {
            pin_thread(t);
            for (uint64_t i = 0; i < ITERS_PER_THREAD; ++i)
                counters[t].value.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) th.join();
    auto t1 = std::chrono::steady_clock::now();

    uint64_t total = 0;
    for (int t = 0; t < NUM_THREADS; ++t) total += counters[t].value.load();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << std::left << std::setw(16) << label
              << " | Time: " << std::right << std::fixed << std::setprecision(2)
              << std::setw(8) << ms << " ms | Total: " << total
              << " | sizeof: " << sizeof(T) << " B\n";
    return ms;
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    if (mode == "atomic_packed") {
        run_atomic<PackedAtomic>("atomic_packed");
    } else if (mode == "atomic_aligned") {
        run_atomic<AlignedAtomic>("atomic_aligned");
    } else {
        double vp = run_volatile<PackedVolatile>("volatile_packed");
        double va = run_volatile<AlignedVolatile>("volatile_aligned");
        double ap = run_atomic<PackedAtomic>("atomic_packed");
        double aa = run_atomic<AlignedAtomic>("atomic_aligned");
        std::cout << "\nSpeedup (volatile aligned vs packed): " << std::fixed << std::setprecision(2) << (vp / va) << "x\n";
        std::cout << "Speedup (atomic   aligned vs packed): " << std::fixed << std::setprecision(2) << (ap / aa) << "x\n";
    }
    return 0;
}

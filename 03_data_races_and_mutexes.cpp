#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>

namespace {

volatile std::uint64_t g_race_counter = 0;

std::mutex g_mutex;
std::uint64_t g_mutex_counter = 0;

std::atomic<std::uint64_t> g_atomic_counter{0};

std::uint64_t g_local_total = 0;

template <typename WorkFn>
double run_parallel(int num_threads, WorkFn&& work) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    std::vector<std::thread> threads;
    threads.reserve(static_cast<std::size_t>(num_threads));

    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&]() {
            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }
            work();
        });
    }

    while (ready.load(std::memory_order_acquire) < num_threads) {
    }

    const auto start = std::chrono::steady_clock::now();
    go.store(true, std::memory_order_release);

    for (auto& th : threads) {
        th.join();
    }
    const auto end = std::chrono::steady_clock::now();

    return std::chrono::duration<double, std::milli>(end - start).count();
}

void print_result(const char* label,
                  std::uint64_t expected,
                  std::uint64_t actual,
                  double ms) {
    const std::int64_t lost =
        static_cast<std::int64_t>(expected) - static_cast<std::int64_t>(actual);
    std::cout << label
              << " | actual=" << actual
              << " | expected=" << expected
              << " | lost=" << lost
              << " | time=" << ms << " ms\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    const int num_threads = (argc > 1) ? std::atoi(argv[1]) : 4;
    const std::uint64_t iters =
        (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 1000000ULL;
    const char* mode = (argc > 3) ? argv[3] : "all";

    const bool run_all = (std::strcmp(mode, "all") == 0);
    const bool do_race = run_all || (std::strcmp(mode, "race") == 0);
    const bool do_mutex = run_all || (std::strcmp(mode, "mutex") == 0);
    const bool do_atomic = run_all || (std::strcmp(mode, "atomic") == 0);
    const bool do_local = run_all || (std::strcmp(mode, "local") == 0);

    if (num_threads <= 0 || iters == 0 ||
        (!do_race && !do_mutex && !do_atomic && !do_local)) {
        std::cerr << "Usage: " << argv[0]
                  << " [num_threads] [iters_per_thread] [all|race|mutex|atomic|local]\n";
        return 1;
    }

    const std::uint64_t expected =
        static_cast<std::uint64_t>(num_threads) * iters;

    if (do_race) {
        g_race_counter = 0;
        const double t_race = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                std::uint64_t tmp = g_race_counter;
                g_race_counter = tmp + 1;
            }
        });
        print_result("race  ", expected, g_race_counter, t_race);
    }

    if (do_mutex) {
        g_mutex_counter = 0;
        const double t_mutex = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                std::lock_guard<std::mutex> lock(g_mutex);
                ++g_mutex_counter;
            }
        });
        print_result("mutex ", expected, g_mutex_counter, t_mutex);
    }

    if (do_atomic) {
        g_atomic_counter.store(0, std::memory_order_relaxed);
        const double t_atomic = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                g_atomic_counter.fetch_add(1, std::memory_order_relaxed);
            }
        });
        print_result("atomic", expected,
                     g_atomic_counter.load(std::memory_order_relaxed), t_atomic);
    }

    if (do_local) {
        g_local_total = 0;
        const double t_local = run_parallel(num_threads, [iters]() {
            std::uint64_t local = 0;
            for (std::uint64_t i = 0; i < iters; ++i) {
                ++local;
                asm volatile("" : "+r"(local));
            }
            std::lock_guard<std::mutex> lock(g_mutex);
            g_local_total += local;
        });
        print_result("local ", expected, g_local_total, t_local);
    }

    return 0;
}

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

static_assert(alignof(std::mutex) <= 32, "Unexpected std::mutex alignment");

// 1. Reproduces Lab 3a's layout: mutex starts at +32 and straddles byte 64.
struct alignas(64) StraddledMutexCounter {
    char pad[32];
    std::mutex m;
    std::uint64_t counter = 0;
};

// 2. Packed into a single 64-byte cache line (48B mutex + 8B counter on AArch64 glibc).
struct alignas(64) PackedMutexCounter {
    std::mutex m;
    std::uint64_t counter = 0;
};

StraddledMutexCounter g_straddle;
PackedMutexCounter g_packed;

// 3. Two cleanly aligned, separate 64-byte cache lines (no straddling).
alignas(64) std::mutex g_mutex_pad;
alignas(64) std::uint64_t g_mutex_pad_counter = 0;

// 4. Naive TAS spinlock (separate 64-byte cache lines for lock vs counter).
alignas(64) std::atomic_flag g_tas_flag = ATOMIC_FLAG_INIT;
alignas(64) std::uint64_t g_tas_counter = 0;

// 5. TTAS spinlock: read-only relaxed load loop before exclusive exchange.
alignas(64) std::atomic<bool> g_ttas_lock{false};
alignas(64) std::uint64_t g_ttas_counter = 0;

void print_span(const char* name, const void* ptr, std::size_t bytes) {
    const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t off = addr & 63U;
    const std::uintptr_t first_line = addr >> 6U;
    const std::uintptr_t last_line = (addr + bytes - 1U) >> 6U;
    std::cout << "  " << name
              << " @ 0x" << std::hex << addr << std::dec
              << " (size=" << bytes
              << "B, mod64=" << off
              << ", lines=" << (last_line - first_line + 1U)
              << ")\n";
}

void print_layout() {
    std::cout << "Layout (sizeof(std::mutex)=" << sizeof(std::mutex) << "):\n";
    print_span("straddle.m      ", &g_straddle.m, sizeof(g_straddle.m));
    print_span("straddle.counter", &g_straddle.counter, sizeof(g_straddle.counter));
    print_span("packed.m        ", &g_packed.m, sizeof(g_packed.m));
    print_span("packed.counter  ", &g_packed.counter, sizeof(g_packed.counter));
    print_span("pad.m           ", &g_mutex_pad, sizeof(g_mutex_pad));
    print_span("pad.counter     ", &g_mutex_pad_counter, sizeof(g_mutex_pad_counter));
    print_span("tas.flag        ", &g_tas_flag, sizeof(g_tas_flag));
    print_span("tas.counter     ", &g_tas_counter, sizeof(g_tas_counter));
    print_span("ttas.lock       ", &g_ttas_lock, sizeof(g_ttas_lock));
    print_span("ttas.counter    ", &g_ttas_counter, sizeof(g_ttas_counter));
}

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

    if (std::strcmp(mode, "layout") == 0) {
        print_layout();
        return 0;
    }

    const bool run_all = (std::strcmp(mode, "all") == 0);
    const bool do_straddle = run_all || (std::strcmp(mode, "mutex_straddle") == 0);
    const bool do_packed = run_all || (std::strcmp(mode, "mutex_packed") == 0);
    const bool do_pad = run_all || (std::strcmp(mode, "mutex_pad") == 0);
    const bool do_tas = run_all || (std::strcmp(mode, "spin_tas") == 0);
    const bool do_ttas = run_all || (std::strcmp(mode, "spin_ttas") == 0);

    if (num_threads <= 0 || iters == 0 ||
        (!do_straddle && !do_packed && !do_pad && !do_tas && !do_ttas)) {
        std::cerr << "Usage: " << argv[0]
                  << " [num_threads] [iters_per_thread]"
                  << " [all|layout|mutex_straddle|mutex_packed|mutex_pad|spin_tas|spin_ttas]\n";
        return 1;
    }

    const std::uint64_t expected =
        static_cast<std::uint64_t>(num_threads) * iters;

    if (do_straddle) {
        g_straddle.counter = 0;
        const double ms = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                std::lock_guard<std::mutex> lock(g_straddle.m);
                ++g_straddle.counter;
            }
        });
        print_result("mutex_straddle", expected, g_straddle.counter, ms);
    }

    if (do_packed) {
        g_packed.counter = 0;
        const double ms = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                std::lock_guard<std::mutex> lock(g_packed.m);
                ++g_packed.counter;
            }
        });
        print_result("mutex_packed  ", expected, g_packed.counter, ms);
    }

    if (do_pad) {
        g_mutex_pad_counter = 0;
        const double ms = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                std::lock_guard<std::mutex> lock(g_mutex_pad);
                ++g_mutex_pad_counter;
            }
        });
        print_result("mutex_pad     ", expected, g_mutex_pad_counter, ms);
    }

    if (do_tas) {
        g_tas_flag.clear(std::memory_order_relaxed);
        g_tas_counter = 0;
        const double ms = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                while (g_tas_flag.test_and_set(std::memory_order_acquire)) {
                }
                ++g_tas_counter;
                g_tas_flag.clear(std::memory_order_release);
            }
        });
        print_result("spin_tas      ", expected, g_tas_counter, ms);
    }

    if (do_ttas) {
        g_ttas_lock.store(false, std::memory_order_relaxed);
        g_ttas_counter = 0;
        const double ms = run_parallel(num_threads, [iters]() {
            for (std::uint64_t i = 0; i < iters; ++i) {
                while (g_ttas_lock.exchange(true, std::memory_order_acquire)) {
                    while (g_ttas_lock.load(std::memory_order_relaxed)) {
                    }
                }
                ++g_ttas_counter;
                g_ttas_lock.store(false, std::memory_order_release);
            }
        });
        print_result("spin_ttas     ", expected, g_ttas_counter, ms);
    }

    return 0;
}

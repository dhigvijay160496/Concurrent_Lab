#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::uint32_t xorshift32(std::uint32_t& state) {
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    return state;
}

std::uint64_t burn_work(std::uint64_t iters, std::uint64_t seed) {
    std::uint64_t acc = seed;
    for (std::uint64_t i = 0; i < iters; ++i) {
        acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
        asm volatile("" : "+r"(acc));
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Mode 1: Deadlock (Dining Philosophers + Coffman) & Livelock + Jitter Fix
// ---------------------------------------------------------------------------
void run_deadlock_livelock_mode() {
    std::cout << "=== Mode: deadlock_livelock (Dining Philosophers) ===\n";

    // Part A: Controlled reproduction of circular-wait deadlock (5 philosophers)
    {
        constexpr int kPhil = 5;
        std::timed_mutex forks[kPhil];
        std::barrier<> picked_left(kPhil);
        std::atomic<int> deadlocked_count{0};
        std::atomic<int> meals_eaten{0};

        std::vector<std::thread> phils;
        const auto t0 = Clock::now();
        for (int i = 0; i < kPhil; ++i) {
            phils.emplace_back([&, i]() {
                const int left = i;
                const int right = (i + 1) % kPhil;
                forks[left].lock();
                picked_left.arrive_and_wait();  // All 5 hold their left fork simultaneously
                if (forks[right].try_lock_for(std::chrono::milliseconds(40))) {
                    meals_eaten.fetch_add(1, std::memory_order_relaxed);
                    forks[right].unlock();
                } else {
                    deadlocked_count.fetch_add(1, std::memory_order_relaxed);
                }
                forks[left].unlock();
            });
        }
        for (auto& th : phils) {
            th.join();
        }
        const auto t1 = Clock::now();
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "  deadlock_repro (unsorted, 40ms timeout) | meals="
                  << meals_eaten.load() << " | timed_out_circular_wait="
                  << deadlocked_count.load() << "/" << kPhil
                  << " | time=" << elapsed_ms(t0, t1) << " ms\n";
    }

    // Part B: Deadlock fix by breaking Circular Wait (canonical fork order)
    {
        constexpr int kPhil = 5;
        constexpr int kMealsEach = 5000;
        std::mutex forks[kPhil];
        std::atomic<int> total_meals{0};

        std::vector<std::thread> phils;
        const auto t0 = Clock::now();
        for (int i = 0; i < kPhil; ++i) {
            phils.emplace_back([&, i]() {
                const int f1 = std::min(i, (i + 1) % kPhil);
                const int f2 = std::max(i, (i + 1) % kPhil);
                for (int m = 0; m < kMealsEach; ++m) {
                    std::lock_guard<std::mutex> l1(forks[f1]);
                    std::lock_guard<std::mutex> l2(forks[f2]);
                    total_meals.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : phils) {
            th.join();
        }
        const auto t1 = Clock::now();
        std::cout << "  deadlock_fixed (ordered min->max)       | meals="
                  << total_meals.load() << "/" << (kPhil * kMealsEach)
                  << " | ok=" << (total_meals.load() == kPhil * kMealsEach)
                  << " | time=" << elapsed_ms(t0, t1) << " ms\n";
    }

    // Part C: Livelock reproduction (symmetric polite backoff in lockstep)
    {
        constexpr int kPhil = 4;
        constexpr int kMaxAttempts = 500;
        std::mutex forks[kPhil];
        std::barrier<> sync_step(kPhil);
        std::atomic<int> meals{0};
        std::atomic<int> failed_retries{0};

        std::vector<std::thread> phils;
        const auto t0 = Clock::now();
        for (int i = 0; i < kPhil; ++i) {
            phils.emplace_back([&, i]() {
                const int left = i;
                const int right = (i + 1) % kPhil;
                for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
                    forks[left].lock();
                    sync_step.arrive_and_wait();  // Lockstep: everyone holds left fork
                    if (forks[right].try_lock()) {
                        meals.fetch_add(1, std::memory_order_relaxed);
                        forks[right].unlock();
                        forks[left].unlock();
                    } else {
                        failed_retries.fetch_add(1, std::memory_order_relaxed);
                        sync_step.arrive_and_wait();  // All fail & politely drop together
                        forks[left].unlock();
                        sync_step.arrive_and_wait();
                    }
                }
            });
        }
        for (auto& th : phils) {
            th.join();
        }
        const auto t1 = Clock::now();
        std::cout << "  livelock_repro (symmetric lockstep)     | meals="
                  << meals.load() << " | failed_retries=" << failed_retries.load()
                  << " | time=" << elapsed_ms(t0, t1) << " ms\n";
    }

    // Part D: Livelock fix (randomized backoff jitter breaks symmetry)
    {
        constexpr int kPhil = 4;
        constexpr int kMealsEach = 1000;
        std::mutex forks[kPhil];
        std::atomic<int> meals{0};
        std::atomic<int> retries{0};

        std::vector<std::thread> phils;
        const auto t0 = Clock::now();
        for (int i = 0; i < kPhil; ++i) {
            phils.emplace_back([&, i]() {
                const int left = i;
                const int right = (i + 1) % kPhil;
                std::uint32_t rng = 0x9E3779B9U ^ static_cast<std::uint32_t>(i * 7919 + 1);
                int eaten = 0;
                while (eaten < kMealsEach) {
                    forks[left].lock();
                    if (forks[right].try_lock()) {
                        ++eaten;
                        meals.fetch_add(1, std::memory_order_relaxed);
                        forks[right].unlock();
                        forks[left].unlock();
                    } else {
                        forks[left].unlock();
                        retries.fetch_add(1, std::memory_order_relaxed);
                        const std::uint64_t jitter = 16ULL + (xorshift32(rng) & 255U);
                        burn_work(jitter, rng);
                    }
                }
            });
        }
        for (auto& th : phils) {
            th.join();
        }
        const auto t1 = Clock::now();
        std::cout << "  livelock_fixed (random jitter backoff)  | meals="
                  << meals.load() << "/" << (kPhil * kMealsEach)
                  << " | retries=" << retries.load()
                  << " | ok=" << (meals.load() == kPhil * kMealsEach)
                  << " | time=" << elapsed_ms(t0, t1) << " ms\n";
    }
}

// ---------------------------------------------------------------------------
// Mode 2: Starvation & Fairness (TTAS Spinlock vs. FIFO Ticket vs. std::mutex)
// ---------------------------------------------------------------------------
class TtasSpinlock {
    alignas(64) std::atomic<bool> locked_{false};

public:
    void lock() {
        while (locked_.exchange(true, std::memory_order_acquire)) {
            while (locked_.load(std::memory_order_relaxed)) {
            }
        }
    }
    void unlock() { locked_.store(false, std::memory_order_release); }
};

class TicketLock {
    alignas(64) std::atomic<std::uint64_t> next_ticket_{0};
    alignas(64) std::atomic<std::uint64_t> now_serving_{0};

public:
    void lock() {
        const std::uint64_t my_ticket =
            next_ticket_.fetch_add(1, std::memory_order_relaxed);
        while (now_serving_.load(std::memory_order_acquire) != my_ticket) {
        }
    }
    void unlock() {
        now_serving_.fetch_add(1, std::memory_order_release);
    }
};

template <typename LockT>
void measure_fairness(const char* label, int num_threads, std::uint64_t target_total) {
    LockT lk;
    std::uint64_t shared_cntr = 0;
    std::vector<std::uint64_t> per_thread(static_cast<std::size_t>(num_threads), 0);
    std::barrier<> start_bar(num_threads);

    std::vector<std::thread> threads;
    const auto t0 = Clock::now();
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            std::uint64_t local_wins = 0;
            start_bar.arrive_and_wait();
            while (true) {
                lk.lock();
                if (shared_cntr >= target_total) {
                    lk.unlock();
                    break;
                }
                ++shared_cntr;
                lk.unlock();
                ++local_wins;
            }
            per_thread[static_cast<std::size_t>(t)] = local_wins;
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    const auto t1 = Clock::now();

    const auto [min_it, max_it] =
        std::minmax_element(per_thread.begin(), per_thread.end());
    const double ratio =
        (*min_it > 0) ? static_cast<double>(*max_it) / static_cast<double>(*min_it)
                      : 999999.0;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  " << std::left << std::setw(14) << label << std::right
              << " | time=" << std::setw(7) << elapsed_ms(t0, t1) << " ms"
              << " | max/min=" << std::setw(6) << ratio << "x"
              << " | per-T=[";
    for (int t = 0; t < num_threads; ++t) {
        if (t > 0) std::cout << ", ";
        std::cout << per_thread[static_cast<std::size_t>(t)];
    }
    std::cout << "] | ok=" << (shared_cntr == target_total) << "\n";
}

void run_starvation_mode(int num_threads) {
    constexpr std::uint64_t kTarget = 400000ULL;
    std::cout << "=== Mode: starvation (" << num_threads
              << "T competing for " << kTarget << " shared counter increments) ===\n";
    measure_fairness<TtasSpinlock>("ttas_spinlock", num_threads, kTarget);
    measure_fairness<TicketLock>("ticket_fifo", num_threads, kTarget);
    measure_fairness<std::mutex>("std_mutex", num_threads, kTarget);
}

// ---------------------------------------------------------------------------
// Mode 3: Priority Inversion (SCHED_FIFO on CPU 0: PRIO_NONE vs PRIO_INHERIT)
// ---------------------------------------------------------------------------
struct PrioInvCtx {
    pthread_mutex_t mtx;
    std::atomic<bool> low_in_cs{false};
    std::atomic<bool> high_ready_to_lock{false};
    double low_cs_ms = 0.0;
    double med_run_ms = 0.0;
    double high_wait_ms = 0.0;
    std::uint64_t sink = 0;
};

int pin_current_thread_to_cpu(int cpu_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

int spawn_rt_thread(pthread_t* tid, int prio, int cpu_id,
                    void* (*fn)(void*), void* arg) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED);
    pthread_attr_setschedpolicy(&attr, SCHED_FIFO);
    sched_param sp{};
    sp.sched_priority = prio;
    pthread_attr_setschedparam(&attr, &sp);

    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    pthread_attr_setaffinity_np(&attr, sizeof(set), &set);

    const int rc = pthread_create(tid, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    return rc;
}

void* prio_low_worker(void* raw) {
    auto* c = static_cast<PrioInvCtx*>(raw);
    pthread_mutex_lock(&c->mtx);
    const auto t0 = Clock::now();
    c->low_in_cs.store(true, std::memory_order_release);
    // ~6 ms of real CPU work on Cortex-A57 (cannot elapse while preempted)
    c->sink ^= burn_work(1500000ULL, 11ULL);
    const auto t1 = Clock::now();
    c->low_cs_ms = elapsed_ms(t0, t1);
    pthread_mutex_unlock(&c->mtx);
    return nullptr;
}

void* prio_high_worker(void* raw) {
    auto* c = static_cast<PrioInvCtx*>(raw);
    const auto t0 = Clock::now();
    c->high_ready_to_lock.store(true, std::memory_order_release);
    pthread_mutex_lock(&c->mtx);
    const auto t1 = Clock::now();
    c->high_wait_ms = elapsed_ms(t0, t1);
    c->sink ^= burn_work(100000ULL, 33ULL);
    pthread_mutex_unlock(&c->mtx);
    return nullptr;
}

void* prio_med_worker(void* raw) {
    auto* c = static_cast<PrioInvCtx*>(raw);
    const auto t0 = Clock::now();
    // ~49 ms of CPU-bound interference on CPU 0 (never touches mutex)
    c->sink ^= burn_work(12000000ULL, 22ULL);
    const auto t1 = Clock::now();
    c->med_run_ms = elapsed_ms(t0, t1);
    return nullptr;
}

void run_prio_case(const char* label, int protocol) {
    PrioInvCtx ctx{};
    pthread_mutexattr_t mattr;
    pthread_mutexattr_init(&mattr);
    const int prc = pthread_mutexattr_setprotocol(&mattr, protocol);
    pthread_mutex_init(&ctx.mtx, &mattr);
    pthread_mutexattr_destroy(&mattr);

    if (prc != 0) {
        std::cout << "  " << label << " | setprotocol failed (rc=" << prc << ")\n";
        pthread_mutex_destroy(&ctx.mtx);
        return;
    }

    pthread_t t_low{}, t_high{}, t_med{};
    const int rc_l = spawn_rt_thread(&t_low, 10, 0, prio_low_worker, &ctx);
    if (rc_l != 0) {
        std::cout << "  " << label << " | SCHED_FIFO spawn failed (rc=" << rc_l
                  << ", run as root)\n";
        pthread_mutex_destroy(&ctx.mtx);
        return;
    }

    while (!ctx.low_in_cs.load(std::memory_order_acquire)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    spawn_rt_thread(&t_high, 30, 0, prio_high_worker, &ctx);
    while (!ctx.high_ready_to_lock.load(std::memory_order_acquire)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    spawn_rt_thread(&t_med, 20, 0, prio_med_worker, &ctx);

    pthread_join(t_low, nullptr);
    pthread_join(t_high, nullptr);
    pthread_join(t_med, nullptr);
    pthread_mutex_destroy(&ctx.mtx);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "  " << std::left << std::setw(22) << label << std::right
              << " | high_wait=" << std::setw(6) << ctx.high_wait_ms << " ms"
              << " | low_cs=" << std::setw(6) << ctx.low_cs_ms << " ms"
              << " | med_run=" << std::setw(6) << ctx.med_run_ms << " ms\n";
}

void run_prio_inversion_mode() {
    std::cout << "=== Mode: prio_inversion (SCHED_FIFO L=10, M=20, H=30 pinned to CPU 0) ===\n";
    // Keep orchestrator thread on CPU 1 so it is never blocked by RT threads on CPU 0
    if (sysconf(_SC_NPROCESSORS_ONLN) >= 2) {
        pin_current_thread_to_cpu(1);
    }
    run_prio_case("PTHREAD_PRIO_NONE", PTHREAD_PRIO_NONE);
    run_prio_case("PTHREAD_PRIO_INHERIT", PTHREAD_PRIO_INHERIT);

    // Restore affinity to all CPUs
    cpu_set_t all;
    CPU_ZERO(&all);
    const long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    for (long c = 0; c < ncpu; ++c) {
        CPU_SET(static_cast<int>(c), &all);
    }
    pthread_setaffinity_np(pthread_self(), sizeof(all), &all);
}

// ---------------------------------------------------------------------------
// Mode 4: Reader-Writer Locks (std::mutex vs std::shared_mutex vs pthread_rwlock)
// ---------------------------------------------------------------------------
struct SharedRecord {
    static constexpr std::size_t kWords = 64;
    std::uint64_t data[kWords];
    std::uint64_t version = 0;

    SharedRecord() {
        for (std::size_t i = 0; i < kWords; ++i) {
            data[i] = i + 1U;
        }
    }
    std::uint64_t read_scan() const {
        std::uint64_t sum = version;
        for (std::size_t i = 0; i < kWords; ++i) {
            sum += data[i];
        }
        return sum;
    }
    std::uint64_t read_tiny() const { return version; }
    void write_update() {
        ++version;
        for (std::size_t i = 0; i < kWords; ++i) {
            data[i] += 1U;
        }
    }
};

struct StdMutexAdapter {
    std::mutex m;
    void rd_lock() { m.lock(); }
    void rd_unlock() { m.unlock(); }
    void wr_lock() { m.lock(); }
    void wr_unlock() { m.unlock(); }
};

struct SharedMutexAdapter {
    std::shared_mutex m;
    void rd_lock() { m.lock_shared(); }
    void rd_unlock() { m.unlock_shared(); }
    void wr_lock() { m.lock(); }
    void wr_unlock() { m.unlock(); }
};

struct PthreadRwlockAdapter {
    pthread_rwlock_t m = PTHREAD_RWLOCK_INITIALIZER;
    ~PthreadRwlockAdapter() { pthread_rwlock_destroy(&m); }
    void rd_lock() { pthread_rwlock_rdlock(&m); }
    void rd_unlock() { pthread_rwlock_unlock(&m); }
    void wr_lock() { pthread_rwlock_wrlock(&m); }
    void wr_unlock() { pthread_rwlock_unlock(&m); }
};

template <typename AdapterT>
double bench_rw(int num_threads, int ops_per_thread, int write_pct, bool tiny_read,
                std::uint64_t& out_writes, std::uint64_t& out_sink) {
    AdapterT lk;
    SharedRecord rec;
    std::barrier<> start_bar(num_threads);
    std::atomic<std::uint64_t> sink{0};

    std::vector<std::thread> threads;
    Clock::time_point t0{};
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back([&, t]() {
            std::uint32_t rng = 0x13579BDFU ^ static_cast<std::uint32_t>(t * 1013 + 7);
            std::uint64_t local_sink = 0;
            start_bar.arrive_and_wait();
            if (t == 0) {
                t0 = Clock::now();
            }
            start_bar.arrive_and_wait();
            for (int i = 0; i < ops_per_thread; ++i) {
                const bool do_write =
                    (write_pct > 0) &&
                    (static_cast<int>(xorshift32(rng) % 100U) < write_pct);
                if (do_write) {
                    lk.wr_lock();
                    rec.write_update();
                    lk.wr_unlock();
                } else {
                    lk.rd_lock();
                    local_sink += tiny_read ? rec.read_tiny() : rec.read_scan();
                    lk.rd_unlock();
                }
            }
            sink.fetch_add(local_sink, std::memory_order_relaxed);
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    const auto t1 = Clock::now();
    out_writes = rec.version;
    out_sink = sink.load();
    return elapsed_ms(t0, t1);
}

void run_rwlocks_mode(int num_threads) {
    constexpr int kOps = 150000;
    std::cout << "=== Mode: rwlocks (" << num_threads << "T x " << kOps
              << " ops/T) ===\n";
    std::cout << std::fixed << std::setprecision(2);

    struct Workload {
        const char* name;
        int write_pct;
        bool tiny;
    };
    const Workload workloads[] = {
        {"98%R / 2%W (64-word scan)", 2, false},
        {"50%R / 50%W (64-word scan)", 50, false},
        {"100%R / 0%W (1-word tiny)", 0, true},
    };

    for (const auto& w : workloads) {
        std::uint64_t w1 = 0, w2 = 0, w3 = 0;
        std::uint64_t s1 = 0, s2 = 0, s3 = 0;
        const double t_mtx = bench_rw<StdMutexAdapter>(num_threads, kOps, w.write_pct, w.tiny, w1, s1);
        const double t_shm = bench_rw<SharedMutexAdapter>(num_threads, kOps, w.write_pct, w.tiny, w2, s2);
        const double t_prw = bench_rw<PthreadRwlockAdapter>(num_threads, kOps, w.write_pct, w.tiny, w3, s3);

        std::cout << "  [" << w.name << "]\n"
                  << "    std::mutex       | time=" << std::setw(7) << t_mtx
                  << " ms | writes=" << w1 << " | sink=" << (s1 & 0xFFFFULL) << "\n"
                  << "    std::shared_mutex| time=" << std::setw(7) << t_shm
                  << " ms | vs_mutex=" << std::setw(5) << (t_mtx / t_shm)
                  << "x | writes=" << w2 << "\n"
                  << "    pthread_rwlock_t | time=" << std::setw(7) << t_prw
                  << " ms | vs_mutex=" << std::setw(5) << (t_mtx / t_prw)
                  << "x | writes=" << w3 << "\n";
    }
}

// ---------------------------------------------------------------------------
// Mode 5: Locking Patterns — 2PL Bank Ledger & Hand-over-Hand Linked List
// ---------------------------------------------------------------------------
struct alignas(64) Account {
    std::mutex lk;
    std::int64_t balance = 10000;
};

struct ListNode {
    std::mutex lk;
    std::uint64_t val = 0;
    ListNode* next = nullptr;
};

void run_patterns_mode(int num_threads) {
    std::cout << "=== Mode: patterns (SGL vs. 2PL Bank Ledger & Hand-over-Hand List) ===\n";
    std::cout << std::fixed << std::setprecision(2);

    // Part A: Bank Ledger (64 accounts, 200k transfers/thread)
    constexpr std::size_t kAccounts = 64;
    constexpr int kTransfersPerThread = 150000;
    constexpr std::int64_t kInitBal = 10000;
    const std::int64_t kExpectedTotal = static_cast<std::int64_t>(kAccounts) * kInitBal;

    auto run_ledger = [&](bool use_2pl) -> std::pair<double, bool> {
        std::vector<Account> accts(kAccounts);
        std::mutex sgl;
        std::barrier<> start_bar(num_threads);
        std::vector<std::thread> threads;
        Clock::time_point t0{};

        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, t]() {
                std::uint32_t rng = 0x55AA1234U ^ static_cast<std::uint32_t>(t * 4099 + 3);
                start_bar.arrive_and_wait();
                if (t == 0) t0 = Clock::now();
                start_bar.arrive_and_wait();

                for (int i = 0; i < kTransfersPerThread; ++i) {
                    const std::size_t a = xorshift32(rng) & (kAccounts - 1U);
                    std::size_t b = xorshift32(rng) & (kAccounts - 1U);
                    if (a == b) b = (b + 1U) & (kAccounts - 1U);
                    const std::int64_t amt = static_cast<std::int64_t>((xorshift32(rng) & 31U) + 1U);

                    if (!use_2pl) {
                        std::lock_guard<std::mutex> g(sgl);
                        burn_work(64ULL, amt);  // Audit/validation work inside CS
                        accts[a].balance -= amt;
                        accts[b].balance += amt;
                    } else {
                        const std::size_t first = std::min(a, b);
                        const std::size_t second = std::max(a, b);
                        std::lock_guard<std::mutex> g1(accts[first].lk);
                        std::lock_guard<std::mutex> g2(accts[second].lk);
                        burn_work(64ULL, amt);
                        accts[a].balance -= amt;
                        accts[b].balance += amt;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        const auto t1 = Clock::now();

        std::int64_t total = 0;
        for (const auto& ac : accts) total += ac.balance;
        return {elapsed_ms(t0, t1), total == kExpectedTotal};
    };

    const auto [t_sgl_bank, ok_sgl_bank] = run_ledger(false);
    const auto [t_2pl_bank, ok_2pl_bank] = run_ledger(true);
    std::cout << "  bank_ledger SGL (1 lock)   | time=" << std::setw(7) << t_sgl_bank
              << " ms | conservation_ok=" << ok_sgl_bank << "\n";
    std::cout << "  bank_ledger 2PL (64 locks) | time=" << std::setw(7) << t_2pl_bank
              << " ms | speedup=" << std::setw(5) << (t_sgl_bank / t_2pl_bank)
              << "x | conservation_ok=" << ok_2pl_bank << "\n";

    // Part B: Linked List Traversal (SGL vs. Hand-over-Hand Lock Coupling)
    constexpr int kNodes = 64;
    constexpr int kPassesPerThread = 600;
    const std::uint64_t kExpectedNodeVal =
        static_cast<std::uint64_t>(num_threads) * static_cast<std::uint64_t>(kPassesPerThread);

    auto run_list = [&](bool hand_over_hand) -> std::pair<double, bool> {
        std::vector<ListNode> nodes(kNodes);
        for (int i = 0; i < kNodes - 1; ++i) {
            nodes[static_cast<std::size_t>(i)].next = &nodes[static_cast<std::size_t>(i + 1)];
        }
        std::mutex sgl;
        std::barrier<> start_bar(num_threads);
        std::vector<std::thread> threads;
        Clock::time_point t0{};

        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, t]() {
                start_bar.arrive_and_wait();
                if (t == 0) t0 = Clock::now();
                start_bar.arrive_and_wait();

                for (int p = 0; p < kPassesPerThread; ++p) {
                    if (!hand_over_hand) {
                        std::lock_guard<std::mutex> g(sgl);
                        ListNode* cur = &nodes[0];
                        while (cur != nullptr) {
                            burn_work(64ULL, cur->val);
                            ++cur->val;
                            cur = cur->next;
                        }
                    } else {
                        ListNode* cur = &nodes[0];
                        cur->lk.lock();
                        while (cur != nullptr) {
                            burn_work(64ULL, cur->val);
                            ++cur->val;
                            ListNode* nxt = cur->next;
                            if (nxt != nullptr) {
                                nxt->lk.lock();
                            }
                            cur->lk.unlock();
                            cur = nxt;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        const auto t1 = Clock::now();

        bool all_ok = true;
        for (const auto& nd : nodes) {
            if (nd.val != kExpectedNodeVal) all_ok = false;
        }
        return {elapsed_ms(t0, t1), all_ok};
    };

    const auto [t_sgl_list, ok_sgl_list] = run_list(false);
    const auto [t_hoh_list, ok_hoh_list] = run_list(true);
    std::cout << "  linked_list SGL (1 lock)   | time=" << std::setw(7) << t_sgl_list
              << " ms | ok=" << ok_sgl_list << "\n";
    std::cout << "  linked_list Hand-over-Hand | time=" << std::setw(7) << t_hoh_list
              << " ms | speedup=" << std::setw(5) << (t_sgl_list / t_hoh_list)
              << "x | ok=" << ok_hoh_list << "\n";
}

// ---------------------------------------------------------------------------
// Mode 6: STL Thread Safety (vector<int> vs vector<bool>, map::find vs [])
// ---------------------------------------------------------------------------
void run_threadsafety_mode(int num_threads) {
    std::cout << "=== Mode: threadsafety (STL Guarantees & Pitfalls) ===\n";

    // Part A: Disjoint element writes on std::vector<int> (SAFE per C++ standard)
    {
        constexpr std::size_t kN = 100000;
        std::vector<int> vec_int(kN, 0);
        std::vector<std::thread> threads;
        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, t]() {
                for (std::size_t i = static_cast<std::size_t>(t);
                     i < kN;
                     i += static_cast<std::size_t>(num_threads)) {
                    vec_int[i] = 1;
                }
            });
        }
        for (auto& th : threads) th.join();
        const std::size_t set_cnt = static_cast<std::size_t>(
            std::count(vec_int.begin(), vec_int.end(), 1));
        std::cout << "  vector<int>  disjoint writes | set=" << set_cnt
                  << "/" << kN << " | lost=" << (kN - set_cnt)
                  << " | safe_per_standard=1\n";
    }

    // Part B: Disjoint element writes on std::vector<bool> (UNSAFE bit-packing race!)
    {
        constexpr std::size_t kN = 100000;
        std::vector<bool> vec_bool(kN, false);
        std::barrier<> start_bar(num_threads);
        std::vector<std::thread> threads;
        for (int t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, t]() {
                start_bar.arrive_and_wait();
                for (std::size_t i = static_cast<std::size_t>(t);
                     i < kN;
                     i += static_cast<std::size_t>(num_threads)) {
                    vec_bool[i] = true;
                }
            });
        }
        for (auto& th : threads) th.join();
        std::size_t set_cnt = 0;
        for (std::size_t i = 0; i < kN; ++i) {
            if (vec_bool[i]) ++set_cnt;
        }
        std::cout << "  vector<bool> disjoint writes | set=" << set_cnt
                  << "/" << kN << " | lost=" << (kN - set_cnt)
                  << " | bit_packing_race=" << (set_cnt != kN) << "\n";
    }

    // Part C: std::map under shared_mutex (const find() is safe; operator[] mutates!)
    {
        std::map<int, int> m;
        std::shared_mutex lk;
        constexpr int kKeys = 2000;
        std::atomic<int> found_sum{0};
        std::atomic<int> misses{0};

        std::thread writer([&]() {
            for (int i = 0; i < kKeys; ++i) {
                std::unique_lock<std::shared_mutex> ul(lk);
                m.emplace(i, i);
            }
        });

        std::vector<std::thread> readers;
        for (int r = 0; r < std::max(1, num_threads - 1); ++r) {
            readers.emplace_back([&]() {
                const std::map<int, int>& cm = m;  // Enforces const-only access (find OK, [] rejected)
                int local_hits = 0;
                int local_misses = 0;
                for (int i = 0; i < kKeys; ++i) {
                    std::shared_lock<std::shared_mutex> sl(lk);
                    auto it = cm.find(i);
                    if (it != cm.end()) {
                        local_hits += (it->second == i) ? 1 : 0;
                    } else {
                        ++local_misses;
                    }
                }
                found_sum.fetch_add(local_hits, std::memory_order_relaxed);
                misses.fetch_add(local_misses, std::memory_order_relaxed);
            });
        }

        writer.join();
        for (auto& rd : readers) rd.join();
        std::cout << "  map<int,int> const find()    | final_size=" << m.size()
                  << "/" << kKeys << " | reader_hits=" << found_sum.load()
                  << " | concurrent_misses=" << misses.load()
                  << " | ok=" << (m.size() == kKeys) << "\n";
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    const char* mode = (argc > 1) ? argv[1] : "all";
    const int num_threads = (argc > 2) ? std::atoi(argv[2]) : 4;

    if (num_threads <= 0) {
        std::cerr << "Usage: " << argv[0]
                  << " [all|deadlock_livelock|starvation|prio_inversion|rwlocks|patterns|threadsafety]"
                  << " [num_threads]\n";
        return 1;
    }

    const bool run_all = (std::strcmp(mode, "all") == 0);
    bool matched = false;

    if (run_all || std::strcmp(mode, "deadlock_livelock") == 0) {
        run_deadlock_livelock_mode();
        matched = true;
    }
    if (run_all || std::strcmp(mode, "starvation") == 0) {
        run_starvation_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "prio_inversion") == 0) {
        run_prio_inversion_mode();
        matched = true;
    }
    if (run_all || std::strcmp(mode, "rwlocks") == 0) {
        run_rwlocks_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "patterns") == 0) {
        run_patterns_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "threadsafety") == 0) {
        run_threadsafety_mode(num_threads);
        matched = true;
    }

    if (!matched) {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}

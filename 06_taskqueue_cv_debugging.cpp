#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <queue>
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
// Lecture 9 (Spinning) vs. Lecture 10 (Condition Variable Monitor) Task Queues
// ---------------------------------------------------------------------------
template <typename T>
class SpinTaskQueue {
    std::queue<T> q_;
    std::mutex lk_;
    bool closed_ = false;
    std::atomic<std::uint64_t> empty_polls_{0};

public:
    void push(T val) {
        lk_.lock();
        q_.push(std::move(val));
        lk_.unlock();
    }

    void close() {
        lk_.lock();
        closed_ = true;
        lk_.unlock();
    }

    bool pop(T& out) {
        while (true) {
            lk_.lock();
            if (!q_.empty()) {
                out = std::move(q_.front());
                q_.pop();
                lk_.unlock();
                return true;
            }
            if (closed_) {
                lk_.unlock();
                return false;
            }
            lk_.unlock();
            empty_polls_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    std::uint64_t empty_polls() const {
        return empty_polls_.load(std::memory_order_relaxed);
    }
};

template <typename T>
class CvTaskQueue {
    std::queue<T> q_;
    std::mutex lk_;
    std::condition_variable_any cv_;
    bool closed_ = false;
    std::atomic<std::uint64_t> wait_calls_{0};

public:
    void push(T val) {
        lk_.lock();
        q_.push(std::move(val));
        cv_.notify_one();
        lk_.unlock();
    }

    void close() {
        lk_.lock();
        closed_ = true;
        cv_.notify_all();
        lk_.unlock();
    }

    bool pop(T& out) {
        lk_.lock();
        while (q_.empty() && !closed_) {
            wait_calls_.fetch_add(1, std::memory_order_relaxed);
            cv_.wait(lk_);
        }
        if (q_.empty() && closed_) {
            lk_.unlock();
            return false;
        }
        out = std::move(q_.front());
        q_.pop();
        lk_.unlock();
        return true;
    }

    std::uint64_t wait_calls() const {
        return wait_calls_.load(std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// Mode 1: Spinning Task Queue vs. Condition-Variable Monitor Task Queue
// ---------------------------------------------------------------------------
struct SimpleTask {
    std::uint64_t id;
    std::uint64_t work_iters;
};

template <typename QueueT>
struct QueueBenchResult {
    double wall_ms;
    std::uint64_t completed;
    std::uint64_t checksum;
    std::uint64_t idle_events;
};

template <typename QueueT>
QueueBenchResult<QueueT> bench_task_queue(int num_consumers,
                                          int num_tasks,
                                          std::uint64_t work_iters,
                                          int producer_pause_us,
                                          bool is_spin) {
    QueueT tq;
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> checksum{0};
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(num_consumers));

    const auto t0 = Clock::now();
    for (int c = 0; c < num_consumers; ++c) {
        workers.emplace_back([&]() {
            SimpleTask task{};
            std::uint64_t local_cnt = 0;
            std::uint64_t local_chk = 0;
            while (tq.pop(task)) {
                local_chk ^= burn_work(task.work_iters, task.id + 1ULL);
                ++local_cnt;
            }
            completed.fetch_add(local_cnt, std::memory_order_relaxed);
            checksum.fetch_xor(local_chk, std::memory_order_relaxed);
        });
    }

    for (int i = 0; i < num_tasks; ++i) {
        if (producer_pause_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(producer_pause_us));
        }
        tq.push(SimpleTask{static_cast<std::uint64_t>(i), work_iters});
    }
    tq.close();

    for (auto& w : workers) {
        w.join();
    }
    const auto t1 = Clock::now();

    std::uint64_t idle_cnt = 0;
    if constexpr (std::is_same_v<QueueT, SpinTaskQueue<SimpleTask>>) {
        idle_cnt = tq.empty_polls();
    } else {
        idle_cnt = tq.wait_calls();
    }
    (void)is_spin;
    return {elapsed_ms(t0, t1), completed.load(), checksum.load(), idle_cnt};
}

void run_spin_vs_cv_mode(int num_threads) {
    const int consumers = std::max(1, num_threads - 1);
    std::cout << "=== Mode: spin_vs_cv (1 producer + " << consumers
              << " consumers) ===\n";
    std::cout << std::fixed << std::setprecision(2);

    // Workload A: Trickle / bursty producer (500 tasks, 100 us pause between pushes)
    {
        constexpr int kTasks = 400;
        constexpr std::uint64_t kWork = 1000;
        const auto sp = bench_task_queue<SpinTaskQueue<SimpleTask>>(consumers, kTasks, kWork, 100, true);
        const auto cv = bench_task_queue<CvTaskQueue<SimpleTask>>(consumers, kTasks, kWork, 100, false);
        std::cout << "  [Trickle producer: " << kTasks << " tasks, 100us inter-arrival]\n"
                  << "    SpinTaskQueue | time=" << std::setw(7) << sp.wall_ms
                  << " ms | empty_polls=" << sp.idle_events
                  << " | ok=" << (sp.completed == kTasks) << "\n"
                  << "    CvTaskQueue   | time=" << std::setw(7) << cv.wall_ms
                  << " ms | cv_waits=" << cv.idle_events
                  << " | ok=" << (cv.completed == kTasks && cv.checksum == sp.checksum) << "\n";
    }

    // Workload B: High-throughput batch (20000 tasks, 0 us pause)
    {
        constexpr int kTasks = 20000;
        constexpr std::uint64_t kWork = 250;
        const auto sp = bench_task_queue<SpinTaskQueue<SimpleTask>>(consumers, kTasks, kWork, 0, true);
        const auto cv = bench_task_queue<CvTaskQueue<SimpleTask>>(consumers, kTasks, kWork, 0, false);
        std::cout << "  [Batch producer: " << kTasks << " tasks, 0us inter-arrival]\n"
                  << "    SpinTaskQueue | time=" << std::setw(7) << sp.wall_ms
                  << " ms | empty_polls=" << sp.idle_events
                  << " | ok=" << (sp.completed == kTasks) << "\n"
                  << "    CvTaskQueue   | time=" << std::setw(7) << cv.wall_ms
                  << " ms | cv_waits=" << cv.idle_events
                  << " | speedup=" << std::setw(4) << (sp.wall_ms / cv.wall_ms) << "x"
                  << " | ok=" << (cv.completed == kTasks && cv.checksum == sp.checksum) << "\n";
    }
}

// ---------------------------------------------------------------------------
// Mode 2: Spurious / Stolen Wakeup — `if` Bug vs. `while` Predicate Recheck
// ---------------------------------------------------------------------------
void run_spurious_wakeup_mode(int num_threads) {
    const int consumers = std::max(2, num_threads);
    constexpr int kRounds = 200;
    std::cout << "=== Mode: spurious_wakeup (" << consumers
              << " consumers, " << kRounds << " single-item broadcasts) ===\n";

    // Part A: Buggy `if (q.empty()) cv.wait(lk);` (no recheck after wakeup)
    {
        std::queue<int> q;
        std::mutex lk;
        std::condition_variable_any cv;
        std::condition_variable_any prod_cv;
        int waiting = 0;
        int round_acks = 0;
        bool done = false;
        int consumed = 0;
        int empty_fallthroughs = 0;

        std::vector<std::thread> ths;
        for (int c = 0; c < consumers; ++c) {
            ths.emplace_back([&]() {
                while (true) {
                    lk.lock();
                    if (done && q.empty()) {
                        lk.unlock();
                        break;
                    }
                    if (q.empty()) {
                        ++waiting;
                        prod_cv.notify_one();
                        cv.wait(lk);
                        --waiting;
                    }
                    if (done && q.empty()) {
                        lk.unlock();
                        break;
                    }
                    // BUG DEMONSTRATION: `if` did not recheck q.empty()!
                    if (q.empty()) {
                        ++empty_fallthroughs;  // Would UB/crash on q.front()/q.pop()
                    } else {
                        q.pop();
                        ++consumed;
                    }
                    ++round_acks;
                    prod_cv.notify_one();
                    lk.unlock();
                }
            });
        }

        for (int r = 0; r < kRounds; ++r) {
            lk.lock();
            while (waiting < consumers) {
                prod_cv.wait(lk);
            }
            round_acks = 0;
            q.push(r);
            cv.notify_all();  // Wake all consumers for 1 item
            while (round_acks < consumers) {
                prod_cv.wait(lk);
            }
            lk.unlock();
        }
        lk.lock();
        done = true;
        cv.notify_all();
        lk.unlock();
        for (auto& th : ths) th.join();

        std::cout << "  buggy_if_check    | consumed=" << consumed << "/" << kRounds
                  << " | empty_fallthroughs=" << empty_fallthroughs
                  << " (expected ~" << kRounds * (consumers - 1) << ")\n";
    }

    // Part B: Correct `while (q.empty() && !done) cv.wait(lk);`
    {
        std::queue<int> q;
        std::mutex lk;
        std::condition_variable_any cv;
        std::condition_variable_any prod_cv;
        int waiting = 0;
        bool done = false;
        int consumed = 0;
        int rechecked_empty = 0;

        std::vector<std::thread> ths;
        for (int c = 0; c < consumers; ++c) {
            ths.emplace_back([&]() {
                while (true) {
                    lk.lock();
                    while (q.empty() && !done) {
                        ++waiting;
                        prod_cv.notify_one();
                        cv.wait(lk);
                        --waiting;
                        if (q.empty() && !done) {
                            ++rechecked_empty;
                        }
                    }
                    if (q.empty() && done) {
                        lk.unlock();
                        break;
                    }
                    q.pop();
                    ++consumed;
                    lk.unlock();
                }
            });
        }

        for (int r = 0; r < kRounds; ++r) {
            lk.lock();
            while (waiting < consumers || !q.empty()) {
                prod_cv.wait(lk);
            }
            q.push(r);
            cv.notify_all();
            lk.unlock();
        }
        lk.lock();
        while (!q.empty()) {
            prod_cv.wait(lk);
        }
        done = true;
        cv.notify_all();
        lk.unlock();
        for (auto& th : ths) th.join();

        std::cout << "  correct_while_loop| consumed=" << consumed << "/" << kRounds
                  << " | rechecked_empty_wakeups=" << rechecked_empty
                  << " | empty_fallthroughs=0 | ok=" << (consumed == kRounds) << "\n";
    }
}

// ---------------------------------------------------------------------------
// Mode 3: Task-Oriented / Dataflow DAG (Word Popularity Task Graph, Lecture 9)
// ---------------------------------------------------------------------------
std::uint64_t hist_checksum(const std::vector<std::uint64_t>& h) {
    std::uint64_t s = 0;
    for (std::size_t i = 0; i < h.size(); ++i) {
        s += h[i] * (i + 1U);
    }
    return s;
}

void run_task_graph_mode(int num_threads) {
    constexpr std::size_t kDocs = 64;
    constexpr std::size_t kWordsPerDoc = 16384;
    constexpr std::size_t kVocab = 1024;
    constexpr std::size_t kShards = 8;
    constexpr std::size_t kDocsPerShard = kDocs / kShards;

    std::vector<std::vector<std::uint16_t>> corpus(
        kDocs, std::vector<std::uint16_t>(kWordsPerDoc));
    std::uint32_t rng = 0x2468ACE0U;
    for (std::size_t d = 0; d < kDocs; ++d) {
        for (std::size_t w = 0; w < kWordsPerDoc; ++w) {
            corpus[d][w] = static_cast<std::uint16_t>(xorshift32(rng) & (kVocab - 1U));
        }
    }

    // Sequential reference
    std::vector<std::uint64_t> ref_hist(kVocab, 0);
    const auto s0 = Clock::now();
    for (const auto& doc : corpus) {
        for (std::uint16_t w : doc) {
            ++ref_hist[w];
        }
    }
    const auto s1 = Clock::now();
    const double t_seq = elapsed_ms(s0, s1);
    const std::uint64_t ref_chk = hist_checksum(ref_hist);

    // Dataflow DAG executed via CvTaskQueue + worker pool
    enum class TaskKind { READ_CORPUS, COUNT_DOC, MERGE_SHARD, FINAL_DONE };
    struct DagTask {
        TaskKind kind;
        std::size_t id;
    };

    CvTaskQueue<DagTask> tq;
    std::vector<std::vector<std::uint64_t>> doc_hists(
        kDocs, std::vector<std::uint64_t>(kVocab, 0));
    std::vector<std::vector<std::uint64_t>> shard_hists(
        kShards, std::vector<std::uint64_t>(kVocab, 0));
    std::vector<std::uint64_t> final_hist(kVocab, 0);

    std::atomic<int> corpus_ready{0};
    std::atomic<int> shard_deps[kShards];
    for (std::size_t s = 0; s < kShards; ++s) {
        shard_deps[s].store(static_cast<int>(kDocsPerShard), std::memory_order_relaxed);
    }
    std::atomic<int> final_deps{static_cast<int>(kShards)};
    std::atomic<int> dep_violations{0};
    std::atomic<int> tasks_executed{0};

    std::vector<std::thread> pool;
    const auto d0 = Clock::now();
    for (int t = 0; t < num_threads; ++t) {
        pool.emplace_back([&]() {
            DagTask task{};
            while (tq.pop(task)) {
                tasks_executed.fetch_add(1, std::memory_order_relaxed);
                switch (task.kind) {
                    case TaskKind::READ_CORPUS:
                        corpus_ready.store(1, std::memory_order_release);
                        for (std::size_t d = 0; d < kDocs; ++d) {
                            tq.push({TaskKind::COUNT_DOC, d});
                        }
                        break;

                    case TaskKind::COUNT_DOC: {
                        if (corpus_ready.load(std::memory_order_acquire) != 1) {
                            dep_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        const std::size_t d = task.id;
                        auto& h = doc_hists[d];
                        for (std::uint16_t w : corpus[d]) {
                            ++h[w];
                        }
                        const std::size_t shard = d / kDocsPerShard;
                        if (shard_deps[shard].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            tq.push({TaskKind::MERGE_SHARD, shard});
                        }
                        break;
                    }

                    case TaskKind::MERGE_SHARD: {
                        const std::size_t s = task.id;
                        if (shard_deps[s].load(std::memory_order_acquire) != 0) {
                            dep_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        auto& sh = shard_hists[s];
                        const std::size_t d_beg = s * kDocsPerShard;
                        for (std::size_t d = d_beg; d < d_beg + kDocsPerShard; ++d) {
                            for (std::size_t i = 0; i < kVocab; ++i) {
                                sh[i] += doc_hists[d][i];
                            }
                        }
                        if (final_deps.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                            tq.push({TaskKind::FINAL_DONE, 0});
                        }
                        break;
                    }

                    case TaskKind::FINAL_DONE:
                        if (final_deps.load(std::memory_order_acquire) != 0) {
                            dep_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        for (std::size_t s = 0; s < kShards; ++s) {
                            for (std::size_t i = 0; i < kVocab; ++i) {
                                final_hist[i] += shard_hists[s][i];
                            }
                        }
                        tq.close();
                        break;
                }
            }
        });
    }

    tq.push({TaskKind::READ_CORPUS, 0});
    for (auto& w : pool) {
        w.join();
    }
    const auto d1 = Clock::now();
    const double t_dag = elapsed_ms(d0, d1);

    std::cout << "=== Mode: task_graph (Word Popularity DAG: 1 -> 64 -> 8 -> 1 = 74 tasks) ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  sequential (1T) | time=" << t_seq << " ms | chk=" << ref_chk << "\n";
    std::cout << "  dag_pool   (" << num_threads << "T) | time=" << t_dag
              << " ms | speedup=" << (t_seq / t_dag) << "x"
              << " | tasks=" << tasks_executed.load() << "/74"
              << " | dep_violations=" << dep_violations.load()
              << " | ok=" << (final_hist == ref_hist && dep_violations.load() == 0) << "\n";
}

// ---------------------------------------------------------------------------
// Mode 4: Lecture 11 Two-Lock Happens-Before Segment Race (for DRD / analysis)
// ---------------------------------------------------------------------------
void run_hb_race_case(bool buggy, int iters) {
    int a = 0;
    int b = 0;
    std::mutex lk_a;
    std::mutex lk_b;

    std::thread t1([&]() {
        for (int i = 0; i < iters; ++i) {
            lk_a.lock();
            ++a;
            lk_a.unlock();

            lk_b.lock();
            ++b;
            lk_b.unlock();
        }
    });

    std::thread t2([&]() {
        for (int i = 0; i < iters; ++i) {
            lk_a.lock();
            ++a;
            lk_a.unlock();

            lk_b.lock();
            if (buggy) {
                ++a;  // BUG (Lecture 11 slide 21): writes `a` under `lk_b` -> incomparable HB!
            } else {
                ++b;  // FIXED: `lk_a` protects `a`, `lk_b` protects `b`
            }
            lk_b.unlock();
        }
    });

    t1.join();
    t2.join();

    if (buggy) {
        const int exp_a = 3 * iters;
        std::cout << "  hb_race_buggy (T2 increments `a` under lk_b) | a=" << a
                  << "/" << exp_a << " (lost=" << (exp_a - a) << ") | b=" << b
                  << "/" << iters << "\n";
    } else {
        const int exp = 2 * iters;
        std::cout << "  hb_race_fixed (lk_a->a, lk_b->b)             | a=" << a
                  << "/" << exp << " | b=" << b << "/" << exp
                  << " | ok=" << (a == exp && b == exp) << "\n";
    }
}

void run_barrier_drd_check(int iters) {
    int x = 0;
    std::barrier<> bar(2);
    std::thread t1([&]() {
        for (int i = 0; i < iters; ++i) {
            if ((i % 2) == 0) {
                ++x;
            }
            bar.arrive_and_wait();
        }
    });
    std::thread t2([&]() {
        for (int i = 0; i < iters; ++i) {
            if ((i % 2) == 1) {
                ++x;
            }
            bar.arrive_and_wait();
        }
    });
    t1.join();
    t2.join();
    std::cout << "  barrier_phases (Lecture 11 slide 14)         | x=" << x
              << "/" << iters << " | ok=" << (x == iters) << "\n";
}

void run_hb_race_mode(int iters) {
    std::cout << "=== Mode: hb_race (Lecture 11 Happens-Before Segments, iters="
              << iters << ") ===\n";
    run_hb_race_case(true, iters);
    run_hb_race_case(false, iters);
    run_barrier_drd_check(std::min(iters, 2000));
}

// ---------------------------------------------------------------------------
// Mode 5: Nondeterministic Heisenbug for Live GDB Debugging (Lecture 9)
// ---------------------------------------------------------------------------
struct SharedPayload {
    int magic;
    int value;
};

SharedPayload* g_heisen_ptr = nullptr;

void run_heisenbug_mode(int iters) {
    std::cout << "=== Mode: heisenbug (Unsynchronized TOCTOU Pointer Race for GDB) ===\n"
              << std::flush;
    SharedPayload obj{0x12345678, 7};
    std::atomic<bool> stop{false};
    std::uint64_t reads = 0;
    std::uint64_t sum = 0;

    std::thread writer([&]() {
        for (int i = 0; i < iters && !stop.load(std::memory_order_relaxed); ++i) {
            g_heisen_ptr = &obj;
            asm volatile("" ::: "memory");
            g_heisen_ptr = nullptr;
            asm volatile("" ::: "memory");
        }
        stop.store(true, std::memory_order_relaxed);
    });

    std::thread reader([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            if (g_heisen_ptr != nullptr) {
                asm volatile("" ::: "memory");
                // Intentional TOCTOU race: g_heisen_ptr can turn NULL here -> SIGSEGV
                sum += static_cast<std::uint64_t>(g_heisen_ptr->value);
                ++reads;
            }
        }
    });

    writer.join();
    reader.join();
    std::cout << "  survived without SIGSEGV! reads=" << reads << " sum=" << sum << "\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    const char* mode = (argc > 1) ? argv[1] : "all";
    const int num_threads = (argc > 2) ? std::atoi(argv[2]) : 4;
    const int iters = (argc > 3) ? std::atoi(argv[3]) : 100000;

    if (num_threads <= 0 || iters <= 0) {
        std::cerr << "Usage: " << argv[0]
                  << " [all|spin_vs_cv|spurious_wakeup|task_graph|hb_race|hb_race_buggy|hb_race_fixed|barrier_drd|heisenbug]"
                  << " [num_threads] [iters]\n";
        return 1;
    }

    const bool run_all = (std::strcmp(mode, "all") == 0);
    bool matched = false;

    if (run_all || std::strcmp(mode, "spin_vs_cv") == 0) {
        run_spin_vs_cv_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "spurious_wakeup") == 0) {
        run_spurious_wakeup_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "task_graph") == 0) {
        run_task_graph_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "hb_race") == 0) {
        run_hb_race_mode(iters);
        matched = true;
    }
    if (std::strcmp(mode, "hb_race_buggy") == 0) {
        run_hb_race_case(true, iters);
        matched = true;
    }
    if (std::strcmp(mode, "hb_race_fixed") == 0) {
        run_hb_race_case(false, iters);
        matched = true;
    }
    if (std::strcmp(mode, "barrier_drd") == 0) {
        run_barrier_drd_check(iters);
        matched = true;
    }
    if (std::strcmp(mode, "heisenbug") == 0) {
        run_heisenbug_mode(iters);
        matched = true;
    }

    if (!matched) {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}

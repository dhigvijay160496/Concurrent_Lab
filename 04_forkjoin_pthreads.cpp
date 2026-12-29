#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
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

struct alignas(64) PaddedU64 {
    std::uint64_t value = 0;
};

// ---------------------------------------------------------------------------
// Mode 1: OS vs. Hardware Threads & Shared vs. Private Thread State
// ---------------------------------------------------------------------------
int g_shared_global = 42;

struct OsProbeArg {
    int tid_idx;
    int* heap_ptr;
    pid_t pid;
    long linux_tid;
    pthread_t ptid;
    int cpu;
    const void* global_addr;
    const void* heap_addr;
    const void* stack_addr;
};

void* os_probe_worker(void* raw) {
    auto* arg = static_cast<OsProbeArg*>(raw);
    int local_stack_var = arg->tid_idx;
    arg->pid = getpid();
    arg->linux_tid = syscall(SYS_gettid);
    arg->ptid = pthread_self();
    arg->cpu = sched_getcpu();
    arg->global_addr = &g_shared_global;
    arg->heap_addr = arg->heap_ptr;
    arg->stack_addr = &local_stack_var;
    return nullptr;
}

void run_os_mode(int num_threads) {
    const long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    const unsigned hw_conc = std::thread::hardware_concurrency();
    int* heap_var = new int(99);
    int main_stack_var = 0;

    std::cout << "=== Mode: os (Shared vs. Private Thread State) ===\n";
    std::cout << "Main PID=" << getpid()
              << " | Main Linux TID=" << syscall(SYS_gettid)
              << " | sysconf(_SC_NPROCESSORS_ONLN)=" << online_cpus
              << " | hardware_concurrency=" << hw_conc << "\n";
    std::cout << "Main addrs: &global=" << static_cast<const void*>(&g_shared_global)
              << " | heap=" << static_cast<const void*>(heap_var)
              << " | &stack=" << static_cast<const void*>(&main_stack_var) << "\n";

    std::vector<pthread_t> threads(static_cast<std::size_t>(num_threads));
    std::vector<OsProbeArg> args(static_cast<std::size_t>(num_threads));

    for (int i = 0; i < num_threads; ++i) {
        args[static_cast<std::size_t>(i)].tid_idx = i;
        args[static_cast<std::size_t>(i)].heap_ptr = heap_var;
        pthread_create(&threads[static_cast<std::size_t>(i)], nullptr,
                       os_probe_worker, &args[static_cast<std::size_t>(i)]);
    }
    for (int i = 0; i < num_threads; ++i) {
        pthread_join(threads[static_cast<std::size_t>(i)], nullptr);
    }

    for (const auto& a : args) {
        std::cout << "  T" << a.tid_idx
                  << " | PID=" << a.pid
                  << " | TID=" << a.linux_tid
                  << " | CPU=" << a.cpu
                  << " | &global=" << a.global_addr
                  << " | heap=" << a.heap_addr
                  << " | &stack=" << a.stack_addr << "\n";
    }
    delete heap_var;
}

// ---------------------------------------------------------------------------
// Mode 2: Fork-Join Word Popularity (Sequential vs. Per-Doc vs. Chunked)
// ---------------------------------------------------------------------------
constexpr std::size_t kNumDocs = 256;
constexpr std::size_t kWordsPerDoc = 8192;
constexpr std::size_t kVocabSize = 1024;

struct DocRangeArg {
    const std::vector<std::vector<std::uint16_t>>* corpus;
    std::size_t doc_begin;
    std::size_t doc_end;
};

void* wordcount_worker(void* raw) {
    const auto* arg = static_cast<const DocRangeArg*>(raw);
    auto* table = new std::vector<std::uint64_t>(kVocabSize, 0);
    for (std::size_t d = arg->doc_begin; d < arg->doc_end; ++d) {
        const auto& doc = (*arg->corpus)[d];
        for (std::uint16_t word : doc) {
            ++(*table)[word];
        }
    }
    return table;
}

std::uint64_t table_checksum(const std::vector<std::uint64_t>& t) {
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
        sum += t[i] * (i + 1U);
    }
    return sum;
}

void run_wordcount_mode(int num_threads) {
    std::vector<std::vector<std::uint16_t>> corpus(
        kNumDocs, std::vector<std::uint16_t>(kWordsPerDoc));
    std::uint32_t rng = 0x12345678U;
    for (std::size_t d = 0; d < kNumDocs; ++d) {
        for (std::size_t w = 0; w < kWordsPerDoc; ++w) {
            corpus[d][w] = static_cast<std::uint16_t>(xorshift32(rng) & (kVocabSize - 1U));
        }
    }

    // 1. Sequential baseline
    std::vector<std::uint64_t> seq_counts(kVocabSize, 0);
    const auto s0 = Clock::now();
    for (const auto& doc : corpus) {
        for (std::uint16_t word : doc) {
            ++seq_counts[word];
        }
    }
    const auto s1 = Clock::now();
    const double t_seq = elapsed_ms(s0, s1);
    const std::uint64_t ref_total =
        std::accumulate(seq_counts.begin(), seq_counts.end(), std::uint64_t{0});
    const std::uint64_t ref_chk = table_checksum(seq_counts);

    // 2. Naive 1-thread-per-document fork-join (Lecture 5 slide 16)
    std::vector<pthread_t> doc_threads(kNumDocs);
    std::vector<DocRangeArg> doc_args(kNumDocs);
    std::vector<std::uint64_t> perdoc_counts(kVocabSize, 0);
    const auto d0 = Clock::now();
    for (std::size_t d = 0; d < kNumDocs; ++d) {
        doc_args[d] = {&corpus, d, d + 1};
        pthread_create(&doc_threads[d], nullptr, wordcount_worker, &doc_args[d]);
    }
    for (std::size_t d = 0; d < kNumDocs; ++d) {
        void* ret = nullptr;
        pthread_join(doc_threads[d], &ret);
        auto* partial = static_cast<std::vector<std::uint64_t>*>(ret);
        for (std::size_t i = 0; i < kVocabSize; ++i) {
            perdoc_counts[i] += (*partial)[i];
        }
        delete partial;
    }
    const auto d1 = Clock::now();
    const double t_perdoc = elapsed_ms(d0, d1);

    // 3. Chunked P-thread fork-join
    const std::size_t p_cnt = static_cast<std::size_t>(num_threads);
    std::vector<pthread_t> chunk_threads(p_cnt);
    std::vector<DocRangeArg> chunk_args(p_cnt);
    std::vector<std::uint64_t> chunk_counts(kVocabSize, 0);
    const auto c0 = Clock::now();
    for (std::size_t t = 0; t < p_cnt; ++t) {
        const std::size_t b = (t * kNumDocs) / p_cnt;
        const std::size_t e = ((t + 1) * kNumDocs) / p_cnt;
        chunk_args[t] = {&corpus, b, e};
        pthread_create(&chunk_threads[t], nullptr, wordcount_worker, &chunk_args[t]);
    }
    for (std::size_t t = 0; t < p_cnt; ++t) {
        void* ret = nullptr;
        pthread_join(chunk_threads[t], &ret);
        auto* partial = static_cast<std::vector<std::uint64_t>*>(ret);
        for (std::size_t i = 0; i < kVocabSize; ++i) {
            chunk_counts[i] += (*partial)[i];
        }
        delete partial;
    }
    const auto c1 = Clock::now();
    const double t_chunk = elapsed_ms(c0, c1);

    std::cout << "=== Mode: wordcount (" << kNumDocs << " docs x " << kWordsPerDoc
              << " words = " << ref_total << " words) ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  sequential  (1T)    | time=" << t_seq
              << " ms | speedup=1.00x | ok=" << (ref_total == kNumDocs * kWordsPerDoc)
              << " | chk=" << ref_chk << "\n";
    std::cout << "  per_doc     (256T)  | time=" << t_perdoc
              << " ms | speedup=" << (t_seq / t_perdoc)
              << "x | ok=" << (perdoc_counts == seq_counts)
              << " | chk=" << table_checksum(perdoc_counts) << "\n";
    std::cout << "  chunked     (" << num_threads << "T)    | time=" << t_chunk
              << " ms | speedup=" << (t_seq / t_chunk)
              << "x | ok=" << (chunk_counts == seq_counts)
              << " | chk=" << table_checksum(chunk_counts) << "\n";
}

// ---------------------------------------------------------------------------
// Mode 3: Barrier Turn-Taking Ordering (Lecture 5 & 6)
// ---------------------------------------------------------------------------
void run_barrier_order_mode() {
    constexpr int kRounds = 1000;
    int x = 0;  // Intentionally non-atomic: ordered strictly by std::barrier
    std::barrier<> bar(2);

    std::cout << "=== Mode: barrier_order (2 threads, " << kRounds
              << " rounds, non-atomic x) ===\n  first 8 turns: ";

    std::thread t1([&]() {
        for (int i = 0; i < kRounds; ++i) {
            ++x;
            if (i < 4) {
                std::cout << "T1:" << x << " " << std::flush;
            }
            bar.arrive_and_wait();
            // T2's turn
            bar.arrive_and_wait();
        }
    });

    std::thread t2([&]() {
        for (int i = 0; i < kRounds; ++i) {
            // T1's turn
            bar.arrive_and_wait();
            ++x;
            if (i < 4) {
                std::cout << "T2:" << x << " " << std::flush;
            }
            bar.arrive_and_wait();
        }
    });

    t1.join();
    t2.join();

    std::cout << "...\n  final x=" << x << " | expected=" << (2 * kRounds)
              << " | ok=" << (x == 2 * kRounds) << "\n";
}

// ---------------------------------------------------------------------------
// Mode 4: Repeated Fork-Join vs. Persistent Threads + Barriers
// ---------------------------------------------------------------------------
std::uint64_t phase_compute(int tid, int phase, int iters) {
    std::uint64_t acc = static_cast<std::uint64_t>(tid + 1) * 2654435761ULL +
                        static_cast<std::uint64_t>(phase);
    for (int i = 0; i < iters; ++i) {
        acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
        asm volatile("" : "+r"(acc));
    }
    return acc;
}

struct SpawnPhaseArg {
    int tid;
    int phase;
    int iters;
    PaddedU64* out;
};

void* spawn_phase_worker(void* raw) {
    auto* a = static_cast<SpawnPhaseArg*>(raw);
    a->out->value = phase_compute(a->tid, a->phase, a->iters);
    return nullptr;
}

struct PtBarrierWorkerArg {
    int tid;
    int phases;
    int iters;
    pthread_barrier_t* bar;
    PaddedU64* out;
};

void* pt_barrier_worker(void* raw) {
    auto* a = static_cast<PtBarrierWorkerArg*>(raw);
    pthread_barrier_wait(a->bar);  // Ready
    pthread_barrier_wait(a->bar);  // Clock started
    for (int p = 0; p < a->phases; ++p) {
        a->out->value = phase_compute(a->tid, p, a->iters);
        pthread_barrier_wait(a->bar);  // End parallel phase
        pthread_barrier_wait(a->bar);  // Wait for master sequential combine
    }
    return nullptr;
}

void run_forkjoin_vs_barrier_mode(int num_threads, int phases) {
    constexpr int kPhaseIters = 20000;
    const std::size_t nt = static_cast<std::size_t>(num_threads);

    // 1. Fresh pthread_create + pthread_join every phase
    std::vector<PaddedU64> partial_spawn(nt);
    std::vector<pthread_t> tids(nt);
    std::vector<SpawnPhaseArg> sargs(nt);
    std::uint64_t total_spawn = 0;

    const auto f0 = Clock::now();
    for (int p = 0; p < phases; ++p) {
        for (int t = 1; t < num_threads; ++t) {
            sargs[static_cast<std::size_t>(t)] = {
                t, p, kPhaseIters, &partial_spawn[static_cast<std::size_t>(t)]};
            pthread_create(&tids[static_cast<std::size_t>(t)], nullptr,
                           spawn_phase_worker, &sargs[static_cast<std::size_t>(t)]);
        }
        partial_spawn[0].value = phase_compute(0, p, kPhaseIters);
        for (int t = 1; t < num_threads; ++t) {
            pthread_join(tids[static_cast<std::size_t>(t)], nullptr);
        }
        for (std::size_t t = 0; t < nt; ++t) {
            total_spawn ^= partial_spawn[t].value;
        }
    }
    const auto f1 = Clock::now();
    const double t_spawn = elapsed_ms(f0, f1);

    // 2. Persistent pthreads + pthread_barrier_t (Lecture 6 slide 13 timing pattern)
    std::vector<PaddedU64> partial_ptbar(nt);
    std::vector<pthread_t> pt_workers(nt);
    std::vector<PtBarrierWorkerArg> pt_args(nt);
    pthread_barrier_t p_bar;
    pthread_barrier_init(&p_bar, nullptr, static_cast<unsigned>(num_threads));

    for (int t = 1; t < num_threads; ++t) {
        pt_args[static_cast<std::size_t>(t)] = {
            t, phases, kPhaseIters, &p_bar, &partial_ptbar[static_cast<std::size_t>(t)]};
        pthread_create(&pt_workers[static_cast<std::size_t>(t)], nullptr,
                       pt_barrier_worker, &pt_args[static_cast<std::size_t>(t)]);
    }

    std::uint64_t total_ptbar = 0;
    pthread_barrier_wait(&p_bar);  // All workers initialized
    const auto b0 = Clock::now();
    pthread_barrier_wait(&p_bar);  // Release into phase loop
    for (int p = 0; p < phases; ++p) {
        partial_ptbar[0].value = phase_compute(0, p, kPhaseIters);
        pthread_barrier_wait(&p_bar);  // End parallel phase
        for (std::size_t t = 0; t < nt; ++t) {
            total_ptbar ^= partial_ptbar[t].value;
        }
        pthread_barrier_wait(&p_bar);  // Next phase
    }
    const auto b1 = Clock::now();
    const double t_ptbar = elapsed_ms(b0, b1);

    for (int t = 1; t < num_threads; ++t) {
        pthread_join(pt_workers[static_cast<std::size_t>(t)], nullptr);
    }
    pthread_barrier_destroy(&p_bar);

    // 3. Persistent std::thread + C++20 std::barrier<>
    std::vector<PaddedU64> partial_cppbar(nt);
    std::barrier<> cpp_bar(num_threads);
    std::vector<std::thread> cpp_workers;
    cpp_workers.reserve(nt > 0 ? nt - 1 : 0);

    for (int t = 1; t < num_threads; ++t) {
        cpp_workers.emplace_back([&, t]() {
            cpp_bar.arrive_and_wait();  // Ready
            cpp_bar.arrive_and_wait();  // Clock started
            for (int p = 0; p < phases; ++p) {
                partial_cppbar[static_cast<std::size_t>(t)].value =
                    phase_compute(t, p, kPhaseIters);
                cpp_bar.arrive_and_wait();  // End parallel phase
                cpp_bar.arrive_and_wait();  // Wait for master combine
            }
        });
    }

    std::uint64_t total_cppbar = 0;
    cpp_bar.arrive_and_wait();
    const auto c0 = Clock::now();
    cpp_bar.arrive_and_wait();
    for (int p = 0; p < phases; ++p) {
        partial_cppbar[0].value = phase_compute(0, p, kPhaseIters);
        cpp_bar.arrive_and_wait();
        for (std::size_t t = 0; t < nt; ++t) {
            total_cppbar ^= partial_cppbar[t].value;
        }
        cpp_bar.arrive_and_wait();
    }
    const auto c1 = Clock::now();
    const double t_cppbar = elapsed_ms(c0, c1);

    for (auto& w : cpp_workers) {
        w.join();
    }

    std::cout << "=== Mode: forkjoin_vs_barrier (" << num_threads << "T, "
              << phases << " phases x " << kPhaseIters << " ops/T) ===\n";
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  spawn_join_each_phase | time=" << t_spawn
              << " ms | us/phase=" << (t_spawn * 1000.0 / phases)
              << " | chk=" << total_spawn << "\n";
    std::cout << "  pthread_barrier_t     | time=" << t_ptbar
              << " ms | us/phase=" << (t_ptbar * 1000.0 / phases)
              << " | speedup=" << (t_spawn / t_ptbar)
              << "x | ok=" << (total_ptbar == total_spawn) << "\n";
    std::cout << "  cpp20_std_barrier     | time=" << t_cppbar
              << " ms | us/phase=" << (t_cppbar * 1000.0 / phases)
              << " | speedup=" << (t_spawn / t_cppbar)
              << "x | ok=" << (total_cppbar == total_spawn) << "\n";
}

// ---------------------------------------------------------------------------
// Mode 5: Fork-Join Parallel Mergesort (Lecture 6 slide 29)
// ---------------------------------------------------------------------------
void merge_ranges(std::int32_t* arr, std::int32_t* tmp,
                  std::size_t lo, std::size_t mid, std::size_t hi) {
    std::size_t i = lo;
    std::size_t j = mid;
    std::size_t k = lo;
    while (i < mid && j < hi) {
        if (arr[i] <= arr[j]) {
            tmp[k++] = arr[i++];
        } else {
            tmp[k++] = arr[j++];
        }
    }
    while (i < mid) {
        tmp[k++] = arr[i++];
    }
    while (j < hi) {
        tmp[k++] = arr[j++];
    }
    std::memcpy(arr + lo, tmp + lo, (hi - lo) * sizeof(std::int32_t));
}

void msort_seq(std::int32_t* arr, std::int32_t* tmp,
               std::size_t lo, std::size_t hi) {
    if (hi - lo <= 1) {
        return;
    }
    const std::size_t mid = lo + (hi - lo) / 2;
    msort_seq(arr, tmp, lo, mid);
    msort_seq(arr, tmp, mid, hi);
    merge_ranges(arr, tmp, lo, mid, hi);
}

struct MsortArg {
    std::int32_t* arr;
    std::int32_t* tmp;
    std::size_t lo;
    std::size_t hi;
    int threads;
};

void msort_parallel(std::int32_t* arr, std::int32_t* tmp,
                    std::size_t lo, std::size_t hi, int threads);

void* msort_worker(void* raw) {
    const auto* a = static_cast<const MsortArg*>(raw);
    msort_parallel(a->arr, a->tmp, a->lo, a->hi, a->threads);
    return nullptr;
}

void msort_parallel(std::int32_t* arr, std::int32_t* tmp,
                    std::size_t lo, std::size_t hi, int threads) {
    if (threads <= 1 || (hi - lo) < 4096) {
        msort_seq(arr, tmp, lo, hi);
        return;
    }
    const std::size_t mid = lo + (hi - lo) / 2;
    const int left_threads = threads / 2;
    const int right_threads = threads - left_threads;

    MsortArg left_arg{arr, tmp, lo, mid, left_threads};
    pthread_t left_tid;
    pthread_create(&left_tid, nullptr, msort_worker, &left_arg);
    msort_parallel(arr, tmp, mid, hi, right_threads);
    pthread_join(left_tid, nullptr);

    merge_ranges(arr, tmp, lo, mid, hi);
}

void run_mergesort_mode(std::size_t n) {
    std::vector<std::int32_t> base(n);
    std::uint32_t rng = 0xCAFEBABEU;
    std::int64_t ref_sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        base[i] = static_cast<std::int32_t>(xorshift32(rng));
        ref_sum += base[i];
    }

    std::vector<std::int32_t> arr(n);
    std::vector<std::int32_t> tmp(n);
    double t1_ms = 0.0;

    std::cout << "=== Mode: mergesort (N=" << n << " int32 elements) ===\n";
    std::cout << std::fixed << std::setprecision(3);

    for (int t : {1, 2, 4, 8}) {
        std::copy(base.begin(), base.end(), arr.begin());
        const auto s0 = Clock::now();
        msort_parallel(arr.data(), tmp.data(), 0, n, t);
        const auto s1 = Clock::now();
        const double ms = elapsed_ms(s0, s1);
        if (t == 1) {
            t1_ms = ms;
        }
        const bool sorted = std::is_sorted(arr.begin(), arr.end());
        const std::int64_t sum =
            std::accumulate(arr.begin(), arr.end(), std::int64_t{0});
        std::cout << "  threads=" << std::setw(2) << t
                  << " | time=" << std::setw(8) << ms << " ms"
                  << " | speedup=" << std::setw(5) << (t1_ms / ms) << "x"
                  << " | ok=" << (sorted && sum == ref_sum) << "\n";
    }
}

// ---------------------------------------------------------------------------
// Mode 6: Little's Law & Oversubscription Knee (Lecture 2 & 3)
// ---------------------------------------------------------------------------
struct KneeWorkerArg {
    int tid;
    std::uint64_t work_iters;
    pthread_barrier_t* bar;
    double latency_ms;
    std::uint64_t sink;
};

void* knee_worker(void* raw) {
    auto* a = static_cast<KneeWorkerArg*>(raw);
    pthread_barrier_wait(a->bar);  // Wait for synchronized start
    const auto t0 = Clock::now();
    std::uint64_t acc = static_cast<std::uint64_t>(a->tid) + 1ULL;
    for (std::uint64_t i = 0; i < a->work_iters; ++i) {
        acc = acc * 6364136223846793005ULL + 1ULL;
        asm volatile("" : "+r"(acc));
    }
    const auto t1 = Clock::now();
    a->latency_ms = elapsed_ms(t0, t1);
    a->sink = acc;
    pthread_barrier_wait(a->bar);  // Done
    return nullptr;
}

void run_knee_mode() {
    constexpr std::uint64_t kWorkIters = 15000000ULL;
    std::cout << "=== Mode: knee (Little's Law & Oversubscription, "
              << kWorkIters << " ops/thread) ===\n";
    std::cout << std::fixed << std::setprecision(2);

    for (int c : {1, 2, 4, 8, 16, 32}) {
        const std::size_t n = static_cast<std::size_t>(c);
        std::vector<pthread_t> tids(n);
        std::vector<KneeWorkerArg> args(n);
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, nullptr, static_cast<unsigned>(c + 1));

        for (int i = 0; i < c; ++i) {
            args[static_cast<std::size_t>(i)] = {i, kWorkIters, &bar, 0.0, 0};
            pthread_create(&tids[static_cast<std::size_t>(i)], nullptr,
                           knee_worker, &args[static_cast<std::size_t>(i)]);
        }

        const auto w0 = Clock::now();
        pthread_barrier_wait(&bar);  // Release all C threads together
        pthread_barrier_wait(&bar);  // Wait for all C threads to finish
        const auto w1 = Clock::now();

        for (int i = 0; i < c; ++i) {
            pthread_join(tids[static_cast<std::size_t>(i)], nullptr);
        }
        pthread_barrier_destroy(&bar);

        const double wall_ms = elapsed_ms(w0, w1);
        double avg_lat_ms = 0.0;
        for (const auto& a : args) {
            avg_lat_ms += a.latency_ms;
        }
        avg_lat_ms /= static_cast<double>(c);

        const double meas_tput = static_cast<double>(c) / (wall_ms / 1000.0);
        const double littles_tput = static_cast<double>(c) / (avg_lat_ms / 1000.0);

        std::cout << "  C=" << std::setw(2) << c
                  << " | wall=" << std::setw(7) << wall_ms << " ms"
                  << " | avg_lat=" << std::setw(7) << avg_lat_ms << " ms"
                  << " | tput=" << std::setw(6) << meas_tput << " tasks/s"
                  << " | C/L=" << std::setw(6) << littles_tput << " tasks/s\n";
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    const char* mode = (argc > 1) ? argv[1] : "all";
    const int num_threads = (argc > 2) ? std::atoi(argv[2]) : 4;
    const int phases = (argc > 3) ? std::atoi(argv[3]) : 200;

    if (num_threads <= 0 || phases <= 0) {
        std::cerr << "Usage: " << argv[0]
                  << " [all|os|wordcount|barrier_order|forkjoin_vs_barrier|mergesort|knee]"
                  << " [num_threads] [phases]\n";
        return 1;
    }

    const bool run_all = (std::strcmp(mode, "all") == 0);
    bool matched = false;

    if (run_all || std::strcmp(mode, "os") == 0) {
        run_os_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "wordcount") == 0) {
        run_wordcount_mode(num_threads);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "barrier_order") == 0) {
        run_barrier_order_mode();
        matched = true;
    }
    if (run_all || std::strcmp(mode, "forkjoin_vs_barrier") == 0) {
        run_forkjoin_vs_barrier_mode(num_threads, phases);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "mergesort") == 0) {
        run_mergesort_mode(2000000);
        matched = true;
    }
    if (run_all || std::strcmp(mode, "knee") == 0) {
        run_knee_mode();
        matched = true;
    }

    if (!matched) {
        std::cerr << "Unknown mode: " << mode << "\n";
        return 1;
    }
    return 0;
}

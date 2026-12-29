# Jetson Nano Concurrency Lab Curriculum (ECEN 4313/5313 Verified Map)

## Master Lab Map (Lectures 1–40 -> 17 Labs)

- [x] Lab 01: `01_parallelism_scaling` (L1, L2) — Amdahl's Law, scaling, throughput
- [x] Lab 02: `02_false_sharing` (L12, L21) — 64B cache-line false sharing, 4th C contention misses
- [x] Lab 03: `03_data_races_and_mutexes` + `_b` (L4, L13, L17) — Data races, volatile failure, mutex layout packing, ARMv8 LL/SC atomics, TAS vs TTAS spinlocks
- [ ] Lab 04: `04_forkjoin_pthreads` (L2, L3, L5, L6) — OS vs HW threads, shared/private state, Little's Law oversubscription, pthread fork-join word count, -pthread vs -lpthread, pthread_barrier_t & C++20 std::barrier timing + persistent-thread fork-join, parallel mergesort/quicksort
- [ ] Lab 05: `05_lock_anomalies_rwlocks_threadsafety` (L4, L7, L8) — Deadlock (Dining Philosophers & Coffman conditions), starvation, priority inversion, livelock, shared_mutex / pthread_rwlock_t, SGL vs hand-over-hand vs 2PL bank ledger, STL thread-safety traps
- [ ] Lab 06: `06_taskqueue_cv_debugging` (L9, L10, L11) — Task graph, spinning vs CV task queue, gdb multithreaded debugging, Valgrind DRD + barrier.supp
- [ ] Lab 07: `07_cache_geometry_coherence_mesif` (L12, L13, L24, L25, L26) — 3 C's cache sweeps, coherence vs torn atomics, MSI/MESI/MESIF/Directory simulator & traces
- [ ] Lab 08: `08_memory_ordering_litmus` (L10, L14, L15, L19, L20) — ARMv8 relaxed reordering, Store-to-Load RC anomaly vs seq_cst fence, SC/relaxed non-transitivity, buggy RC Peterson's vs SC/fence fix
- [ ] Lab 09: `09_custom_locks_primitives` (L16, L17, L18) — CAS/vCAS, TAS, TTAS, Ticket Lock, MCS Lock, LIFO vs FIFO fairness & oversubscription
- [ ] Lab 10: `10_barriers_and_custom_cv` (L15, L18, L19) — One-time barrier, Sense Reversal Barrier (lock & lock-free + thread_local), custom CV
- [ ] Lab 11: `11_perf_flamegraphs_openmp` (L21, L22, L23) — Implicit sync, perf record/report & Flame Graphs, OpenMP work-sharing/scheduling/reduction + OpenMP sort
- [ ] Lab 12: `12_correctness_histories_liveness` (L26, L27, L28, L29, L30, L31) — Linearizability vs SC history checker, SC non-composability, wait-free vs lock-free vs blocking counters, snapshot isolation write-skew
- [ ] Lab 13: `13_treiber_stack_aba_elimination` (L31, L32, L33, L34) — Treiber Stack, ABA reproduction, Counted Pointers (ARM64 tagged / 128-bit), Elimination Backoff Stack
- [ ] Lab 14: `14_ms_queue_flat_combining` (L32, L33, L34) — Michael & Scott Queue, SGL vs MSQueue vs Flat Combining scaling
- [ ] Lab 15: `15_memory_reclamation_ebr_hp` (L32, L36, L37) — Reclamation races, Epoch-Based Reclamation (EBR) vs Hazard Pointers (with ARMv8 store-load fence)
- [ ] Lab 16: `16_transactions_stm_tl2` (L29, L30, L34, L35) — Pessimistic UNDO/REDO STM, Optimistic TL2 (opacity, versioned write-locks), Bank Transfer & Towers of Hanoi
- [ ] Lab 17: `17_cuda_gpu_and_distsys` (L38, L39) — CUDA SAXPY/blur/reduction/prefix-sum/radix-sort + multi-process IPC, Lamport/Vector clocks, consensus

## Mandatory 7-Section PDF Report Contract (Every Lab)

1. Objective of the lab
2. Complete source code used (100% of every line, split cleanly across pages with zero clipping)
3. Explanation of all non-basic APIs used (excluding basic print/log calls)
4. How we compiled using the Makefile (Yocto SDK setup + exact compiler command)
5. How we ran the binary on the Jetson Nano (deployment + execution + profiling commands)
6. Expectation vs. actual hardware execution (verbatim verification output logs, perf stat logs, and complete relevant objdump disassembly)
7. Detailed background and fundamentals of the lab and all elements involved (explained from first principles without assuming prior knowledge)

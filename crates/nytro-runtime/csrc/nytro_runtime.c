/*
 * nytro-runtime (Pure C11 Zero-Dependency No-GIL Active Borrow Registry)
 *
 * Semantically 1:1 with `crates/nytro-runtime/src/lib.rs`:
 *   1. 64 cache-line-aligned shards (`_Alignas(64)`) indexed by 2 MiB region
 *      `(addr >> 21) & 63`, serialized by C11 `<stdatomic.h>` acquire/release spinlocks.
 *   2. Multi-shard spans acquire locks in strictly ascending shard order (`0..64`)
 *      for guaranteed deadlock-freedom and 100% soundness across arbitrary overlaps.
 *   3. Exact sorted-stride N-D injectivity & `__int128` overflow-checked bounding-box
 *      guard (`nytro_strided_guard`) rejecting broadcast (`stride == 0`) or
 *      overlapping mutable views and handling negative strides (`a[::-1]`).
 *
 * Define `NYTRO_EMBEDDED_RUNTIME` before including to compile with `static`
 * linkage directly inside a single-TU `.abi3.so` extension (zero `.a` file needed!).
 */

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#else
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#endif

#ifdef NYTRO_EMBEDDED_RUNTIME
#define PYR_RT_API static
#ifdef NYTRO_NATIVE_NO_PYTHON
typedef ptrdiff_t pyr_ssize_t;
#else
typedef Py_ssize_t pyr_ssize_t;
#endif
#elif defined(_WIN32)
#define PYR_RT_API
typedef ptrdiff_t pyr_ssize_t;
#else
#include <sys/types.h>
#define PYR_RT_API
typedef ssize_t pyr_ssize_t;
#endif

#define PYR_NUM_SHARDS 64u
#define PYR_BUCKET_SHIFT 21u
#define PYR_INLINE_SLOTS 16u

typedef struct {
    uintptr_t lo;
    uintptr_t hi;
    uint32_t refcount;
    uint8_t is_mut;
} PyrBorrowEntry;

typedef struct {
    PyrBorrowEntry inline_slots[PYR_INLINE_SLOTS];
    size_t inline_len;
    PyrBorrowEntry *overflow;
    size_t overflow_len;
    size_t overflow_cap;
} PyrShardInner;

typedef struct {
    _Alignas(64) atomic_uint_fast8_t lock;
    PyrShardInner inner;
} PyrShard;

static PyrShard pyr_registry[PYR_NUM_SHARDS];

static inline void pyr_cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static inline void pyr_shard_lock(PyrShard *s) {
    uint_fast8_t expected = 0;
    while (!atomic_compare_exchange_weak_explicit(
        &s->lock, &expected, 1, memory_order_acquire, memory_order_relaxed
    )) {
        expected = 0;
        pyr_cpu_relax();
    }
}

static inline void pyr_shard_unlock(PyrShard *s) {
    atomic_store_explicit(&s->lock, 0, memory_order_release);
}

static inline bool pyr_entry_overlaps(const PyrBorrowEntry *e, uintptr_t lo, uintptr_t hi) {
    return e->lo < hi && lo < e->hi;
}

static inline bool pyr_inner_has_conflict(
    const PyrShardInner *in, uintptr_t lo, uintptr_t hi, uint8_t is_mut
) {
    for (size_t i = 0; i < in->inline_len; i++) {
        const PyrBorrowEntry *e = &in->inline_slots[i];
        if (pyr_entry_overlaps(e, lo, hi) && (is_mut || e->is_mut)) {
            return true;
        }
    }
    for (size_t i = 0; i < in->overflow_len; i++) {
        const PyrBorrowEntry *e = &in->overflow[i];
        if (pyr_entry_overlaps(e, lo, hi) && (is_mut || e->is_mut)) {
            return true;
        }
    }
    return false;
}

static inline bool pyr_inner_insert(
    PyrShardInner *in, uintptr_t lo, uintptr_t hi, uint8_t is_mut
) {
    if (!is_mut) {
        for (size_t i = 0; i < in->inline_len; i++) {
            PyrBorrowEntry *e = &in->inline_slots[i];
            if (!e->is_mut && e->lo == lo && e->hi == hi) {
                if (e->refcount < UINT32_MAX) e->refcount++;
                return true;
            }
        }
        for (size_t i = 0; i < in->overflow_len; i++) {
            PyrBorrowEntry *e = &in->overflow[i];
            if (!e->is_mut && e->lo == lo && e->hi == hi) {
                if (e->refcount < UINT32_MAX) e->refcount++;
                return true;
            }
        }
    }
    PyrBorrowEntry entry;
    entry.lo = lo;
    entry.hi = hi;
    entry.refcount = 1;
    entry.is_mut = is_mut ? 1 : 0;

    if (in->inline_len < PYR_INLINE_SLOTS) {
        in->inline_slots[in->inline_len++] = entry;
        return true;
    }
    if (in->overflow_len == in->overflow_cap) {
        size_t new_cap = in->overflow_cap == 0 ? 16 : in->overflow_cap * 2;
        PyrBorrowEntry *nb = (PyrBorrowEntry *)realloc(in->overflow, new_cap * sizeof(PyrBorrowEntry));
        if (!nb) return false;
        in->overflow = nb;
        in->overflow_cap = new_cap;
    }
    in->overflow[in->overflow_len++] = entry;
    return true;
}

static inline void pyr_inner_remove(
    PyrShardInner *in, uintptr_t lo, uintptr_t hi, uint8_t is_mut
) {
    uint8_t mut_flag = is_mut ? 1 : 0;
    for (size_t i = 0; i < in->inline_len; i++) {
        PyrBorrowEntry *e = &in->inline_slots[i];
        if (e->lo == lo && e->hi == hi && e->is_mut == mut_flag) {
            if (e->refcount > 1) {
                e->refcount--;
            } else {
                in->inline_len--;
                in->inline_slots[i] = in->inline_slots[in->inline_len];
            }
            return;
        }
    }
    for (size_t i = 0; i < in->overflow_len; i++) {
        PyrBorrowEntry *e = &in->overflow[i];
        if (e->lo == lo && e->hi == hi && e->is_mut == mut_flag) {
            if (e->refcount > 1) {
                e->refcount--;
            } else {
                in->overflow_len--;
                in->overflow[i] = in->overflow[in->overflow_len];
            }
            return;
        }
    }
}

static inline uint64_t pyr_touched_shard_mask(uintptr_t lo, uintptr_t hi) {
    uintptr_t first = lo >> PYR_BUCKET_SHIFT;
    uintptr_t last = (hi - 1u) >> PYR_BUCKET_SHIFT;
    uintptr_t span = last - first;
    if (span == 0) {
        return UINT64_C(1) << (first & (PYR_NUM_SHARDS - 1u));
    }
    if (span + 1u >= PYR_NUM_SHARDS) {
        return UINT64_MAX;
    }
    uint64_t mask = 0;
    for (uintptr_t b = first; b <= last; b++) {
        mask |= UINT64_C(1) << (b & (PYR_NUM_SHARDS - 1u));
    }
    return mask;
}

PYR_RT_API int32_t nytro_borrow_acquire(uintptr_t ptr, size_t byte_len, uint8_t is_mut) {
    if (byte_len == 0) return 0;
    uintptr_t hi = 0;
    if (__builtin_add_overflow(ptr, (uintptr_t)byte_len, &hi)) return -1;

    uint64_t mask = pyr_touched_shard_mask(ptr, hi);

    /* Fast path: single shard (99%+ of calls) */
    if ((mask & (mask - 1u)) == 0) {
        unsigned idx = (unsigned)__builtin_ctzll(mask);
        PyrShard *s = &pyr_registry[idx];
        pyr_shard_lock(s);
        bool conflict = pyr_inner_has_conflict(&s->inner, ptr, hi, is_mut);
        bool ok = !conflict;
        if (ok) {
            ok = pyr_inner_insert(&s->inner, ptr, hi, is_mut);
        }
        pyr_shard_unlock(s);
        return ok ? 0 : -1;
    }

    /* Multi-shard path: lock strictly in ascending shard index order -> deadlock-free! */
    uint64_t m = mask;
    while (m != 0) {
        unsigned idx = (unsigned)__builtin_ctzll(m);
        pyr_shard_lock(&pyr_registry[idx]);
        m &= m - 1u;
    }

    bool conflict = false;
    uint64_t cm = mask;
    while (cm != 0) {
        unsigned idx = (unsigned)__builtin_ctzll(cm);
        if (pyr_inner_has_conflict(&pyr_registry[idx].inner, ptr, hi, is_mut)) {
            conflict = true;
            break;
        }
        cm &= cm - 1u;
    }

    bool ok = !conflict;
    if (ok) {
        uint64_t im = mask;
        uint64_t inserted = 0;
        while (im != 0) {
            unsigned idx = (unsigned)__builtin_ctzll(im);
            if (!pyr_inner_insert(&pyr_registry[idx].inner, ptr, hi, is_mut)) {
                ok = false;
                break;
            }
            inserted |= UINT64_C(1) << idx;
            im &= im - 1u;
        }
        if (!ok) {
            while (inserted != 0) {
                unsigned idx = (unsigned)__builtin_ctzll(inserted);
                pyr_inner_remove(&pyr_registry[idx].inner, ptr, hi, is_mut);
                inserted &= inserted - 1u;
            }
        }
    }

    uint64_t rm = mask;
    while (rm != 0) {
        unsigned idx = (unsigned)__builtin_ctzll(rm);
        pyr_shard_unlock(&pyr_registry[idx]);
        rm &= rm - 1u;
    }
    return ok ? 0 : -1;
}

PYR_RT_API void nytro_borrow_release(uintptr_t ptr, size_t byte_len, uint8_t is_mut) {
    if (byte_len == 0) return;
    uintptr_t hi = 0;
    if (__builtin_add_overflow(ptr, (uintptr_t)byte_len, &hi)) return;

    uint64_t mask = pyr_touched_shard_mask(ptr, hi);
    if ((mask & (mask - 1u)) == 0) {
        unsigned idx = (unsigned)__builtin_ctzll(mask);
        PyrShard *s = &pyr_registry[idx];
        pyr_shard_lock(s);
        pyr_inner_remove(&s->inner, ptr, hi, is_mut);
        pyr_shard_unlock(s);
        return;
    }

    uint64_t m = mask;
    while (m != 0) {
        unsigned idx = (unsigned)__builtin_ctzll(m);
        PyrShard *s = &pyr_registry[idx];
        pyr_shard_lock(s);
        pyr_inner_remove(&s->inner, ptr, hi, is_mut);
        pyr_shard_unlock(s);
        m &= m - 1u;
    }
}

PYR_RT_API int32_t nytro_strided_guard(
    uintptr_t base_ptr,
    int32_t ndim,
    const pyr_ssize_t *shape,
    const pyr_ssize_t *strides,
    pyr_ssize_t itemsize,
    uint8_t check_injective,
    uintptr_t *out_lo,
    size_t *out_len
) {
    if (ndim < 0 || ndim > 8 || itemsize <= 0 || !out_lo || !out_len) return -1;
    if (ndim == 0) {
        *out_lo = base_ptr;
        *out_len = (size_t)itemsize;
        return 0;
    }
    if (!shape || !strides) return -1;

    for (int32_t i = 0; i < ndim; i++) {
        if (shape[i] < 0) return -1;
        if (shape[i] == 0) {
            *out_lo = base_ptr;
            *out_len = 0;
            return 0;
        }
    }

    __int128 min_off = 0;
    __int128 max_off = 0;
    __int128 ax_stride[8];
    __int128 ax_extent[8];
    int32_t n_axes = 0;

    for (int32_t i = 0; i < ndim; i++) {
        __int128 extent = (__int128)(shape[i] - 1);
        __int128 st = (__int128)strides[i];
        if (extent > 0) {
            /* Both extent (<= INT64_MAX - 1) and st (int64_t) are 64-bit, so their __int128 product
             * is strictly < 2^126 < INT128_MAX and cannot overflow (avoids Clang __muloti4 on Linux aarch64). */
            __int128 span = extent * st;
            if (span < 0) {
                if (__builtin_add_overflow(min_off, span, &min_off)) return -1;
            } else {
                if (__builtin_add_overflow(max_off, span, &max_off)) return -1;
            }
            ax_stride[n_axes] = st < 0 ? -st : st;
            ax_extent[n_axes] = extent;
            n_axes++;
        }
    }

    if (check_injective && n_axes > 0) {
        /* Insertion sort small array (<= 8 axes) by |stride| ascending */
        for (int32_t i = 1; i < n_axes; i++) {
            __int128 ks = ax_stride[i];
            __int128 ke = ax_extent[i];
            int32_t j = i;
            while (j > 0 && ax_stride[j - 1] > ks) {
                ax_stride[j] = ax_stride[j - 1];
                ax_extent[j] = ax_extent[j - 1];
                j--;
            }
            ax_stride[j] = ks;
            ax_extent[j] = ke;
        }
        __int128 max_lower_span = (__int128)itemsize;
        for (int32_t i = 0; i < n_axes; i++) {
            if (ax_stride[i] < max_lower_span) {
                /* Self-aliasing detected (broadcast stride=0 or overlapping sub-element stride)! */
                return -1;
            }
            /* ax_stride[i] <= 2^63 and ax_extent[i] <= 2^63 - 2 -> exact in __int128 without __muloti4. */
            __int128 add = ax_stride[i] * ax_extent[i];
            if (__builtin_add_overflow(max_lower_span, add, &max_lower_span)) return -1;
        }
    }

    __int128 lo_128 = 0;
    __int128 hi_128 = 0;
    if (__builtin_add_overflow((__int128)base_ptr, min_off, &lo_128)) return -1;
    if (__builtin_add_overflow((__int128)base_ptr, max_off, &hi_128)) return -1;
    if (__builtin_add_overflow(hi_128, (__int128)itemsize, &hi_128)) return -1;
    if (lo_128 < 0 || hi_128 < lo_128 || hi_128 > (__int128)UINTPTR_MAX) return -1;

    *out_lo = (uintptr_t)lo_128;
    *out_len = (size_t)(hi_128 - lo_128);
    return 0;
}

/* --- Zero-Dependency Persistent POSIX `pthread` Work-Stealing Pool for Verified `prange` --- */

typedef void (*PyrParFn)(int64_t chunk_start, int64_t chunk_end, void *ctx);

#define PYR_MAX_THREADS 32

typedef struct {
    int64_t start;
    int64_t end;
    int64_t step;
    int64_t align;
    int64_t total_iters;
    int64_t total_units;
    int64_t tile_units;
    PyrParFn fn;
    void *ctx;
} PyrParJob;

#ifdef _WIN32
typedef struct {
    SRWLOCK dispatch_mu;
    SRWLOCK mu;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    int n_threads;
    uint64_t generation;
    _Alignas(64) atomic_int_least64_t next_unit;
    _Alignas(64) atomic_int remaining;
    PyrParJob job;
} PyrThreadPool;

static PyrThreadPool pyr_pool;
static INIT_ONCE pyr_pool_once = INIT_ONCE_STATIC_INIT;

static inline void pyr_run_stealing_loop(const PyrParJob *job);

static unsigned __stdcall pyr_worker_main(void *arg) {
    (void)arg;
    uint64_t seen_gen = 0;
    for (;;) {
        AcquireSRWLockExclusive(&pyr_pool.mu);
        while (pyr_pool.generation == seen_gen) {
            SleepConditionVariableSRW(&pyr_pool.cv_start, &pyr_pool.mu, INFINITE, 0);
        }
        seen_gen = pyr_pool.generation;
        PyrParJob job = pyr_pool.job;
        ReleaseSRWLockExclusive(&pyr_pool.mu);

        pyr_run_stealing_loop(&job);

        if (atomic_fetch_sub_explicit(&pyr_pool.remaining, 1, memory_order_acq_rel) == 1) {
            AcquireSRWLockExclusive(&pyr_pool.mu);
            WakeConditionVariable(&pyr_pool.cv_done);
            ReleaseSRWLockExclusive(&pyr_pool.mu);
        }
    }
    return 0;
}

static BOOL CALLBACK pyr_pool_init_win(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeSRWLock(&pyr_pool.dispatch_mu);
    InitializeSRWLock(&pyr_pool.mu);
    InitializeConditionVariable(&pyr_pool.cv_start);
    InitializeConditionVariable(&pyr_pool.cv_done);
    pyr_pool.generation = 0;
    atomic_init(&pyr_pool.next_unit, 0);
    atomic_init(&pyr_pool.remaining, 0);

    long nt = 0;
    const char *env_nt = getenv("NYTRO_NUM_THREADS");
    if (env_nt && env_nt[0] != '\0') nt = strtol(env_nt, NULL, 10);
    if (nt <= 0) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        nt = (long)si.dwNumberOfProcessors;
    }
    if (nt < 1) nt = 1;
    if (nt > PYR_MAX_THREADS) nt = PYR_MAX_THREADS;
    pyr_pool.n_threads = (int)nt;

    for (int t = 1; t < pyr_pool.n_threads; t++) {
        uintptr_t th = _beginthreadex(NULL, 0, pyr_worker_main, NULL, 0, NULL);
        if (th != 0) {
            CloseHandle((HANDLE)th);
        } else {
            pyr_pool.n_threads = t;
            break;
        }
    }
    return TRUE;
}
#else
typedef struct {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int n_threads;
    uint64_t generation;
    _Alignas(64) atomic_int_least64_t next_unit;
    _Alignas(64) atomic_int remaining;
    PyrParJob job;
} PyrThreadPool;

static PyrThreadPool pyr_pool;
static pthread_once_t pyr_pool_once = PTHREAD_ONCE_INIT;
#endif

static inline void pyr_run_stealing_loop(const PyrParJob *job) {
    for (;;) {
        int64_t u0 = atomic_fetch_add_explicit(&pyr_pool.next_unit, job->tile_units, memory_order_relaxed);
        if (u0 >= job->total_units) break;
        int64_t u1 = u0 + job->tile_units;
        if (u1 > job->total_units) u1 = job->total_units;

        int64_t iter_lo = u0 * job->align;
        int64_t iter_hi = u1 * job->align;
        if (iter_lo >= job->total_iters) break;
        if (iter_hi > job->total_iters) iter_hi = job->total_iters;

        int64_t lo = job->start + iter_lo * job->step;
        int64_t hi = job->start + iter_hi * job->step;
        if (hi > job->end) hi = job->end;
        if (lo < hi) {
            job->fn(lo, hi, job->ctx);
        }
    }
}

#ifndef _WIN32
static void *pyr_worker_main(void *arg) {
    (void)arg;
    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&pyr_pool.mu);
        while (pyr_pool.generation == seen_gen) {
            pthread_cond_wait(&pyr_pool.cv_start, &pyr_pool.mu);
        }
        seen_gen = pyr_pool.generation;
        PyrParJob job = pyr_pool.job;
        pthread_mutex_unlock(&pyr_pool.mu);

        pyr_run_stealing_loop(&job);

        if (atomic_fetch_sub_explicit(&pyr_pool.remaining, 1, memory_order_acq_rel) == 1) {
            pthread_mutex_lock(&pyr_pool.mu);
            pthread_cond_signal(&pyr_pool.cv_done);
            pthread_mutex_unlock(&pyr_pool.mu);
        }
    }
    return NULL;
}

static void pyr_pool_init(void) {
    pthread_mutex_init(&pyr_pool.dispatch_mu, NULL);
    pthread_mutex_init(&pyr_pool.mu, NULL);
    pthread_cond_init(&pyr_pool.cv_start, NULL);
    pthread_cond_init(&pyr_pool.cv_done, NULL);
    pyr_pool.generation = 0;
    atomic_init(&pyr_pool.next_unit, 0);
    atomic_init(&pyr_pool.remaining, 0);

    long nt = 0;
    const char *env_nt = getenv("NYTRO_NUM_THREADS");
    if (env_nt && env_nt[0] != '\0') {
        nt = strtol(env_nt, NULL, 10);
    }
    if (nt <= 0) {
        nt = sysconf(_SC_NPROCESSORS_ONLN);
    }
    if (nt < 1) nt = 1;
    if (nt > PYR_MAX_THREADS) nt = PYR_MAX_THREADS;
    pyr_pool.n_threads = (int)nt;

    for (int t = 1; t < pyr_pool.n_threads; t++) {
        pthread_t th;
        if (pthread_create(&th, NULL, pyr_worker_main, NULL) == 0) {
            pthread_detach(th);
        } else {
            pyr_pool.n_threads = t;
            break;
        }
    }
}
#endif

PYR_RT_API void nytro_parallel_for(
    int64_t start,
    int64_t end,
    int64_t step,
    int64_t align,
    PyrParFn fn,
    void *ctx
) {
    if (end <= start || step <= 0) return;
    if (align < 1) align = 1;
    int64_t total_iters = (end - start + step - 1) / step;
    if (total_iters <= 1) {
        fn(start, end, ctx);
        return;
    }

#ifdef _WIN32
    InitOnceExecuteOnce(&pyr_pool_once, pyr_pool_init_win, NULL, NULL);
#else
    pthread_once(&pyr_pool_once, pyr_pool_init);
#endif
    int nt = pyr_pool.n_threads;
    int64_t total_units = (total_iters + align - 1) / align;
    if (nt <= 1 || total_units <= 1) {
        fn(start, end, ctx);
        return;
    }

    /* Non-blocking dispatch lock: if another Python thread owns the pool, run inline deadlock-free! */
#ifdef _WIN32
    if (!TryAcquireSRWLockExclusive(&pyr_pool.dispatch_mu)) {
        fn(start, end, ctx);
        return;
    }
#else
    if (pthread_mutex_trylock(&pyr_pool.dispatch_mu) != 0) {
        fn(start, end, ctx);
        return;
    }
#endif

    /* Dynamic work-stealing granularity (~4-6 tiles per thread balances Apple Silicon P+E cores!) */
    int64_t tile_units = total_units / ((int64_t)nt * 5);
    if (tile_units < 1) tile_units = 1;

    PyrParJob job;
    job.start = start;
    job.end = end;
    job.step = step;
    job.align = align;
    job.total_iters = total_iters;
    job.total_units = total_units;
    job.tile_units = tile_units;
    job.fn = fn;
    job.ctx = ctx;

#ifdef _WIN32
    AcquireSRWLockExclusive(&pyr_pool.mu);
    pyr_pool.job = job;
    atomic_store_explicit(&pyr_pool.next_unit, 0, memory_order_release);
    atomic_store_explicit(&pyr_pool.remaining, nt - 1, memory_order_release);
    pyr_pool.generation++;
    WakeAllConditionVariable(&pyr_pool.cv_start);
    ReleaseSRWLockExclusive(&pyr_pool.mu);
#else
    pthread_mutex_lock(&pyr_pool.mu);
    pyr_pool.job = job;
    atomic_store_explicit(&pyr_pool.next_unit, 0, memory_order_release);
    atomic_store_explicit(&pyr_pool.remaining, nt - 1, memory_order_release);
    pyr_pool.generation++;
    pthread_cond_broadcast(&pyr_pool.cv_start);
    pthread_mutex_unlock(&pyr_pool.mu);
#endif

    /* Calling thread participates directly as a worker! */
    pyr_run_stealing_loop(&job);

    /* Brief spin before sleeping on condvar for ultra-low fork-join tail latency */
    for (int sp = 0; sp < 256; sp++) {
        if (atomic_load_explicit(&pyr_pool.remaining, memory_order_acquire) == 0) break;
        pyr_cpu_relax();
    }
    if (atomic_load_explicit(&pyr_pool.remaining, memory_order_acquire) > 0) {
#ifdef _WIN32
        AcquireSRWLockExclusive(&pyr_pool.mu);
        while (atomic_load_explicit(&pyr_pool.remaining, memory_order_acquire) > 0) {
            SleepConditionVariableSRW(&pyr_pool.cv_done, &pyr_pool.mu, INFINITE, 0);
        }
        ReleaseSRWLockExclusive(&pyr_pool.mu);
#else
        pthread_mutex_lock(&pyr_pool.mu);
        while (atomic_load_explicit(&pyr_pool.remaining, memory_order_acquire) > 0) {
            pthread_cond_wait(&pyr_pool.cv_done, &pyr_pool.mu);
        }
        pthread_mutex_unlock(&pyr_pool.mu);
#endif
    }

#ifdef _WIN32
    ReleaseSRWLockExclusive(&pyr_pool.dispatch_mu);
#else
    pthread_mutex_unlock(&pyr_pool.dispatch_mu);
#endif
}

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

#if !defined(_WIN32) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <stdatomic.h>
#endif
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#else
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PYR_UNUSED __attribute__((unused))
#else
#define PYR_UNUSED
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define PYR_ALIGN64 __declspec(align(64))
typedef volatile char pyr_atomic_u8_t;
typedef volatile long pyr_atomic_i32_t;
typedef volatile long long pyr_atomic_i64_t;
typedef volatile long long pyr_atomic_u64_t;
static inline PYR_UNUSED void pyr_atomic_init_i64(pyr_atomic_i64_t *p, int64_t v) { *p = (long long)v; }
static inline PYR_UNUSED void pyr_atomic_init_i32(pyr_atomic_i32_t *p, int v) { *p = (long)v; }
static inline PYR_UNUSED uint64_t pyr_atomic_load_u64_acq(pyr_atomic_u64_t *p) {
    return (uint64_t)InterlockedOr64(p, 0);
}
static inline PYR_UNUSED void pyr_atomic_store_u64_rel(pyr_atomic_u64_t *p, uint64_t v) {
    InterlockedExchange64(p, (long long)v);
}
static inline PYR_UNUSED int pyr_atomic_cas_u8_acq(pyr_atomic_u8_t *p, uint8_t *expected, uint8_t desired) {
    char prev = _InterlockedCompareExchange8(p, (char)desired, (char)(*expected));
    if ((uint8_t)prev == *expected) return 1;
    *expected = (uint8_t)prev;
    return 0;
}
static inline PYR_UNUSED void pyr_atomic_store_u8_rel(pyr_atomic_u8_t *p, uint8_t v) {
    _InterlockedExchange8(p, (char)v);
}
static inline PYR_UNUSED int64_t pyr_atomic_fetch_add_i64_rlx(pyr_atomic_i64_t *p, int64_t v) {
    return (int64_t)InterlockedExchangeAdd64(p, (long long)v);
}
static inline PYR_UNUSED void pyr_atomic_store_i64_rel(pyr_atomic_i64_t *p, int64_t v) {
    InterlockedExchange64(p, (long long)v);
}
static inline PYR_UNUSED int pyr_atomic_load_i32_acq(pyr_atomic_i32_t *p) {
    return (int)InterlockedOr(p, 0);
}
static inline PYR_UNUSED void pyr_atomic_store_i32_rel(pyr_atomic_i32_t *p, int v) {
    InterlockedExchange(p, (long)v);
}
static inline PYR_UNUSED int pyr_atomic_fetch_add_i32_rel(pyr_atomic_i32_t *p, int v) {
    return (int)InterlockedExchangeAdd(p, (long)v);
}
static inline PYR_UNUSED int pyr_atomic_fetch_sub_i32_acq_rel(pyr_atomic_i32_t *p, int v) {
    return (int)InterlockedExchangeAdd(p, -(long)v);
}
static inline PYR_UNUSED void pyr_atomic_init_u64(pyr_atomic_u64_t *p, uint64_t v) { *p = (long long)v; }
static inline PYR_UNUSED void pyr_atomic_fence_seq_cst(void) { MemoryBarrier(); }
static inline PYR_UNUSED unsigned pyr_ctz64(uint64_t mask) {
    unsigned long idx = 0;
    _BitScanForward64(&idx, mask);
    return (unsigned)idx;
}
#else
#define PYR_ALIGN64 _Alignas(64)
typedef atomic_uint_fast8_t pyr_atomic_u8_t;
typedef atomic_int pyr_atomic_i32_t;
typedef atomic_int_least64_t pyr_atomic_i64_t;
typedef atomic_uint_least64_t pyr_atomic_u64_t;
static inline PYR_UNUSED void pyr_atomic_init_i64(pyr_atomic_i64_t *p, int64_t v) { atomic_init(p, v); }
static inline PYR_UNUSED void pyr_atomic_init_i32(pyr_atomic_i32_t *p, int v) { atomic_init(p, v); }
static inline PYR_UNUSED uint64_t pyr_atomic_load_u64_acq(pyr_atomic_u64_t *p) {
    return (uint64_t)atomic_load_explicit(p, memory_order_acquire);
}
static inline PYR_UNUSED void pyr_atomic_store_u64_rel(pyr_atomic_u64_t *p, uint64_t v) {
    atomic_store_explicit(p, (uint_least64_t)v, memory_order_release);
}
static inline PYR_UNUSED int pyr_atomic_cas_u8_acq(pyr_atomic_u8_t *p, uint8_t *expected, uint8_t desired) {
    uint_fast8_t exp = (uint_fast8_t)(*expected);
    int ok = atomic_compare_exchange_weak_explicit(p, &exp, (uint_fast8_t)desired, memory_order_acquire, memory_order_relaxed);
    *expected = (uint8_t)exp;
    return ok;
}
static inline PYR_UNUSED void pyr_atomic_store_u8_rel(pyr_atomic_u8_t *p, uint8_t v) {
    atomic_store_explicit(p, (uint_fast8_t)v, memory_order_release);
}
static inline PYR_UNUSED int64_t pyr_atomic_fetch_add_i64_rlx(pyr_atomic_i64_t *p, int64_t v) {
    return (int64_t)atomic_fetch_add_explicit(p, v, memory_order_relaxed);
}
static inline PYR_UNUSED void pyr_atomic_store_i64_rel(pyr_atomic_i64_t *p, int64_t v) {
    atomic_store_explicit(p, v, memory_order_release);
}
static inline PYR_UNUSED int pyr_atomic_load_i32_acq(pyr_atomic_i32_t *p) {
    return atomic_load_explicit(p, memory_order_acquire);
}
static inline PYR_UNUSED void pyr_atomic_store_i32_rel(pyr_atomic_i32_t *p, int v) {
    atomic_store_explicit(p, v, memory_order_release);
}
static inline PYR_UNUSED int pyr_atomic_fetch_add_i32_rel(pyr_atomic_i32_t *p, int v) {
    return atomic_fetch_add_explicit(p, v, memory_order_release);
}
static inline PYR_UNUSED int pyr_atomic_fetch_sub_i32_acq_rel(pyr_atomic_i32_t *p, int v) {
    return atomic_fetch_sub_explicit(p, v, memory_order_acq_rel);
}
static inline PYR_UNUSED void pyr_atomic_init_u64(pyr_atomic_u64_t *p, uint64_t v) { atomic_init(p, (uint_least64_t)v); }
static inline PYR_UNUSED void pyr_atomic_fence_seq_cst(void) { atomic_thread_fence(memory_order_seq_cst); }
static inline PYR_UNUSED unsigned pyr_ctz64(uint64_t mask) {
    return (unsigned)__builtin_ctzll(mask);
}
#endif

static inline int pyr_add_overflow_uintptr(uintptr_t a, uintptr_t b, uintptr_t *out) {
    if (b > UINTPTR_MAX - a) return 1;
    *out = a + b;
    return 0;
}

#ifdef NYTRO_EMBEDDED_RUNTIME
#define PYR_RT_API static PYR_UNUSED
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

typedef void (*PyrParFn)(int64_t chunk_start, int64_t chunk_end, void *ctx);

/* Process-wide shared runtime dispatch table (`PyrSharedRuntimeV1`).
 * Loaded once via `RTLD_GLOBAL` on `import nytro` so every `.abi3.so` shares a single
 * Active Borrow Registry (`pyr_registry`) and single `prange` worker pool (`pyr_pool`). */
typedef struct {
    uint32_t version;
    uint32_t size;
    int32_t (*borrow_acquire)(uintptr_t ptr, size_t byte_len, uint8_t is_mut);
    void (*borrow_release)(uintptr_t ptr, size_t byte_len, uint8_t is_mut);
    void (*parallel_for)(int64_t start, int64_t end, int64_t step, int64_t align, PyrParFn fn, void *ctx);
    void (*pool_warmup)(void);
} PyrSharedRuntimeV1;

#if !defined(_WIN32) && !defined(NYTRO_BUILD_SHARED_RUNTIME) && !defined(NYTRO_HARD_REALTIME) && !defined(NYTRO_NATIVE_NO_PYTHON)
#define PYR_USE_SHARED_RUNTIME_BRIDGE 1
static pyr_atomic_u64_t pyr_shared_rt_ptr; /* 0 = unprobed, 1 = standalone, else const PyrSharedRuntimeV1* */

static inline const PyrSharedRuntimeV1 *pyr_get_shared_runtime_cached(void) {
    uint64_t v = pyr_atomic_load_u64_acq(&pyr_shared_rt_ptr);
    if (v == UINT64_C(0)) {
        const PyrSharedRuntimeV1 *rt = NULL;
#ifdef RTLD_DEFAULT
        typedef const PyrSharedRuntimeV1 *(*PyrGetSharedRtFn)(void);
        void *sym = dlsym(RTLD_DEFAULT, "nytro_get_shared_runtime_v1");
        if (sym != NULL) {
            PyrGetSharedRtFn fn = NULL;
            memcpy(&fn, &sym, sizeof(fn));
            const PyrSharedRuntimeV1 *cand = fn();
            if (cand != NULL && cand->version == 1u && cand->size >= (uint32_t)sizeof(PyrSharedRuntimeV1)) {
                rt = cand;
            }
        }
#endif
        uint64_t store_val = rt != NULL ? (uint64_t)(uintptr_t)rt : UINT64_C(1);
        pyr_atomic_store_u64_rel(&pyr_shared_rt_ptr, store_val);
        return rt;
    }
    if (v == UINT64_C(1)) return NULL;
    return (const PyrSharedRuntimeV1 *)(uintptr_t)v;
}
#else
#define PYR_USE_SHARED_RUNTIME_BRIDGE 0
#endif

#define PYR_NUM_SHARDS 64u
#define PYR_BUCKET_SHIFT 21u
#ifdef NYTRO_HARD_REALTIME
#define PYR_INLINE_SLOTS 64u
#else
#define PYR_INLINE_SLOTS 16u
#endif

typedef struct {
    uintptr_t lo;
    uintptr_t hi;
    uint32_t refcount;
    uint8_t is_mut;
} PyrBorrowEntry;

typedef struct {
    PyrBorrowEntry inline_slots[PYR_INLINE_SLOTS];
    size_t inline_len;
#ifndef NYTRO_HARD_REALTIME
    PyrBorrowEntry *overflow;
    size_t overflow_len;
    size_t overflow_cap;
#endif
} PyrShardInner;

typedef struct {
    PYR_ALIGN64 pyr_atomic_u8_t lock;
    PyrShardInner inner;
} PyrShard;

static PyrShard pyr_registry[PYR_NUM_SHARDS];

static inline void pyr_cpu_relax(void) {
#if defined(__GNUC__) || defined(__clang__)
#define PYR_UNUSED __attribute__((unused))
#else
#define PYR_UNUSED
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#  if defined(_M_X64) || defined(_M_IX86)
    _mm_pause();
#  elif defined(_M_ARM64)
    __yield();
#  else
    MemoryBarrier();
#  endif
#elif defined(__aarch64__) || defined(__arm64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

static inline void pyr_shard_lock(PyrShard *s) {
    uint8_t expected = 0;
    while (!pyr_atomic_cas_u8_acq(&s->lock, &expected, 1)) {
        expected = 0;
        pyr_cpu_relax();
    }
}

static inline void pyr_shard_unlock(PyrShard *s) {
    pyr_atomic_store_u8_rel(&s->lock, 0);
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
#ifndef NYTRO_HARD_REALTIME
    for (size_t i = 0; i < in->overflow_len; i++) {
        const PyrBorrowEntry *e = &in->overflow[i];
        if (pyr_entry_overlaps(e, lo, hi) && (is_mut || e->is_mut)) {
            return true;
        }
    }
#endif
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
#ifndef NYTRO_HARD_REALTIME
        for (size_t i = 0; i < in->overflow_len; i++) {
            PyrBorrowEntry *e = &in->overflow[i];
            if (!e->is_mut && e->lo == lo && e->hi == hi) {
                if (e->refcount < UINT32_MAX) e->refcount++;
                return true;
            }
        }
#endif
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
#ifdef NYTRO_HARD_REALTIME
    /* Hard real-time mode: strictly zero malloc/realloc on hot path! */
    return false;
#else
    if (in->overflow_len == in->overflow_cap) {
        size_t new_cap = in->overflow_cap == 0 ? 16 : in->overflow_cap * 2;
        PyrBorrowEntry *nb = (PyrBorrowEntry *)realloc(in->overflow, new_cap * sizeof(PyrBorrowEntry));
        if (!nb) return false;
        in->overflow = nb;
        in->overflow_cap = new_cap;
    }
    in->overflow[in->overflow_len++] = entry;
    return true;
#endif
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
#ifndef NYTRO_HARD_REALTIME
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
#endif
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

static int32_t pyr_local_borrow_acquire(uintptr_t ptr, size_t byte_len, uint8_t is_mut) {
    if (byte_len == 0) return 0;
    uintptr_t hi = 0;
    if (pyr_add_overflow_uintptr(ptr, (uintptr_t)byte_len, &hi)) return -1;

    uint64_t mask = pyr_touched_shard_mask(ptr, hi);

    /* Fast path: single shard (99%+ of calls) */
    if ((mask & (mask - 1u)) == 0) {
        unsigned idx = pyr_ctz64(mask);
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
        unsigned idx = pyr_ctz64(m);
        pyr_shard_lock(&pyr_registry[idx]);
        m &= m - 1u;
    }

    bool conflict = false;
    uint64_t cm = mask;
    while (cm != 0) {
        unsigned idx = pyr_ctz64(cm);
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
            unsigned idx = pyr_ctz64(im);
            if (!pyr_inner_insert(&pyr_registry[idx].inner, ptr, hi, is_mut)) {
                ok = false;
                break;
            }
            inserted |= UINT64_C(1) << idx;
            im &= im - 1u;
        }
        if (!ok) {
            while (inserted != 0) {
                unsigned idx = pyr_ctz64(inserted);
                pyr_inner_remove(&pyr_registry[idx].inner, ptr, hi, is_mut);
                inserted &= inserted - 1u;
            }
        }
    }

    uint64_t rm = mask;
    while (rm != 0) {
        unsigned idx = pyr_ctz64(rm);
        pyr_shard_unlock(&pyr_registry[idx]);
        rm &= rm - 1u;
    }
    return ok ? 0 : -1;
}

static void pyr_local_borrow_release(uintptr_t ptr, size_t byte_len, uint8_t is_mut) {
    if (byte_len == 0) return;
    uintptr_t hi = 0;
    if (pyr_add_overflow_uintptr(ptr, (uintptr_t)byte_len, &hi)) return;

    uint64_t mask = pyr_touched_shard_mask(ptr, hi);
    if ((mask & (mask - 1u)) == 0) {
        unsigned idx = pyr_ctz64(mask);
        PyrShard *s = &pyr_registry[idx];
        pyr_shard_lock(s);
        pyr_inner_remove(&s->inner, ptr, hi, is_mut);
        pyr_shard_unlock(s);
        return;
    }

    uint64_t m = mask;
    while (m != 0) {
        unsigned idx = pyr_ctz64(m);
        PyrShard *s = &pyr_registry[idx];
        pyr_shard_lock(s);
        pyr_inner_remove(&s->inner, ptr, hi, is_mut);
        pyr_shard_unlock(s);
        m &= m - 1u;
    }
}

PYR_RT_API int32_t nytro_borrow_acquire(uintptr_t ptr, size_t byte_len, uint8_t is_mut) {
#if PYR_USE_SHARED_RUNTIME_BRIDGE
    const PyrSharedRuntimeV1 *srt = pyr_get_shared_runtime_cached();
    if (srt != NULL && srt->borrow_acquire != NULL) {
        return srt->borrow_acquire(ptr, byte_len, is_mut);
    }
#endif
    return pyr_local_borrow_acquire(ptr, byte_len, is_mut);
}

PYR_RT_API void nytro_borrow_release(uintptr_t ptr, size_t byte_len, uint8_t is_mut) {
#if PYR_USE_SHARED_RUNTIME_BRIDGE
    const PyrSharedRuntimeV1 *srt = pyr_get_shared_runtime_cached();
    if (srt != NULL && srt->borrow_release != NULL) {
        srt->borrow_release(ptr, byte_len, is_mut);
        return;
    }
#endif
    pyr_local_borrow_release(ptr, byte_len, is_mut);
}

#if !defined(__SIZEOF_INT128__)
typedef struct {
    uint64_t lo;
    int64_t hi;
} PyrI128;

static inline PyrI128 pyr_i128_from_i64(int64_t v) {
    PyrI128 r; r.lo = (uint64_t)v; r.hi = v < 0 ? -1 : 0; return r;
}
static inline PyrI128 pyr_i128_from_u64(uint64_t v) {
    PyrI128 r; r.lo = v; r.hi = 0; return r;
}
static inline PyrI128 pyr_i128_neg(PyrI128 a) {
    PyrI128 r; r.lo = ~a.lo + 1u; r.hi = ~a.hi + (r.lo == 0 ? 1 : 0); return r;
}
static inline int pyr_i128_cmp(PyrI128 a, PyrI128 b) {
    if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}
static inline int pyr_i128_add_overflow(PyrI128 a, PyrI128 b, PyrI128 *out) {
    uint64_t lo = a.lo + b.lo;
    uint64_t carry = lo < a.lo ? 1u : 0u;
    uint64_t uhi = (uint64_t)a.hi + (uint64_t)b.hi + carry;
    int64_t hi = (int64_t)uhi;
    int a_neg = a.hi < 0, b_neg = b.hi < 0, r_neg = hi < 0;
    if (a_neg == b_neg && r_neg != a_neg) return 1;
    out->lo = lo; out->hi = hi;
    return 0;
}
static inline PyrI128 pyr_i128_mul_u64(uint64_t a, uint64_t b) {
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    PyrI128 r;
    r.lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    r.hi = (int64_t)(p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32));
    return r;
}
static inline PyrI128 pyr_i128_mul_nonneg_i64(int64_t nonneg_a, int64_t b) {
    uint64_t ua = (uint64_t)nonneg_a;
    uint64_t ub = b < 0 ? (0ULL - (uint64_t)b) : (uint64_t)b;
    PyrI128 p = pyr_i128_mul_u64(ua, ub);
    return b < 0 ? pyr_i128_neg(p) : p;
}
#endif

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

#if defined(__SIZEOF_INT128__)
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
#else
    PyrI128 min_off = pyr_i128_from_i64(0);
    PyrI128 max_off = pyr_i128_from_i64(0);
    uint64_t ax_stride[8];
    uint64_t ax_extent[8];
    int32_t n_axes = 0;

    for (int32_t i = 0; i < ndim; i++) {
        int64_t extent = (int64_t)(shape[i] - 1);
        int64_t st = (int64_t)strides[i];
        if (extent > 0) {
            PyrI128 span = pyr_i128_mul_nonneg_i64(extent, st);
            if (span.hi < 0) {
                if (pyr_i128_add_overflow(min_off, span, &min_off)) return -1;
            } else {
                if (pyr_i128_add_overflow(max_off, span, &max_off)) return -1;
            }
            ax_stride[n_axes] = st < 0 ? (0ULL - (uint64_t)st) : (uint64_t)st;
            ax_extent[n_axes] = (uint64_t)extent;
            n_axes++;
        }
    }

    if (check_injective && n_axes > 0) {
        for (int32_t i = 1; i < n_axes; i++) {
            uint64_t ks = ax_stride[i];
            uint64_t ke = ax_extent[i];
            int32_t j = i;
            while (j > 0 && ax_stride[j - 1] > ks) {
                ax_stride[j] = ax_stride[j - 1];
                ax_extent[j] = ax_extent[j - 1];
                j--;
            }
            ax_stride[j] = ks;
            ax_extent[j] = ke;
        }
        PyrI128 max_lower_span = pyr_i128_from_i64((int64_t)itemsize);
        for (int32_t i = 0; i < n_axes; i++) {
            if (pyr_i128_cmp(pyr_i128_from_u64(ax_stride[i]), max_lower_span) < 0) {
                return -1;
            }
            PyrI128 add = pyr_i128_mul_u64(ax_stride[i], ax_extent[i]);
            if (pyr_i128_add_overflow(max_lower_span, add, &max_lower_span)) return -1;
        }
    }

    PyrI128 lo_128, hi_128;
    PyrI128 base_128 = pyr_i128_from_u64((uint64_t)base_ptr);
    if (pyr_i128_add_overflow(base_128, min_off, &lo_128)) return -1;
    if (pyr_i128_add_overflow(base_128, max_off, &hi_128)) return -1;
    if (pyr_i128_add_overflow(hi_128, pyr_i128_from_i64((int64_t)itemsize), &hi_128)) return -1;
    if (lo_128.hi < 0 || pyr_i128_cmp(hi_128, lo_128) < 0 || pyr_i128_cmp(hi_128, pyr_i128_from_u64((uint64_t)UINTPTR_MAX)) > 0) return -1;

    *out_lo = (uintptr_t)lo_128.lo;
    *out_len = (size_t)(hi_128.lo - lo_128.lo);
    return 0;
#endif
}

/* --- Zero-Dependency Persistent POSIX `pthread` Work-Stealing Pool for Verified `prange` --- */

#ifndef NYTRO_HARD_REALTIME
#define PYR_MAX_THREADS 32
#define PYR_MIN_UNITS_PER_THREAD 4
#define PYR_WORKER_STACK_BYTES ((size_t)(2u * 1024u * 1024u))
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
/* Intel Skylake+ / Sapphire Rapids PAUSE is ~140 cycles; 256 spins ~= 10-15 us. */
#define PYR_SPIN_ITERS 256
#else
#define PYR_SPIN_ITERS 2048
#endif

typedef struct {
    PYR_ALIGN64 pyr_atomic_u64_t start_gen;
    PYR_ALIGN64 pyr_atomic_i32_t sleeping;
#ifdef _WIN32
    SRWLOCK mu;
    CONDITION_VARIABLE cv_start;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
#endif
} PyrWorkerSlot;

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
    SRWLOCK done_mu;
    CONDITION_VARIABLE cv_done;
    int initialized;
    int n_threads;
    uint64_t dispatch_gen;
    PYR_ALIGN64 pyr_atomic_i32_t remaining;
    PYR_ALIGN64 pyr_atomic_i32_t caller_sleeping;
    PYR_ALIGN64 pyr_atomic_i64_t next_unit;
    PyrWorkerSlot workers[PYR_MAX_THREADS];
    PyrParJob job;
} PyrThreadPool;

static PyrThreadPool pyr_pool;
static INIT_ONCE pyr_pool_once = INIT_ONCE_STATIC_INIT;

static inline void pyr_run_stealing_loop(const PyrParJob *job);

static unsigned __stdcall pyr_worker_main(void *arg) {
    int worker_id = (int)(intptr_t)arg;
    PyrWorkerSlot *slot = &pyr_pool.workers[worker_id];
    uint64_t seen_gen = 0;
    for (;;) {
        uint64_t cur_gen = pyr_atomic_load_u64_acq(&slot->start_gen);
        if (cur_gen == seen_gen) {
            for (int sp = 0; sp < PYR_SPIN_ITERS; sp++) {
                pyr_cpu_relax();
                cur_gen = pyr_atomic_load_u64_acq(&slot->start_gen);
                if (cur_gen != seen_gen) break;
            }
        }
        if (cur_gen == seen_gen) {
            AcquireSRWLockExclusive(&slot->mu);
            pyr_atomic_store_i32_rel(&slot->sleeping, 1);
            pyr_atomic_fence_seq_cst();
            while ((cur_gen = pyr_atomic_load_u64_acq(&slot->start_gen)) == seen_gen) {
                SleepConditionVariableSRW(&slot->cv_start, &slot->mu, INFINITE, 0);
            }
            pyr_atomic_store_i32_rel(&slot->sleeping, 0);
            ReleaseSRWLockExclusive(&slot->mu);
        }
        seen_gen = cur_gen;
        PyrParJob job = pyr_pool.job;

        pyr_run_stealing_loop(&job);

        /* Last worker only signals cv_done (eliminates N-thread done_mu convoy). */
        if (pyr_atomic_fetch_sub_i32_acq_rel(&pyr_pool.remaining, 1) == 1) {
            pyr_atomic_fence_seq_cst();
            if (pyr_atomic_load_i32_acq(&pyr_pool.caller_sleeping) != 0) {
                AcquireSRWLockExclusive(&pyr_pool.done_mu);
                WakeConditionVariable(&pyr_pool.cv_done);
                ReleaseSRWLockExclusive(&pyr_pool.done_mu);
            }
        }
    }
    return 0;
}

static BOOL CALLBACK pyr_pool_init_win(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeSRWLock(&pyr_pool.dispatch_mu);
    InitializeSRWLock(&pyr_pool.done_mu);
    InitializeConditionVariable(&pyr_pool.cv_done);
    pyr_pool.dispatch_gen = 0;
    pyr_atomic_init_i32(&pyr_pool.remaining, 0);
    pyr_atomic_init_i32(&pyr_pool.caller_sleeping, 0);
    pyr_atomic_init_i64(&pyr_pool.next_unit, 0);
    for (int t = 0; t < PYR_MAX_THREADS; t++) {
        pyr_atomic_init_u64(&pyr_pool.workers[t].start_gen, 0);
        pyr_atomic_init_i32(&pyr_pool.workers[t].sleeping, 0);
        InitializeSRWLock(&pyr_pool.workers[t].mu);
        InitializeConditionVariable(&pyr_pool.workers[t].cv_start);
    }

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
        uintptr_t th = _beginthreadex(NULL, 0, pyr_worker_main, (void *)(intptr_t)t, 0, NULL);
        if (th != 0) {
            CloseHandle((HANDLE)th);
        } else {
            pyr_pool.n_threads = t;
            break;
        }
    }
    pyr_pool.initialized = 1;
    return TRUE;
}
#else
typedef struct {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t done_mu;
    pthread_cond_t cv_done;
    int initialized;
    int n_threads;
    uint64_t dispatch_gen;
    PYR_ALIGN64 pyr_atomic_i32_t remaining;
    PYR_ALIGN64 pyr_atomic_i32_t caller_sleeping;
    PYR_ALIGN64 pyr_atomic_i64_t next_unit;
    PyrWorkerSlot workers[PYR_MAX_THREADS];
    PyrParJob job;
} PyrThreadPool;

static PyrThreadPool pyr_pool;
static pthread_once_t pyr_pool_once = PTHREAD_ONCE_INIT;
static int pyr_atfork_registered = 0;
#endif

static inline void pyr_run_stealing_loop(const PyrParJob *job) {
    for (;;) {
        int64_t u0 = pyr_atomic_fetch_add_i64_rlx(&pyr_pool.next_unit, job->tile_units);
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
    int worker_id = (int)(intptr_t)arg;
    PyrWorkerSlot *slot = &pyr_pool.workers[worker_id];
    uint64_t seen_gen = 0;
    for (;;) {
        uint64_t cur_gen = pyr_atomic_load_u64_acq(&slot->start_gen);
        if (cur_gen == seen_gen) {
            /* Private per-worker cache-line spin: arch-tuned to avoid 140-cycle x86 PAUSE stall. */
            for (int sp = 0; sp < PYR_SPIN_ITERS; sp++) {
                pyr_cpu_relax();
                cur_gen = pyr_atomic_load_u64_acq(&slot->start_gen);
                if (cur_gen != seen_gen) break;
            }
        }
        if (cur_gen == seen_gen) {
            pthread_mutex_lock(&slot->mu);
            pyr_atomic_store_i32_rel(&slot->sleeping, 1);
            pyr_atomic_fence_seq_cst();
            while ((cur_gen = pyr_atomic_load_u64_acq(&slot->start_gen)) == seen_gen) {
                pthread_cond_wait(&slot->cv_start, &slot->mu);
            }
            pyr_atomic_store_i32_rel(&slot->sleeping, 0);
            pthread_mutex_unlock(&slot->mu);
        }
        seen_gen = cur_gen;
        PyrParJob job = pyr_pool.job;

        pyr_run_stealing_loop(&job);

        /* Last worker only signals cv_done (eliminates 31-thread done_mu convoy). */
        if (pyr_atomic_fetch_sub_i32_acq_rel(&pyr_pool.remaining, 1) == 1) {
            pyr_atomic_fence_seq_cst();
            if (pyr_atomic_load_i32_acq(&pyr_pool.caller_sleeping) != 0) {
                pthread_mutex_lock(&pyr_pool.done_mu);
                pthread_cond_signal(&pyr_pool.cv_done);
                pthread_mutex_unlock(&pyr_pool.done_mu);
            }
        }
    }
    return NULL;
}

static void pyr_pool_reset_after_fork(void) {
    /* In a forked child process, all parent worker pthreads no longer exist.
     * Reset `pyr_pool_once`, pool state, mutexes, condvars, and shard spinlocks
     * so the first `prange` in the child cleanly spawns fresh worker threads. */
    static const pthread_once_t once_init = PTHREAD_ONCE_INIT;
    pyr_pool_once = once_init;
    pyr_pool.initialized = 0;
    pyr_pool.n_threads = 0;
    pyr_pool.dispatch_gen = 0;
    pyr_atomic_init_i32(&pyr_pool.remaining, 0);
    pyr_atomic_init_i32(&pyr_pool.caller_sleeping, 0);
    pyr_atomic_init_i64(&pyr_pool.next_unit, 0);
    pthread_mutex_init(&pyr_pool.dispatch_mu, NULL);
    pthread_mutex_init(&pyr_pool.done_mu, NULL);
    pthread_cond_init(&pyr_pool.cv_done, NULL);
    for (int t = 0; t < PYR_MAX_THREADS; t++) {
        pyr_atomic_init_u64(&pyr_pool.workers[t].start_gen, 0);
        pyr_atomic_init_i32(&pyr_pool.workers[t].sleeping, 0);
        pthread_mutex_init(&pyr_pool.workers[t].mu, NULL);
        pthread_cond_init(&pyr_pool.workers[t].cv_start, NULL);
    }
    for (unsigned s = 0; s < PYR_NUM_SHARDS; s++) {
        pyr_atomic_store_u8_rel(&pyr_registry[s].lock, 0);
    }
}

static void pyr_pool_init_once(void) {
    if (!pyr_atfork_registered) {
        pyr_atfork_registered = 1;
        pthread_atfork(NULL, NULL, pyr_pool_reset_after_fork);
    }
    pthread_mutex_init(&pyr_pool.dispatch_mu, NULL);
    pthread_mutex_init(&pyr_pool.done_mu, NULL);
    pthread_cond_init(&pyr_pool.cv_done, NULL);
    pyr_pool.dispatch_gen = 0;
    pyr_atomic_init_i32(&pyr_pool.remaining, 0);
    pyr_atomic_init_i32(&pyr_pool.caller_sleeping, 0);
    pyr_atomic_init_i64(&pyr_pool.next_unit, 0);
    for (int t = 0; t < PYR_MAX_THREADS; t++) {
        pyr_atomic_init_u64(&pyr_pool.workers[t].start_gen, 0);
        pyr_atomic_init_i32(&pyr_pool.workers[t].sleeping, 0);
        pthread_mutex_init(&pyr_pool.workers[t].mu, NULL);
        pthread_cond_init(&pyr_pool.workers[t].cv_start, NULL);
    }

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

    pthread_attr_t attr;
    int has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) {
        (void)pthread_attr_setstacksize(&attr, PYR_WORKER_STACK_BYTES);
    }
    for (int t = 1; t < pyr_pool.n_threads; t++) {
        pthread_t th;
        if (pthread_create(&th, has_attr ? &attr : NULL, pyr_worker_main, (void *)(intptr_t)t) == 0) {
            pthread_detach(th);
        } else {
            pyr_pool.n_threads = t;
            break;
        }
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
    pyr_pool.initialized = 1;
}
#endif
#endif /* !NYTRO_HARD_REALTIME */

#ifdef NYTRO_HARD_REALTIME
static PYR_UNUSED void pyr_local_pool_warmup(void) {}

static PYR_UNUSED void pyr_local_parallel_for(
    int64_t start,
    int64_t end,
    int64_t step,
    int64_t align,
    PyrParFn fn,
    void *ctx
) {
    (void)align;
    if (end <= start || step <= 0) return;
    /* Hard real-time mode: deterministic zero-jitter inline execution on caller's pinned core (0 thread spawns!) */
    fn(start, end, ctx);
}

PYR_RT_API void nytro_runtime_pool_warmup(void) {
    pyr_local_pool_warmup();
}

PYR_RT_API void nytro_parallel_for(
    int64_t start,
    int64_t end,
    int64_t step,
    int64_t align,
    PyrParFn fn,
    void *ctx
) {
    pyr_local_parallel_for(start, end, step, align, fn, ctx);
}
#else
static PYR_UNUSED void pyr_local_pool_warmup(void) {
#ifdef _WIN32
    InitOnceExecuteOnce(&pyr_pool_once, pyr_pool_init_win, NULL, NULL);
#else
    pthread_once(&pyr_pool_once, pyr_pool_init_once);
#endif
}

static PYR_UNUSED void pyr_local_parallel_for(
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

    pyr_local_pool_warmup();
    int nt = pyr_pool.n_threads;
    int64_t total_units = (total_iters + align - 1) / align;
    if (nt <= 1 || total_units <= 1) {
        fn(start, end, ctx);
        return;
    }
    int64_t unit_cap = total_units / PYR_MIN_UNITS_PER_THREAD;
    int active = nt;
    if (unit_cap < (int64_t)active) active = (int)unit_cap;
    if (align >= 8) {
        /* Cap active workers on fine-grained 1D SIMD pranges to avoid waking 32 cores on small slices. */
        int64_t work_cap = total_iters / INT64_C(32768);
        if (work_cap < (int64_t)active) active = (int)work_cap;
    }
    if (active < 1) active = 1;
    if (active == 1) {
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

    /* Dynamic work-stealing granularity (~2 tiles/thread cuts next_unit contention on 32c while keeping P+E balance). */
    int64_t tile_units = total_units / ((int64_t)active * 2);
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

    /* Per-worker Dekker seq_cst publish: only wake workers 1..active-1; idle workers active..nt-1 stay untouched! */
    uint64_t gen = pyr_pool.dispatch_gen + 1;
    pyr_pool.job = job;
    pyr_atomic_store_i64_rel(&pyr_pool.next_unit, 0);
    pyr_atomic_store_i32_rel(&pyr_pool.remaining, active - 1);
    pyr_atomic_store_i32_rel(&pyr_pool.caller_sleeping, 0);
    pyr_pool.dispatch_gen = gen;
    for (int t = 1; t < active; t++) {
        pyr_atomic_store_u64_rel(&pyr_pool.workers[t].start_gen, gen);
    }
    pyr_atomic_fence_seq_cst();
    for (int t = 1; t < active; t++) {
        if (pyr_atomic_load_i32_acq(&pyr_pool.workers[t].sleeping) != 0) {
#ifdef _WIN32
            AcquireSRWLockExclusive(&pyr_pool.workers[t].mu);
            WakeConditionVariable(&pyr_pool.workers[t].cv_start);
            ReleaseSRWLockExclusive(&pyr_pool.workers[t].mu);
#else
            pthread_mutex_lock(&pyr_pool.workers[t].mu);
            pthread_cond_signal(&pyr_pool.workers[t].cv_start);
            pthread_mutex_unlock(&pyr_pool.workers[t].mu);
#endif
        }
    }

    /* Calling thread participates directly as a worker! */
    pyr_run_stealing_loop(&job);

    /* Single cache-line remaining-counter spin before condvar wait (zero 31-line polling). */
    for (int sp = 0; sp < PYR_SPIN_ITERS; sp++) {
        if (pyr_atomic_load_i32_acq(&pyr_pool.remaining) == 0) break;
        pyr_cpu_relax();
    }
    if (pyr_atomic_load_i32_acq(&pyr_pool.remaining) != 0) {
#ifdef _WIN32
        AcquireSRWLockExclusive(&pyr_pool.done_mu);
        pyr_atomic_store_i32_rel(&pyr_pool.caller_sleeping, 1);
        pyr_atomic_fence_seq_cst();
        while (pyr_atomic_load_i32_acq(&pyr_pool.remaining) != 0) {
            SleepConditionVariableSRW(&pyr_pool.cv_done, &pyr_pool.done_mu, INFINITE, 0);
        }
        pyr_atomic_store_i32_rel(&pyr_pool.caller_sleeping, 0);
        ReleaseSRWLockExclusive(&pyr_pool.done_mu);
#else
        pthread_mutex_lock(&pyr_pool.done_mu);
        pyr_atomic_store_i32_rel(&pyr_pool.caller_sleeping, 1);
        pyr_atomic_fence_seq_cst();
        while (pyr_atomic_load_i32_acq(&pyr_pool.remaining) != 0) {
            pthread_cond_wait(&pyr_pool.cv_done, &pyr_pool.done_mu);
        }
        pyr_atomic_store_i32_rel(&pyr_pool.caller_sleeping, 0);
        pthread_mutex_unlock(&pyr_pool.done_mu);
#endif
    }

#ifdef _WIN32
    ReleaseSRWLockExclusive(&pyr_pool.dispatch_mu);
#else
    pthread_mutex_unlock(&pyr_pool.dispatch_mu);
#endif
}

PYR_RT_API void nytro_runtime_pool_warmup(void) {
#if PYR_USE_SHARED_RUNTIME_BRIDGE
    const PyrSharedRuntimeV1 *srt = pyr_get_shared_runtime_cached();
    if (srt != NULL && srt->pool_warmup != NULL) {
        srt->pool_warmup();
        return;
    }
#endif
    pyr_local_pool_warmup();
}

PYR_RT_API void nytro_parallel_for(
    int64_t start,
    int64_t end,
    int64_t step,
    int64_t align,
    PyrParFn fn,
    void *ctx
) {
#if PYR_USE_SHARED_RUNTIME_BRIDGE
    const PyrSharedRuntimeV1 *srt = pyr_get_shared_runtime_cached();
    if (srt != NULL && srt->parallel_for != NULL) {
        srt->parallel_for(start, end, step, align, fn, ctx);
        return;
    }
#endif
    pyr_local_parallel_for(start, end, step, align, fn, ctx);
}
#endif /* NYTRO_HARD_REALTIME */

#ifdef NYTRO_BUILD_SHARED_RUNTIME
static const PyrSharedRuntimeV1 pyr_shared_runtime_v1_table = {
    1u,
    (uint32_t)sizeof(PyrSharedRuntimeV1),
    pyr_local_borrow_acquire,
    pyr_local_borrow_release,
    pyr_local_parallel_for,
    pyr_local_pool_warmup
};

#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const PyrSharedRuntimeV1 *nytro_get_shared_runtime_v1(void) {
    return &pyr_shared_runtime_v1_table;
}
#endif /* NYTRO_BUILD_SHARED_RUNTIME */

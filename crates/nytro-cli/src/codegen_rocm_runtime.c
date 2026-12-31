/*
 * Nytro Phase 4D - Zero-SDK Dynamic AMD ROCm / HIP Runtime (`libamdhip64.so` + `libhiprtc.so`)
 * Host arrays: copy in/out and synchronize. Live kDLROCM tensors: launched in place on the active HIP
 * stream with no allocation, copy or synchronization, so hipGraph stream capture sees only the launch.
 * Hosts without a usable AMD GPU use the identically-verified C11 CPU kernels.
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define pyr_rocm_dlopen(p) ((void *)LoadLibraryA(p))
#define pyr_rocm_dlopen_loaded(p) ((void *)GetModuleHandleA(p))
#define pyr_rocm_dlsym(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
#define PYR_ROCM_TLS __declspec(thread)
static SRWLOCK g_rocm_mutex = SRWLOCK_INIT;
static inline void pyr_rocm_lock(void) { AcquireSRWLockExclusive(&g_rocm_mutex); }
static inline void pyr_rocm_unlock(void) { ReleaseSRWLockExclusive(&g_rocm_mutex); }
#else
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#define pyr_rocm_dlopen(p) dlopen((p), RTLD_LAZY)
#define pyr_rocm_dlopen_loaded(p) dlopen((p), RTLD_LAZY | RTLD_NOLOAD)
#define pyr_rocm_dlsym(h, s) dlsym((h), (s))
#define PYR_ROCM_TLS __thread
static pthread_mutex_t g_rocm_mutex = PTHREAD_MUTEX_INITIALIZER;
static inline void pyr_rocm_lock(void) { pthread_mutex_lock(&g_rocm_mutex); }
static inline void pyr_rocm_unlock(void) { pthread_mutex_unlock(&g_rocm_mutex); }
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int PyrHipError;
typedef void *PyrHipModule;
typedef void *PyrHipFunction;
typedef void *PyrHipStream;
typedef void *PyrHiprtcProgram;
typedef PyrHipError (*pyr_hipInit_t)(unsigned int);
typedef PyrHipError (*pyr_hipGetDeviceCount_t)(int *);
typedef PyrHipError (*pyr_hipSetDevice_t)(int);
typedef PyrHipError (*pyr_hipGetDevice_t)(int *);
typedef PyrHipError (*pyr_hipDeviceGetName_t)(char *, int, int);
typedef PyrHipError (*pyr_hipGetDeviceProperties_t)(void *, int);
typedef PyrHipError (*pyr_hipRuntimeGetVersion_t)(int *);
typedef PyrHipError (*pyr_hipMalloc_t)(void **, size_t);
typedef PyrHipError (*pyr_hipFree_t)(void *);
typedef PyrHipError (*pyr_hipMemcpy_t)(void *, const void *, size_t, int);
typedef PyrHipError (*pyr_hipModuleLoadData_t)(PyrHipModule *, const void *);
typedef PyrHipError (*pyr_hipModuleGetFunction_t)(PyrHipFunction *, PyrHipModule, const char *);
typedef PyrHipError (*pyr_hipModuleLaunchKernel_t)(PyrHipFunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int, PyrHipStream, void **, void **);
typedef PyrHipError (*pyr_hipDeviceSynchronize_t)(void);
typedef int (*pyr_hiprtcCreateProgram_t)(PyrHiprtcProgram *, const char *, const char *, int, const char **, const char **);
typedef int (*pyr_hiprtcCompileProgram_t)(PyrHiprtcProgram, int, const char **);
typedef int (*pyr_hiprtcGetCodeSize_t)(PyrHiprtcProgram, size_t *);
typedef int (*pyr_hiprtcGetCode_t)(PyrHiprtcProgram, char *);
typedef int (*pyr_hiprtcDestroyProgram_t)(PyrHiprtcProgram *);

static const char PYR_HIP_SRC[] =
@HIP_SRC@;
static const size_t PYR_HIP_BYTES = @HIP_LEN@;
static const char PYR_HIP_SHA256[] = "@HIP_SHA@";

#define PYR_ROCM_MAX_DEVS 16
typedef struct {
    int inited, avail;
    int mfma;   /* CDNA matrix cores: selects NYTRO_HIP_MFMA and the matching launch shape */
    int wave64; /* wave64-only ISA (gfx9*): required by the __shfl_xor reductions */
    char name[128];
    char arch[128]; /* full target id, e.g. "gfx90a:sramecc+:xnack-" */
    const char *source; /* "prebuilt" | "cache" | "hiprtc" */
    PyrHipModule mod;
} PyrRocmDevState;
static PyrRocmDevState g_rocm_devs[PYR_ROCM_MAX_DEVS];
static int g_rocm_driver_inited = 0, g_rocm_driver_ok = 0, g_rocm_dev_count = 0, g_rocm_version = 0;
static char g_rocm_last_err[256] = "";
static uint64_t g_rocm_dispatches = 0;
static uint64_t g_rocm_zero_copy_dispatches = 0;
static uint64_t g_rocm_cpu_fallbacks = 0;
static uint64_t g_rocm_rtc_compiles = 0;
static uint64_t g_rocm_device_finite_unchecked = 0;
static void *g_rocm_hip_dl = NULL;
static void *g_rocm_rtc_dl = NULL;
#define PYR_ROCM_FNS(X) X(hipInit) X(hipGetDeviceCount) X(hipSetDevice) X(hipGetDevice) X(hipMalloc) X(hipFree) X(hipMemcpy) \
    X(hipModuleLoadData) X(hipModuleGetFunction) X(hipModuleLaunchKernel) X(hipDeviceSynchronize)
#define PYR_ROCM_RTC_FNS(X) X(hiprtcCreateProgram) X(hiprtcCompileProgram) X(hiprtcGetCodeSize) X(hiprtcGetCode) X(hiprtcDestroyProgram)
#define PYR_ROCM_DECL(f) static pyr_##f##_t p_##f = NULL;
PYR_ROCM_FNS(PYR_ROCM_DECL)
PYR_ROCM_RTC_FNS(PYR_ROCM_DECL)

/* Thread-local active stream (0 = HIP default stream) and per-call live device tensor state */
static PYR_ROCM_TLS PyrHipStream g_rocm_active_stream = NULL;
static PYR_ROCM_TLS int g_rocm_active_stream_set = 0;
static PYR_ROCM_TLS int g_rocm_cur_dev = 0;
#define PYR_ROCM_LIVE_DEV_MAX 32
static PYR_ROCM_TLS uintptr_t g_rocm_live_dev_ptrs[PYR_ROCM_LIVE_DEV_MAX];
static PYR_ROCM_TLS int g_rocm_live_dev_count = 0;
static PYR_ROCM_TLS int g_rocm_live_dev_id = -1; /* >= 0 iff any argument is a live device tensor */
static PYR_ROCM_TLS int g_rocm_live_dev_all_device = 0;
static PYR_ROCM_TLS int g_rocm_live_dev_failed = 0;

static inline void pyr_rocm_set_stream(uint64_t s) { g_rocm_active_stream = (PyrHipStream)(uintptr_t)s; g_rocm_active_stream_set = 1; }
static inline PyrHipStream pyr_rocm_active_stream(void) { return g_rocm_active_stream; }
static inline int pyr_rocm_active_stream_is_set(void) { return g_rocm_active_stream_set; }
static inline uint64_t pyr_rocm_active_stream_u64(void) { return (uint64_t)(uintptr_t)g_rocm_active_stream; }
static inline int pyr_rocm_note_device_finite_unchecked(void) {
    g_rocm_device_finite_unchecked++;
    const char *sf = getenv("NYTRO_ROCM_STRICT_FINITE");
    return (sf && sf[0] == '1' && sf[1] == '\0') ? 1 : 0;
}
static inline void pyr_rocm_live_dev_reset(void) {
    g_rocm_live_dev_count = 0; g_rocm_live_dev_id = -1; g_rocm_live_dev_all_device = 0; g_rocm_live_dev_failed = 0;
}
static inline void pyr_rocm_live_dev_register(const void *ptr) {
    if (ptr && g_rocm_live_dev_count < PYR_ROCM_LIVE_DEV_MAX) g_rocm_live_dev_ptrs[g_rocm_live_dev_count++] = (uintptr_t)ptr;
}
static inline void pyr_rocm_live_dev_set_all_device(int all_dev) { g_rocm_live_dev_all_device = all_dev; }
static inline void pyr_rocm_live_dev_set_device(int dev_id) { g_rocm_live_dev_id = dev_id; }
static inline int pyr_rocm_live_dev_take_error(void) { int e = g_rocm_live_dev_failed; g_rocm_live_dev_failed = 0; return e; }
static inline int pyr_rocm_is_live_dev_ptr(const void *ptr) {
    for (int i = 0; ptr && i < g_rocm_live_dev_count; i++) if (g_rocm_live_dev_ptrs[i] == (uintptr_t)ptr) return 1;
    return 0;
}

static void *pyr_rocm_open(const char *env, const char *const *names) {
    const char *e = getenv(env);
    if (e && e[0]) return pyr_rocm_dlopen(e);
    /* Prefer a runtime already in the process (e.g. PyTorch's own copy): device pointers and streams are
     * only meaningful inside the HIP runtime instance that created them. */
    for (int i = 0; names[i]; i++) { void *h = pyr_rocm_dlopen_loaded(names[i]); if (h) return h; }
    for (int i = 0; names[i]; i++) { void *h = pyr_rocm_dlopen(names[i]); if (h) return h; }
    return NULL;
}

#define PYR_ROCM_FAIL(...) do { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), __VA_ARGS__); return 0; } while (0)

static int pyr_rocm_load_driver_locked(void) {
    static const char *const libs[] = { "libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so.5", "amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll", NULL };
    if (g_rocm_driver_inited) return g_rocm_driver_ok;
    g_rocm_driver_inited = 1;
    g_rocm_hip_dl = pyr_rocm_open("NYTRO_ROCM_LIB", libs);
    if (!g_rocm_hip_dl) PYR_ROCM_FAIL("libamdhip64.so not found (using verified C11 CPU fallback)");
#define PYR_ROCM_LOAD(f) p_##f = (pyr_##f##_t)pyr_rocm_dlsym(g_rocm_hip_dl, #f); if (!p_##f) PYR_ROCM_FAIL("ROCm symbol lookup incomplete: %s", #f);
    PYR_ROCM_FNS(PYR_ROCM_LOAD)
    if (p_hipInit(0) != 0) PYR_ROCM_FAIL("hipInit failed");
    if (p_hipGetDeviceCount(&g_rocm_dev_count) != 0 || g_rocm_dev_count <= 0) PYR_ROCM_FAIL("no AMD ROCm GPU found");
    pyr_hipRuntimeGetVersion_t ver = (pyr_hipRuntimeGetVersion_t)pyr_rocm_dlsym(g_rocm_hip_dl, "hipRuntimeGetVersion");
    if (!ver || ver(&g_rocm_version) != 0) g_rocm_version = 0;
    g_rocm_driver_ok = 1;
    return 1;
}

/* Read gcnArchName without depending on hipDeviceProp_t's layout, which differs between ROCm releases:
 * it is the last "gfx<hex>" string in the struct. Leaves `arch` empty if the probe fails. */
static void pyr_rocm_probe_arch(int dev, char *arch, size_t cap) {
    static char buf[16384];
    pyr_hipGetDeviceProperties_t props = (pyr_hipGetDeviceProperties_t)pyr_rocm_dlsym(g_rocm_hip_dl, "hipGetDevicePropertiesR0600");
    if (!props) props = (pyr_hipGetDeviceProperties_t)pyr_rocm_dlsym(g_rocm_hip_dl, "hipGetDeviceProperties");
    arch[0] = '\0';
    memset(buf, 0, sizeof(buf));
    if (!props || props(buf, dev) != 0) return;
    for (size_t i = 0; i + 4 < sizeof(buf); i++) {
        if (memcmp(buf + i, "gfx", 3) != 0 || buf[i + 3] < '0' || buf[i + 3] > '9') continue;
        size_t n = 0;
        while (n + 1 < cap && i + n < sizeof(buf) - 1) {
            char c = buf[i + n];
            if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == ':' || c == '+' || c == '-')) break;
            arch[n++] = c;
        }
        arch[n] = '\0';
        i += n;
    }
}

static int pyr_rocm_arch_is_mfma(const char *arch) {
    static const char *const cdna[] = { @MFMA_ARCHES@, NULL };
    size_t n = strcspn(arch, ":");
    for (int i = 0; cdna[i]; i++) if (strlen(cdna[i]) == n && memcmp(arch, cdna[i], n) == 0) return 1;
    return 0;
}

#ifndef _WIN32
/* HSACO cache file: "NYHSACO1" | u64 length | u64 FNV-1a | payload. The checksum catches truncation and
 * corruption; tampering is prevented by requiring files and directory to be owned by, and writable only by, us. */
static uint64_t pyr_rocm_fnv1a(const char *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) { h ^= (unsigned char)p[i]; h *= 1099511628211ULL; }
    return h;
}
static int pyr_rocm_private(const struct stat *st) { return st->st_uid == geteuid() && (st->st_mode & 022) == 0; }

static char *pyr_rocm_read_file(const char *path, int cached, size_t *out_n) {
    int fd = open(path, O_RDONLY | O_CLOEXEC | (cached ? O_NOFOLLOW : 0));
    if (fd < 0) return NULL;
    struct stat st;
    char *buf = NULL;
    size_t hdr = cached ? 24 : 0, n = 0, got = 0;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > (off_t)hdr && st.st_size < ((off_t)1 << 28) &&
        (!cached || pyr_rocm_private(&st)) && (buf = (char *)malloc((size_t)st.st_size))) {
        n = (size_t)st.st_size;
        while (got < n) { ssize_t r = read(fd, buf + got, n - got); if (r <= 0) break; got += (size_t)r; }
    }
    close(fd);
    if (!buf || got != n) { free(buf); return NULL; }
    if (cached) {
        uint64_t len, sum;
        memcpy(&len, buf + 8, 8); memcpy(&sum, buf + 16, 8);
        if (memcmp(buf, "NYHSACO1", 8) != 0 || len != n - hdr || sum != pyr_rocm_fnv1a(buf + hdr, n - hdr)) { free(buf); return NULL; }
        memmove(buf, buf + hdr, n - hdr);
    }
    *out_n = n - hdr;
    return buf;
}

/* Resolve <cache dir>/<hip_sha256>-<arch>-<hip version>.hsaco, creating the directory. 0 disables caching. */
static int pyr_rocm_cache_path(const char *key, char *out, size_t cap) {
    char dir[1024];
    const char *e = getenv("NYTRO_ROCM_CACHE_DIR"), *home = getenv("HOME");
    int n = (e && e[0]) ? snprintf(dir, sizeof(dir), "%s", e)
                        : (home && home[0]) ? snprintf(dir, sizeof(dir), "%s/.cache/nytro/hsaco", home) : -1;
    if (n <= 0 || (size_t)n >= sizeof(dir)) return 0;
    for (char *p = dir + 1; ; p++) {
        if (*p != '/' && *p != '\0') continue;
        char c = *p;
        *p = '\0';
        if (mkdir(dir, 0700) != 0 && errno != EEXIST) return 0;
        *p = c;
        if (!c) break;
    }
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode) || !pyr_rocm_private(&st)) return 0;
    n = snprintf(out, cap, "%s/%s-%d.hsaco", dir, key, g_rocm_version);
    return n > 0 && (size_t)n < cap;
}

static void pyr_rocm_cache_store(const char *path, const char *code, size_t n) {
    char tmp[1400];
    int k = snprintf(tmp, sizeof(tmp), "%s.XXXXXX", path);
    if (k <= 0 || (size_t)k >= sizeof(tmp)) return;
    int fd = mkstemp(tmp); /* 0600 */
    if (fd < 0) return;
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); unlink(tmp); return; }
    uint64_t len = n, sum = pyr_rocm_fnv1a(code, n);
    int ok = fwrite("NYHSACO1", 1, 8, f) == 8 && fwrite(&len, 8, 1, f) == 1 && fwrite(&sum, 8, 1, f) == 1 && fwrite(code, 1, n, f) == n;
    ok = (fclose(f) == 0) && ok;
    if (!ok || rename(tmp, path) != 0) unlink(tmp);
}
#endif

static char *pyr_rocm_hiprtc_compile(int mfma, size_t *out_n) {
    static const char *const libs[] = { "libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so.5", "hiprtc.dll", NULL };
    if (!g_rocm_rtc_dl) {
        g_rocm_rtc_dl = pyr_rocm_open("NYTRO_HIPRTC_LIB", libs);
        if (!g_rocm_rtc_dl) PYR_ROCM_FAIL("libhiprtc.so not found (using verified C11 CPU fallback)");
#define PYR_ROCM_LOAD_RTC(f) p_##f = (pyr_##f##_t)pyr_rocm_dlsym(g_rocm_rtc_dl, #f);
        PYR_ROCM_RTC_FNS(PYR_ROCM_LOAD_RTC)
    }
    if (!p_hiprtcCreateProgram || !p_hiprtcCompileProgram || !p_hiprtcGetCodeSize || !p_hiprtcGetCode || !p_hiprtcDestroyProgram)
        PYR_ROCM_FAIL("HIPRTC symbol lookup incomplete");
    PyrHiprtcProgram prog = NULL;
    if (p_hiprtcCreateProgram(&prog, PYR_HIP_SRC, "nytro_verified.hip", 0, NULL, NULL) != 0) PYR_ROCM_FAIL("hiprtcCreateProgram failed");
    const char *opts[2] = { "-O3", mfma ? "-DNYTRO_HIP_MFMA=1" : "-DNYTRO_HIP_MFMA=0" };
    char *code = NULL;
    size_t n = 0;
    g_rocm_rtc_compiles++;
    if (p_hiprtcCompileProgram(prog, 2, opts) == 0 && p_hiprtcGetCodeSize(prog, &n) == 0 && n > 0 && (code = (char *)malloc(n)) &&
        p_hiprtcGetCode(prog, code) != 0) { free(code); code = NULL; }
    p_hiprtcDestroyProgram(&prog);
    if (!code) PYR_ROCM_FAIL("hiprtcCompileProgram failed");
    *out_n = n;
    return code;
}

static int pyr_rocm_try_load(PyrRocmDevState *ds, char *code, const char *source) {
    if (!code) return 0;
    PyrHipModule mod = NULL;
    int rc = p_hipModuleLoadData(&mod, code);
    free(code);
    if (rc != 0 || !mod) PYR_ROCM_FAIL("hipModuleLoadData failed on %s HSACO (rc=%d)", source, rc);
    ds->mod = mod;
    ds->source = source;
    g_rocm_last_err[0] = '\0';
    return 1;
}

/* Prebuilt override -> disk cache -> hiprtc. Called with `ds`'s device current. */
static int pyr_rocm_load_module_locked(PyrRocmDevState *ds) {
    size_t n = 0;
#ifndef _WIN32
    char key[256], path[1300], cache[1300];
    int have_cache = 0;
    if (ds->arch[0]) { /* never key code objects on an unknown architecture */
        int k = snprintf(key, sizeof(key), "%s-%s", PYR_HIP_SHA256, ds->arch);
        for (char *p = key; *p; p++) { if (*p == ':') *p = '_'; else if (*p == '+') *p = 'P'; else if (*p == '-' && p > key + 64) *p = 'M'; }
        const char *pre = getenv("NYTRO_ROCM_HSACO_DIR");
        if (pre && pre[0] && k > 0) {
            k = snprintf(path, sizeof(path), "%s/%s.hsaco", pre, key);
            if (k > 0 && (size_t)k < sizeof(path) && pyr_rocm_try_load(ds, pyr_rocm_read_file(path, 0, &n), "prebuilt")) return 1;
        }
        have_cache = pyr_rocm_cache_path(key, cache, sizeof(cache));
        if (have_cache && pyr_rocm_try_load(ds, pyr_rocm_read_file(cache, 1, &n), "cache")) return 1;
    }
#endif
    char *code = pyr_rocm_hiprtc_compile(ds->mfma, &n);
#ifndef _WIN32
    if (code && have_cache) pyr_rocm_cache_store(cache, code, n);
#endif
    return pyr_rocm_try_load(ds, code, "hiprtc");
}

static int pyr_rocm_init_device_locked(int dev) {
    if (!pyr_rocm_load_driver_locked()) return 0;
    if (dev < 0 || dev >= PYR_ROCM_MAX_DEVS || dev >= g_rocm_dev_count) PYR_ROCM_FAIL("ROCm device %d out of range (device_count=%d)", dev, g_rocm_dev_count);
    PyrRocmDevState *ds = &g_rocm_devs[dev];
    if (ds->inited) return ds->avail;
    ds->inited = 1;
    pyr_hipDeviceGetName_t name = (pyr_hipDeviceGetName_t)pyr_rocm_dlsym(g_rocm_hip_dl, "hipDeviceGetName");
    if (name) name(ds->name, (int)sizeof(ds->name), dev);
    pyr_rocm_probe_arch(dev, ds->arch, sizeof(ds->arch));
    ds->mfma = pyr_rocm_arch_is_mfma(ds->arch);
    ds->wave64 = strncmp(ds->arch, "gfx9", 4) == 0;
    int prev = dev;
    p_hipGetDevice(&prev);
    if (p_hipSetDevice(dev) != 0) PYR_ROCM_FAIL("hipSetDevice(%d) failed", dev);
    ds->avail = pyr_rocm_load_module_locked(ds);
    if (prev != dev) p_hipSetDevice(prev);
    return ds->avail;
}

/* Select the device owning this call's live tensors (device 0 for host-only calls). */
static int pyr_rocm_init(void) {
    int dev = g_rocm_live_dev_id >= 0 ? g_rocm_live_dev_id : 0;
    pyr_rocm_lock();
    int ok = pyr_rocm_init_device_locked(dev);
    pyr_rocm_unlock();
    if (ok) g_rocm_cur_dev = dev;
    return ok;
}

typedef struct { void *host; size_t bytes; int is_mut; void *dptr; int owned; } PyrRocmBuf;

/* Launch on the active stream with the buffers' device current, restoring the caller's device afterwards.
 * `args` may point at b[i].dptr, which is filled in here before the launch. */
static int pyr_rocm_dispatch(PyrHipFunction *cache, const char *name, PyrRocmBuf *b, int nb, void **args,
    unsigned int gx, unsigned int gy, unsigned int bx, unsigned int by) {
    PyrRocmDevState *ds = &g_rocm_devs[g_rocm_cur_dev];
    int prev = g_rocm_cur_dev, ok = 0;
    p_hipGetDevice(&prev);
    if (prev != g_rocm_cur_dev && p_hipSetDevice(g_rocm_cur_dev) != 0) { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "hipSetDevice failed"); return 0; }
    if (!*cache && p_hipModuleGetFunction(cache, ds->mod, name) != 0) *cache = NULL;
    if (!*cache) { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "hipModuleGetFunction(%s) failed", name); goto done; }
    for (int i = 0; i < nb; i++) {
        if (pyr_rocm_is_live_dev_ptr(b[i].host)) { b[i].dptr = b[i].host; continue; }
        if (g_rocm_live_dev_all_device) { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "unregistered or empty device tensor"); goto done; }
        if (b[i].bytes == 0 || p_hipMalloc(&b[i].dptr, b[i].bytes) != 0) { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "hipMalloc failed"); goto done; }
        b[i].owned = 1;
        if (p_hipMemcpy(b[i].dptr, b[i].host, b[i].bytes, 1) != 0) { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "hipMemcpy(H2D) failed"); goto done; }
    }
    int rc = p_hipModuleLaunchKernel(*cache, gx, gy, 1u, bx, by, 1u, 0u, pyr_rocm_active_stream(), args, NULL);
    if (rc != 0) { snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "hipModuleLaunchKernel(%s) failed (rc=%d)", name, rc); goto done; }
    if (g_rocm_live_dev_all_device) {
        g_rocm_zero_copy_dispatches++; /* asynchronous: ordering is the caller's stream */
        ok = 1;
    } else {
        ok = p_hipDeviceSynchronize() == 0;
        for (int i = 0; ok && i < nb; i++) if (b[i].owned && b[i].is_mut) ok = p_hipMemcpy(b[i].host, b[i].dptr, b[i].bytes, 2) == 0;
        if (!ok) snprintf(g_rocm_last_err, sizeof(g_rocm_last_err), "ROCm synchronize/readback failed in %s", name);
    }
done:
    for (int i = 0; i < nb; i++) if (b[i].owned && b[i].dptr) p_hipFree(b[i].dptr);
    if (prev != g_rocm_cur_dev) p_hipSetDevice(prev);
    if (ok) g_rocm_dispatches++;
    return ok;
}

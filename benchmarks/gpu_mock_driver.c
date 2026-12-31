/* Recording mock of the CUDA / HIP / HIPRTC driver entry points used by the Nytro runtimes.
 * "Device" memory is host memory. Struct layouts are written out here independently of the emitter. */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char g_log[1 << 20];
static size_t g_len;
static void rec(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(g_log + g_len, sizeof(g_log) - g_len, fmt, ap);
    va_end(ap);
    if (n > 0 && g_len + (size_t)n < sizeof(g_log)) g_len += (size_t)n;
}
const char *mock_log(void) { return g_log; }
void mock_reset(void) { g_len = 0; g_log[0] = '\0'; }
static int env_int(const char *k, int d) { const char *e = getenv(k); return e && e[0] ? atoi(e) : d; }
static int g_dev = 0;

#ifdef MOCK_CUDA
typedef unsigned long long dptr_t;
typedef struct { int id; union { char pad[64]; void *align; int flag; } value; } Attr;
typedef struct { unsigned gx, gy, gz, bx, by, bz, shmem; void *stream; Attr *attrs; unsigned n; } Config;
int cuInit(unsigned f) { return (int)f; }
int cuDeviceGetCount(int *n) { *n = 1; return 0; }
int cuDeviceGet(int *d, int i) { *d = i; return 0; }
int cuDeviceGetName(char *b, int n, int d) { snprintf(b, (size_t)n, "MockGPU%d", d); return 0; }
int cuDeviceGetAttribute(int *v, int a, int d) { (void)d; *v = a == 16 ? 8 : a == 75 ? env_int("MOCK_CC", 9) : 0; return 0; }
int cuCtxCreate_v2(void **c, unsigned f, int d) { (void)f; (void)d; *c = &g_dev; return 0; }
int cuCtxGetCurrent(void **c) { *c = &g_dev; return 0; }
int cuCtxSetCurrent(void *c) { (void)c; return 0; }
static size_t g_launches;
int cuCtxGetLimit(size_t *v, int limit) {
    if (limit != 1) return 215;
    *v = 1024 + g_launches * (size_t)env_int("MOCK_STACK_GROW", 0);
    return env_int("MOCK_LIMIT_ERROR", 0);
}
int cuModuleLoadDataEx(void **m, const void *src, unsigned n, int *o, void **v) {
    (void)n; (void)o; (void)v;
    const char *s = (const char *)src;
    int entries = 0, waits = 0;
    for (const char *p = s; (p = strstr(p, ".entry ")); p++) entries++;
    for (const char *p = s; (p = strstr(p, "griddepcontrol.wait;")); p++) waits++;
    rec("module sm=%.2s entries=%d waits=%d\n", strstr(s, ".target sm_") + 11, entries, waits);
    if (waits && env_int("MOCK_REJECT_PDL", 0)) return 218;
    *m = malloc(1);
    return 0;
}
int cuModuleGetFunction(void **f, void *m, const char *n) { (void)m; *f = strdup(n); return 0; }
int cuFuncGetAttribute(int *v, int a, void *f) { (void)f; *v = a == 3 ? env_int("MOCK_SPILL", 0) : -1; return 0; }
int cuMemAlloc_v2(dptr_t *p, size_t n) { rec("malloc\n"); *p = (dptr_t)(size_t)malloc(n); return 0; }
int cuMemFree_v2(dptr_t p) { free((void *)(size_t)p); return 0; }
int cuMemcpyHtoD_v2(dptr_t d, const void *s, size_t n) { rec("memcpy\n"); memcpy((void *)(size_t)d, s, n); return 0; }
int cuMemcpyDtoH_v2(void *d, dptr_t s, size_t n) { rec("memcpy\n"); memcpy(d, (void *)(size_t)s, n); return 0; }
int cuCtxSynchronize(void) { rec("sync\n"); return 0; }
int cuLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void *st, void **a, void **x) {
    (void)sh; (void)x;
    g_launches++;
    rec("launch %s %u,%u,%u %u,%u,%u stream=%zu arg0=%zu\n", (char *)f, gx, gy, gz, bx, by, bz, (size_t)st, *(size_t *)a[0]);
    return 0;
}
#ifndef MOCK_NO_EX
int cuLaunchKernelEx(const Config *c, void *f, void **a, void **x) {
    (void)x;
    rec("launch_ex %s %u,%u,%u %u,%u,%u stream=%zu arg0=%zu attrs=%u id=%d flag=%d\n", (char *)f, c->gx, c->gy, c->gz, c->bx, c->by, c->bz,
        (size_t)c->stream, *(size_t *)a[0], c->n, c->attrs[0].id, c->attrs[0].value.flag);
    return 0;
}
#endif
#else
int hipInit(unsigned f) { return (int)f; }
int hipGetDeviceCount(int *n) { *n = 2; return 0; }
int hipSetDevice(int d) { rec("set_device %d\n", d); g_dev = d; return 0; }
int hipGetDevice(int *d) { *d = g_dev; return 0; }
int hipDeviceGetName(char *b, int n, int d) { snprintf(b, (size_t)n, "MockMI%d", d); return 0; }
int hipRuntimeGetVersion(int *v) { *v = env_int("MOCK_HIP_VERSION", 70200000); return 0; }
int hipGetDevicePropertiesR0600(void *p, int d) {
    const char *a = getenv("MOCK_ARCH");
    (void)d;
    if (!a) return 1;
    snprintf((char *)p, 256, "AMD Instinct gfx marketing name");
    snprintf((char *)p + env_int("MOCK_ARCH_OFFSET", 1160), 256, "%s", a);
    return 0;
}
int hipMalloc(void **p, size_t n) { rec("malloc\n"); *p = malloc(n); return 0; }
int hipFree(void *p) { free(p); return 0; }
int hipMemcpy(void *d, const void *s, size_t n, int k) { rec("memcpy %d\n", k); memcpy(d, s, n); return 0; }
int hipModuleLoadData(void **m, const void *code) {
    rec("module %.32s\n", (const char *)code);
    if (memcmp(code, "HSACO", 5) != 0) return 200;
    *m = malloc(1);
    return 0;
}
int hipModuleGetFunction(void **f, void *m, const char *n) { (void)m; *f = strdup(n); return 0; }
int hipModuleLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned sh, void *st, void **a, void **x) {
    (void)sh; (void)x;
    rec("launch %s %u,%u,%u %u,%u,%u stream=%zu arg0=%zu dev=%d\n", (char *)f, gx, gy, gz, bx, by, bz, (size_t)st, *(size_t *)a[0], g_dev);
    return env_int("MOCK_LAUNCH_RC", 0);
}
int hipDeviceSynchronize(void) { rec("sync\n"); return 0; }
static char g_code[64];
int hiprtcCreateProgram(void **p, const char *s, const char *n, int k, const char **h, const char **i) {
    (void)s; (void)n; (void)k; (void)h; (void)i;
    *p = g_code;
    return 0;
}
int hiprtcCompileProgram(void *p, int n, const char **o) { (void)p; snprintf(g_code, sizeof(g_code), "HSACO rtc %s", o[n - 1]); return 0; }
int hiprtcGetCodeSize(void *p, size_t *n) { (void)p; *n = sizeof(g_code); return 0; }
int hiprtcGetCode(void *p, char *c) { (void)p; memcpy(c, g_code, sizeof(g_code)); return 0; }
int hiprtcDestroyProgram(void **p) { *p = NULL; return 0; }
#endif

"""Track 3 (`T3.3` + `T3.4`): Verified Race-Free GPU Kernels (Apple Metal + NVIDIA Hopper PTX + Lean 4).

Compiles the exact same frozen `PyVIR` kernels to:
- Apple Silicon Metal Shading Language (`.metal`) + compiled `Metal.framework` host binary,
- NVIDIA Hopper PTX (`.ptx`, `sm_90`, `TensorLean` verification target),
- Unified Lean 4 thread-disjointness & bounds proof (`.lean`), AND
- Bounds-elided CPU `.abi3.so` extension (with 400-case VM differential equivalence!).
"""


@verified
def gpu_swiglu(gate: Slice[f64], up: Slice[f64], out: MutSlice[f64]) -> i64:
    requires(len(gate) >= 1)
    requires(len(gate) <= 10000000)
    requires(len(up) == len(gate))
    requires(len(out) == len(gate))
    requires(gpu_grid(len(gate)))
    ensures(result >= 1)

    n: i64 = len(gate)
    for tid in range(0, n):
        g: f64 = gate[tid]
        denom: f64 = 1.0 + exp(-g)
        silu: f64 = g / denom
        out[tid] = silu * up[tid]
    return n


@verified
def gpu_axpy_relu(x: Slice[f64], y: Slice[f64], out: MutSlice[f64], alpha: f64) -> i64:
    requires(len(x) >= 1)
    requires(len(x) <= 10000000)
    requires(len(y) == len(x))
    requires(len(out) == len(x))
    requires(gpu_grid(len(x)))
    ensures(result >= 1)

    n: i64 = len(x)
    for tid in range(0, n):
        v: f64 = alpha * x[tid] + y[tid]
        out[tid] = max(0.0, v)
    return n

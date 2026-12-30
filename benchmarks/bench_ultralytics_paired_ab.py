#!/usr/bin/env python3
"""30-round alternating AB/BA paired benchmark comparing Nytro verified kernels
directly against real Ultralytics (`0526280`) code paths and installed PIL/SciPy/NumPy.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
import tracemalloc

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment as scipy_lsa

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from nytro.stdlib import ml, stats, vision  # noqa: E402


def _load_ultralytics_lsa():
    """Extract verbatim `_linear_sum_assignment_numpy` from `/tmp/ultralytics-audit/ultralytics/utils/ops.py`."""
    ops_path = Path("/tmp/ultralytics-audit/ultralytics/utils/ops.py")
    src = ops_path.read_text(encoding="utf-8")
    start = src.index("def _linear_sum_assignment_numpy(")
    ns = {"np": np, "math": math}
    exec(src[start:], ns)
    return ns["_linear_sum_assignment_numpy"]


def _load_ultralytics_kalman():
    """Load verbatim `KalmanFilterXYAH` from `/tmp/ultralytics-audit/ultralytics/trackers/utils/kalman_filter.py`."""
    kf_path = Path("/tmp/ultralytics-audit/ultralytics/trackers/utils/kalman_filter.py")
    spec = importlib.util.spec_from_file_location("_ultra_kf", str(kf_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.KalmanFilterXYAH()


def _ultra_torch_nms_host_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Exact host NumPy algorithm from `ultralytics/utils/nms.py:278-295` (`TorchNMS.nms`)."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes[order, :4].T
    thr = np.array([iou_threshold], np.float64)
    keep = np.ones(len(order), dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        area = (x2 - x1) * (y2 - y1)
        for s in range(0, len(order), 256):
            r, c = np.arange(s, min(s + 256, len(order)))[:, None], np.flatnonzero(keep[s:]) + s
            w = (np.minimum(x2[r], x2[c]) - np.maximum(x1[r], x1[c])).clip(0)
            inter = w * (np.minimum(y2[r], y2[c]) - np.maximum(y1[r], y1[c])).clip(0)
            over = (inter / (area[r] + area[c] - inter) > thr) & (c > r)
            for i, row in zip(r[:, 0].tolist(), over):
                if keep[i]:
                    keep[c[row]] = False
    return order[keep]


def _ultra_probiou_nms_numpy(xywhr: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Exact blocked ProbIoU NMS algorithm from `ultralytics/utils/nms.py:168-181` + `metrics.py:348-386`."""
    order = np.argsort(-scores, kind="stable")
    b = xywhr[order]
    n = len(order)
    keep = np.ones(n, dtype=bool)
    eps = 1e-7
    w, h, r = b[:, 2], b[:, 3], b[:, 4]
    a0, b0 = (w**2) / 12.0, (h**2) / 12.0
    cs, sn = np.cos(r), np.sin(r)
    a = a0 * cs**2 + b0 * sn**2
    bv = a0 * sn**2 + b0 * cs**2
    cv = (a0 - b0) * cs * sn
    cx, cy = b[:, 0], b[:, 1]
    for s in range(0, n, 128):
        end = min(s + 128, n)
        c_idx = np.flatnonzero(keep[s:]) + s
        r_idx = np.arange(s, end)[:, None]
        dx = cx[r_idx] - cx[c_idx]
        dy = cy[r_idx] - cy[c_idx]
        asum = a[r_idx] + a[c_idx]
        bsum = bv[r_idx] + bv[c_idx]
        csum = cv[r_idx] + cv[c_idx]
        det_raw = np.maximum(asum * bsum - csum * csum, 0.0)
        denom = det_raw + eps
        t1 = (((asum * dy * dy + bsum * dx * dx) / denom) * 0.25)
        t2 = (((csum * dx * dy) / denom) * (-0.5))
        s1 = np.sqrt(np.maximum(a[r_idx] * bv[r_idx] - cv[r_idx] * cv[r_idx], 0.0))
        s2 = np.sqrt(np.maximum(a[c_idx] * bv[c_idx] - cv[c_idx] * cv[c_idx], 0.0))
        t3 = 0.5 * np.log(det_raw / (4.0 * s1 * s2 + eps) + eps)
        bd = np.clip(t1 + t2 + t3, eps, 80.0)
        iou = 1.0 - np.sqrt(np.maximum(1.0 - np.exp(-bd) + eps, 0.0))
        over = (iou > iou_threshold) & (c_idx > r_idx)
        for i, row in zip(r_idx[:, 0].tolist(), over):
            if keep[i]:
                keep[c_idx[row]] = False
    return order[keep]


def paired_bench(name: str, base_fn, nytro_fn, rounds: int = 30, inner: int = 5):
    # Warmup
    for _ in range(3):
        base_fn()
        nytro_fn()

    # Peak Python heap via tracemalloc
    gc.collect()
    tracemalloc.start()
    base_fn()
    _, peak_base = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    gc.collect()
    tracemalloc.start()
    nytro_fn()
    _, peak_nytro = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    t_base = []
    t_nytro = []
    ratios = []
    for r in range(rounds):
        if r % 2 == 0:
            t0 = time.perf_counter()
            for _ in range(inner):
                base_fn()
            dt_b = (time.perf_counter() - t0) * 1e6 / inner
            t0 = time.perf_counter()
            for _ in range(inner):
                nytro_fn()
            dt_n = (time.perf_counter() - t0) * 1e6 / inner
        else:
            t0 = time.perf_counter()
            for _ in range(inner):
                nytro_fn()
            dt_n = (time.perf_counter() - t0) * 1e6 / inner
            t0 = time.perf_counter()
            for _ in range(inner):
                base_fn()
            dt_b = (time.perf_counter() - t0) * 1e6 / inner
        t_base.append(dt_b)
        t_nytro.append(dt_n)
        ratios.append(dt_b / dt_n)

    p50_b = statistics.median(t_base)
    p50_n = statistics.median(t_nytro)
    p95_n = sorted(t_nytro)[int(0.95 * (rounds - 1))]
    rng = np.random.default_rng(2026)
    boots = [float(np.median(rng.choice(ratios, size=rounds, replace=True))) for _ in range(2000)]
    boots.sort()
    ci_lo, ci_hi = boots[50], boots[1950]
    row = {
        "name": name,
        "base_p50_us": round(p50_b, 2),
        "nytro_p50_us": round(p50_n, 2),
        "nytro_p95_us": round(p95_n, 2),
        "speedup": round(p50_b / p50_n, 2),
        "ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "peak_base_kb": round(peak_base / 1024.0, 1),
        "peak_nytro_kb": round(peak_nytro / 1024.0, 1),
    }
    print(
        f"{name:52s} | base={row['base_p50_us']:9.2f} us | nytro={row['nytro_p50_us']:8.2f} us | "
        f"x={row['speedup']:6.2f}x [{ci_lo:5.2f}, {ci_hi:5.2f}] | heap={row['peak_base_kb']:7.1f} -> {row['peak_nytro_kb']:6.1f} KB"
    )
    return row


def main():
    rng = np.random.default_rng(2026)
    ultra_lsa = _load_ultralytics_lsa()
    ultra_kf = _load_ultralytics_kalman()
    results = []

    # 1. YOLO 1080p -> 640x640 LetterBox + BGR->RGB + HWC->CHW + /255 (PIL+NumPy unfused vs Nytro 1-pass out=)
    img_1080p = rng.integers(0, 256, size=(1080, 1920, 3), dtype=np.uint8)
    out_chw = np.empty((3, 640, 640), dtype=np.float32)

    def base_yolo_prep():
        pil = Image.fromarray(img_1080p[:, :, ::-1]).resize((640, 360), Image.Resampling.BILINEAR)
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[140:500, :, :] = np.asarray(pil)
        return np.ascontiguousarray(canvas.transpose(2, 0, 1)).astype(np.float32) / 255.0

    def nytro_yolo_prep():
        return vision.yolo_letterbox_bgr2rgb_chw_norm_f32(
            img_1080p, 640, 640, 360, 640, 140, 0, pad_value=114, bgr_to_rgb=True, out=out_chw
        )

    results.append(paired_bench("YOLO 1080p->640 LetterBox+BGR2RGB+CHW+/255 (out=)", base_yolo_prep, nytro_yolo_prep, inner=3))

    # 2. Classification 640x640 BGR -> 224x224 BICUBIC + ImageNet norm (PIL vs Nytro bicubic + hwc_u8_to_chw_norm)
    img_640 = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
    mean_v = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std_v = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    out_cls = np.empty((3, 224, 224), dtype=np.float32)

    def base_cls_prep():
        pil = Image.fromarray(img_640[:, :, ::-1]).resize((224, 224), Image.Resampling.BICUBIC)
        arr = np.asarray(pil).transpose(2, 0, 1).astype(np.float32) / 255.0
        return (arr - mean_v) / std_v

    def nytro_cls_prep():
        return vision.yolo_letterbox_bgr2rgb_chw_norm_f32(
            img_640, 224, 224, 224, 224, 0, 0, bgr_to_rgb=True, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), out=out_cls
        )

    results.append(paired_bench("Classify 640->224 BGR2RGB+Norm (PIL->NP vs Nytro)", base_cls_prep, nytro_cls_prep, inner=5))

    # 3. NMS xyxy: N=128 (TorchNMS.nms threshold!) and N=1000
    for n_boxes in (128, 1000):
        cx = rng.uniform(0, 640, size=n_boxes).astype(np.float32)
        cy = rng.uniform(0, 640, size=n_boxes).astype(np.float32)
        bw = rng.uniform(12, 110, size=n_boxes).astype(np.float32)
        bh = rng.uniform(12, 110, size=n_boxes).astype(np.float32)
        boxes = np.ascontiguousarray(np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1))
        scores = rng.uniform(0.25, 0.99, size=n_boxes).astype(np.float32)
        ref_k = _ultra_torch_nms_host_numpy(boxes, scores, 0.45)
        got_k = vision.nms_xyxy_f32(boxes, scores, 0.45)
        assert np.array_equal(ref_k, got_k), f"NMS parity failed at N={n_boxes}"
        results.append(
            paired_bench(
                f"TorchNMS.nms host greedy xyxy (N={n_boxes})",
                lambda b=boxes, s=scores: _ultra_torch_nms_host_numpy(b, s, 0.45),
                lambda b=boxes, s=scores: vision.nms_xyxy_f32(b, s, 0.45),
                inner=20 if n_boxes == 128 else 5,
            )
        )

    # 4. OBB Rotated ProbIoU NMS (N=256)
    n_obb = 256
    xywhr = np.ascontiguousarray(
        np.column_stack(
            [
                rng.uniform(0, 640, size=n_obb),
                rng.uniform(0, 640, size=n_obb),
                rng.uniform(15, 90, size=n_obb),
                rng.uniform(15, 90, size=n_obb),
                rng.uniform(0, math.pi, size=n_obb),
            ]
        ).astype(np.float32)
    )
    scores_obb = rng.uniform(0.25, 0.99, size=n_obb).astype(np.float32)
    assert np.array_equal(_ultra_probiou_nms_numpy(xywhr, scores_obb, 0.45), vision.rotated_nms_probiou_f32(xywhr, scores_obb, 0.45))
    results.append(
        paired_bench(
            f"OBB batch_probiou NMS (N={n_obb})",
            lambda: _ultra_probiou_nms_numpy(xywhr, scores_obb, 0.45),
            lambda: vision.rotated_nms_probiou_f32(xywhr, scores_obb, 0.45),
            inner=5,
        )
    )

    # 5. Linear Sum Assignment (64x64 tracker association): vs Ultralytics NumPy AND vs SciPy C++!
    cost64 = rng.uniform(0.0, 1.0, size=(64, 64)).astype(np.float64)
    r_u, c_u = ultra_lsa(cost64)
    r_s, c_s = scipy_lsa(cost64)
    r_n, c_n = stats.linear_sum_assignment_f64(cost64)
    assert abs(float(cost64[r_n, c_n].sum()) - float(cost64[r_s, c_s].sum())) < 1e-11
    assert abs(float(cost64[r_n, c_n].sum()) - float(cost64[r_u, c_u].sum())) < 1e-11
    results.append(
        paired_bench(
            "Hungarian 64x64 vs Ultralytics _lsa_numpy",
            lambda: ultra_lsa(cost64),
            lambda: stats.linear_sum_assignment_f64(cost64),
            inner=10,
        )
    )
    results.append(
        paired_bench(
            "Hungarian 64x64 vs SciPy 1.18 C++ lsa",
            lambda: scipy_lsa(cost64),
            lambda: stats.linear_sum_assignment_f64(cost64),
            inner=20,
        )
    )

    # 6. KalmanFilterXYAH predict (N=128 tracks) & per-track update loop (N=128 tracks)
    n_tr = 128
    means = np.column_stack(
        [
            rng.uniform(50, 600, size=n_tr),
            rng.uniform(50, 600, size=n_tr),
            rng.uniform(0.5, 2.0, size=n_tr),
            rng.uniform(30, 180, size=n_tr),
            rng.uniform(-4, 4, size=(n_tr, 4)),
        ]
    ).astype(np.float64)
    covs = np.zeros((n_tr, 8, 8), dtype=np.float64)
    for i in range(n_tr):
        a = rng.normal(0, 0.3, size=(8, 8))
        covs[i] = a @ a.T + np.eye(8) * 4.0
    meas = means[:, :4] + rng.normal(0, 1.5, size=(n_tr, 4))

    pm_u, pc_u = ultra_kf.multi_predict(means, covs)
    pm_n, pc_n = stats.kalman_xyah_predict_f64(means, covs)
    assert float(np.max(np.abs(pm_u - pm_n))) < 1e-11
    assert float(np.max(np.abs(pc_u - pc_n))) < 1e-10
    results.append(
        paired_bench(
            "KalmanFilterXYAH.multi_predict (128 tracks)",
            lambda: ultra_kf.multi_predict(means, covs),
            lambda: stats.kalman_xyah_predict_f64(means, covs),
            inner=20,
        )
    )

    def base_kf_update_loop():
        out_m = np.empty_like(pm_u)
        out_c = np.empty_like(pc_u)
        for i in range(n_tr):
            out_m[i], out_c[i] = ultra_kf.update(pm_u[i], pc_u[i], meas[i])
        return out_m, out_c

    um_u, uc_u = base_kf_update_loop()
    um_n, uc_n = stats.kalman_xyah_update_f64(pm_u, pc_u, meas)
    assert float(np.max(np.abs(um_u - um_n))) < 1e-10
    assert float(np.max(np.abs(uc_u - uc_n))) < 1e-9
    results.append(
        paired_bench(
            "KalmanFilterXYAH.update loop (128 tracks)",
            base_kf_update_loop,
            lambda: stats.kalman_xyah_update_f64(pm_u, pc_u, meas),
            inner=10,
        )
    )

    # 7. RandomHSV 640x640 in-place timing
    img_hsv = rng.integers(0, 256, size=(640, 640, 3), dtype=np.uint8)
    lh = ((np.arange(256) + 13) % 180).astype(np.uint8)
    ls = np.clip(np.arange(256) * 1.15, 0, 255).astype(np.uint8)
    ls[0] = 0
    lv = np.clip(np.arange(256) * 0.9, 0, 255).astype(np.uint8)
    t_hsv = []
    for _ in range(30):
        t0 = time.perf_counter()
        vision.random_hsv_bgr_u8(img_hsv, lh, ls, lv, inplace=True)
        t_hsv.append((time.perf_counter() - t0) * 1e6)
    hsv_p50 = round(statistics.median(t_hsv), 2)
    print(f"{'RandomHSV 640x640 in-place (0 temp buffers)':52s} | nytro={hsv_p50:8.2f} us (0 B scratch)")

    receipt = {
        "hardware": f"{platform.machine()} / {platform.platform()}",
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "ultralytics_head": "0526280",
        "rounds": 30,
        "benchmarks": results,
        "random_hsv_640_inplace_p50_us": hsv_p50,
    }
    out_json = ROOT / "benchmarks" / "baselines" / "ultralytics_m3pro_paired_ab_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved receipt: {out_json}")


if __name__ == "__main__":
    main()

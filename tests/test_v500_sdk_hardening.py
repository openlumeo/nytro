"""Regression tests for the dispatcher, SSE, codec, cosine, audit and toolchain fixes (#50, #53, #55-#58, #68, #71-#73)."""

from __future__ import annotations

import math
import os
import random
import re
import subprocess
import sys
import tempfile
import textwrap
import threading
import zlib
from array import array
from pathlib import Path

import numpy as np
import pytest

import nytro
from nytro.affected import compute_affected
from nytro.dispatch import AdaptiveDispatcher, FallbackSignal
from nytro.repo_graph import audit_repository, build_repo_graph
from nytro.stdlib import audio, codecs, reduce, serving, stats, text

PYTHON = str(Path(nytro.__file__).resolve().parents[1])


def run_python(code: str, **env: str) -> str:
    path = os.pathsep.join(p for p in (PYTHON, os.environ.get("PYTHONPATH", "")) if p)
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "script.py"  # `verified` reads the source of its function
        script.write_text(textwrap.dedent(code), encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONPATH=path, **env),
        )
    assert res.returncode == 0, res.stderr
    return res.stdout


# --- AdaptiveDispatcher ---------------------------------------------------------------------------


def returned_instance(x):
    return FallbackSignal("streaming")


def returned_class(x):
    return FallbackSignal


def raised(x):
    raise FallbackSignal("streaming")


def returned_none(x):
    return None


@pytest.mark.parametrize(
    "native, reason",
    [
        (returned_instance, "streaming"),
        (returned_class, "unsupported"),
        (raised, "streaming"),
        (returned_none, "returned_none"),
    ],
)
def test_dispatcher_every_way_to_decline_is_the_same(native, reason):
    disp = AdaptiveDispatcher(native, lambda x: ("py", x), window=4, max_fallback_rate=0.5, reprobe_every=4)
    assert [disp(i) for i in range(16)] == [("py", i) for i in range(16)]
    st = disp.stats()
    # 4 attempts fill the window. Then each run of 4 calls is 3 bypassed ones and a re-probe that re-arms.
    assert (st["native_calls"], st["fallback_calls"], st["adaptive_bypasses"], st["reprobes"]) == (0, 7, 9, 3)
    assert st["reasons"] == {reason: 7}
    assert st["bypass_active"]


def test_dispatcher_min_size_applies_to_keyword_arguments():
    def native(data, scale=1):
        return "native"

    disp = AdaptiveDispatcher(native, lambda data, scale=1: "py", min_size=4)
    assert disp(data=b"ab") == "py"
    assert disp(scale=2, data=b"ab") == "py"
    assert disp(scale=2, data=b"abcd") == "native"
    assert disp(b"ab", scale=2) == "py"
    st = disp.stats()
    assert (st["early_returns"], st["adaptive_bypasses"], st["bypassed_calls"]) == (3, 0, 3)

    by_attribute = AdaptiveDispatcher(native, lambda data, scale=1: "py", min_size=4, size_fn=lambda a: a.size)
    assert by_attribute(data=np.zeros(3)) == "py"
    assert by_attribute(data=np.zeros(4)) == "native"


def test_dispatcher_small_input_does_not_use_up_a_reprobe():
    supported = False

    def native(x):
        return "native" if supported else None

    disp = AdaptiveDispatcher(native, lambda x: "py", min_size=4, window=2, max_fallback_rate=0.5, reprobe_every=2)
    for _ in range(3):
        disp(b"large")
    before = disp.stats()
    assert before["bypass_active"] and before["reprobes"] == 0
    for _ in range(10):
        assert disp(b"s") == "py"
    st = disp.stats()
    assert st["bypass_active"] and st["reprobes"] == 0 and st["early_returns"] == 10
    supported = True
    assert disp(b"large") == "native"
    assert disp.stats()["reprobes"] == 1 and not disp.stats()["bypass_active"]


def test_dispatcher_native_exception_reaches_the_caller_and_rearms():
    def native(x):
        if x == "bad":
            raise KeyError(x)
        return None

    disp = AdaptiveDispatcher(native, lambda x: "py", window=2, max_fallback_rate=0.5, reprobe_every=2)
    disp("a"), disp("a"), disp("a")
    with pytest.raises(KeyError):
        disp("bad")
    st = disp.stats()
    assert (st["execution_errors"], st["fallback_calls"], st["reprobes"]) == (1, 2, 1)
    assert st["bypass_active"]


def test_dispatcher_counts_every_call_under_threads_and_does_not_hold_its_lock():
    def native(x):
        disp.stats()  # deadlocks if the lock is held
        return None if len(x) % 3 == 0 else len(x)

    disp = AdaptiveDispatcher(native, len, min_size=2, window=8, max_fallback_rate=0.3, reprobe_every=5)
    wrong = []

    def work(seed):
        rng = random.Random(seed)
        for _ in range(3000):
            x = b"x" * rng.randint(0, 9)
            if disp(x) != len(x):
                wrong.append(x)

    threads = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
        assert not t.is_alive()
    st = disp.stats()
    assert not wrong
    assert st["native_calls"] + st["fallback_calls"] + st["bypassed_calls"] == 24000
    assert st["bypassed_calls"] == st["early_returns"] + st["adaptive_bypasses"]
    assert st["early_returns"] == st["reasons"]["below_min_size"]
    assert st["fallback_calls"] == st["reasons"]["returned_none"]


# --- SSE scanner ----------------------------------------------------------------------------------


def test_sse_scan_stops_when_the_output_is_full():
    event = b"data: a\n\n"
    offsets = array("q", [0, 0])
    # What follows is unsupported. Scanning on would report that instead of the full buffer.
    for rest in (b"data: b\r\n\r\n", b"event: x\n\n", event, b"data: cut"):
        assert text.scan_sse_lf_batch_u8(event + rest, offsets) == (text.SSE_CAPACITY_FULL, len(event), 1)
    assert text.scan_sse_lf_batch_u8(event, offsets) == (text.SSE_COMPLETE, len(event), 1)


def test_sse_cursor_never_passes_the_end():
    buf = b"data: a\n\n"
    offsets = array("q", [0] * 8)
    for start in (len(buf), len(buf) + 1, 10**6):
        assert text.scan_sse_lf_batch_u8(buf, offsets, start_pos=start) == (text.SSE_COMPLETE, len(buf), 0)
    assert text.scan_sse_lf_batch_u8(b"", offsets, start_pos=3) == (text.SSE_COMPLETE, 0, 0)


def test_sse_resumed_scans_find_the_same_events():
    rng = random.Random(50)
    for _ in range(300):
        buf = b"".join(b"data: " + b"x" * rng.randint(0, 20) + b"\n\n" for _ in range(rng.randint(1, 9)))

        def events(capacity):
            offsets, pos, found = array("q", [0] * (2 * capacity)), 0, []
            while True:
                status, pos, n = text.scan_sse_lf_batch_u8(buf, offsets, start_pos=pos)
                found += [tuple(offsets[2 * i : 2 * i + 2]) for i in range(n)]
                if status != text.SSE_CAPACITY_FULL:
                    return status, pos, found

        assert events(1) == events(2) == events(3) == events(64)


# --- Codecs and buffers ---------------------------------------------------------------------------


def test_codecs_work_without_numpy():
    out = run_python(
        """
        import sys
        sys.modules["numpy"] = None
        import zlib
        from array import array
        from nytro.stdlib import codecs, text
        assert codecs.np is None
        src = '{"a": [1, true, "é"]}'.encode()
        want = ['{', '"a"', ':', '[', '1', ',', 'true', ',', '"é"', ']', '}']
        for data in (src, bytearray(src), memoryview(src), array("B", src)):
            assert codecs.tokenize_json(data) == want
            assert codecs.validate_utf8(data) == (len(src) - 1, len(src))
        assert codecs.validate_utf8(b"ok\\xff")[0] == -1
        assert codecs.validate_utf8(b"") == (0, 0) and codecs.tokenize_json(b"") == []
        try:
            codecs.tokenize_json(b'["cut')
        except ValueError:
            pass
        else:
            raise AssertionError("invalid JSON accepted")
        assert codecs.crc32(memoryview(src)[::2]) == zlib.crc32(src[::2])
        assert text.normalize_text("a  b " * 40) == ("a b " * 40).strip()
        print("done")
        """
    )
    assert out.strip() == "done"


def test_strided_views_are_read_in_order():
    import hashlib

    rng = random.Random(72)
    src = bytes(rng.randrange(32, 127) for _ in range(501))
    for view in (memoryview(src)[::2], memoryview(src)[::-1]):
        raw = view.tobytes()
        assert codecs.crc32(view) == zlib.crc32(raw)
        assert codecs.adler32(view) == zlib.adler32(raw)
        assert codecs.sha256(view) == hashlib.sha256(raw).digest()
        assert codecs.xxh3_128(view) == codecs.xxh3_128(raw)
        assert codecs.validate_utf8(view) == (len(raw), len(raw))
        assert text.count_words_utf8_u8(view) == len(raw.split())
        assert text.collapse_ascii_ws_u8(view) == text.collapse_ascii_ws_u8(raw)
        even = view[:250]
        want = audio.pcm16_stream_resample_u8(even.tobytes(), b"", 16000, 8000)
        assert audio.pcm16_stream_resample_u8(even, b"", 16000, 8000) == want


def test_validate_utf8_matches_python():
    rng = random.Random(58)
    parts = ["a", "b" * 7, "c" * 16, "d" * 33, "é", "€", "😀"]
    for _ in range(1500):
        data = bytearray("".join(rng.choice(parts) for _ in range(rng.randint(0, 12))).encode())
        if data and rng.random() < 0.5:
            data[rng.randrange(len(data))] = rng.randrange(256)
        try:
            want = (len(data.decode()), len(data))
        except UnicodeDecodeError:
            want = None
        got = codecs.validate_utf8(bytes(data))
        assert got == want if want else got[0] == -1


# --- Cosine similarity ----------------------------------------------------------------------------


def test_cosine_stays_in_range():
    rng = np.random.default_rng(57)
    for _ in range(2000):
        a = rng.standard_normal(rng.integers(1, 12))
        b = a * rng.choice([-3.0, 0.1, 7.0])
        math.acos(reduce.cosine_similarity_scaled_f64(a, b))
        math.acos(reduce.cosine_l2_stats_f32(a.astype(np.float32), b.astype(np.float32))[3])


def test_cosine_checks_lengths_before_the_empty_shortcut():
    for a, b in (([], [1.0, 2.0]), ([1.0, 2.0], []), ([1.0], [1.0, 2.0])):
        with pytest.raises(ValueError):
            reduce.cosine_similarity_scaled_f64(a, b)
    assert reduce.cosine_similarity_scaled_f64([], []) == 0.0


def test_batch_cosine_agrees_with_the_scaled_version():
    rng = np.random.default_rng(45)
    for scale in (1.0, 1e-170, 1e170, 1e300):
        q, mat = rng.standard_normal(9) * scale, rng.standard_normal((6, 9))
        mat *= np.array([1.0, 1e-170, 1e170, 0.0, 1e-300, 1e300])[:, None]
        got = reduce.batch_cosine_similarity_f64(q, mat)
        np.testing.assert_allclose(got, [reduce.cosine_similarity_scaled_f64(q, r) for r in mat], atol=1e-13)
    mat[2, 3] = np.nan
    with pytest.raises(ValueError):
        reduce.batch_cosine_similarity_f64(np.ones(9), mat)


# --- Kernels from PR #74 --------------------------------------------------------------------------


def test_group_norm_defines_every_element_and_rejects_overflow():
    for _ in range(20):
        got = stats.group_advantage_norm_f64([5.0, 1.0, 3.0, 9.0], [1, 3])
        np.testing.assert_allclose(got, [0.0, -1.0, 1.0, 0.0], atol=1e-7)
    with pytest.raises(ValueError, match="overflow"):
        stats.group_advantage_norm_f64([1e308, -1e308], [0, 2])


def test_pcm_kernels_read_all_samples_of_int16_arrays():
    rng = np.random.default_rng(44)
    for n in (1, 3, 8191, 8195):
        a, b = rng.integers(-32768, 32768, (2, n), dtype=np.int16)
        want = np.clip(a.astype(np.int64) + b, -32768, 32767).astype(np.int16)
        for x, y in ((a, b), (a.tobytes(), b.tobytes())):
            assert np.array_equal(np.frombuffer(audio.pcm16_mix_gain_clip_u8(x, y), dtype=np.int16), want)
            rms, peak, _ = audio.pcm16_rms_dbfs_u8(x)
            scaled = a / 32768.0
            assert rms == pytest.approx(np.sqrt(np.mean(scaled**2)), rel=1e-12) and peak == np.abs(scaled).max()
    with pytest.raises(ValueError):
        audio.pcm16_mix_gain_clip_u8(b"aaaa", b"aaaa", out=bytearray(2))


def test_jaro_winkler_cdist_handles_long_strings():
    rng = random.Random(45)
    words = ["".join(rng.choice("ABCD") for _ in range(n)) for n in (0, 1, 5, 64, 65, 90)]
    got = text.jaro_winkler_cdist_u8(words, words)
    want = [[text.jaro_winkler_similarity(a, b) for b in words] for a in words]
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_whitespace_and_json_kernels_match_references():
    rng = random.Random(71)
    ws = [" ", "    ", "\t", "\n", "\v", "\x1c", "\x1f"]
    for _ in range(800):
        data = "".join(rng.choice(ws + ["\x00", "é", "abcd", "xyz"]) for _ in range(rng.randint(40, 90))).encode()
        assert text.collapse_ascii_ws_u8(data) == re.sub(rb"[ \t\n\r\f]+", b" ", data).strip(b" \t\n\r\f")
        assert text.collapse_ascii_ws_u8(data, mode=1) == re.sub(rb"[ \t\n\r\f\v\x1c-\x1f]+", b" ", data)
    words = np.arange(100, dtype=np.int32)
    assert text.collapse_ascii_ws_u8(memoryview(words), mode=1) == text.collapse_ascii_ws_u8(words.tobytes(), mode=1)
    for gap in (0, 7, 511, 512, 2000):
        data = b"x" * gap + b'{"a": "}", "b": {"c": 1}} {"d": 2}'
        start, end = text.json_object_span_u8(data)
        assert data[start:end] == b'{"a": "}", "b": {"c": 1}}'


def test_rate_limiter_matches_a_plain_one():
    rng = np.random.default_rng(60)
    for _ in range(300):
        n = int(rng.integers(1, 50))
        ts, wt = np.sort(rng.integers(0, 400, n)), rng.integers(0, 50, n)
        window, max_req, max_wt = int(rng.integers(1, 300)), int(rng.choice([0, 1, 5])), int(rng.choice([0, 40, 200]))
        active, want = [], []
        for t, w in zip(ts.tolist(), wt.tolist()):
            active = [(x, y) for x, y in active if x > t - window]
            weight = sum(y for _, y in active)
            ok = (not max_req or len(active) < max_req) and (not max_wt or weight + w <= max_wt)
            active += [(t, w)] if ok else []
            want.append((int(ok), len(active), sum(y for _, y in active)))
        ok, req, weight, total = serving.sliding_window_rate_check_i64(
            ts, wt, window_ms=window, max_requests=max_req, max_weight=max_wt
        )
        assert list(zip(ok.tolist(), req.tolist(), weight.tolist())) == want and total == sum(w[0] for w in want)


def test_indices_beyond_int32_are_rejected():
    with pytest.raises(ValueError):
        stats.csr_scatter_f32([1.0], [2**32 + 1], 4)
    with pytest.raises(ValueError):
        stats.inv_freq_weights_f64([2**32], [1])
    for scaler in (math.inf, math.nan, -1.0):
        with pytest.raises(ValueError):
            stats.inv_freq_weights_f64([0], [1], scaler=scaler)


def test_stdlib_modules_load_on_first_use():
    out = run_python(
        """
        import sys
        import nytro.stdlib as stdlib
        assert "nytro.stdlib.text" not in sys.modules
        assert "text" in dir(stdlib)
        stdlib.text.scan_sse_lf_batch_u8
        from nytro.stdlib import vision
        for module in ("audio", "reduce", "serving", "stats", "text", "vision"):
            for name in stdlib.catalog()[module]:
                assert hasattr(getattr(stdlib, module), name), (module, name)
        try:
            stdlib.missing
        except AttributeError:
            print("done")
        """
    )
    assert out.strip() == "done"


# --- nytro audit / affected -----------------------------------------------------------------------


def calls(root: Path):
    graph, _ = build_repo_graph(root)
    return {(e.source.split("::")[1], e.target.split(":", 1)[1]) for e in graph.edges if e.relation == "calls"}


def test_calls_resolve_through_their_receiver(tmp_path):
    (tmp_path / "paths.py").write_text(
        "class TrialPaths:\n"
        "    def mkdir(self): self.check()\n"
        "    def check(self): pass\n"
    )
    (tmp_path / "use.py").write_text(
        "from pathlib import Path\n"
        "import paths\n"
        "from paths import TrialPaths\n"
        "def unrelated(): Path('out').mkdir()\n"
        "def unknown(x): x.mkdir()\n"
        "def direct(): TrialPaths().mkdir()\n"
        "def module(): paths.TrialPaths().mkdir()\n"
        "def variable():\n"
        "    t = TrialPaths()\n"
        "    t.mkdir()\n"
        "def annotated(t: TrialPaths): t.mkdir()\n"
        "class Holder:\n"
        "    def __init__(self): self.paths = TrialPaths()\n"
        "    def run(self): self.paths.mkdir()\n"
    )
    edges = calls(tmp_path)
    linked = {src for src, dst in edges if dst == "paths.py::TrialPaths.mkdir"}
    assert linked == {"direct", "module", "variable", "annotated", "Holder.run"}
    assert ("TrialPaths.mkdir", "paths.py::TrialPaths.check") in edges


def test_import_aliases_stay_in_their_scope(tmp_path):
    for name in ("left", "right"):
        (tmp_path / f"{name}.py").write_text("def transform(x): return x\n")
    users = [
        f"def use_{n}(x):\n    from {n} import transform as convert\n    def inner(): return convert(x)\n    return inner()\n"
        for n in ("left", "right")
    ]
    for source in (users[0] + users[1], users[1] + users[0]):
        (tmp_path / "calls.py").write_text(source)
        for name in ("left", "right"):
            items = compute_affected(tmp_path, [f"{name}.py::transform"], max_depth=1)["items"]
            assert [i["label"] for i in items if i["via_relation"] == "calls"] == [f"use_{name}"]


def hotspots(root: Path):
    return {(h["symbol"], h["category"]): h for h in audit_repository(root, top_k=100)["hotspots"]}


def test_loop_depth_restarts_in_nested_scopes(tmp_path):
    (tmp_path / "loops.py").write_text(
        "def nested_def(rows):\n"
        "    for row in rows:\n"
        "        def inner(xs):\n"
        "            for x in xs:\n"
        "                print(x)\n"
        "        inner(row)\n"
        "def real(rows):\n"
        "    for row in rows:\n"
        "        for x in row:\n"
        "            print(x)\n"
    )
    found = {symbol for symbol, category in hotspots(tmp_path) if category == "PYTHON_NESTED_LOOP"}
    assert found == {"real"}


def test_tolist_needs_a_gpu_import(tmp_path):
    body = "def f(frame):\n    for c in frame:\n        print(frame[c].tolist())\n"
    (tmp_path / "frames.py").write_text("import pandas as pd\n" + body)
    assert not hotspots(tmp_path)
    (tmp_path / "frames.py").write_text("import torch\n" + body)
    assert ("f", "GPU_SYNC_BUBBLE") in hotspots(tmp_path)


def test_fan_in_counts_callers_of_the_symbol(tmp_path):
    loop = "def {}(rows):\n    for row in rows:\n        for x in row:\n            print(x)\n"
    (tmp_path / "lib.py").write_text(loop.format("used") + loop.format("unused"))
    for i in range(5):
        (tmp_path / f"user{i}.py").write_text("from lib import used\ndef go(): used([])\n")
    found = hotspots(tmp_path)
    used, unused = (found[name, "PYTHON_NESTED_LOOP"] for name in ("used", "unused"))
    assert (used["fan_in"], unused["fan_in"]) == (5, 0)
    assert used["file_fan_in"] == unused["file_fan_in"] == 5
    assert used["score"] > unused["score"]


# --- ToolchainError -------------------------------------------------------------------------------

BUILD = """
    import nytro
    from nytro import *

    def attempt(body, batch):
        def k(x: Slice[f64]) -> f64:
            requires(len(x) >= 1)
            return x[0]
        def bad(x: Slice[f64]) -> f64:
            return x[5]
        try:
            (verified_module if batch else verified)(bad if body == "bad" else k)
            print("built")
        except nytro.VerificationError as e:
            print(type(e).__name__, e.code)

    for body in ("good", "bad"):
        for batch in (False, True):
            attempt(body, batch)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="CC is not used with MSVC")
def test_toolchain_failures_are_not_proof_failures(tmp_path):
    rejected = ["VerificationError OUT_OF_BOUNDS"] * 2
    for i, env in enumerate(({"CC": "/nonexistent"}, {"CC": "false"}, {"NYTRO_PYTHON_INCLUDE": str(tmp_path)})):
        out = run_python(BUILD, NYTRO_CACHE_DIR=str(tmp_path / f"cache{i}"), **env)
        assert out.splitlines() == ["ToolchainError TOOLCHAIN_ERROR"] * 2 + rejected
    out = run_python(BUILD, NYTRO_CACHE_DIR=str(tmp_path / "cache"))
    assert out.splitlines() == ["built"] * 2 + rejected


def test_toolchain_error_is_exported_and_catchable_as_before():
    assert "ToolchainError" in nytro.__all__ and "verified" in nytro.__all__
    assert issubclass(nytro.ToolchainError, nytro.VerificationError)
    assert nytro.ToolchainError("cc is missing").code == "TOOLCHAIN_ERROR"
    assert nytro.VerificationError("no proof").code == "VERIFY_FAIL"

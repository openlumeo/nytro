"""Regression & Monte Carlo tests for issues #68, #71, #72, #73."""

from __future__ import annotations

import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from nytro.affected import compute_affected
from nytro.repo_graph import audit_repository, build_repo_graph
from nytro.stdlib import text

_WS_DISPLAY_RE = re.compile(r"[ \t\n\r\f]+")
_WS_MATCH_RE = re.compile(r"[ \t\n\r\f\v\x1c-\x1f]+")


def test_issue73_nested_loop_order_independence():
    compute = (
        "def total(rows):\n"
        "    result = 0\n"
        "    for row in rows:\n"
        "        for value in row:\n"
        "            result += value\n"
        "    return result\n"
    )
    wait = (
        "def poll(events):\n"
        "    while events.ready():\n"
        "        for event in events.read():\n"
        "            event.wait()\n"
    )
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        results = []
        for source in (compute + wait, wait + compute):
            (root / "loops.py").write_text(source, encoding="utf-8")
            report = audit_repository(root, top_k=100)
            results.append(sorted(h["symbol"] for h in report["hotspots"]))
        assert results[0] == results[1] == ["poll", "total"]


def test_issue73_scoped_local_import_aliases():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("left", "right"):
            (root / f"{name}.py").write_text("def transform(x): return x\n", encoding="utf-8")

        def caller(name: str) -> str:
            return (
                f"def use_{name}(x):\n"
                f"    from {name} import transform as convert\n"
                "    return convert(x)\n"
            )

        for order in (("left", "right"), ("right", "left")):
            (root / "calls.py").write_text("".join(map(caller, order)), encoding="utf-8")
            for name in ("left", "right"):
                result = compute_affected(root, [f"{name}.py::transform"], max_depth=1)
                direct = sorted(
                    i["label"] for i in result["items"] if i["via_relation"] == "calls"
                )
                assert direct == [f"use_{name}"]


def test_issue68_no_spurious_receiver_or_pandas_gpu_sync():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "example.py").write_text(
            "from pathlib import Path\n"
            "class TrialPaths:\n"
            "    def mkdir(self):\n"
            "        pass\n"
            "def unrelated():\n"
            "    Path('out').mkdir()\n"
            "def summarize(frame):\n"
            "    for column in frame:\n"
            "        print(frame[column].tolist())\n",
            encoding="utf-8",
        )
        g, _ = build_repo_graph(root)
        spurious = [
            e
            for e in g.edges
            if e.relation == "calls" and "unrelated" in e.src and "TrialPaths.mkdir" in e.dst
        ]
        assert spurious == []
        hotspots = audit_repository(root)["hotspots"]
        assert all(h["category"] != "GPU_SYNC_BUBBLE" for h in hotspots)


def test_issue72_count_words_non_contiguous_memoryview():
    for view in (memoryview(b"a b c")[::2], memoryview(b"abc")[::-1]):
        expected = len(view.tobytes().decode("utf-8", errors="ignore").split())
        assert text.count_words_utf8_u8(view) == expected


def test_issue72_collapse_ascii_ws_mc_parity():
    rng = random.Random(45013)
    alphabet = "abcXYZ0123 \t\n\r\f\v\x1c\x1d\x1e\x1f"
    for _ in range(500):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 64)))
        b = s.encode("ascii")
        exp_disp = _WS_DISPLAY_RE.sub(" ", s).strip(" \t\n\r\f").encode("ascii")
        exp_match = _WS_MATCH_RE.sub(" ", s).encode("ascii")
        assert text.collapse_ascii_ws_u8(b, mode=0) == exp_disp
        assert text.collapse_ascii_ws_u8(b, mode=1) == exp_match


def test_issue68_71_json_object_span():
    sample = b'prefix {"outer":{"inner":"a}b\\""}} suffix'
    s, e = text.json_object_span_u8(sample, mode=1)
    assert sample[s:e] == b'{"outer":{"inner":"a}b\\""}}'
    assert text.json_object_span_u8(b"no json here", mode=1) == (-1, -1)
    assert text.json_object_span_u8(b"", mode=0) == (-1, -1)
    assert text.json_object_span_u8(b'{"truncated": 1', mode=1) == (-1, -1)
    # Leading unmatched closing brace must not poison depth or hide the real object
    leading_close = b'} junk {"ok": 1} tail'
    s2, e2 = text.json_object_span_u8(leading_close, mode=1)
    assert leading_close[s2:e2] == b'{"ok": 1}'
    # Non-bytes input fails explicitly with TypeError
    try:
        text.json_object_span_u8('{"a":1}')  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for str input")
    # Early-hit inside >512B buffer
    early = b'{"ok": 1}' + (b" " * 2048)
    s3, e3 = text.json_object_span_u8(early, mode=1)
    assert early[s3:e3] == b'{"ok": 1}'


def test_issue71_toolchain_error_hierarchy():
    import nytro

    err = nytro.ToolchainError("cc not found", code="TOOLCHAIN_MISSING")
    assert isinstance(err, nytro.VerificationError)
    assert err.code == "TOOLCHAIN_MISSING"


def test_best_of_both_normalize_and_extract():
    # normalize_text handles str (ASCII >= 64, short, Unicode) and bytes
    long_ascii = "  hello   world\t\tfoo\n\nbar  " * 5
    assert text.normalize_text(long_ascii, mode=0) == " ".join(long_ascii.split())
    uni = "café   au\t\tlait"
    assert text.normalize_text(uni, mode=0) == "café au lait"

    # extract_first_json_object fast-paths clean str and falls back for quoted/unicode/truncated
    s, e, parsed = text.extract_first_json_object('ok {"a": 1} end')
    assert parsed == {"a": 1}
    assert 'ok {"a": 1} end'[s:e] == '{"a": 1}'

    quoted = 'said "hi" {"b": 2} done'
    s2, e2, p2 = text.extract_first_json_object(quoted)
    assert quoted[s2:e2] == '{"b": 2}'
    assert p2 is None

    uni_j = 'héllo 🚀 {"k": "v"} bye'
    s3, e3, p3 = text.extract_first_json_object(uni_j)
    assert uni_j[s3:e3] == '{"k": "v"}'

    assert text.extract_first_json_object('{"trunc": 1') == (-1, -1, None)

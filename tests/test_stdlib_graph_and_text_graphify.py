"""Tests for `nytro.stdlib.graph` and Graphify text/similarity kernels (`nytro.stdlib.text`)."""

from __future__ import annotations

import array
import hashlib
import random
import struct

from nytro import stdlib
from nytro.stdlib import graph, text


def test_catalog_registers_graph_and_text_kernels() -> None:
    cat = stdlib.catalog()
    assert "graph" in cat
    for fn_name in ("louvain_one_level_csr_f64", "brandes_betweenness_csr_f64", "minhash_batch_shingles_u32"):
        assert fn_name in cat["graph"]
    for fn_name in ("count_words_utf8_u8", "jaro_similarity", "jaro_winkler_similarity", "jaro_winkler_batch", "damerau_levenshtein_le1"):
        assert fn_name in cat["text"]


def test_count_words_utf8_exact_parity() -> None:
    rng = random.Random(1337)
    cases = [
        b"",
        b"   \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f ",
        b"single",
        b"hello world\nfoo\tbar",
        b"a\x1cb\x1dc\x1ed\x1fe",
        "हिंदी\u00a0भाषा\u3000日本語\u2000\u200a\u2028\u2029\u202f\u205f\u1680\u0085word".encode("utf-8"),
        b"abc\xff\xfe\x80def",
        b"\xff\xfe\x80",
        b"a\xed\xa0\x80b",
        b"a\xe0\x80\xafb",
        b"a\xf0\x80\x80\xafb",
        b"a\xf4\x90\x80\x80b",
        b"a\xc2",
        b"a\xe2\x80",
        b"a\xf0\x9f\x98",
        "🚀🔥 hello 🌍".encode("utf-8"),
    ]
    for _ in range(1000):
        ln = rng.randint(0, 96)
        cases.append(
            bytes(
                rng.choice([32, 9, 10, 28, 31, 65, 97, 0xC2, 0xA0, 0xE3, 0x80, 0x80, 0xF0, 0x9F, 0x98, 0x80, 0xFF, 0x80, 0xED])
                for _ in range(ln)
            )
        )
    for raw in cases:
        want = len(raw.decode("utf-8", errors="ignore").split())
        assert text.count_words_utf8_u8(raw) == want


def test_jaro_winkler_and_damerau_le1_parity() -> None:
    rng = random.Random(2026)
    alpha = "abcdef012345 _-"
    uni_alpha = "abcहिंदी日本語éü_"

    def ref_jaro(a: str, b: str, winkler: bool) -> float:
        la, lb = len(a), len(b)
        if la == 0 and lb == 0:
            return 1.0
        if la == 0 or lb == 0:
            return 0.0
        md = max(0, max(la, lb) // 2 - 1)
        am = [False] * la
        bm = [False] * lb
        m = 0
        for i in range(la):
            for j in range(max(0, i - md), min(lb, i + md + 1)):
                if not bm[j] and b[j] == a[i]:
                    am[i] = True
                    bm[j] = True
                    m += 1
                    break
        if m == 0:
            return 0.0
        t = 0
        k = 0
        for i in range(la):
            if am[i]:
                while not bm[k]:
                    k += 1
                if a[i] != b[k]:
                    t += 1
                k += 1
        j_val = (m / la + m / lb + (m - (t // 2)) / m) / 3.0
        if winkler and j_val >= 0.7:
            p = 0
            for ca, cb in zip(a[:4], b[:4]):
                if ca == cb:
                    p += 1
                else:
                    break
            return min(1.0, j_val + p * 0.1 * (1.0 - j_val))
        return j_val

    strings = []
    for i in range(200):
        pool = uni_alpha if i % 5 == 0 else alpha
        strings.append("".join(rng.choice(pool) for _ in range(rng.randint(0, 28))))

    for i in range(0, len(strings), 2):
        a, b = strings[i], strings[i + 1]
        assert abs(text.jaro_similarity(a, b) - ref_jaro(a, b, False)) <= 1e-15
        assert abs(text.jaro_winkler_similarity(a, b) - ref_jaro(a, b, True)) <= 1e-15

    # Exact Damerau-Levenshtein <= 1 on equal-length pairs
    assert text.damerau_levenshtein_le1("extractor", "extractor") is True
    assert text.damerau_levenshtein_le1("extractor", "extractar") is True
    assert text.damerau_levenshtein_le1("extractor", "exrtactor") is True
    assert text.damerau_levenshtein_le1("extractor", "exrtactar") is False
    assert text.damerau_levenshtein_le1("ab", "abc") is False
    assert text.damerau_levenshtein_le1("हिंदी", "हिंदो") is True

    # Batch ASCII path
    ascii_strs = [f"service_handler_{i:03d}" for i in range(30)]
    pa = [rng.randrange(30) for _ in range(60)]
    pb = [rng.randrange(30) for _ in range(60)]
    pw = [i % 2 for i in range(60)]
    scores = text.jaro_winkler_batch(ascii_strs, pa, pb, pw)
    for i in range(60):
        want = ref_jaro(ascii_strs[pa[i]], ascii_strs[pb[i]], bool(pw[i]))
        assert abs(float(scores[i]) - want) <= 1e-15


def test_minhash_batch_bit_exact_with_and_without_numpy() -> None:
    mp = (1 << 61) - 1
    mask32 = 0xFFFFFFFF
    rng = random.Random(1)
    a_c = [rng.randint(1, mp - 1) for _ in range(64)]
    b_c = [rng.randint(0, mp - 1) for _ in range(64)]

    texts = ["", "a", "ab", "abc", "graph extractor", "graphextractor", "हिंदी भाषा test", "service_v2"]
    got = graph.minhash_batch_shingles_u32(texts, a_c, b_c, shingle_k=3, strip_spaces=True)

    for idx, s in enumerate(texts):
        t = s.replace(" ", "")
        shs = [t] if len(t) < 3 else [t[j : j + 3] for j in range(len(t) - 2)]
        want = [mask32] * 64
        for sh in shs:
            hv = struct.unpack("<I", hashlib.sha1(sh.encode("utf-8")).digest()[:4])[0]
            for p in range(64):
                val64 = ((a_c[p] * hv) + b_c[p]) & 0xFFFFFFFFFFFFFFFF
                phv = (val64 % mp) & mask32
                if phv < want[p]:
                    want[p] = phv
        row = list(got[idx]) if hasattr(got, "shape") else list(got[idx * 64 : (idx + 1) * 64])
        assert row == want


def test_brandes_betweenness_csr_bit_exact() -> None:
    # 5-node path 0-1-2-3-4 (undirected) -> raw Brandes sums (unscaled):
    # node 0: 0, node 1: 6, node 2: 8, node 3: 6, node 4: 0
    indptr = array.array("q", [0, 1, 3, 5, 7, 8])
    indices = array.array("q", [1, 0, 2, 1, 3, 2, 4, 3])
    sources = array.array("q", [0, 1, 2, 3, 4])
    raw = graph.brandes_betweenness_csr_f64(indptr, indices, sources)
    assert [float(x) for x in raw] == [0.0, 6.0, 8.0, 6.0, 0.0]


def test_louvain_one_level_and_modularity_csr() -> None:
    # Two disjoint triangles (0-1-2) and (3-4-5) joined by one weak bridge (2-3, w=0.1)
    adj = [
        [(1, 1.0), (2, 1.0)],
        [(0, 1.0), (2, 1.0)],
        [(0, 1.0), (1, 1.0), (3, 0.1)],
        [(2, 0.1), (4, 1.0), (5, 1.0)],
        [(3, 1.0), (5, 1.0)],
        [(3, 1.0), (4, 1.0)],
    ]
    ip = array.array("q", [0])
    ix = array.array("q")
    wt = array.array("d")
    degs = array.array("d")
    for nb in adj:
        d = 0.0
        for v, w in nb:
            ix.append(v)
            wt.append(w)
            d += w
        degs.append(d)
        ip.append(len(ix))
    rn = array.array("q", [0, 1, 2, 3, 4, 5])
    com, k, imp = graph.louvain_one_level_csr_f64(ip, ix, wt, degs, rn, sum(degs) / 2.0, 1.0, 64)
    assert imp == 1
    assert k == 2
    assert com[0] == com[1] == com[2]
    assert com[3] == com[4] == com[5]
    assert com[0] != com[3]

    comm_in = array.array("d", [0.0]) * k
    comm_deg = array.array("d", [0.0]) * k
    sl = array.array("d", [0.0]) * 6
    mod = float(
        graph.get_louvain_modularity_csr_f64()(
            memoryview(ip), memoryview(ix), memoryview(wt), memoryview(degs), memoryview(sl),
            memoryview(com), k, 1.0, memoryview(comm_in), memoryview(comm_deg),
        )
    )
    assert mod > 0.45

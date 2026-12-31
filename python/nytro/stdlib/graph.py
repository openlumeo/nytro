"""Pre-verified Graph & Sketching kernels (`nytro.stdlib.graph`).

Zero-dependency (NumPy-optional!) verified C11/SIMD kernels for knowledge-graph
clustering, centrality, and LSH deduplication:
  - `louvain_one_level_csr_f64` / `louvain_modularity_csr_f64` / `louvain_communities_csr`:
    Bit-exact drop-in for NetworkX >= 3.7 Louvain community detection on CSR arrays.
  - `brandes_betweenness_csr_f64`:
    Bit-exact Brandes unweighted betweenness centrality on CSR arrays using a
    zero-allocation FIFO singly-linked predecessor store (identical float summation
    order to `networkx.betweenness_centrality`).
  - `minhash_batch_ascii_u32` / `minhash_batch_shingles_u32`:
    Parallel single-pass batch MinHash over k-gram shingles using RFC 3174 SHA-1
    `<I` + wrapping uint64 Mersenne-prime folding (`(a * hv + b) % (2^61 - 1) & 0xFFFFFFFF`),
    100% bit-exact with `datasketch.MinHash` and NumPy `uint64` arithmetic.

Every kernel accepts standard Python `array.array` / `memoryview` / `bytearray` OR
`numpy.ndarray` buffers so downstream projects can drop `numpy` cleanly.
"""

from __future__ import annotations

import array as _array
from functools import lru_cache
from typing import Any, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    MutSlice2D,
    Slice,
    cols,
    ensures,
    f64,
    i64,
    local_array,
    prange,
    requires,
    rows,
    u32,
    u64,
    u8,
    ushr,
    verified,
)

_MERSENNE_PRIME_61 = (1 << 61) - 1
_MAX_HASH_32 = 0xFFFFFFFF


# ---------------------------------------------------------------------------
# 1. Bit-Exact Louvain Community Detection on CSR
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_louvain_one_level_csr_f64() -> Any:
    """Verified single-level Louvain local-moving phase on CSR arrays.

    Matches `networkx >= 3.7` (`gh-8739`) modularity-gain arithmetic and
    first-seen tie-breaking order (`gain > best_gain`) bit-for-bit when given
    the exact `rand_nodes` permutation from `random.Random(seed)`.
    """

    @verified(strict_fp=True)
    def stdlib_louvain_one_level_csr_f64(
        indptr: Slice[i64],
        indices: Slice[i64],
        weights: Slice[f64],
        degrees: Slice[f64],
        rand_nodes: Slice[i64],
        m: f64,
        resolution: f64,
        max_passes: i64,
        node2com: MutSlice[i64],
        stot: MutSlice[f64],
        acc: MutSlice[f64],
        acc_present: MutSlice[u8],
        touched: MutSlice[i64],
    ) -> i64:
        requires(len(degrees) >= 1)
        requires(len(degrees) <= 2000000)
        requires(len(indptr) == len(degrees) + 1)
        requires(len(indices) >= 1)
        requires(len(indices) <= 50000000)
        requires(len(weights) == len(indices))
        requires(len(rand_nodes) == len(degrees))
        requires(len(node2com) == len(degrees))
        requires(len(stot) == len(degrees))
        requires(len(acc) == len(degrees))
        requires(len(acc_present) == len(degrees))
        requires(len(touched) == len(degrees))
        requires(finite(weights))
        requires(finite(degrees))
        requires(m > 0.0)
        requires(resolution >= 0.0)
        requires(max_passes >= 1)
        requires(max_passes <= 1024)
        ensures(result >= 0)
        ensures(result <= 1)

        n: i64 = len(degrees)
        m_edges: i64 = len(indices)
        gamma: f64 = resolution * 0.5
        for i in range(0, n):
            node2com[i] = i
            stot[i] = degrees[i]
            acc[i] = 0.0
            acc_present[i] = u8(0)

        improvement: i64 = 0
        for _pass in range(0, max_passes):
            nb_moves: i64 = 0
            for idx in range(0, n):
                u: i64 = rand_nodes[idx]
                if u < 0 or u >= n:
                    continue
                u_com: i64 = node2com[u]
                if u_com < 0 or u_com >= n:
                    continue

                n_touched: i64 = 0
                start: i64 = indptr[u]
                end: i64 = indptr[u + 1]
                if start < 0:
                    start = 0
                if end > m_edges:
                    end = m_edges
                if end > start:
                    for e in range(start, end):
                        v: i64 = indices[e]
                        if v >= 0 and v < n:
                            c: i64 = node2com[v]
                            if c >= 0 and c < n:
                                wt: f64 = weights[e]
                                if acc_present[c] == u8(0):
                                    acc_present[c] = u8(1)
                                    acc[c] = 0.0 + wt
                                    if n_touched >= 0 and n_touched < n:
                                        touched[n_touched] = c
                                        n_touched = n_touched + 1
                                else:
                                    acc[c] = acc[c] + wt

                degree: f64 = degrees[u]
                stot[u_com] = stot[u_com] - degree
                x0: f64 = stot[u_com] * degree
                w_own: f64 = 0.0
                if acc_present[u_com] == u8(0):
                    acc_present[u_com] = u8(1)
                    acc[u_com] = 0.0
                    if n_touched >= 0 and n_touched < n:
                        touched[n_touched] = u_com
                        n_touched = n_touched + 1
                else:
                    w_own = acc[u_com]

                t1: f64 = w_own * m
                t2: f64 = gamma * x0
                remove_cost: f64 = t1 - t2
                best_gain: f64 = remove_cost
                best_com: i64 = u_com

                for ti in range(0, n_touched):
                    if ti >= 0 and ti < n:
                        nbr_com: i64 = touched[ti]
                        if nbr_com >= 0 and nbr_com < n:
                            xn: f64 = stot[nbr_com] * degree
                            g1: f64 = acc[nbr_com] * m
                            g2: f64 = gamma * xn
                            gain: f64 = g1 - g2
                            acc_present[nbr_com] = u8(0)
                            if gain > best_gain:
                                best_gain = gain
                                best_com = nbr_com

                stot[best_com] = stot[best_com] + degree
                if best_com != u_com:
                    improvement = 1
                    nb_moves = nb_moves + 1
                    node2com[u] = best_com

            if nb_moves == 0:
                break

        return improvement

    return stdlib_louvain_one_level_csr_f64


@lru_cache(maxsize=1)
def get_louvain_modularity_csr_f64() -> Any:
    """Verified O(V + E) modularity computation on undirected CSR arrays."""

    @verified(strict_fp=True)
    def stdlib_louvain_modularity_csr_f64(
        indptr: Slice[i64],
        indices: Slice[i64],
        weights: Slice[f64],
        degrees: Slice[f64],
        self_loops: Slice[f64],
        com: Slice[i64],
        num_comms: i64,
        resolution: f64,
        comm_in: MutSlice[f64],
        comm_deg: MutSlice[f64],
    ) -> f64:
        requires(len(degrees) >= 1)
        requires(len(degrees) <= 2000000)
        requires(len(indptr) == len(degrees) + 1)
        requires(len(indices) >= 1)
        requires(len(indices) <= 50000000)
        requires(len(weights) == len(indices))
        requires(len(self_loops) == len(degrees))
        requires(len(com) == len(degrees))
        requires(num_comms >= 1)
        requires(num_comms <= len(degrees))
        requires(len(comm_in) >= num_comms)
        requires(len(comm_deg) >= num_comms)
        requires(finite(weights))
        requires(finite(degrees))
        requires(finite(self_loops))
        requires(resolution >= 0.0)

        n: i64 = len(degrees)
        m_edges: i64 = len(indices)
        for c in range(0, num_comms):
            comm_in[c] = 0.0
            comm_deg[c] = 0.0

        deg_sum: f64 = 0.0
        for i in range(0, n):
            deg_sum = deg_sum + degrees[i]
            ci: i64 = com[i]
            if ci >= 0 and ci < num_comms:
                comm_deg[ci] = comm_deg[ci] + degrees[i]
                comm_in[ci] = comm_in[ci] + self_loops[i]
                start: i64 = indptr[i]
                end: i64 = indptr[i + 1]
                if start < 0:
                    start = 0
                if end > m_edges:
                    end = m_edges
                if end > start:
                    for e in range(start, end):
                        v: i64 = indices[e]
                        if v > i and v < n:
                            if com[v] == ci:
                                comm_in[ci] = comm_in[ci] + weights[e]

        m: f64 = deg_sum * 0.5
        if m <= 0.0:
            return 0.0
        denom: f64 = deg_sum * deg_sum
        if denom <= 0.0:
            return 0.0
        norm: f64 = 1.0 / denom
        total: f64 = 0.0
        for c in range(0, num_comms):
            lc: f64 = comm_in[c]
            ods: f64 = comm_deg[c]
            total = total + (lc / m - resolution * ods * ods * norm)
        return total

    return stdlib_louvain_modularity_csr_f64


def louvain_one_level_csr_f64(
    indptr: Any,
    indices: Any,
    weights: Any,
    degrees: Any,
    rand_nodes: Any,
    m: float,
    resolution: float = 1.0,
    max_passes: int = 256,
) -> Tuple[Any, int, int]:
    """Run verified single-level Louvain on CSR buffers (works with or without NumPy).

    Returns `(renumbered_com, num_comms, improved)` where `renumbered_com[i]` is
    node `i`'s renumbered community id in `[0, num_comms)`.
    """
    n = len(degrees)
    if n == 0 or len(indices) == 0:
        out_empty = np.arange(n, dtype=np.int64) if np is not None else _array.array("q", range(n))
        return out_empty, n, 0

    if np is not None and isinstance(indptr, np.ndarray):
        ip = np.ascontiguousarray(indptr, dtype=np.int64).ravel()
        ix = np.ascontiguousarray(indices, dtype=np.int64).ravel()
        wt = np.ascontiguousarray(weights, dtype=np.float64).ravel()
        dg = np.ascontiguousarray(degrees, dtype=np.float64).ravel()
        rn = np.ascontiguousarray(rand_nodes, dtype=np.int64).ravel()
        node2com = np.empty(n, dtype=np.int64)
        stot = np.empty(n, dtype=np.float64)
        acc = np.empty(n, dtype=np.float64)
        acc_present = np.empty(n, dtype=np.uint8)
        touched = np.empty(n, dtype=np.int64)
        imp = int(
            get_louvain_one_level_csr_f64()(
                ip, ix, wt, dg, rn, float(m), float(resolution), int(max_passes),
                node2com, stot, acc, acc_present, touched,
            )
        )
        # Renumber non-empty communities in ascending original-community index order
        present = np.zeros(n, dtype=np.uint8)
        present[node2com] = 1
        renum = np.full(n, -1, dtype=np.int64)
        kept = np.flatnonzero(present)
        renum[kept] = np.arange(kept.size, dtype=np.int64)
        return renum[node2com], int(kept.size), imp

    ip_a = indptr if isinstance(indptr, _array.array) and indptr.typecode == "q" else _array.array("q", indptr)
    ix_a = indices if isinstance(indices, _array.array) and indices.typecode == "q" else _array.array("q", indices)
    wt_a = weights if isinstance(weights, _array.array) and weights.typecode == "d" else _array.array("d", weights)
    dg_a = degrees if isinstance(degrees, _array.array) and degrees.typecode == "d" else _array.array("d", degrees)
    rn_a = rand_nodes if isinstance(rand_nodes, _array.array) and rand_nodes.typecode == "q" else _array.array("q", rand_nodes)
    node2com_a = _array.array("q", [0]) * n
    stot_a = _array.array("d", [0.0]) * n
    acc_a = _array.array("d", [0.0]) * n
    acc_p = bytearray(n)
    touched_a = _array.array("q", [0]) * n
    imp = int(
        get_louvain_one_level_csr_f64()(
            memoryview(ip_a), memoryview(ix_a), memoryview(wt_a), memoryview(dg_a), memoryview(rn_a),
            float(m), float(resolution), int(max_passes),
            memoryview(node2com_a), memoryview(stot_a), memoryview(acc_a),
            memoryview(acc_p), memoryview(touched_a),
        )
    )
    present_b = bytearray(n)
    for c in node2com_a:
        present_b[c] = 1
    renum_l = [-1] * n
    k = 0
    for c in range(n):
        if present_b[c]:
            renum_l[c] = k
            k += 1
    out_a = _array.array("q", (renum_l[c] for c in node2com_a))
    return out_a, k, imp


# ---------------------------------------------------------------------------
# 2. Bit-Exact Brandes Unweighted Betweenness Centrality on CSR
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_brandes_betweenness_csr_f64() -> Any:
    """Verified Brandes unweighted betweenness centrality kernel on CSR arrays.

    Uses a zero-allocation FIFO singly-linked predecessor store so predecessors
    are traversed in exact BFS discovery order, reproducing
    `networkx.betweenness_centrality` floating-point bits verbatim.
    """

    @verified(strict_fp=True)
    def stdlib_brandes_betweenness_csr_f64(
        indptr: Slice[i64],
        indices: Slice[i64],
        sources: Slice[i64],
        dist: MutSlice[i64],
        sigma: MutSlice[f64],
        delta: MutSlice[f64],
        order: MutSlice[i64],
        pred_head: MutSlice[i64],
        pred_tail: MutSlice[i64],
        pred_node: MutSlice[i64],
        pred_next: MutSlice[i64],
        scores: MutSlice[f64],
    ) -> i64:
        requires(len(scores) >= 1)
        requires(len(scores) <= 2000000)
        requires(len(indptr) == len(scores) + 1)
        requires(len(indices) >= 1)
        requires(len(indices) <= 50000000)
        requires(len(sources) >= 1)
        requires(len(sources) <= 2000000)
        requires(len(dist) == len(scores))
        requires(len(sigma) == len(scores))
        requires(len(delta) == len(scores))
        requires(len(order) == len(scores))
        requires(len(pred_head) == len(scores))
        requires(len(pred_tail) == len(scores))
        requires(len(pred_node) == len(indices))
        requires(len(pred_next) == len(indices))
        ensures(result == len(sources))

        n: i64 = len(scores)
        m_edges: i64 = len(indices)
        k: i64 = len(sources)

        for i in range(0, n):
            dist[i] = -1
            sigma[i] = 0.0
            delta[i] = 0.0
            pred_head[i] = -1
            pred_tail[i] = -1
            scores[i] = 0.0

        for si in range(0, k):
            s: i64 = sources[si]
            if s < 0 or s >= n:
                continue

            dist[s] = 0
            sigma[s] = 1.0
            order[0] = s
            q_tail: i64 = 1
            pred_cnt: i64 = 0

            # Forward BFS in exact CSR neighbor order
            for qi in range(0, n):
                if qi >= q_tail:
                    break
                v: i64 = order[qi]
                if v < 0 or v >= n:
                    continue
                dv: i64 = dist[v]
                if dv < 0 or dv >= n:
                    continue
                next_dist: i64 = dv + 1
                sigma_v: f64 = sigma[v]
                start: i64 = indptr[v]
                end: i64 = indptr[v + 1]
                if start < 0:
                    start = 0
                if end > m_edges:
                    end = m_edges
                if end > start:
                    for e in range(start, end):
                        w: i64 = indices[e]
                        if w >= 0 and w < n:
                            dw: i64 = dist[w]
                            if dw < 0:
                                dist[w] = next_dist
                                if q_tail >= 0 and q_tail < n:
                                    order[q_tail] = w
                                    q_tail = q_tail + 1
                                sigma[w] = sigma[w] + sigma_v
                                if pred_cnt >= 0 and pred_cnt < m_edges:
                                    pred_node[pred_cnt] = v
                                    pred_next[pred_cnt] = -1
                                    pt: i64 = pred_tail[w]
                                    if pt < 0:
                                        pred_head[w] = pred_cnt
                                        pred_tail[w] = pred_cnt
                                    else:
                                        if pt < m_edges:
                                            pred_next[pt] = pred_cnt
                                        pred_tail[w] = pred_cnt
                                    pred_cnt = pred_cnt + 1
                            elif dw == next_dist:
                                sigma[w] = sigma[w] + sigma_v
                                if pred_cnt >= 0 and pred_cnt < m_edges:
                                    pred_node[pred_cnt] = v
                                    pred_next[pred_cnt] = -1
                                    pt2: i64 = pred_tail[w]
                                    if pt2 < 0:
                                        pred_head[w] = pred_cnt
                                        pred_tail[w] = pred_cnt
                                    else:
                                        if pt2 < m_edges:
                                            pred_next[pt2] = pred_cnt
                                        pred_tail[w] = pred_cnt
                                    pred_cnt = pred_cnt + 1

            # Back-propagation in reverse BFS order (exact FIFO pred walk)
            for bi in range(0, n):
                if bi >= q_tail:
                    break
                idx_rev: i64 = q_tail - 1 - bi
                if idx_rev >= 0 and idx_rev < n:
                    w2: i64 = order[idx_rev]
                    if w2 >= 0 and w2 < n:
                        sw: f64 = sigma[w2]
                        if sw > 0.0:
                            coeff: f64 = (1.0 + delta[w2]) / sw
                            pe: i64 = pred_head[w2]
                            for _step in range(0, m_edges):
                                if pe < 0 or pe >= m_edges:
                                    break
                                pv: i64 = pred_node[pe]
                                if pv >= 0 and pv < n:
                                    delta[pv] = delta[pv] + sigma[pv] * coeff
                                pe = pred_next[pe]
                        if w2 != s:
                            scores[w2] = scores[w2] + delta[w2]

            # Sparse O(|reachable|) reset
            for ri in range(0, n):
                if ri >= q_tail:
                    break
                rv: i64 = order[ri]
                if rv >= 0 and rv < n:
                    dist[rv] = -1
                    sigma[rv] = 0.0
                    delta[rv] = 0.0
                    pred_head[rv] = -1
                    pred_tail[rv] = -1

        return k

    return stdlib_brandes_betweenness_csr_f64


@lru_cache(maxsize=1)
def get_brandes_betweenness_tiled_csr_f64() -> Any:
    """Verified parallel batch-tiled Brandes betweenness kernel on CSR arrays.

    Runs `batch_size` BFS sources concurrently via `prange(0, batch_size)` into
    row-disjoint `MutSlice2D` scratch tables, then reduces per-source `delta`
    contributions into `scores` in exact ascending source order so the result
    remains 100% bit-for-bit identical to `networkx.betweenness_centrality`.
    """

    @verified(strict_fp=True)
    def stdlib_brandes_betweenness_tiled_csr_f64(
        indptr: Slice[i64],
        indices: Slice[i64],
        sources: Slice[i64],
        batch_start: i64,
        batch_size: i64,
        dist: MutSlice2D[i64],
        sigma: MutSlice2D[f64],
        delta: MutSlice2D[f64],
        order: MutSlice2D[i64],
        pred_head: MutSlice2D[i64],
        pred_tail: MutSlice2D[i64],
        pred_node: MutSlice2D[i64],
        pred_next: MutSlice2D[i64],
        q_tails: MutSlice[i64],
        scores: MutSlice[f64],
    ) -> i64:
        requires(len(scores) >= 1)
        requires(len(scores) <= 2000000)
        requires(len(indptr) == len(scores) + 1)
        requires(len(indices) >= 1)
        requires(len(indices) <= 50000000)
        requires(len(sources) >= 1)
        requires(len(sources) <= 2000000)
        requires(batch_start >= 0)
        requires(batch_size >= 1)
        requires(batch_size <= 16)
        requires(batch_start + batch_size <= len(sources))
        requires(rows(dist) == batch_size)
        requires(cols(dist) == len(scores))
        requires(rows(sigma) == batch_size)
        requires(cols(sigma) == len(scores))
        requires(rows(delta) == batch_size)
        requires(cols(delta) == len(scores))
        requires(rows(order) == batch_size)
        requires(cols(order) == len(scores))
        requires(rows(pred_head) == batch_size)
        requires(cols(pred_head) == len(scores))
        requires(rows(pred_tail) == batch_size)
        requires(cols(pred_tail) == len(scores))
        requires(rows(pred_node) == batch_size)
        requires(cols(pred_node) == len(indices))
        requires(rows(pred_next) == batch_size)
        requires(cols(pred_next) == len(indices))
        requires(len(q_tails) == batch_size)
        ensures(result == batch_size)

        n: i64 = len(scores)
        m_edges: i64 = len(indices)

        # Parallel BFS + back-propagation across `batch_size` independent sources
        for bi_slot in prange(0, batch_size):
            s: i64 = sources[batch_start + bi_slot]
            if s < 0 or s >= n:
                q_tails[bi_slot] = 0
                continue

            dist[bi_slot, s] = 0
            sigma[bi_slot, s] = 1.0
            order[bi_slot, 0] = s
            q_tail: i64 = 1
            pred_cnt: i64 = 0

            for qi in range(0, n):
                if qi >= q_tail:
                    break
                v: i64 = order[bi_slot, qi]
                if v < 0 or v >= n:
                    continue
                dv: i64 = dist[bi_slot, v]
                if dv < 0 or dv >= n:
                    continue
                next_dist: i64 = dv + 1
                sigma_v: f64 = sigma[bi_slot, v]
                start: i64 = indptr[v]
                end: i64 = indptr[v + 1]
                if start < 0:
                    start = 0
                if end > m_edges:
                    end = m_edges
                if end > start:
                    for e in range(start, end):
                        w: i64 = indices[e]
                        if w >= 0 and w < n:
                            dw: i64 = dist[bi_slot, w]
                            if dw < 0:
                                dist[bi_slot, w] = next_dist
                                if q_tail >= 0 and q_tail < n:
                                    order[bi_slot, q_tail] = w
                                    q_tail = q_tail + 1
                                sigma[bi_slot, w] = sigma[bi_slot, w] + sigma_v
                                if pred_cnt >= 0 and pred_cnt < m_edges:
                                    pred_node[bi_slot, pred_cnt] = v
                                    pred_next[bi_slot, pred_cnt] = -1
                                    pt: i64 = pred_tail[bi_slot, w]
                                    if pt < 0:
                                        pred_head[bi_slot, w] = pred_cnt
                                        pred_tail[bi_slot, w] = pred_cnt
                                    else:
                                        if pt < m_edges:
                                            pred_next[bi_slot, pt] = pred_cnt
                                        pred_tail[bi_slot, w] = pred_cnt
                                    pred_cnt = pred_cnt + 1
                            elif dw == next_dist:
                                sigma[bi_slot, w] = sigma[bi_slot, w] + sigma_v
                                if pred_cnt >= 0 and pred_cnt < m_edges:
                                    pred_node[bi_slot, pred_cnt] = v
                                    pred_next[bi_slot, pred_cnt] = -1
                                    pt2: i64 = pred_tail[bi_slot, w]
                                    if pt2 < 0:
                                        pred_head[bi_slot, w] = pred_cnt
                                        pred_tail[bi_slot, w] = pred_cnt
                                    else:
                                        if pt2 < m_edges:
                                            pred_next[bi_slot, pt2] = pred_cnt
                                        pred_tail[bi_slot, w] = pred_cnt
                                    pred_cnt = pred_cnt + 1

            for bi in range(0, n):
                if bi >= q_tail:
                    break
                idx_rev: i64 = q_tail - 1 - bi
                if idx_rev >= 0 and idx_rev < n:
                    w2: i64 = order[bi_slot, idx_rev]
                    if w2 >= 0 and w2 < n:
                        sw: f64 = sigma[bi_slot, w2]
                        if sw > 0.0:
                            coeff: f64 = (1.0 + delta[bi_slot, w2]) / sw
                            pe: i64 = pred_head[bi_slot, w2]
                            for _step in range(0, m_edges):
                                if pe < 0 or pe >= m_edges:
                                    break
                                pv: i64 = pred_node[bi_slot, pe]
                                if pv >= 0 and pv < n:
                                    delta[bi_slot, pv] = delta[bi_slot, pv] + sigma[bi_slot, pv] * coeff
                                pe = pred_next[bi_slot, pe]

            q_tails[bi_slot] = q_tail

        # Exact ascending-source-order reduction + sparse O(|reachable|) reset
        for bi_slot in range(0, batch_size):
            s2: i64 = sources[batch_start + bi_slot]
            qt: i64 = q_tails[bi_slot]
            for ri in range(0, n):
                if ri >= qt:
                    break
                rv: i64 = order[bi_slot, ri]
                if rv >= 0 and rv < n:
                    if rv != s2:
                        scores[rv] = scores[rv] + delta[bi_slot, rv]
                    dist[bi_slot, rv] = -1
                    sigma[bi_slot, rv] = 0.0
                    delta[bi_slot, rv] = 0.0
                    pred_head[bi_slot, rv] = -1
                    pred_tail[bi_slot, rv] = -1

        return batch_size

    return stdlib_brandes_betweenness_tiled_csr_f64


def brandes_betweenness_csr_f64(
    indptr: Any,
    indices: Any,
    sources: Any,
    *,
    num_nodes: Optional[int] = None,
) -> Any:
    """Compute raw (unscaled) Brandes betweenness sums on CSR arrays.

    Works with or without NumPy (`array.array('q')` or `np.ndarray`). Returns
    `np.ndarray(float64)` if `indptr` is a NumPy array, else `array.array('d')`.
    Preserves exact BFS discovery and ascending source reduction order
    (`0` bit diffs vs `networkx.betweenness_centrality`).
    """
    n = (len(indptr) - 1) if num_nodes is None else int(num_nodes)
    k = len(sources)
    m_edges = len(indices)
    use_np = np is not None and isinstance(indptr, np.ndarray)
    if n <= 0 or k <= 0 or m_edges <= 0:
        return np.zeros(max(0, n), dtype=np.float64) if use_np else _array.array("d", [0.0]) * max(0, n)

    if use_np:
        ip = np.ascontiguousarray(indptr, dtype=np.int64).ravel()
        ix = np.ascontiguousarray(indices, dtype=np.int64).ravel()
        src = np.ascontiguousarray(sources, dtype=np.int64).ravel()
        dist = np.empty(n, dtype=np.int64)
        sigma = np.empty(n, dtype=np.float64)
        delta = np.empty(n, dtype=np.float64)
        order = np.empty(n, dtype=np.int64)
        pred_head = np.empty(n, dtype=np.int64)
        pred_tail = np.empty(n, dtype=np.int64)
        pred_node = np.empty(m_edges, dtype=np.int64)
        pred_next = np.empty(m_edges, dtype=np.int64)
        scores = np.empty(n, dtype=np.float64)
        get_brandes_betweenness_csr_f64()(
            ip, ix, src, dist, sigma, delta, order,
            pred_head, pred_tail, pred_node, pred_next, scores,
        )
        return scores

    ip_a = indptr if isinstance(indptr, _array.array) and indptr.typecode == "q" else _array.array("q", indptr)
    ix_a = indices if isinstance(indices, _array.array) and indices.typecode == "q" else _array.array("q", indices)
    src_a = sources if isinstance(sources, _array.array) and sources.typecode == "q" else _array.array("q", sources)
    dist_a = _array.array("q", [0]) * n
    sigma_a = _array.array("d", [0.0]) * n
    delta_a = _array.array("d", [0.0]) * n
    order_a = _array.array("q", [0]) * n
    pred_head_a = _array.array("q", [0]) * n
    pred_tail_a = _array.array("q", [0]) * n
    pred_node_a = _array.array("q", [0]) * m_edges
    pred_next_a = _array.array("q", [0]) * m_edges
    scores_a = _array.array("d", [0.0]) * n
    get_brandes_betweenness_csr_f64()(
        memoryview(ip_a), memoryview(ix_a), memoryview(src_a),
        memoryview(dist_a), memoryview(sigma_a), memoryview(delta_a), memoryview(order_a),
        memoryview(pred_head_a), memoryview(pred_tail_a),
        memoryview(pred_node_a), memoryview(pred_next_a), memoryview(scores_a),
    )
    return scores_a


# ---------------------------------------------------------------------------
# 3. Bit-Exact Batch MinHash (SHA-1 <I + Wrapping u64 Mersenne-Prime Folding)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_minhash_batch_ascii_u32() -> Any:
    """Verified parallel batch MinHash over packed ASCII byte strings.

    For each item `i` in `0..n_items`:
      - slices `k`-byte shingles across `data[offsets[i]:offsets[i+1]]`
        (or the entire item if its length `< k`);
      - hashes each shingle with RFC 3174 SHA-1 (`<I` first 4 bytes);
      - folds `((a[p] * hv + b[p]) mod 2^64) % (2^61 - 1) & 0xFFFFFFFF`
        (100% bit-exact with NumPy `uint64` arithmetic and `datasketch.MinHash`)
        and reduces the elementwise minimum into `out_hv[i * num_perm + p]`.
    """

    @verified
    def stdlib_minhash_batch_ascii_u32(
        data: Slice[u8],
        offsets: Slice[i64],
        a_lo: Slice[u64],
        a_hi: Slice[u64],
        b_lo: Slice[u64],
        b_hi: Slice[u64],
        shingle_k: i64,
        out_hv: MutSlice2D[u64],
    ) -> i64:
        requires(len(offsets) >= 2)
        requires(len(offsets) <= 2000001)
        requires(len(data) >= 1)
        requires(len(data) <= 500000000)
        requires(len(a_lo) >= 1)
        requires(len(a_lo) <= 1024)
        requires(len(a_hi) == len(a_lo))
        requires(len(b_lo) == len(a_lo))
        requires(len(b_hi) == len(a_lo))
        requires(shingle_k >= 1)
        requires(shingle_k <= 55)
        requires(rows(out_hv) == len(offsets) - 1)
        requires(cols(out_hv) == len(a_lo))
        ensures(result == len(offsets) - 1)

        n_items: i64 = len(offsets) - 1
        n_data: i64 = len(data)
        num_perm: i64 = len(a_lo)
        mp61: u64 = u64(0x1FFFFFFFFFFFFFFF)
        mask32: u64 = u64(0xFFFFFFFF)

        for idx in prange(0, n_items):
            for p in range(0, num_perm):
                out_hv[idx, p] = mask32

            st: i64 = offsets[idx]
            en: i64 = offsets[idx + 1]
            if st < 0:
                st = 0
            if st > n_data:
                st = n_data
            if en < 0:
                en = 0
            if en > n_data:
                en = n_data
            slen_total: i64 = en - st
            if slen_total < 0:
                slen_total = 0

            n_shingles: i64 = 1
            eff_k: i64 = slen_total
            if slen_total >= shingle_k:
                n_shingles = slen_total - shingle_k + 1
                eff_k = shingle_k
            elif eff_k > 55:
                eff_k = 55

            w: LocalArray[i64, 80] = local_array(i64, 80)

            for sh in range(0, n_shingles):
                s_start: i64 = st + sh
                # Build 512-bit big-endian SHA-1 message block (eff_k <= 55)
                for wi in range(0, 16):
                    w[wi] = 0
                for bi in range(0, eff_k):
                    bpos: i64 = s_start + bi
                    if bpos >= 0 and bpos < n_data:
                        word_idx: i64 = bi >> 2
                        shift_amt: i64 = (3 - (bi & 3)) << 3
                        if word_idx >= 0 and word_idx < 14:
                            w[word_idx] = u32(w[word_idx] | (i64(data[bpos]) << shift_amt))
                # Append 0x80 padding byte at index eff_k
                pad_word: i64 = eff_k >> 2
                pad_shift: i64 = (3 - (eff_k & 3)) << 3
                if pad_word >= 0 and pad_word < 14:
                    w[pad_word] = u32(w[pad_word] | (0x80 << pad_shift))
                w[15] = u32(eff_k << 3)

                for j in range(16, 80):
                    tw: i64 = u32(w[j - 3] ^ w[j - 8] ^ w[j - 14] ^ w[j - 16])
                    w[j] = u32((tw << 1) | ushr(tw, 31))

                a: i64 = 0x67452301
                b: i64 = 0xEFCDAB89
                c: i64 = 0x98BADCFE
                d: i64 = 0x10325476
                e: i64 = 0xC3D2E1F0

                for r in range(0, 80):
                    f_val: i64 = 0
                    k_val: i64 = 0
                    if r < 20:
                        f_val = u32((b & c) | ((u32(b ^ 0xFFFFFFFF)) & d))
                        k_val = 0x5A827999
                    elif r < 40:
                        f_val = u32(b ^ c ^ d)
                        k_val = 0x6ED9EBA1
                    elif r < 60:
                        f_val = u32((b & c) | (b & d) | (c & d))
                        k_val = 0x8F1BBCDC
                    else:
                        f_val = u32(b ^ c ^ d)
                        k_val = 0xCA62C1D6
                    rot5: i64 = u32((a << 5) | ushr(a, 27))
                    wr: i64 = u32(w[r])
                    temp: i64 = u32(u32(u32(rot5 + f_val) + u32(e)) + u32(k_val + wr))
                    e = d
                    d = c
                    c = u32((b << 30) | ushr(b, 2))
                    b = a
                    a = temp

                h0_be: i64 = u32(0x67452301 + a)
                # Little-endian <I unpack of big-endian h0_be = bswap32(h0_be)
                hv_i: i64 = u32(
                    ((h0_be & 0xFF) << 24)
                    | (((h0_be >> 8) & 0xFF) << 16)
                    | (((h0_be >> 16) & 0xFF) << 8)
                    | ushr(h0_be, 24)
                )
                hv: u64 = u64(hv_i)

                # Wrapping uint64: ((a * hv + b) mod 2^64) % (2^61 - 1) & 0xFFFFFFFF
                for p in range(0, num_perm):
                    al: u64 = a_lo[p] & mask32
                    ah: u64 = a_hi[p] & mask32
                    bl: u64 = b_lo[p] & mask32
                    bh: u64 = b_hi[p] & mask32
                    p_lo: u64 = al * hv
                    p_hi: u64 = (ah * hv) & mask32
                    lo32: u64 = p_lo & mask32
                    hi32: u64 = ((p_lo >> u64(32)) + p_hi) & mask32
                    s_lo: u64 = lo32 + bl
                    s_hi: u64 = (hi32 + bh + (s_lo >> u64(32))) & mask32
                    val64: u64 = (s_hi << u64(32)) | (s_lo & mask32)
                    # Exact 3-cycle Mersenne prime (2^61 - 1) reduction
                    red: u64 = (val64 & mp61) + (val64 >> u64(61))
                    if red >= mp61:
                        red = red - mp61
                    phv: u64 = red & mask32
                    cur: u64 = out_hv[idx, p]
                    if phv < cur:
                        out_hv[idx, p] = phv

        return n_items

    return stdlib_minhash_batch_ascii_u32


@lru_cache(maxsize=1)
def get_minhash_update_hashes_u64() -> Any:
    """Verified MinHash batch update from pre-hashed `u32` shingle values (arbitrary Unicode)."""

    @verified
    def stdlib_minhash_update_hashes_u64(
        shingle_hashes: Slice[u64],
        item_offsets: Slice[i64],
        a_lo: Slice[u64],
        a_hi: Slice[u64],
        b_lo: Slice[u64],
        b_hi: Slice[u64],
        out_hv: MutSlice2D[u64],
    ) -> i64:
        requires(len(item_offsets) >= 2)
        requires(len(item_offsets) <= 2000001)
        requires(len(shingle_hashes) >= 1)
        requires(len(shingle_hashes) <= 200000000)
        requires(len(a_lo) >= 1)
        requires(len(a_lo) <= 1024)
        requires(len(a_hi) == len(a_lo))
        requires(len(b_lo) == len(a_lo))
        requires(len(b_hi) == len(a_lo))
        requires(rows(out_hv) == len(item_offsets) - 1)
        requires(cols(out_hv) == len(a_lo))
        ensures(result == len(item_offsets) - 1)

        n_items: i64 = len(item_offsets) - 1
        n_hashes: i64 = len(shingle_hashes)
        num_perm: i64 = len(a_lo)
        mp61: u64 = u64(0x1FFFFFFFFFFFFFFF)
        mask32: u64 = u64(0xFFFFFFFF)

        for idx in prange(0, n_items):
            for p in range(0, num_perm):
                out_hv[idx, p] = mask32
            st: i64 = item_offsets[idx]
            en: i64 = item_offsets[idx + 1]
            if st < 0:
                st = 0
            if st > n_hashes:
                st = n_hashes
            if en < 0:
                en = 0
            if en > n_hashes:
                en = n_hashes
            if en > st:
                for si in range(st, en):
                    hv: u64 = shingle_hashes[si] & mask32
                    for p in range(0, num_perm):
                        al: u64 = a_lo[p] & mask32
                        ah: u64 = a_hi[p] & mask32
                        bl: u64 = b_lo[p] & mask32
                        bh: u64 = b_hi[p] & mask32
                        p_lo: u64 = al * hv
                        p_hi: u64 = (ah * hv) & mask32
                        lo32: u64 = p_lo & mask32
                        hi32: u64 = ((p_lo >> u64(32)) + p_hi) & mask32
                        s_lo: u64 = lo32 + bl
                        s_hi: u64 = (hi32 + bh + (s_lo >> u64(32))) & mask32
                        val64: u64 = (s_hi << u64(32)) | (s_lo & mask32)
                        red: u64 = (val64 & mp61) + (val64 >> u64(61))
                        if red >= mp61:
                            red = red - mp61
                        phv: u64 = red & mask32
                        cur: u64 = out_hv[idx, p]
                        if phv < cur:
                            out_hv[idx, p] = phv

        return n_items

    return stdlib_minhash_update_hashes_u64


@lru_cache(maxsize=16)
def _split_coeffs_cached(
    a_tuple: Tuple[int, ...],
    b_tuple: Tuple[int, ...],
) -> Tuple[Any, Any, Any, Any]:
    if np is not None:
        a_arr = np.asarray(a_tuple, dtype=np.uint64)
        b_arr = np.asarray(b_tuple, dtype=np.uint64)
        return (
            np.ascontiguousarray(a_arr & np.uint64(0xFFFFFFFF), dtype=np.uint64),
            np.ascontiguousarray(a_arr >> np.uint64(32), dtype=np.uint64),
            np.ascontiguousarray(b_arr & np.uint64(0xFFFFFFFF), dtype=np.uint64),
            np.ascontiguousarray(b_arr >> np.uint64(32), dtype=np.uint64),
        )
    return (
        _array.array("Q", (x & 0xFFFFFFFF for x in a_tuple)),
        _array.array("Q", ((x >> 32) & 0xFFFFFFFF for x in a_tuple)),
        _array.array("Q", (x & 0xFFFFFFFF for x in b_tuple)),
        _array.array("Q", ((x >> 32) & 0xFFFFFFFF for x in b_tuple)),
    )


def minhash_batch_shingles_u32(
    texts: Sequence[str],
    a_coeffs: Sequence[int],
    b_coeffs: Sequence[int],
    *,
    shingle_k: int = 3,
    strip_spaces: bool = True,
) -> Any:
    """Compute exact `datasketch`-compatible MinHash signatures for a batch of strings.

    Works with or without NumPy. Returns `np.ndarray` of shape `(len(texts), num_perm)`
    and dtype `uint64` when NumPy is installed, else a flat `array.array('Q')` of length
    `len(texts) * num_perm`.
    """
    import hashlib
    import struct

    n_items = len(texts)
    num_perm = len(a_coeffs)
    if n_items == 0:
        return np.empty((0, num_perm), dtype=np.uint64) if np is not None else _array.array("Q")

    a_t = tuple(int(x) for x in a_coeffs)
    b_t = tuple(int(x) for x in b_coeffs)
    a_lo, a_hi, b_lo, b_hi = _split_coeffs_cached(a_t, b_t)

    # Check if all texts are pure ASCII (the fast zero-Python-shingle path)
    encoded: list[bytes] = []
    all_ascii = True
    total_bytes = 0
    for s in texts:
        t = s.replace(" ", "") if strip_spaces else s
        if not t.isascii():
            all_ascii = False
            break
        bs = t.encode("ascii")
        encoded.append(bs)
        total_bytes += len(bs)

    if all_ascii and total_bytes > 0:
        buf = b"".join(encoded)
        offsets = _array.array("q", [0])
        acc_off = 0
        for bs in encoded:
            acc_off += len(bs)
            offsets.append(acc_off)
        if np is not None:
            data_arr = np.frombuffer(buf, dtype=np.uint8)
            off_arr = np.frombuffer(offsets, dtype=np.int64)
            out_arr = np.empty((n_items, num_perm), dtype=np.uint64)
            get_minhash_batch_ascii_u32()(
                data_arr, off_arr, a_lo, a_hi, b_lo, b_hi, int(shingle_k), out_arr,
            )
            return out_arr
        out_q = _array.array("Q", [0]) * (n_items * num_perm)
        out_mv = memoryview(out_q).cast("B").cast("Q", shape=(n_items, num_perm))
        get_minhash_batch_ascii_u32()(
            memoryview(buf), memoryview(offsets),
            memoryview(a_lo), memoryview(a_hi), memoryview(b_lo), memoryview(b_hi),
            int(shingle_k), out_mv,
        )
        return out_q

    # General Unicode / all-empty path: exact char-level k-gram SHA-1 <I hashes -> C11 fold
    hashes = _array.array("Q")
    item_offs = _array.array("q", [0])
    k = int(shingle_k)
    for s in texts:
        t = s.replace(" ", "") if strip_spaces else s
        if len(t) < k:
            shs = (t,)
        else:
            shs = tuple(t[i : i + k] for i in range(len(t) - k + 1))
        for sh in shs:
            hv = struct.unpack("<I", hashlib.sha1(sh.encode("utf-8")).digest()[:4])[0]
            hashes.append(hv)
        item_offs.append(len(hashes))

    if np is not None:
        h_arr = np.frombuffer(hashes, dtype=np.uint64)
        o_arr = np.frombuffer(item_offs, dtype=np.int64)
        out_arr = np.empty((n_items, num_perm), dtype=np.uint64)
        get_minhash_update_hashes_u64()(h_arr, o_arr, a_lo, a_hi, b_lo, b_hi, out_arr)
        return out_arr
    out_q = _array.array("Q", [0]) * (n_items * num_perm)
    out_mv = memoryview(out_q).cast("Q", shape=(n_items, num_perm))
    get_minhash_update_hashes_u64()(
        memoryview(hashes), memoryview(item_offs),
        memoryview(a_lo), memoryview(a_hi), memoryview(b_lo), memoryview(b_hi),
        out_mv,
    )
    return out_q


__all__ = [
    "brandes_betweenness_csr_f64",
    "get_brandes_betweenness_csr_f64",
    "get_brandes_betweenness_tiled_csr_f64",
    "get_louvain_modularity_csr_f64",
    "get_louvain_one_level_csr_f64",
    "get_minhash_batch_ascii_u32",
    "get_minhash_update_hashes_u64",
    "louvain_one_level_csr_f64",
    "minhash_batch_shingles_u32",
]

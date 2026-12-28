"""Continuous-Batching Local LLM Serving Engine (`nytro.llm.engine`, `v2.2.0`).

Applies SGLang + vLLM serving architecture lessons directly onto Nytro's verified kernels:
  1. **Single-Owner Engine Thread (`ContinuousBatchEngine`):** One dedicated thread owns
     all KV-pool & scheduler state, joined to HTTP threads by a bounded `queue.Queue` (No-GIL safe).
  2. **Pure Token-Budget Planner (`plan_step`):** Deterministic pure function admitting
     decode tokens + chunked prefill slices under strict `(max_batched_tokens, max_batch_rows,
     max_pages)` budgets — property-tested for zero budget violations and zero page leaks.
  3. **Reference-Counted Paged-KV Allocator (`PagedKVAllocator`):** Manages `block_table`
     guaranteed `all_in(0, num_blocks - 1)` for verified `paged_kv_write_*` & `paged_attention_decode_f32`.
  4. **Proof-Bound Chained Prefix Cache (`HashPrefixCache`):** Keys every KV page by
     `SHA-256(parent_key || block_tokens || tenant_salt || pyvir_sha256)`, guaranteeing cached
     KV never crosses tenants or verified kernel proof versions.
  5. **Draft-Free Verified N-Gram Speculative Decoding (`lossless_rejection_sample`):**
     Zero extra draft-model RAM, statistically lossless at `temperature > 0`, with O(1) rollback.
"""

from __future__ import annotations

import array
import hashlib
import queue
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

_IS_LITTLE_ENDIAN = sys.byteorder == "little"


# =============================================================================
# 1. Pure Token-Budget Continuous Batching Planner (Chunked Prefill + Decode)
# =============================================================================

@dataclass(frozen=True)
class SchedulerBudgets:
    max_batched_tokens: int = 256
    max_batch_rows: int = 8
    block_size: int = 16


@dataclass
class RequestState:
    req_id: int
    prompt_tokens: List[int]
    max_new_tokens: int
    tenant_salt: str = "default"
    computed_tokens: int = 0
    generated_tokens: List[int] = field(default_factory=list)
    pages: List[int] = field(default_factory=list)
    prefix_cached_tokens: int = 0
    arrival_ts: float = field(default_factory=time.perf_counter)
    first_token_ts: Optional[float] = None
    done: bool = False

    @property
    def total_len(self) -> int:
        return len(self.prompt_tokens) + len(self.generated_tokens)

    @property
    def remaining_prefill(self) -> int:
        return max(0, len(self.prompt_tokens) - self.computed_tokens)

    @property
    def is_decoding(self) -> bool:
        return self.remaining_prefill == 0 and not self.done


@dataclass(frozen=True)
class ScheduledItem:
    req_id: int
    num_tokens: int  # 1 for decode, chunk_size for chunked prefill
    is_prefill: bool
    new_pages_needed: int


@dataclass(frozen=True)
class StepPlan:
    items: Tuple[ScheduledItem, ...]
    total_tokens: int
    total_new_pages: int


def _pages_for_tokens(num_tokens: int, block_size: int) -> int:
    if num_tokens <= 0:
        return 0
    return (num_tokens + block_size - 1) // block_size


def plan_step(
    running: Sequence[RequestState],
    waiting: Sequence[RequestState],
    free_pages: int,
    budgets: SchedulerBudgets,
) -> StepPlan:
    """Pure, deterministic continuous-batching planner (`decode-first` + chunked prefill).

    Invariants (property-tested):
      - `plan.total_tokens <= budgets.max_batched_tokens`
      - `len(plan.items) <= budgets.max_batch_rows`
      - `plan.total_new_pages <= free_pages`
      - No duplicate `req_id` in `plan.items`
    """
    items: List[ScheduledItem] = []
    used_tokens = 0
    used_pages = 0
    seen_ids = set()

    def try_admit(req: RequestState) -> None:
        nonlocal used_tokens, used_pages
        if req.done or req.req_id in seen_ids:
            return
        if len(items) >= budgets.max_batch_rows:
            return
        rem_tok_budget = budgets.max_batched_tokens - used_tokens
        if rem_tok_budget <= 0:
            return

        if req.is_decoding:
            # Decode advances by 1 token
            next_total = req.computed_tokens + 1
            need_pages = max(0, _pages_for_tokens(next_total, budgets.block_size) - len(req.pages))
            if used_pages + need_pages > free_pages:
                return
            items.append(ScheduledItem(req.req_id, 1, False, need_pages))
            used_tokens += 1
            used_pages += need_pages
            seen_ids.add(req.req_id)
        else:
            # Chunked prefill: admit as many prompt tokens as token & page budgets allow
            rem_prefill = req.remaining_prefill
            if rem_prefill <= 0:
                return
            chunk = min(rem_prefill, rem_tok_budget)
            # Clamp chunk if page budget is tight
            avail_pages = free_pages - used_pages
            max_total_by_pages = (len(req.pages) + avail_pages) * budgets.block_size
            max_chunk_by_pages = max(0, max_total_by_pages - req.computed_tokens)
            chunk = min(chunk, max_chunk_by_pages)
            if chunk <= 0:
                return
            need_pages = max(
                0,
                _pages_for_tokens(req.computed_tokens + chunk, budgets.block_size) - len(req.pages),
            )
            if used_pages + need_pages > free_pages:
                return
            items.append(ScheduledItem(req.req_id, chunk, True, need_pages))
            used_tokens += chunk
            used_pages += need_pages
            seen_ids.add(req.req_id)

    # 1. Prioritize active decode requests (keeps inter-token latency low)
    for r in running:
        if r.is_decoding:
            try_admit(r)
    # 2. Continue in-flight chunked prefill requests
    for r in running:
        if not r.is_decoding:
            try_admit(r)
    # 3. Admit waiting requests into remaining budget
    for r in waiting:
        try_admit(r)

    return StepPlan(items=tuple(items), total_tokens=used_tokens, total_new_pages=used_pages)


# =============================================================================
# 2. Reference-Counted Paged-KV Allocator + Proof-Bound Hash-Chained Prefix Cache
# =============================================================================

class PagedKVAllocator:
    """Reference-counted physical page pool producing verified `int32` `block_table` arrays."""

    def __init__(self, num_blocks: int, block_size: int = 16, max_reqs: int = 64, max_blocks_per_req: int = 256) -> None:
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.max_reqs = max_reqs
        self.max_blocks_per_req = max_blocks_per_req
        self._free: List[int] = list(range(num_blocks - 1, -1, -1))
        self._refcount: List[int] = [0] * num_blocks
        self._req_pages: Dict[int, List[int]] = {}
        self.block_table = np.zeros((max_reqs, max_blocks_per_req), dtype=np.int32)

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.num_blocks - len(self._free)

    def alloc_pages(self, count: int) -> List[int]:
        if count > len(self._free):
            raise MemoryError(f"Requested {count} KV pages, only {len(self._free)} free")
        out: List[int] = []
        for _ in range(count):
            pid = self._free.pop()
            assert self._refcount[pid] == 0, f"Allocator invariant broken: free page {pid} has refcount {self._refcount[pid]}"
            self._refcount[pid] = 1
            out.append(pid)
        return out

    def retain_page(self, pid: int) -> None:
        if not (0 <= pid < self.num_blocks) or self._refcount[pid] <= 0:
            raise ValueError(f"Cannot retain unallocated page {pid}")
        self._refcount[pid] += 1

    def release_page(self, pid: int) -> None:
        if not (0 <= pid < self.num_blocks) or self._refcount[pid] <= 0:
            raise ValueError(f"Double-free detected on KV page {pid}!")
        self._refcount[pid] -= 1
        if self._refcount[pid] == 0:
            self._free.append(pid)

    def bind_request_pages(self, slot_idx: int, req_id: int, pages: List[int]) -> None:
        if len(pages) > self.max_blocks_per_req:
            raise ValueError("Request exceeds max_blocks_per_req")
        self._req_pages[req_id] = pages
        for i, p in enumerate(pages):
            if not (0 <= p < self.num_blocks):
                raise ValueError(f"Page id {p} out of [0, {self.num_blocks})")
            self.block_table[slot_idx, i] = p

    def free_request(self, req_id: int) -> None:
        pages = self._req_pages.pop(req_id, None)
        if pages is not None:
            for p in pages:
                self.release_page(p)


class HashPrefixCache:
    """Chained SHA-256 prefix cache keyed by `(parent_key, block_tokens, tenant_salt, pyvir_sha256)`.

    Untrusted tree structure, fail-safe by construction:
      - Root key folds `pyvir_sha256` + `tenant_salt`, preventing cross-tenant & cross-proof hits.
      - Returned page IDs are reference-counted in `PagedKVAllocator` and validated by verified kernels.
    """

    def __init__(self, allocator: PagedKVAllocator, pyvir_sha256: str) -> None:
        self.allocator = allocator
        self.pyvir_sha256 = pyvir_sha256
        self.block_size = allocator.block_size
        self._block_nbytes = self.block_size * 4
        self._block_packer = struct.Struct(f"<{self.block_size}i")
        self._cache: Dict[bytes, int] = {}
        self.lookups: int = 0
        self.hits: int = 0

    def _root_key(self, tenant_salt: str) -> bytes:
        h = hashlib.sha256()
        h.update(b"nytro-prefix-v1\0")
        h.update(self.pyvir_sha256.encode("utf-8"))
        h.update(b"\0")
        h.update(tenant_salt.encode("utf-8"))
        return h.digest()

    @staticmethod
    def _as_le_i32_bytes_view(tokens: Any) -> Optional[memoryview]:
        if isinstance(tokens, np.ndarray):
            if (
                tokens.ndim == 1
                and tokens.dtype == np.int32
                and tokens.flags.c_contiguous
                and (tokens.dtype.byteorder == "<" or (tokens.dtype.byteorder == "=" and _IS_LITTLE_ENDIAN))
            ):
                return memoryview(tokens).cast("B")
        elif isinstance(tokens, array.array):
            if tokens.typecode == "i" and tokens.itemsize == 4 and _IS_LITTLE_ENDIAN:
                return memoryview(tokens).cast("B")
        elif isinstance(tokens, memoryview) and tokens.c_contiguous:
            if tokens.format == "i" and tokens.itemsize == 4 and _IS_LITTLE_ENDIAN:
                return tokens.cast("B")
            if tokens.format == "B":
                return tokens
        return None

    def _chain_key(self, parent: bytes, block_tokens: Any) -> bytes:
        h = hashlib.sha256()
        h.update(parent)
        mv = self._as_le_i32_bytes_view(block_tokens)
        if mv is not None and mv.nbytes == self._block_nbytes:
            h.update(mv)
            return h.digest()
        h.update(self._block_packer.pack(*block_tokens))
        return h.digest()

    def match_prefix(self, tokens: Sequence[int], tenant_salt: str = "default") -> Tuple[List[int], int]:
        """Return `(retained_page_ids, matched_token_count)` (always leaves >= 1 tail token to recompute)."""
        self.lookups += 1
        bs = self.block_size
        bn = self._block_nbytes
        # Always keep at least the final prompt token uncached so logits are fresh
        max_full_blocks = max(0, (len(tokens) - 1) // bs)
        key = self._root_key(tenant_salt)
        mv = self._as_le_i32_bytes_view(tokens)
        matched_pages: List[int] = []
        for b in range(max_full_blocks):
            blk: Any = mv[b * bn : (b + 1) * bn] if mv is not None else tokens[b * bs : (b + 1) * bs]
            key = self._chain_key(key, blk)
            pid = self._cache.get(key)
            if pid is None:
                break
            self.allocator.retain_page(pid)
            matched_pages.append(pid)
        if matched_pages:
            self.hits += 1
        return matched_pages, len(matched_pages) * bs

    def insert_blocks(self, tokens: Sequence[int], pages: Sequence[int], tenant_salt: str = "default") -> int:
        bs = self.block_size
        bn = self._block_nbytes
        n_full = min(len(pages), len(tokens) // bs)
        key = self._root_key(tenant_salt)
        mv = self._as_le_i32_bytes_view(tokens)
        inserted = 0
        for b in range(n_full):
            blk: Any = mv[b * bn : (b + 1) * bn] if mv is not None else tokens[b * bs : (b + 1) * bs]
            key = self._chain_key(key, blk)
            if key not in self._cache:
                self.allocator.retain_page(pages[b])
                self._cache[key] = pages[b]
                inserted += 1
        return inserted

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups > 0 else 0.0

    def clear(self) -> None:
        for pid in self._cache.values():
            self.allocator.release_page(pid)
        self._cache.clear()


# =============================================================================
# 3. Lossless Speculative Rejection Sampler (Statistically Exact at T > 0)
# =============================================================================

def lossless_rejection_sample(
    draft_tokens: Sequence[int],
    p_draft: np.ndarray,
    p_target: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[List[int], int]:
    """Standard Leviathan et al. lossless speculative rejection sampler.

    `p_draft`: shape `[K, V]` draft probability distributions
    `p_target`: shape `[K + 1, V]` target probability distributions
    Returns `(accepted_and_bonus_tokens, num_draft_accepted)`.
    Guaranteed to sample identically to `p_target` at any `temperature > 0`!
    """
    k = len(draft_tokens)
    accepted: List[int] = []
    for i in range(k):
        tok = int(draft_tokens[i])
        pt = float(p_target[i, tok])
        pd = float(p_draft[i, tok])
        ratio = 1.0 if pd <= 0.0 else min(1.0, pt / pd)
        if float(rng.random()) < ratio:
            accepted.append(tok)
        else:
            # Sample residual distribution `norm(max(0, p_target[i] - p_draft[i]))`
            diff = np.maximum(0.0, p_target[i] - p_draft[i])
            s = float(np.sum(diff))
            probs = diff / s if s > 1e-12 else p_target[i]
            bonus = int(rng.choice(len(probs), p=probs))
            accepted.append(bonus)
            return accepted, i
    # All K draft tokens accepted -> sample bonus token from `p_target[K]`
    bonus = int(rng.choice(p_target.shape[1], p=p_target[k]))
    accepted.append(bonus)
    return accepted, k


# =============================================================================
# 4. Single-Owner Engine Thread (`ingest -> plan -> run -> commit`)
# =============================================================================

class ContinuousBatchEngine:
    """Single-owner continuous-batching engine thread (No-GIL safe, bounded queue)."""

    def __init__(
        self,
        step_fn: Callable[[List[Tuple[RequestState, ScheduledItem]]], Dict[int, int]],
        *,
        pyvir_sha256: str,
        backend_name: str = "metal",
        num_blocks: int = 512,
        block_size: int = 16,
        budgets: Optional[SchedulerBudgets] = None,
        queue_capacity: int = 128,
    ) -> None:
        self._step_fn = step_fn
        self.pyvir_sha256 = pyvir_sha256
        self.backend_name = backend_name
        self.budgets = budgets or SchedulerBudgets(block_size=block_size)
        self.allocator = PagedKVAllocator(num_blocks=num_blocks, block_size=block_size)
        self.prefix_cache = HashPrefixCache(self.allocator, pyvir_sha256=pyvir_sha256)
        self._inbox: "queue.Queue[Tuple[RequestState, threading.Event]]" = queue.Queue(maxsize=queue_capacity)
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._req_counter = 0
        self._counter_lock = threading.Lock()
        self._events: Dict[int, threading.Event] = {}

        # Live Prometheus telemetry
        self.ttft_samples: List[float] = []
        self.itl_samples: List[float] = []
        self.num_running_reqs: int = 0
        self.num_queue_reqs: int = 0
        self.total_steps: int = 0
        self.total_tokens_generated: int = 0
        self.spec_accept_lengths: List[int] = []

        self._thread = threading.Thread(target=self._loop, name="nytro-engine", daemon=True)
        self._thread.start()

    def submit(self, prompt_tokens: List[int], max_new_tokens: int = 16, tenant_salt: str = "default") -> RequestState:
        with self._counter_lock:
            self._req_counter += 1
            rid = self._req_counter
        req = RequestState(
            req_id=rid,
            prompt_tokens=list(prompt_tokens),
            max_new_tokens=max_new_tokens,
            tenant_salt=tenant_salt,
        )
        done_ev = threading.Event()
        self._inbox.put((req, done_ev), timeout=10.0)
        with self._cond:
            self._cond.notify()
        done_ev.wait(timeout=60.0)
        return req

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        running: List[RequestState] = []
        waiting: List[RequestState] = []
        req_by_id: Dict[int, RequestState] = {}
        last_tok_ts: Dict[int, float] = {}

        while not self._stop.is_set():
            # 1. Ingest newly arrived requests
            while True:
                try:
                    req, ev = self._inbox.get_nowait()
                except queue.Empty:
                    break
                # Prefix-cache match on admission
                cached_pages, matched_toks = self.prefix_cache.match_prefix(
                    req.prompt_tokens, tenant_salt=req.tenant_salt
                )
                req.pages = cached_pages
                req.computed_tokens = matched_toks
                req.prefix_cached_tokens = matched_toks
                waiting.append(req)
                req_by_id[req.req_id] = req
                self._events[req.req_id] = ev

            self.num_running_reqs = len(running)
            self.num_queue_reqs = len(waiting)
            if not running and not waiting:
                with self._cond:
                    if not self._stop.is_set() and self._inbox.empty():
                        self._cond.wait(timeout=0.05)
                continue

            # 2. Pure token-budget planning
            plan = plan_step(running, waiting, self.allocator.num_free, self.budgets)
            if not plan.items:
                with self._cond:
                    if not self._stop.is_set() and self._inbox.empty():
                        self._cond.wait(timeout=0.005)
                continue

            # 3. Allocate new pages & move admitted waiting requests to running
            batch_pairs: List[Tuple[RequestState, ScheduledItem]] = []
            for idx, item in enumerate(plan.items):
                req = req_by_id[item.req_id]
                if req in waiting:
                    waiting.remove(req)
                    running.append(req)
                if item.new_pages_needed > 0:
                    req.pages.extend(self.allocator.alloc_pages(item.new_pages_needed))
                self.allocator.bind_request_pages(idx % self.allocator.max_reqs, req.req_id, req.pages)
                batch_pairs.append((req, item))

            # 4. Run batched verified step
            out_tokens = self._step_fn(batch_pairs)
            self.total_steps += 1
            now = time.perf_counter()

            # 5. Commit progress, cache completed prefix blocks, & finish done requests
            for req, item in batch_pairs:
                req.computed_tokens += item.num_tokens
                if req.req_id in out_tokens:
                    tok = int(out_tokens[req.req_id])
                    req.generated_tokens.append(tok)
                    self.total_tokens_generated += 1
                    if req.first_token_ts is None:
                        req.first_token_ts = now
                        self.ttft_samples.append(now - req.arrival_ts)
                    else:
                        self.itl_samples.append(now - last_tok_ts.get(req.req_id, now))
                    last_tok_ts[req.req_id] = now

                if len(req.generated_tokens) >= req.max_new_tokens:
                    req.done = True
                    self.prefix_cache.insert_blocks(req.prompt_tokens, req.pages, tenant_salt=req.tenant_salt)
                    self.allocator.free_request(req.req_id)
                    running.remove(req)
                    req_by_id.pop(req.req_id, None)
                    ev = self._events.pop(req.req_id, None)
                    if ev is not None:
                        ev.set()


# =============================================================================
# 5. Live Metal GPU Continuous-Batching Adapter for `VerifiedLLaMA3Model`
# =============================================================================

class VerifiedModelBatchAdapter:
    """Connects `ContinuousBatchEngine` directly to a live `VerifiedLLaMA3Model` on Metal/C11.

    - Owns `max_batch_rows` isolated 16 KiB-aligned KV-cache slots (`metal_pin`-ready).
    - Runs prefill requests through verified `prefill_with_prefix_cache(...)` on their assigned slot.
    - Fuses ALL concurrent decoding requests in each step into ONE `model.decode_batch_step(...)`
      (`1` single `MTLCommandBuffer` commit sharing 4-bit weight reads across all `B` clients!).
    """

    def __init__(
        self,
        model: Any,
        *,
        max_batch_rows: int = 8,
        use_batch: bool = True,
        temperature: float = 0.0,
    ) -> None:
        import nytro

        self.model = model
        self.max_batch_rows = max(1, int(max_batch_rows))
        self.use_batch = use_batch
        self.temperature = float(temperature)
        cfg = model.cfg

        # Unified 16 KiB-aligned contiguous KV pools `[max_slots * n_kv_heads, max_seq_len, head_dim]`
        # backing both zero-copy per-slot views AND 1-dispatch batched Metal RoPE + FlashAttention-2!
        self.k_pools: List[np.ndarray] = []
        self.v_pools: List[np.ndarray] = []
        for _ in range(cfg.n_layers):
            kp = nytro.aligned_empty((self.max_batch_rows * cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), np.float32)
            vp = nytro.aligned_empty((self.max_batch_rows * cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), np.float32)
            kp.fill(0.0)
            vp.fill(0.0)
            self.k_pools.append(kp)
            self.v_pools.append(vp)

        self.slot_k_caches: List[List[np.ndarray]] = []
        self.slot_v_caches: List[List[np.ndarray]] = []
        for s in range(self.max_batch_rows):
            h0 = s * cfg.n_kv_heads
            h1 = (s + 1) * cfg.n_kv_heads
            self.slot_k_caches.append([self.k_pools[l][h0:h1] for l in range(cfg.n_layers)])
            self.slot_v_caches.append([self.v_pools[l][h0:h1] for l in range(cfg.n_layers)])
        # Point model's primary slot-0 caches into the unified pool so zero copies occur!
        model.k_caches = self.slot_k_caches[0]
        model.v_caches = self.slot_v_caches[0]

        self._slot_cached_tokens: List[List[int]] = [[] for _ in range(self.max_batch_rows)]
        self._free_slots: List[int] = list(range(self.max_batch_rows - 1, -1, -1))
        self._req_to_slot: Dict[int, int] = {}
        self.batched_decode_steps: int = 0
        self.batched_decode_tokens: int = 0
        self.prefix_reused_tokens: int = 0

    def pinnable_buffers(self, batch_sizes: Sequence[int] = (2, 4, 8)) -> List[np.ndarray]:
        """Collect unified KV pools, slot views & continuous-batching scratch buffers for `metal_pin`."""
        bufs: List[np.ndarray] = list(self.k_pools) + list(self.v_pools)
        for s in range(self.max_batch_rows):
            bufs.extend(self.slot_k_caches[s])
            bufs.extend(self.slot_v_caches[s])
        bufs.extend(self.model.pinnable_batch_buffers(batch_sizes=batch_sizes))
        return bufs

    def _acquire_slot(self, req_id: int) -> int:
        if req_id in self._req_to_slot:
            return self._req_to_slot[req_id]
        if not self._free_slots:
            raise RuntimeError("No free KV-cache slots available in VerifiedModelBatchAdapter")
        slot = self._free_slots.pop()
        self._req_to_slot[req_id] = slot
        return slot

    def _release_slot(self, req_id: int) -> None:
        slot = self._req_to_slot.pop(req_id, None)
        if slot is not None:
            self._free_slots.append(slot)

    def __call__(self, batch: List[Tuple[RequestState, ScheduledItem]]) -> Dict[int, int]:
        from nytro.llm.verified_llama import sample_next_token

        out_tokens: Dict[int, int] = {}
        decode_reqs: List[Tuple[RequestState, int, int, int]] = []

        for req, item in batch:
            slot = self._acquire_slot(req.req_id)
            if item.is_prefill:
                # Only emit first token once the full prompt has been prefilled
                end_pos = req.computed_tokens + item.num_tokens
                if end_pos >= len(req.prompt_tokens):
                    old_k, old_v, old_ct = self.model.k_caches, self.model.v_caches, self.model._cached_tokens
                    self.model.k_caches = self.slot_k_caches[slot]
                    self.model.v_caches = self.slot_v_caches[slot]
                    self.model._cached_tokens = self._slot_cached_tokens[slot]
                    try:
                        logits, reused, _ = self.model.prefill_with_prefix_cache(
                            req.prompt_tokens, use_batch=self.use_batch
                        )
                        self._slot_cached_tokens[slot] = list(self.model._cached_tokens)
                        self.prefix_reused_tokens += int(reused)
                    finally:
                        self.model.k_caches, self.model.v_caches, self.model._cached_tokens = old_k, old_v, old_ct
                    tok = sample_next_token(logits, temperature=self.temperature)
                    out_tokens[req.req_id] = tok
                    self._slot_cached_tokens[slot].append(tok)
                    if len(req.generated_tokens) + 1 >= req.max_new_tokens:
                        self._release_slot(req.req_id)
            else:
                last_tok = int(req.generated_tokens[-1]) if req.generated_tokens else int(req.prompt_tokens[-1])
                pos = len(req.prompt_tokens) + len(req.generated_tokens) - 1
                decode_reqs.append((req, slot, last_tok, pos))

        if decode_reqs:
            from nytro.llm.runtime_guards import verified_check_distinct_slots

            batch_items = [(slot, tok, pos) for (_r, slot, tok, pos) in decode_reqs]
            verified_check_distinct_slots([s for (s, _t, _p) in batch_items], self.max_batch_rows)
            logits_2d = self.model.decode_batch_step(
                batch_items,
                self.slot_k_caches,
                self.slot_v_caches,
                use_batch=self.use_batch,
                k_pools=self.k_pools,
                v_pools=self.v_pools,
            )
            self.batched_decode_steps += 1
            self.batched_decode_tokens += len(decode_reqs)
            for b_i, (req, slot, _tok, _pos) in enumerate(decode_reqs):
                next_tok = sample_next_token(logits_2d[b_i], temperature=self.temperature)
                out_tokens[req.req_id] = next_tok
                self._slot_cached_tokens[slot].append(next_tok)
                if len(req.generated_tokens) + 1 >= req.max_new_tokens:
                    self._release_slot(req.req_id)

        return out_tokens


class VerifiedPagedKVPool:
    """Live Paged-KV physical block pool executing reads & writes through TCB-verified kernels.

    Combines `PagedKVAllocator` (ref-counted physical pages) with `verified_paged_kv_write`
    (`paged_kv_write_f32`) and `verified_paged_attention_decode` (`paged_attention_decode_f32`).
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        n_kv_heads: int,
        head_dim: int,
        max_reqs: int = 16,
        max_blocks_per_req: int = 64,
    ) -> None:
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.allocator = PagedKVAllocator(self.num_blocks)
        self.k_pool = np.zeros((self.num_blocks, self.n_kv_heads * self.block_size, self.head_dim), dtype=np.float32)
        self.v_pool = np.zeros((self.num_blocks, self.n_kv_heads * self.block_size, self.head_dim), dtype=np.float32)
        self.block_table = np.zeros((max_reqs, max_blocks_per_req), dtype=np.int32)
        self._req_pages: Dict[int, List[int]] = {}

    def ensure_capacity(self, req_slot: int, pos: int) -> None:
        need_blocks = (int(pos) // self.block_size) + 1
        pages = self._req_pages.setdefault(int(req_slot), [])
        while len(pages) < need_blocks:
            blk = self.allocator.alloc_pages(1)[0]
            self.block_table[int(req_slot), len(pages)] = int(blk)
            pages.append(int(blk))

    def write_token(self, req_slot: int, pos: int, k_in: np.ndarray, v_in: np.ndarray) -> None:
        from nytro.llm.runtime_guards import verified_paged_kv_write

        self.ensure_capacity(req_slot, pos)
        verified_paged_kv_write(
            np.ascontiguousarray(k_in, dtype=np.float32),
            np.ascontiguousarray(v_in, dtype=np.float32),
            self.block_table,
            self.k_pool,
            self.v_pool,
            int(req_slot),
            int(pos),
            self.block_size,
        )

    def attention_decode(self, req_slot: int, seq_len: int, q: np.ndarray, kv_groups: int, scale: float) -> np.ndarray:
        from nytro.llm.runtime_guards import verified_paged_attention_decode

        q_c = np.ascontiguousarray(q, dtype=np.float32)
        out = np.zeros_like(q_c)
        verified_paged_attention_decode(
            q_c,
            self.k_pool,
            self.v_pool,
            self.block_table,
            out,
            int(req_slot),
            int(seq_len),
            self.block_size,
            int(kv_groups),
            float(scale),
        )
        return out

    def release_req(self, req_slot: int) -> None:
        pages = self._req_pages.pop(int(req_slot), [])
        for p in pages:
            self.allocator.release_page(p)



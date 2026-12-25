"""Institutional Hardware-Counter Real-Time Benchmark Harness (`nytro bench-rt`).

Compiles Nytro's formally verified HFT hot-path suite with `--hard-realtime
--emit-header-only --strict-fp`, audits the static archive for zero heap
allocations / zero lazy thread spawns, and benchmarks 5 HFT kernels across
up to 10M+ live ticks using serialized hardware cycle counters:
  - Linux / macOS x86_64: `rdtscp` (calibrated over 50 ms) + `mlockall` + `sched_setaffinity`
  - Linux / macOS ARM64:  `cntvct_el0` / `cntfrq_el0` (zero-syscall hardware timer)
  - Windows x64 MSVC:     `__rdtscp` + `SetThreadAffinityMask`

Exports institutional `min / p50 / p90 / p99 / p99.9 / p99.99 / max` latency
histograms (ns) + throughput (M ops/s, GB/s) to terminal, JSON, and CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


HFT_BENCH_SUITE_PY = """
from nytro import Slice, i64, requires, u8, verified, verified_struct


@verified_struct
class ItchAddOrder:
    valid: i64
    msg_type: i64
    stock_locate: i64
    timestamp_ns: i64
    order_ref: i64
    side: i64
    shares: i64
    price_ticks: i64


@verified_struct
class SbeMdEntry:
    valid: i64
    block_length: i64
    template_id: i64
    schema_id: i64
    security_id: i64
    price_mantissa: i64
    entry_size: i64
    update_action: i64


@verified_struct
class HftEngineState:
    best_bid: i64
    best_ask: i64
    bid_qty: i64
    ask_qty: i64
    cum_pv: i64
    cum_vol: i64
    msg_count: i64
    rejected_msgs: i64


@verified
def pretrade_check(price_ticks: i64, qty: i64, max_notional: i64) -> tuple[i64, i64]:
    requires(price_ticks >= 1)
    requires(price_ticks <= 10000000)
    requires(qty >= 1)
    requires(qty <= 100000)
    requires(max_notional >= 1)
    requires(max_notional <= 1000000000000)
    notional: i64 = price_ticks * qty
    allowed: i64 = 0
    if notional <= max_notional:
        allowed = 1
    return allowed, notional


@verified
def on_book_tick(state: HftEngineState, side: i64, price: i64, qty: i64) -> HftEngineState:
    requires(side >= 0)
    requires(side <= 1)
    requires(price >= 1)
    requires(price <= 10000000)
    requires(qty >= 1)
    requires(qty <= 100000)
    requires(state.best_bid >= 0)
    requires(state.best_bid <= 100000000)
    requires(state.best_ask >= 0)
    requires(state.best_ask <= 100000000)
    requires(state.bid_qty >= 0)
    requires(state.bid_qty <= 1000000000)
    requires(state.ask_qty >= 0)
    requires(state.ask_qty <= 1000000000)
    requires(state.cum_pv >= 0)
    requires(state.cum_pv <= 10000000000000000)
    requires(state.cum_vol >= 0)
    requires(state.cum_vol <= 1000000000000)
    requires(state.msg_count >= 0)
    requires(state.msg_count <= 1000000000)
    requires(state.rejected_msgs >= 0)
    requires(state.rejected_msgs <= 1000000000)

    nbid: i64 = state.best_bid
    nask: i64 = state.best_ask
    nbq: i64 = state.bid_qty
    naq: i64 = state.ask_qty
    if side == 0:
        nbid = price
        nbq = qty
    else:
        nask = price
        naq = qty
    pv_add: i64 = price * qty
    return HftEngineState(
        nbid, nask, nbq, naq,
        state.cum_pv + pv_add,
        state.cum_vol + qty,
        state.msg_count + 1,
        state.rejected_msgs,
    )


@verified
def decode_itch5_add_order(buf: Slice[u8], offset: i64) -> ItchAddOrder:
    requires(len(buf) >= 0)
    requires(len(buf) <= 10000000)
    requires(offset >= 0)
    requires(offset <= 10000000)
    n: i64 = len(buf)
    if offset + 36 > n:
        return ItchAddOrder(0, 0, 0, 0, 0, 0, 0, 0)
    mtype: i64 = i64(buf[offset])
    if mtype != 65 and mtype != 70:
        return ItchAddOrder(0, mtype, 0, 0, 0, 0, 0, 0)
    locate: i64 = (i64(buf[offset + 1]) << 8) | i64(buf[offset + 2])
    ts_hi: i64 = (i64(buf[offset + 5]) << 16) | (i64(buf[offset + 6]) << 8) | i64(buf[offset + 7])
    ts_lo: i64 = (i64(buf[offset + 8]) << 16) | (i64(buf[offset + 9]) << 8) | i64(buf[offset + 10])
    ts_ns: i64 = (ts_hi << 24) | ts_lo
    ref_hi: i64 = ((i64(buf[offset + 11]) & 127) << 24) | (i64(buf[offset + 12]) << 16) | (i64(buf[offset + 13]) << 8) | i64(buf[offset + 14])
    ref_lo: i64 = (i64(buf[offset + 15]) << 24) | (i64(buf[offset + 16]) << 16) | (i64(buf[offset + 17]) << 8) | i64(buf[offset + 18])
    order_ref: i64 = (ref_hi << 32) | ref_lo
    side_byte: i64 = i64(buf[offset + 19])
    side: i64 = -1
    if side_byte == 66:
        side = 0
    elif side_byte == 83:
        side = 1
    else:
        return ItchAddOrder(0, mtype, locate, ts_ns, order_ref, -1, 0, 0)
    shares: i64 = (i64(buf[offset + 20]) << 24) | (i64(buf[offset + 21]) << 16) | (i64(buf[offset + 22]) << 8) | i64(buf[offset + 23])
    price: i64 = (i64(buf[offset + 32]) << 24) | (i64(buf[offset + 33]) << 16) | (i64(buf[offset + 34]) << 8) | i64(buf[offset + 35])
    return ItchAddOrder(1, mtype, locate, ts_ns, order_ref, side, shares, price)


@verified
def decode_cme_sbe_md_entry(buf: Slice[u8], offset: i64) -> SbeMdEntry:
    requires(len(buf) >= 0)
    requires(len(buf) <= 10000000)
    requires(offset >= 0)
    requires(offset <= 10000000)
    n: i64 = len(buf)
    if offset + 32 > n:
        return SbeMdEntry(0, 0, 0, 0, 0, 0, 0, 0)
    block_len: i64 = i64(buf[offset]) | (i64(buf[offset + 1]) << 8)
    tmpl_id: i64 = i64(buf[offset + 2]) | (i64(buf[offset + 3]) << 8)
    schema_id: i64 = i64(buf[offset + 4]) | (i64(buf[offset + 5]) << 8)
    if block_len < 24 or tmpl_id <= 0:
        return SbeMdEntry(0, block_len, tmpl_id, schema_id, 0, 0, 0, 0)
    sec_id: i64 = i64(buf[offset + 12]) | (i64(buf[offset + 13]) << 8) | (i64(buf[offset + 14]) << 16) | (i64(buf[offset + 15]) << 24)
    px_lo: i64 = i64(buf[offset + 16]) | (i64(buf[offset + 17]) << 8) | (i64(buf[offset + 18]) << 16) | (i64(buf[offset + 19]) << 24)
    px_hi: i64 = i64(buf[offset + 20]) | (i64(buf[offset + 21]) << 8) | (i64(buf[offset + 22]) << 16) | ((i64(buf[offset + 23]) & 127) << 24)
    price_mantissa: i64 = (px_hi << 32) | px_lo
    entry_sz: i64 = i64(buf[offset + 24]) | (i64(buf[offset + 25]) << 8) | (i64(buf[offset + 26]) << 16) | (i64(buf[offset + 27]) << 24)
    action: i64 = i64(buf[offset + 28])
    if action > 2:
        return SbeMdEntry(0, block_len, tmpl_id, schema_id, sec_id, price_mantissa, entry_sz, action)
    return SbeMdEntry(1, block_len, tmpl_id, schema_id, sec_id, price_mantissa, entry_sz, action)


@verified
def on_itch5_packet_tick(state: HftEngineState, buf: Slice[u8], offset: i64) -> HftEngineState:
    requires(len(buf) >= 0)
    requires(len(buf) <= 10000000)
    requires(offset >= 0)
    requires(offset <= 10000000)
    requires(state.best_bid >= 0)
    requires(state.best_bid <= 100000000)
    requires(state.best_ask >= 0)
    requires(state.best_ask <= 100000000)
    requires(state.bid_qty >= 0)
    requires(state.bid_qty <= 1000000000)
    requires(state.ask_qty >= 0)
    requires(state.ask_qty <= 1000000000)
    requires(state.cum_pv >= 0)
    requires(state.cum_pv <= 10000000000000000)
    requires(state.cum_vol >= 0)
    requires(state.cum_vol <= 1000000000000)
    requires(state.msg_count >= 0)
    requires(state.msg_count <= 1000000000)
    requires(state.rejected_msgs >= 0)
    requires(state.rejected_msgs <= 1000000000)

    n: i64 = len(buf)
    if offset + 36 > n:
        return HftEngineState(
            state.best_bid, state.best_ask, state.bid_qty, state.ask_qty,
            state.cum_pv, state.cum_vol, state.msg_count, state.rejected_msgs + 1,
        )
    mtype: i64 = i64(buf[offset])
    side_byte: i64 = i64(buf[offset + 19])
    shares: i64 = (i64(buf[offset + 20]) << 24) | (i64(buf[offset + 21]) << 16) | (i64(buf[offset + 22]) << 8) | i64(buf[offset + 23])
    price: i64 = (i64(buf[offset + 32]) << 24) | (i64(buf[offset + 33]) << 16) | (i64(buf[offset + 34]) << 8) | i64(buf[offset + 35])
    if (
        (mtype == 65 or mtype == 70)
        and (side_byte == 66 or side_byte == 83)
        and shares >= 1 and shares <= 100000
        and price >= 1 and price <= 10000000
    ):
        nbid: i64 = state.best_bid
        nask: i64 = state.best_ask
        nbq: i64 = state.bid_qty
        naq: i64 = state.ask_qty
        if side_byte == 66:
            nbid = price
            nbq = shares
        else:
            nask = price
            naq = shares
        pv_add: i64 = price * shares
        return HftEngineState(
            nbid, nask, nbq, naq,
            state.cum_pv + pv_add, state.cum_vol + shares,
            state.msg_count + 1, state.rejected_msgs,
        )
    return HftEngineState(
        state.best_bid, state.best_ask, state.bid_qty, state.ask_qty,
        state.cum_pv, state.cum_vol, state.msg_count, state.rejected_msgs + 1,
    )
"""


CPP_HARNESS_TEMPLATE = r"""
#include "hft_bench_suite.h"
#include "hft_bench_suite_inline.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__linux__)
#  include <sched.h>
#  include <sys/mman.h>
#  include <unistd.h>
#elif defined(__APPLE__)
#  include <mach/mach_time.h>
#  include <pthread/qos.h>
#  include <sys/mman.h>
#elif defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <intrin.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(_MSC_VER)
#  include <x86intrin.h>
#endif

static inline void compiler_barrier() noexcept {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#else
    asm volatile("" ::: "memory");
#endif
}

static inline uint64_t hw_ticks_now() noexcept {
    compiler_barrier();
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned int aux = 0;
    uint64_t t = __rdtscp(&aux);
#elif defined(__x86_64__)
    unsigned int aux = 0;
    uint64_t t = __rdtscp(&aux);
#elif defined(__APPLE__)
    uint64_t t = mach_absolute_time();
#elif defined(__aarch64__)
    uint64_t t = 0;
    asm volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t) :: "memory");
#else
    uint64_t t = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()
        ).count()
    );
#endif
    compiler_barrier();
    return t;
}

static const char *hw_clock_name() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return "rdtscp";
#elif defined(__APPLE__)
    return "mach_cntvct_el0";
#elif defined(__aarch64__)
    return "cntvct_el0";
#else
    return "steady_clock";
#endif
}

static double calibrate_ns_per_tick() {
#if defined(__APPLE__) && !defined(__x86_64__)
    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);
    if (tb.denom > 0) return static_cast<double>(tb.numer) / static_cast<double>(tb.denom);
#elif defined(__aarch64__) && defined(__linux__)
    uint64_t freq = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    if (freq > 0) return 1e9 / static_cast<double>(freq);
#endif
    auto w0 = std::chrono::steady_clock::now();
    uint64_t t0 = hw_ticks_now();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    uint64_t t1 = hw_ticks_now();
    auto w1 = std::chrono::steady_clock::now();
    double elapsed_ns = std::chrono::duration<double, std::nano>(w1 - w0).count();
    uint64_t dt = (t1 > t0) ? (t1 - t0) : 1;
    return elapsed_ns / static_cast<double>(dt);
}

struct Stats {
    const char *name;
    size_t total_ops;
    size_t bytes_per_op;
    double min_ns;
    double p50_ns;
    double p90_ns;
    double p99_ns;
    double p999_ns;
    double p9999_ns;
    double max_ns;
    double mops;
    double gbs;
};

static double pct(const std::vector<double> &s, double p) {
    return s[static_cast<size_t>(p * static_cast<double>(s.size() - 1))];
}

static Stats compute_stats(
    const char *name,
    std::vector<double> &samples_ns,
    size_t total_ops,
    size_t bytes_per_op,
    double total_sec
) {
    std::sort(samples_ns.begin(), samples_ns.end());
    double mops = (static_cast<double>(total_ops) / std::max(total_sec, 1e-12)) / 1e6;
    double gbs = (static_cast<double>(total_ops) * static_cast<double>(bytes_per_op) / std::max(total_sec, 1e-12)) / 1e9;
    return Stats{
        name, total_ops, bytes_per_op,
        samples_ns.front(),
        pct(samples_ns, 0.50),
        pct(samples_ns, 0.90),
        pct(samples_ns, 0.99),
        pct(samples_ns, 0.999),
        pct(samples_ns, 0.9999),
        samples_ns.back(),
        mops, gbs
    };
}

int main() {
    namespace hb = nytro::hft_bench_suite;
    namespace inl = nytro::hft_bench_suite::inline_rt;
    assert(hb::hard_realtime() && hb::runtime_warmup() == NYTRO_OK);

    int mlock_ok = 0;
    int pinned_core = -1;
    int target_core = __PIN_CORE__;
#if defined(__linux__)
    if (mlockall(MCL_CURRENT | MCL_FUTURE) == 0) mlock_ok = 1;
    if (target_core >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(target_core, &set);
        if (sched_setaffinity(0, sizeof(set), &set) == 0) pinned_core = target_core;
    }
    struct sched_param sp{};
    sp.sched_priority = 50;
    (void)sched_setscheduler(0, SCHED_FIFO, &sp);
#elif defined(__APPLE__)
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    (void)target_core;
#elif defined(_WIN32)
    if (target_core >= 0 && target_core < 64) {
        if (SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR(1) << target_core)) != 0) pinned_core = target_core;
    }
#endif

    double ns_per_tick = calibrate_ns_per_tick();
    constexpr size_t TOTAL_TICKS = __TOTAL_TICKS__ULL;
    constexpr size_t BATCH = 64;
    const size_t NSAMP = std::max<size_t>(1000, (TOTAL_TICKS + BATCH - 1) / BATCH);
    const size_t ACTUAL_OPS = NSAMP * BATCH;

    // Build fixed-size `std::array<uint8_t, 36>` ITCH 5.0 ring & `std::array<uint8_t, 32>` CME SBE ring
    constexpr size_t RING = 1024;
    std::vector<std::array<uint8_t, 36>> itch_ring(RING);
    std::vector<std::array<uint8_t, 32>> sbe_ring(RING);
    const uint8_t base_itch[36] = {
        'A', 0x00, 0x2A, 0x00, 0x00,
        0x00, 0x1F, 0x1B, 0x4E, 0x20, 0x05,
        0x00, 0x00, 0x00, 0xE5, 0xF4, 0xC8, 0xF3, 0x94,
        'B', 0x00, 0x00, 0x01, 0xF4,
        'A', 'A', 'P', 'L', ' ', ' ', ' ', ' ',
        0x00, 0x1D, 0x5F, 0x48
    };
    const uint8_t base_sbe[32] = {
        24, 0, 46, 0, 1, 0, 9, 0,
        0, 0, 0, 0, 0xE3, 0xBF, 0, 0,
        0x00, 0x7A, 0x2B, 0x22, 0x7A, 0, 0, 0,
        120, 0, 0, 0, 0, 0, 0, 0
    };
    for (size_t i = 0; i < RING; i++) {
        std::memcpy(itch_ring[i].data(), base_itch, 36);
        itch_ring[i][19] = (i & 1) ? static_cast<uint8_t>('S') : static_cast<uint8_t>('B');
        uint32_t px = 1925000u + static_cast<uint32_t>(i & 127);
        itch_ring[i][32] = static_cast<uint8_t>((px >> 24) & 0xFFu);
        itch_ring[i][33] = static_cast<uint8_t>((px >> 16) & 0xFFu);
        itch_ring[i][34] = static_cast<uint8_t>((px >> 8) & 0xFFu);
        itch_ring[i][35] = static_cast<uint8_t>(px & 0xFFu);

        std::memcpy(sbe_ring[i].data(), base_sbe, 32);
        sbe_ring[i][12] = static_cast<uint8_t>(i & 0xFFu);
    }

    volatile int64_t sink = 0;
    std::vector<Stats> all_stats;

    // 1. inline_rt::pretrade_check
    {
        std::vector<double> samples;
        samples.reserve(NSAMP);
        std::tuple<int64_t, int64_t> out{0, 0};
        for (int w = 0; w < 2000; w++) assert(inl::pretrade_check(10000 + (w & 255), 200, 5000000, out) == NYTRO_OK);
        auto wt0 = std::chrono::steady_clock::now();
        int64_t acc = 0;
        for (size_t s = 0; s < NSAMP; s++) {
            uint64_t c0 = hw_ticks_now();
            for (size_t k = 0; k < BATCH; k++) {
                int64_t p = 10000 + static_cast<int64_t>((s + k) & 511);
                auto st = inl::pretrade_check(p, 200, 5000000, out);
                assert(st == NYTRO_OK);
                acc += std::get<1>(out);
            }
            uint64_t c1 = hw_ticks_now();
            uint64_t dc = (c1 >= c0) ? (c1 - c0) : 0;
            samples.push_back((static_cast<double>(dc) * ns_per_tick) / static_cast<double>(BATCH));
        }
        auto wt1 = std::chrono::steady_clock::now();
        sink += acc;
        all_stats.push_back(compute_stats("inline_rt::pretrade_check", samples, ACTUAL_OPS, 24, std::chrono::duration<double>(wt1 - wt0).count()));
    }

    // 2. inline_rt::on_book_tick_inplace
    {
        std::vector<double> samples;
        samples.reserve(NSAMP);
        hb::HftEngineState st{10000, 10010, 50, 50, 0, 0, 0, 0};
        for (int w = 0; w < 2000; w++) assert(inl::on_book_tick_inplace(st, w & 1, 10000 + (w & 63), 10 + (w & 31)) == NYTRO_OK);
        st = hb::HftEngineState{10000, 10010, 50, 50, 0, 0, 0, 0};
        auto wt0 = std::chrono::steady_clock::now();
        for (size_t s = 0; s < NSAMP; s++) {
            uint64_t c0 = hw_ticks_now();
            for (size_t k = 0; k < BATCH; k++) {
                size_t idx = s * BATCH + k;
                if (st.msg_count >= 500000000) st.msg_count = 0;
                if (st.cum_pv >= 5000000000000000LL) { st.cum_pv = 0; st.cum_vol = 0; }
                auto r = inl::on_book_tick_inplace(st, static_cast<int64_t>(idx & 1), 10000 + static_cast<int64_t>(idx & 127), 10 + static_cast<int64_t>(idx & 31));
                assert(r == NYTRO_OK);
            }
            uint64_t c1 = hw_ticks_now();
            uint64_t dc = (c1 >= c0) ? (c1 - c0) : 0;
            samples.push_back((static_cast<double>(dc) * ns_per_tick) / static_cast<double>(BATCH));
        }
        auto wt1 = std::chrono::steady_clock::now();
        sink += st.cum_pv;
        all_stats.push_back(compute_stats("inline_rt::on_book_tick_inplace", samples, ACTUAL_OPS, 64, std::chrono::duration<double>(wt1 - wt0).count()));
    }

    // 3. inline_rt::decode_itch5_add_order (fixed std::array<uint8_t, 36>!)
    {
        std::vector<double> samples;
        samples.reserve(NSAMP);
        hb::ItchAddOrder o{};
        for (size_t w = 0; w < 2000; w++) assert(inl::decode_itch5_add_order(itch_ring[w & (RING - 1)], 0, o) == NYTRO_OK);
        auto wt0 = std::chrono::steady_clock::now();
        int64_t acc = 0;
        for (size_t s = 0; s < NSAMP; s++) {
            uint64_t c0 = hw_ticks_now();
            for (size_t k = 0; k < BATCH; k++) {
                size_t idx = (s * BATCH + k) & (RING - 1);
                auto r = inl::decode_itch5_add_order(itch_ring[idx], 0, o);
                assert(r == NYTRO_OK);
                acc += o.price_ticks ^ o.shares ^ o.order_ref ^ o.timestamp_ns ^ o.stock_locate ^ o.side;
            }
            uint64_t c1 = hw_ticks_now();
            uint64_t dc = (c1 >= c0) ? (c1 - c0) : 0;
            samples.push_back((static_cast<double>(dc) * ns_per_tick) / static_cast<double>(BATCH));
        }
        auto wt1 = std::chrono::steady_clock::now();
        sink += acc;
        all_stats.push_back(compute_stats("inline_rt::decode_itch5_add_order[36B]", samples, ACTUAL_OPS, 36, std::chrono::duration<double>(wt1 - wt0).count()));
    }

    // 4. inline_rt::decode_cme_sbe_md_entry (fixed std::array<uint8_t, 32>!)
    {
        std::vector<double> samples;
        samples.reserve(NSAMP);
        hb::SbeMdEntry e{};
        for (size_t w = 0; w < 2000; w++) assert(inl::decode_cme_sbe_md_entry(sbe_ring[w & (RING - 1)], 0, e) == NYTRO_OK);
        auto wt0 = std::chrono::steady_clock::now();
        int64_t acc = 0;
        for (size_t s = 0; s < NSAMP; s++) {
            uint64_t c0 = hw_ticks_now();
            for (size_t k = 0; k < BATCH; k++) {
                size_t idx = (s * BATCH + k) & (RING - 1);
                auto r = inl::decode_cme_sbe_md_entry(sbe_ring[idx], 0, e);
                assert(r == NYTRO_OK);
                acc += e.security_id ^ e.price_mantissa ^ e.entry_size ^ e.template_id ^ e.block_length ^ e.update_action;
            }
            uint64_t c1 = hw_ticks_now();
            uint64_t dc = (c1 >= c0) ? (c1 - c0) : 0;
            samples.push_back((static_cast<double>(dc) * ns_per_tick) / static_cast<double>(BATCH));
        }
        auto wt1 = std::chrono::steady_clock::now();
        sink += acc;
        all_stats.push_back(compute_stats("inline_rt::decode_cme_sbe_md_entry[32B]", samples, ACTUAL_OPS, 32, std::chrono::duration<double>(wt1 - wt0).count()));
    }

    // 5. Full Wire-to-Book `inline_rt::on_itch5_packet_tick_inplace` (fixed std::array<uint8_t, 36>!)
    {
        std::vector<double> samples;
        samples.reserve(NSAMP);
        hb::HftEngineState eng{0, 0, 0, 0, 0, 0, 0, 0};
        for (size_t w = 0; w < 2000; w++) assert(inl::on_itch5_packet_tick_inplace(eng, itch_ring[w & (RING - 1)], 0) == NYTRO_OK);
        eng = hb::HftEngineState{0, 0, 0, 0, 0, 0, 0, 0};
        auto wt0 = std::chrono::steady_clock::now();
        for (size_t s = 0; s < NSAMP; s++) {
            uint64_t c0 = hw_ticks_now();
            for (size_t k = 0; k < BATCH; k++) {
                size_t idx = (s * BATCH + k) & (RING - 1);
                if (eng.msg_count >= 500000000) eng.msg_count = 0;
                if (eng.cum_pv >= 5000000000000000LL) { eng.cum_pv = 0; eng.cum_vol = 0; }
                auto r = inl::on_itch5_packet_tick_inplace(eng, itch_ring[idx], 0);
                assert(r == NYTRO_OK);
            }
            uint64_t c1 = hw_ticks_now();
            uint64_t dc = (c1 >= c0) ? (c1 - c0) : 0;
            samples.push_back((static_cast<double>(dc) * ns_per_tick) / static_cast<double>(BATCH));
        }
        auto wt1 = std::chrono::steady_clock::now();
        assert(eng.rejected_msgs == 0);
        sink += eng.cum_pv;
        all_stats.push_back(compute_stats("inline_rt::wire_to_book_itch5[36B]", samples, ACTUAL_OPS, 36, std::chrono::duration<double>(wt1 - wt0).count()));
    }

    std::printf("META clock=%s ns_per_tick=%.6f mlock_ok=%d pinned_core=%d sink=%lld\n",
                hw_clock_name(), ns_per_tick, mlock_ok, pinned_core, static_cast<long long>(sink));
    for (const auto &st : all_stats) {
        std::printf(
            "ROW name=%s ops=%zu bpo=%zu min=%.3f p50=%.3f p90=%.3f p99=%.3f p999=%.3f p9999=%.3f max=%.3f mops=%.2f gbs=%.2f\n",
            st.name, st.total_ops, st.bytes_per_op,
            st.min_ns, st.p50_ns, st.p90_ns, st.p99_ns, st.p999_ns, st.p9999_ns, st.max_ns,
            st.mops, st.gbs
        );
    }
    return 0;
}
"""


def _find_cxx() -> str:
    for cand in (os.environ.get("CXX"), "clang++", "g++", "c++"):
        if cand and shutil.which(cand):
            return cand
    return "c++"


def run_bench_rt(
    *,
    ticks: int = 1_000_000,
    pin_core: int = -1,
    out_json: Optional[Path] = None,
    out_csv: Optional[Path] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    from nytro.native_export import export_native_lib

    is_win = platform.system() == "Windows"
    cxx = _find_cxx()

    with tempfile.TemporaryDirectory(prefix="nytro_bench_rt_") as td:
        tmp = Path(td)
        src_py = tmp / "hft_bench_suite.py"
        src_py.write_text(HFT_BENCH_SUITE_PY, encoding="utf-8")
        dist = tmp / "dist"

        rep = export_native_lib(
            src_py,
            dist,
            strict_fp=True,
            hard_realtime=True,
            emit_header_only=True,
        )

        zero_malloc_audited = False
        if not is_win and shutil.which("nm"):
            nm_u = subprocess.run(["nm", "-u", str(rep.static_lib_path)], capture_output=True, text=True, check=True).stdout
            undef = {ln.strip().split()[-1].lstrip("_") for ln in nm_u.splitlines() if ln.strip()}
            for banned in ("malloc", "calloc", "realloc", "free", "pthread_create", "PyObject_"):
                if banned in undef:
                    raise RuntimeError(f"Hard-realtime archive audit failed: found `{banned}`")
            zero_malloc_audited = True

        cpp_src = tmp / "bench_rt.cpp"
        cpp_bin = tmp / ("bench_rt.exe" if is_win else "bench_rt")
        cpp_text = (
            CPP_HARNESS_TEMPLATE
            .replace("__TOTAL_TICKS__", str(int(max(64_000, ticks))))
            .replace("__PIN_CORE__", str(int(pin_core)))
        )
        cpp_src.write_text(cpp_text, encoding="utf-8")

        if is_win:
            cmd = ["cl.exe", "/nologo", "/std:c++20", "/EHsc", "/O2", "/MD", f"/I{dist}", str(cpp_src), str(rep.static_lib_path), f"/Fe{cpp_bin}"]
        else:
            cmd = [cxx, "-std=c++20", "-O3", f"-I{dist}", str(cpp_src), str(rep.static_lib_path), "-lm"]
            if platform.system() == "Linux":
                cmd.append("-lpthread")
            cmd.extend(["-o", str(cpp_bin)])

        cc_res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(tmp))
        if cc_res.returncode != 0:
            raise RuntimeError(f"bench-rt C++20 compile failed:\n{cc_res.stdout}\n{cc_res.stderr}")

        run_res = subprocess.run([str(cpp_bin)], capture_output=True, text=True)
        if run_res.returncode != 0:
            raise RuntimeError(f"bench-rt execution failed:\n{run_res.stdout}\n{run_res.stderr}")

        meta: Dict[str, Any] = {}
        rows: List[Dict[str, Any]] = []
        for ln in run_res.stdout.splitlines():
            if ln.startswith("META "):
                for tok in ln.split()[1:]:
                    k, v = tok.split("=", 1)
                    meta[k] = v
            elif ln.startswith("ROW "):
                kv = dict(tok.split("=", 1) for tok in ln.split()[1:])
                rows.append({
                    "kernel": kv["name"],
                    "ops": int(kv["ops"]),
                    "bytes_per_op": int(kv["bpo"]),
                    "min_ns": float(kv["min"]),
                    "p50_ns": float(kv["p50"]),
                    "p90_ns": float(kv["p90"]),
                    "p99_ns": float(kv["p99"]),
                    "p999_ns": float(kv["p999"]),
                    "p9999_ns": float(kv["p9999"]),
                    "max_ns": float(kv["max"]),
                    "throughput_mops": float(kv["mops"]),
                    "throughput_gbs": float(kv["gbs"]),
                })

        report: Dict[str, Any] = {
            "schema": "nytro.bench_rt.v1",
            "os": platform.system(),
            "arch": platform.machine(),
            "processor": platform.processor() or platform.machine(),
            "compiler": "msvc" if is_win else cxx,
            "clock_source": meta.get("clock", "unknown"),
            "ns_per_tick": float(meta.get("ns_per_tick", "1.0")),
            "mlockall_ok": meta.get("mlock_ok") == "1",
            "pinned_core": int(meta.get("pinned_core", "-1")),
            "hard_realtime": True,
            "strict_fp": True,
            "zero_malloc_audited": zero_malloc_audited,
            "obligations_verified": rep.obligations_verified,
            "pyvir_sha256": rep.pyvir_sha256,
            "benchmarks": rows,
        }

        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        if out_csv is not None:
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            fieldnames = [
                "kernel", "ops", "bytes_per_op",
                "min_ns", "p50_ns", "p90_ns", "p99_ns", "p999_ns", "p9999_ns", "max_ns",
                "throughput_mops", "throughput_gbs",
            ]
            with out_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fieldnames)
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)

        if not quiet:
            print(
                f"=== Nytro bench-rt ({report['os']} {report['arch']} | clock={report['clock_source']} | "
                f"mlockall={report['mlockall_ok']} | pinned_core={report['pinned_core']} | "
                f"zero_malloc={report['zero_malloc_audited']} | obligations={report['obligations_verified']}) ==="
            )
            print(
                f"{'Kernel':<42} {'p50(ns)':>8} {'p99(ns)':>8} {'p99.9':>8} {'p99.99':>8} {'Mops/s':>9} {'GB/s':>7}"
            )
            print("-" * 96)
            for r in rows:
                print(
                    f"{r['kernel']:<42} {r['p50_ns']:8.2f} {r['p99_ns']:8.2f} {r['p999_ns']:8.2f} "
                    f"{r['p9999_ns']:8.2f} {r['throughput_mops']:9.1f} {r['throughput_gbs']:7.2f}"
                )

        return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nytro bench-rt",
        description="Institutional hardware-counter HFT tail-latency benchmark harness (rdtscp / cntvct_el0)",
    )
    parser.add_argument("--ticks", type=int, default=1_000_000, help="Total ticks per kernel (default: 1,000,000)")
    parser.add_argument("--pin-core", type=int, default=-1, help="CPU core ID to pin thread on Linux/Windows (default: -1)")
    parser.add_argument("--out-json", type=str, default=None, help="Write full JSON proof sheet to path")
    parser.add_argument("--out-csv", type=str, default=None, help="Write latency/throughput CSV to path")
    parser.add_argument("--quiet", action="store_true", help="Suppress table output")
    args = parser.parse_args(argv)

    run_bench_rt(
        ticks=args.ticks,
        pin_core=args.pin_core,
        out_json=Path(args.out_json) if args.out_json else None,
        out_csv=Path(args.out_csv) if args.out_csv else None,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

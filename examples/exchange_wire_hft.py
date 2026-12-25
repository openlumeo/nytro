"""Verified Zero-Copy Exchange Wire Decoders & End-to-End HFT Tick Pipeline.

Implements formally verified, zero-copy, zero-allocation binary market-data
parsers and a stateful wire-to-book hot-loop transition in `@verified` Python,
compiled to `--hard-realtime` + `--emit-header-only` C11 / C++20 / Rust:

  1. `decode_itch5_add_order`: NASDAQ TotalView-ITCH 5.0 ('A'/'F') 36-byte
     big-endian Add Order decoder (0 OOB reads, 0 overflow, 0 heap allocs).
  2. `decode_cme_sbe_md_entry`: CME MDP 3.0 SBE little-endian 8-byte header +
     24-byte MDIncrementalRefreshBook entry decoder (32 bytes total).
  3. `scan_fix_order_fast`: SOH (0x01) delimited FIX 4.2/4.4 order tag scanner
     (`38=` qty, `44=` price ticks, `54=` side) with `decreases(...)` termination
     proved immune to hostile unclosed packets.
  4. `on_itch5_packet_tick`: Full stateful wire-to-book transition
     (`raw NIC bytes -> ITCH 5.0 decode -> L1 book + VWAP update`) compiling to
     a transactional C++20/Rust `on_itch5_packet_tick_inplace(state, pkt, 0)`.
"""

from nytro import (
    Slice,
    decreases,
    i64,
    invariant,
    requires,
    u8,
    verified,
    verified_struct,
)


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
class FixFastFrame:
    valid: i64
    order_qty: i64
    price_ticks: i64
    side: i64
    fields_parsed: i64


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
def decode_itch5_add_order(buf: Slice[u8], offset: i64) -> ItchAddOrder:
    """Zero-copy NASDAQ TotalView-ITCH 5.0 ('A' 36B / 'F' 40B) big-endian decoder."""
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

    # Stock locate: big-endian u16 at [offset+1 .. offset+3]
    locate: i64 = (i64(buf[offset + 1]) << 8) | i64(buf[offset + 2])

    # 48-bit big-endian nanosecond timestamp at [offset+5 .. offset+11]
    ts_hi: i64 = (
        (i64(buf[offset + 5]) << 16)
        | (i64(buf[offset + 6]) << 8)
        | i64(buf[offset + 7])
    )
    ts_lo: i64 = (
        (i64(buf[offset + 8]) << 16)
        | (i64(buf[offset + 9]) << 8)
        | i64(buf[offset + 10])
    )
    ts_ns: i64 = (ts_hi << 24) | ts_lo

    # Order reference number: big-endian 63-bit positive key at [offset+11 .. offset+19]
    ref_hi: i64 = (
        ((i64(buf[offset + 11]) & 127) << 24)
        | (i64(buf[offset + 12]) << 16)
        | (i64(buf[offset + 13]) << 8)
        | i64(buf[offset + 14])
    )
    ref_lo: i64 = (
        (i64(buf[offset + 15]) << 24)
        | (i64(buf[offset + 16]) << 16)
        | (i64(buf[offset + 17]) << 8)
        | i64(buf[offset + 18])
    )
    order_ref: i64 = (ref_hi << 32) | ref_lo

    # Buy/Sell indicator at offset+19 ('B' = 66 -> 0, 'S' = 83 -> 1)
    side_byte: i64 = i64(buf[offset + 19])
    side: i64 = -1
    if side_byte == 66:
        side = 0
    elif side_byte == 83:
        side = 1
    else:
        return ItchAddOrder(0, mtype, locate, ts_ns, order_ref, -1, 0, 0)

    # Shares: big-endian u32 at [offset+20 .. offset+24]
    shares: i64 = (
        (i64(buf[offset + 20]) << 24)
        | (i64(buf[offset + 21]) << 16)
        | (i64(buf[offset + 22]) << 8)
        | i64(buf[offset + 23])
    )

    # Price (fixed-point 1e-4 USD): big-endian u32 at [offset+32 .. offset+36]
    price: i64 = (
        (i64(buf[offset + 32]) << 24)
        | (i64(buf[offset + 33]) << 16)
        | (i64(buf[offset + 34]) << 8)
        | i64(buf[offset + 35])
    )

    return ItchAddOrder(1, mtype, locate, ts_ns, order_ref, side, shares, price)


@verified
def decode_cme_sbe_md_entry(buf: Slice[u8], offset: i64) -> SbeMdEntry:
    """Zero-copy CME MDP 3.0 SBE little-endian 8B header + 24B book entry decoder."""
    requires(len(buf) >= 0)
    requires(len(buf) <= 10000000)
    requires(offset >= 0)
    requires(offset <= 10000000)

    n: i64 = len(buf)
    if offset + 32 > n:
        return SbeMdEntry(0, 0, 0, 0, 0, 0, 0, 0)

    # 8-byte SBE Message Header (little-endian): blockLength, templateId, schemaId, version
    block_len: i64 = i64(buf[offset]) | (i64(buf[offset + 1]) << 8)
    tmpl_id: i64 = i64(buf[offset + 2]) | (i64(buf[offset + 3]) << 8)
    schema_id: i64 = i64(buf[offset + 4]) | (i64(buf[offset + 5]) << 8)
    if block_len < 24 or tmpl_id <= 0:
        return SbeMdEntry(0, block_len, tmpl_id, schema_id, 0, 0, 0, 0)

    # SecurityID (u32/i32 LE at offset+12..16)
    sec_id: i64 = (
        i64(buf[offset + 12])
        | (i64(buf[offset + 13]) << 8)
        | (i64(buf[offset + 14]) << 16)
        | (i64(buf[offset + 15]) << 24)
    )

    # MDEntryPx mantissa (63-bit LE unsigned-safe mantissa at offset+16..24)
    px_lo: i64 = (
        i64(buf[offset + 16])
        | (i64(buf[offset + 17]) << 8)
        | (i64(buf[offset + 18]) << 16)
        | (i64(buf[offset + 19]) << 24)
    )
    px_hi: i64 = (
        i64(buf[offset + 20])
        | (i64(buf[offset + 21]) << 8)
        | (i64(buf[offset + 22]) << 16)
        | ((i64(buf[offset + 23]) & 127) << 24)
    )
    price_mantissa: i64 = (px_hi << 32) | px_lo

    # MDEntrySize (u32 LE at offset+24..28)
    entry_sz: i64 = (
        i64(buf[offset + 24])
        | (i64(buf[offset + 25]) << 8)
        | (i64(buf[offset + 26]) << 16)
        | (i64(buf[offset + 27]) << 24)
    )

    # MDUpdateAction (u8 at offset+28: 0=New, 1=Change, 2=Delete)
    action: i64 = i64(buf[offset + 28])
    if action > 2:
        return SbeMdEntry(0, block_len, tmpl_id, schema_id, sec_id, price_mantissa, entry_sz, action)

    return SbeMdEntry(1, block_len, tmpl_id, schema_id, sec_id, price_mantissa, entry_sz, action)


@verified
def scan_fix_order_fast(buf: Slice[u8]) -> FixFastFrame:
    """Single-pass, zero-copy, termination-proved FIX 4.2/4.4 SOH (0x01) scanner (`38=`, `44=`, `54=`)."""
    requires(len(buf) >= 0)
    requires(len(buf) <= 65536)

    n: i64 = len(buf)
    pos: i64 = 0
    mode: i64 = 0  # 0 = reading tag, 1 = reading value
    tag: i64 = 0
    tag_ok: i64 = 1
    val: i64 = 0
    val_digits: i64 = 0
    qty: i64 = 0
    price: i64 = 0
    side: i64 = -1
    fields: i64 = 0

    while pos < n:
        invariant(pos >= 0)
        invariant(pos <= n)
        invariant(tag >= 0)
        invariant(tag <= 1000000)
        invariant(val >= 0)
        invariant(val <= 1000000000000)
        invariant(val_digits >= 0)
        invariant(val_digits <= pos)
        invariant(fields >= 0)
        invariant(fields <= pos)
        invariant(qty >= 0)
        invariant(qty <= 1000000000000)
        invariant(price >= 0)
        invariant(price <= 1000000000000)
        decreases(n - pos)

        b: i64 = i64(buf[pos])
        pos += 1
        if mode == 0:
            if b == 61:  # '='
                mode = 1
                val = 0
                val_digits = 0
            elif b == 1:  # SOH before '=' -> reset malformed field
                tag = 0
                tag_ok = 1
            elif b >= 48 and b <= 57 and tag < 100000:
                tag = tag * 10 + (b - 48)
            else:
                tag_ok = 0
        else:
            if b == 1:  # SOH -> commit parsed field
                if tag_ok == 1 and val_digits > 0:
                    fields += 1
                    if tag == 38:
                        qty = val
                    elif tag == 44:
                        price = val
                    elif tag == 54:
                        if val == 1:
                            side = 0
                        elif val == 2:
                            side = 1
                mode = 0
                tag = 0
                tag_ok = 1
                val = 0
                val_digits = 0
            elif b >= 48 and b <= 57 and val < 100000000000:
                val = val * 10 + (b - 48)
                val_digits += 1

    ok: i64 = 0
    if qty > 0 and price > 0 and (side == 0 or side == 1):
        ok = 1
    return FixFastFrame(ok, qty, price, side, fields)


@verified
def on_itch5_packet_tick(state: HftEngineState, buf: Slice[u8], offset: i64) -> HftEngineState:
    """Full end-to-end verified wire-to-book transition: raw ITCH 5.0 bytes -> L1 book + VWAP."""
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
            state.best_bid,
            state.best_ask,
            state.bid_qty,
            state.ask_qty,
            state.cum_pv,
            state.cum_vol,
            state.msg_count,
            state.rejected_msgs + 1,
        )

    mtype: i64 = i64(buf[offset])
    side_byte: i64 = i64(buf[offset + 19])
    shares: i64 = (
        (i64(buf[offset + 20]) << 24)
        | (i64(buf[offset + 21]) << 16)
        | (i64(buf[offset + 22]) << 8)
        | i64(buf[offset + 23])
    )
    price: i64 = (
        (i64(buf[offset + 32]) << 24)
        | (i64(buf[offset + 33]) << 16)
        | (i64(buf[offset + 34]) << 8)
        | i64(buf[offset + 35])
    )

    # Sanity-gate hostile / corrupted wire values before touching live book state
    if (
        (mtype == 65 or mtype == 70)
        and (side_byte == 66 or side_byte == 83)
        and shares >= 1
        and shares <= 100000
        and price >= 1
        and price <= 10000000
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
            nbid,
            nask,
            nbq,
            naq,
            state.cum_pv + pv_add,
            state.cum_vol + shares,
            state.msg_count + 1,
            state.rejected_msgs,
        )

    return HftEngineState(
        state.best_bid,
        state.best_ask,
        state.bid_qty,
        state.ask_qty,
        state.cum_pv,
        state.cum_vol,
        state.msg_count,
        state.rejected_msgs + 1,
    )

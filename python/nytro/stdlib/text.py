"""Pre-verified Text Processing & Stemming kernels (`nytro.stdlib.text`).

Zero-dependency verified English Snowball (Porter2) stemmer operating on ASCII
byte buffers (`Slice[u8]` / `MutSlice[u8]`) with zero heap allocations inside
the C11 kernel:
  - `get_porter2_batch_u8()` — table-driven verified batch stemmer covering
    `R1`/`R2`, `y`-marking, Steps `1a`, `1b`, `1c`, `2`, `3`, `4`, and `5`
    in a single native call.
  - `stem_english(word: str) -> str` — single-word convenience wrapper.
  - `stem_english_batch(words: Sequence[str]) -> list[str]` — fast batch API.

Matches `snowballstemmer==3.2.1` (`english` / Porter2) for lowercase ASCII
`[a-z0-9]+` tokens (including `exception1` / `exception2`, `li`-endings,
`ogi` after `l`, `ative` in `R2`, and `ion` after `s`/`t`).

`has_supplementary()` is a host-Python Unicode predicate, not a verified kernel.
"""

from __future__ import annotations

import re
from array import array
from functools import lru_cache
from typing import Any, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

from nytro import (
    LocalArray,
    MutSlice,
    Slice,
    Tuple as NytroTuple,
    ensures,
    f64,
    i32,
    i64,
    local_array,
    prange,
    requires,
    u8,
    verified,
)

# Exact Porter2 exception1 table (Snowball v3.x: `skis` pruned in 3.0.0)
_EXCEPTIONS_EXACT: dict[str, str] = {
    "skies": "sky",
    "dying": "die",
    "lying": "lie",
    "tying": "tie",
    "idly": "idl",
    "gently": "gentl",
    "ugly": "ugli",
    "early": "earli",
    "only": "onli",
    "singly": "singl",
    "sky": "sky",
    "news": "news",
    "howe": "howe",
    "atlas": "atlas",
    "cosmos": "cosmos",
    "bias": "bias",
    "andes": "andes",
}

# Table-driven Porter2 suffix rules: (suffix, replacement, flag)
# flag: 0 = in R1, 1 = in R2, 2 = in R1 + preceded by 'l' (ogi),
#       3 = in R1 + preceded by valid li-ending (cdeghkmnrt),
#       4 = in R2 + preceded by 's' or 't' (ion).
_STEP2_RULES: tuple[tuple[str, str, int], ...] = (
    ("ational", "ate", 0),
    ("fulness", "ful", 0),
    ("iveness", "ive", 0),
    ("ization", "ize", 0),
    ("ousness", "ous", 0),
    ("biliti", "ble", 0),
    ("lessli", "less", 0),
    ("tional", "tion", 0),
    ("alism", "al", 0),
    ("aliti", "al", 0),
    ("ation", "ate", 0),
    ("entli", "ent", 0),
    ("fulli", "ful", 0),
    ("iviti", "ive", 0),
    ("ousli", "ous", 0),
    ("abli", "able", 0),
    ("alli", "al", 0),
    ("anci", "ance", 0),
    ("ator", "ate", 0),
    ("enci", "ence", 0),
    ("izer", "ize", 0),
    ("bli", "ble", 0),
    ("ogi", "og", 2),
    ("li", "", 3),
)

_STEP3_RULES: tuple[tuple[str, str, int], ...] = (
    ("ational", "ate", 0),
    ("tional", "tion", 0),
    ("alize", "al", 0),
    ("ative", "", 1),
    ("icate", "ic", 0),
    ("iciti", "ic", 0),
    ("ical", "ic", 0),
    ("ness", "", 0),
    ("ful", "", 0),
)

_STEP4_RULES: tuple[tuple[str, str, int], ...] = (
    ("ement", "", 1),
    ("ance", "", 1),
    ("ence", "", 1),
    ("able", "", 1),
    ("ible", "", 1),
    ("ment", "", 1),
    ("ant", "", 1),
    ("ent", "", 1),
    ("ism", "", 1),
    ("ate", "", 1),
    ("iti", "", 1),
    ("ous", "", 1),
    ("ive", "", 1),
    ("ize", "", 1),
    ("ion", "", 4),
    ("al", "", 1),
    ("er", "", 1),
    ("ic", "", 1),
)


def _pack_rules(rules: tuple[tuple[str, str, int], ...]):
    p_bytes = bytearray()
    p_off: list[int] = []
    p_len: list[int] = []
    r_bytes = bytearray()
    r_off: list[int] = []
    r_len: list[int] = []
    flags: list[int] = []
    for pat, rep, fl in rules:
        pb = pat.encode("ascii")
        rb = rep.encode("ascii")
        p_off.append(len(p_bytes))
        p_len.append(len(pb))
        p_bytes.extend(pb)
        r_off.append(len(r_bytes))
        r_len.append(len(rb))
        r_bytes.extend(rb)
        flags.append(fl)
    if np is not None:
        return (
            np.frombuffer(bytes(p_bytes), dtype=np.uint8),
            np.array(p_off, dtype=np.int64),
            np.array(p_len, dtype=np.int64),
            np.frombuffer(bytes(r_bytes), dtype=np.uint8),
            np.array(r_off, dtype=np.int64),
            np.array(r_len, dtype=np.int64),
            np.array(flags, dtype=np.int64),
        )
    return (
        bytearray(p_bytes),
        array("q", p_off),
        array("q", p_len),
        bytearray(r_bytes),
        array("q", r_off),
        array("q", r_len),
        array("q", flags),
    )


def _pack_all_rules():
    """Pack Steps 2, 3, and 4 into one contiguous rule table with step boundaries."""
    all_rules = _STEP2_RULES + _STEP3_RULES + _STEP4_RULES
    s2_end = len(_STEP2_RULES)
    s3_end = s2_end + len(_STEP3_RULES)
    s4_end = s3_end + len(_STEP4_RULES)
    return (*_pack_rules(all_rules), s2_end, s3_end, s4_end)


_PACKED_RULES = _pack_all_rules()

# Search the original PEP 393 string directly; the regex engine handles its
# internal representation without an intermediate UTF-8 encoding or copy.
_SUPPLEMENTARY_RE = re.compile(r"[\U00010000-\U0010FFFF]")
_SUPPLEMENTARY_PREFIX = 256
_SUPPLEMENTARY_SHORT = 1024
_SUPPLEMENTARY_CHUNK = 65536


def has_supplementary(text: str) -> bool:
    """Return whether iteration over ``text`` yields a code point above U+FFFF.

    Exact strings use regex for short inputs and bounded strict UTF-16 checks
    for longer ones. String subclasses retain their Python ``__iter__``
    behavior. Lone or adjacent surrogate code points do not count as
    supplementary characters.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if type(text) is not str:
        return any(ord(char) > 0xFFFF for char in text)
    if text.isascii():
        return False
    if text and ord(text[0]) > 0xFFFF:
        return True
    text_len = len(text)
    if text_len <= _SUPPLEMENTARY_SHORT:
        return _SUPPLEMENTARY_RE.search(text) is not None
    if _SUPPLEMENTARY_RE.search(text, 0, _SUPPLEMENTARY_PREFIX) is not None:
        return True

    return _has_supplementary_tail(text, _SUPPLEMENTARY_PREFIX)


def _has_supplementary_tail(text: str, start: int) -> bool:
    """Check an exact string tail with bounded strict UTF-16 conversions."""
    text_len = len(text)
    # UTF-16 uses two bytes per BMP code point and four per supplementary one.
    # Strict encoding rejects explicit surrogates; regex then checks the tail.
    block = 1024
    while start < text_len:
        end = min(start + block, text_len)
        chunk = text[start:end]
        try:
            if not chunk.isascii() and len(chunk.encode("utf-16-le")) > 2 * len(chunk):
                return True
        except UnicodeEncodeError:
            return _SUPPLEMENTARY_RE.search(text, start) is not None
        start = end
        block = min(block * 4, _SUPPLEMENTARY_CHUNK)
    return False


def has_supplementary_or(text: str, forbidden: str) -> bool:
    """Return whether ``text`` contains ``forbidden`` or a supplementary code point.

    ``forbidden`` must be exactly one character (an exact ``str``). String
    subclasses retain the ordinary containment-then-iteration behavior. Exact
    strings check a short supplementary prefix before searching for the
    forbidden character, then use bounded checks for the remaining tail.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if type(forbidden) is not str:
        raise TypeError("forbidden must be an exact str")
    if len(forbidden) != 1:
        raise ValueError("forbidden must contain exactly one character")
    if type(text) is not str:
        return forbidden in text or any(ord(char) > 0xFFFF for char in text)

    if text.isascii():
        return forbidden in text
    if text and ord(text[0]) > 0xFFFF:
        return True
    if text and text[0] == forbidden:
        return True
    text_len = len(text)
    prefix_end = min(text_len, _SUPPLEMENTARY_PREFIX)
    if _SUPPLEMENTARY_RE.search(text, 0, prefix_end) is not None:
        return True
    if text.find(forbidden, 1) >= 0:
        return True
    return _has_supplementary_tail(text, prefix_end)


@lru_cache(maxsize=1)
def get_porter2_batch_u8() -> Any:
    """Verified batch English Porter2 (Snowball) stemmer over packed ASCII bytes.

    Each word ``w`` occupies ``buf[offsets[w] : offsets[w] + lengths[w]]`` and is
    stemmed **in place** in ``buf`` (Porter2 never lengthens a word), writing
    the resulting stem length into ``out_lengths[w]``. Covers Regions `R1`/`R2`,
    `y`-consonant marking, post-Step-1a `exception2`, and Steps `1a`, `1b`,
    `1c`, `2`, `3`, `4`, and `5`.
    """

    @verified
    def stdlib_porter2_batch_u8(
        buf: MutSlice[u8],
        offsets: Slice[i64],
        lengths: Slice[i64],
        out_lengths: MutSlice[i64],
        p_bytes: Slice[u8],
        p_off: Slice[i64],
        p_len: Slice[i64],
        r_bytes: Slice[u8],
        r_off: Slice[i64],
        r_len: Slice[i64],
        r_flag: Slice[i64],
        s2_end: i64,
        s3_end: i64,
        s4_end: i64,
    ) -> i64:
        requires(len(buf) >= 1)
        requires(len(buf) <= 50000000)
        requires(len(offsets) >= 1)
        requires(len(offsets) <= 2000000)
        requires(len(lengths) == len(offsets))
        requires(len(out_lengths) == len(offsets))
        requires(len(p_bytes) >= 1)
        requires(len(p_bytes) <= 4096)
        requires(len(p_off) >= 1)
        requires(len(p_off) <= 256)
        requires(len(p_len) == len(p_off))
        requires(len(r_bytes) >= 1)
        requires(len(r_bytes) <= 4096)
        requires(len(r_off) == len(p_off))
        requires(len(r_len) == len(p_off))
        requires(len(r_flag) == len(p_off))
        requires(s2_end >= 0)
        requires(s3_end >= s2_end)
        requires(s4_end >= s3_end)
        requires(s4_end <= len(p_off))
        ensures(result >= 0)
        n_words: i64 = len(offsets)
        buf_cap: i64 = len(buf)
        pb_cap: i64 = len(p_bytes)
        rb_cap: i64 = len(r_bytes)
        for wi in range(0, n_words):
            off: i64 = offsets[wi]
            ln: i64 = lengths[wi]
            if off < 0:
                off = 0
            if ln < 0:
                ln = 0
            if ln > 256:
                ln = 256
            if off >= buf_cap:
                out_lengths[wi] = 0
            elif ln <= 2 or off + ln > buf_cap:
                if off + ln > buf_cap:
                    ln = buf_cap - off
                out_lengths[wi] = ln
            else:
                # 1. Mark initial 'y' and 'y' after vowel as consonant 'Y' (89)
                if buf[off] == u8(121):
                    buf[off] = u8(89)
                for k in range(1, ln):
                    p_idx: i64 = off + k
                    if p_idx >= 1 and p_idx < buf_cap:
                        prev_c: u8 = buf[p_idx - 1]
                        if buf[p_idx] == u8(121):
                            if (
                                prev_c == u8(97)
                                or prev_c == u8(101)
                                or prev_c == u8(105)
                                or prev_c == u8(111)
                                or prev_c == u8(117)
                                or prev_c == u8(121)
                            ):
                                buf[p_idx] = u8(89)

                # 2. Compute regions R1 and R2
                r1: i64 = ln
                matched_prefix: i64 = 0
                if ln >= 5:
                    if (
                        buf[off] == u8(103)
                        and buf[off + 1] == u8(101)
                        and buf[off + 2] == u8(110)
                        and buf[off + 3] == u8(101)
                        and buf[off + 4] == u8(114)
                    ):
                        r1 = 5
                        matched_prefix = 1
                    elif (
                        buf[off] == u8(97)
                        and buf[off + 1] == u8(114)
                        and buf[off + 2] == u8(115)
                        and buf[off + 3] == u8(101)
                        and buf[off + 4] == u8(110)
                    ):
                        r1 = 5
                        matched_prefix = 1
                if matched_prefix == 0 and ln >= 6:
                    if (
                        buf[off] == u8(99)
                        and buf[off + 1] == u8(111)
                        and buf[off + 2] == u8(109)
                        and buf[off + 3] == u8(109)
                        and buf[off + 4] == u8(117)
                        and buf[off + 5] == u8(110)
                    ):
                        r1 = 6
                        matched_prefix = 1
                if matched_prefix == 0:
                    seen_v: i64 = 0
                    found_r1: i64 = 0
                    for k in range(0, ln):
                        rk1: i64 = off + k
                        if found_r1 == 0 and rk1 >= 0 and rk1 < buf_cap:
                            ch: u8 = buf[rk1]
                            is_v: i64 = 0
                            if (
                                ch == u8(97)
                                or ch == u8(101)
                                or ch == u8(105)
                                or ch == u8(111)
                                or ch == u8(117)
                                or ch == u8(121)
                            ):
                                is_v = 1
                            if seen_v == 1 and is_v == 0:
                                r1 = k + 1
                                found_r1 = 1
                            elif is_v == 1:
                                seen_v = 1

                r2: i64 = ln
                seen_v2: i64 = 0
                found_r2: i64 = 0
                for k in range(r1, ln):
                    rk2: i64 = off + k
                    if found_r2 == 0 and k >= 0 and rk2 >= 0 and rk2 < buf_cap:
                        ch2: u8 = buf[rk2]
                        is_v2: i64 = 0
                        if (
                            ch2 == u8(97)
                            or ch2 == u8(101)
                            or ch2 == u8(105)
                            or ch2 == u8(111)
                            or ch2 == u8(117)
                            or ch2 == u8(121)
                        ):
                            is_v2 = 1
                        if seen_v2 == 1 and is_v2 == 0:
                            r2 = k + 1
                            found_r2 = 1
                        elif is_v2 == 1:
                            seen_v2 = 1

                # 3. Step 1a: sses->ss, ied/ies->i or ie, us/ss keep, s delete
                wlen: i64 = ln
                if wlen >= 4 and off + wlen - 4 >= 0 and off + wlen <= buf_cap:
                    if (
                        buf[off + wlen - 4] == u8(115)
                        and buf[off + wlen - 3] == u8(115)
                        and buf[off + wlen - 2] == u8(101)
                        and buf[off + wlen - 1] == u8(115)
                    ):
                        wlen = wlen - 2
                if wlen == ln and wlen >= 3 and off + wlen - 3 >= 0 and off + wlen <= buf_cap:
                    c_m3: u8 = buf[off + wlen - 3]
                    c_m2: u8 = buf[off + wlen - 2]
                    c_m1: u8 = buf[off + wlen - 1]
                    if c_m3 == u8(105) and c_m2 == u8(101) and (c_m1 == u8(100) or c_m1 == u8(115)):
                        if wlen > 4:
                            wlen = wlen - 2
                        else:
                            wlen = wlen - 1
                if wlen == ln and wlen >= 2 and off + wlen - 2 >= 0 and off + wlen <= buf_cap:
                    c_a: u8 = buf[off + wlen - 2]
                    c_b: u8 = buf[off + wlen - 1]
                    if c_b == u8(115) and c_a != u8(115) and c_a != u8(117):
                        has_v: i64 = 0
                        end_scan: i64 = wlen - 2
                        for k in range(0, end_scan):
                            sk1: i64 = off + k
                            if sk1 >= 0 and sk1 < buf_cap:
                                ck: u8 = buf[sk1]
                                if (
                                    ck == u8(97)
                                    or ck == u8(101)
                                    or ck == u8(105)
                                    or ck == u8(111)
                                    or ck == u8(117)
                                    or ck == u8(121)
                                ):
                                    has_v = 1
                        if has_v == 1:
                            wlen = wlen - 1

                # 3b. Exception2 check AFTER Step 1a (e.g. innings -> inning, proceeds -> proceed)
                is_exc2: i64 = 0
                if wlen == 6 and off + 6 <= buf_cap:
                    c0e: u8 = buf[off]
                    c1e: u8 = buf[off + 1]
                    c2e: u8 = buf[off + 2]
                    c3e: u8 = buf[off + 3]
                    c4e: u8 = buf[off + 4]
                    c5e: u8 = buf[off + 5]
                    if c0e == u8(105) and c1e == u8(110) and c2e == u8(110) and c3e == u8(105) and c4e == u8(110) and c5e == u8(103):
                        is_exc2 = 1
                    elif c0e == u8(111) and c1e == u8(117) and c2e == u8(116) and c3e == u8(105) and c4e == u8(110) and c5e == u8(103):
                        is_exc2 = 1
                    elif c0e == u8(101) and c1e == u8(120) and c2e == u8(99) and c3e == u8(101) and c4e == u8(101) and c5e == u8(100):
                        is_exc2 = 1
                elif wlen == 7 and off + 7 <= buf_cap:
                    d0e: u8 = buf[off]
                    d1e: u8 = buf[off + 1]
                    d2e: u8 = buf[off + 2]
                    d3e: u8 = buf[off + 3]
                    d4e: u8 = buf[off + 4]
                    d5e: u8 = buf[off + 5]
                    d6e: u8 = buf[off + 6]
                    if d0e == u8(99) and d1e == u8(97) and d2e == u8(110) and d3e == u8(110) and d4e == u8(105) and d5e == u8(110) and d6e == u8(103):
                        is_exc2 = 1
                    elif d0e == u8(104) and d1e == u8(101) and d2e == u8(114) and d3e == u8(114) and d4e == u8(105) and d5e == u8(110) and d6e == u8(103):
                        is_exc2 = 1
                    elif d0e == u8(101) and d1e == u8(97) and d2e == u8(114) and d3e == u8(114) and d4e == u8(105) and d5e == u8(110) and d6e == u8(103):
                        is_exc2 = 1
                    elif d0e == u8(112) and d1e == u8(114) and d2e == u8(111) and d3e == u8(99) and d4e == u8(101) and d5e == u8(101) and d6e == u8(100):
                        is_exc2 = 1
                    elif d0e == u8(115) and d1e == u8(117) and d2e == u8(99) and d3e == u8(99) and d4e == u8(101) and d5e == u8(101) and d6e == u8(100):
                        is_exc2 = 1

                # 4. Step 1b: eed/eedly (if in R1 -> ee), ed/edly/ing/ingly
                s1b_done: i64 = is_exc2
                if is_exc2 == 0 and wlen >= 5 and off + wlen - 5 >= 0 and off + wlen <= buf_cap:
                    if (
                        buf[off + wlen - 5] == u8(101)
                        and buf[off + wlen - 4] == u8(101)
                        and buf[off + wlen - 3] == u8(100)
                        and buf[off + wlen - 2] == u8(108)
                        and buf[off + wlen - 1] == u8(121)
                    ):
                        if wlen - 5 >= r1:
                            wlen = wlen - 3
                        s1b_done = 1
                if s1b_done == 0 and wlen >= 3 and off + wlen - 3 >= 0 and off + wlen <= buf_cap:
                    if (
                        buf[off + wlen - 3] == u8(101)
                        and buf[off + wlen - 2] == u8(101)
                        and buf[off + wlen - 1] == u8(100)
                    ):
                        if wlen - 3 >= r1:
                            wlen = wlen - 1
                        s1b_done = 1

                stem_cut: i64 = 0
                if s1b_done == 0:
                    if wlen >= 5 and off + wlen - 5 >= 0 and off + wlen <= buf_cap:
                        if (
                            buf[off + wlen - 5] == u8(105)
                            and buf[off + wlen - 4] == u8(110)
                            and buf[off + wlen - 3] == u8(103)
                            and buf[off + wlen - 2] == u8(108)
                            and buf[off + wlen - 1] == u8(121)
                        ):
                            stem_cut = 5
                    if stem_cut == 0 and wlen >= 4 and off + wlen - 4 >= 0 and off + wlen <= buf_cap:
                        if (
                            buf[off + wlen - 4] == u8(101)
                            and buf[off + wlen - 3] == u8(100)
                            and buf[off + wlen - 2] == u8(108)
                            and buf[off + wlen - 1] == u8(121)
                        ):
                            stem_cut = 4
                    if stem_cut == 0 and wlen >= 3 and off + wlen - 3 >= 0 and off + wlen <= buf_cap:
                        if (
                            buf[off + wlen - 3] == u8(105)
                            and buf[off + wlen - 2] == u8(110)
                            and buf[off + wlen - 1] == u8(103)
                        ):
                            stem_cut = 3
                    if stem_cut == 0 and wlen >= 2 and off + wlen - 2 >= 0 and off + wlen <= buf_cap:
                        if buf[off + wlen - 2] == u8(101) and buf[off + wlen - 1] == u8(100):
                            stem_cut = 2
                    if stem_cut > 0:
                        cand_len: i64 = wlen - stem_cut
                        has_sv: i64 = 0
                        for k in range(0, cand_len):
                            sk2: i64 = off + k
                            if sk2 >= 0 and sk2 < buf_cap:
                                ck2: u8 = buf[sk2]
                                if (
                                    ck2 == u8(97)
                                    or ck2 == u8(101)
                                    or ck2 == u8(105)
                                    or ck2 == u8(111)
                                    or ck2 == u8(117)
                                    or ck2 == u8(121)
                                ):
                                    has_sv = 1
                        if has_sv == 1:
                            wlen = cand_len
                            if wlen >= 2 and off + wlen - 2 >= 0 and off + wlen <= buf_cap:
                                e1: u8 = buf[off + wlen - 2]
                                e2: u8 = buf[off + wlen - 1]
                                if (
                                    (e1 == u8(97) and e2 == u8(116))
                                    or (e1 == u8(98) and e2 == u8(108))
                                    or (e1 == u8(105) and e2 == u8(122))
                                ):
                                    ew1: i64 = off + wlen
                                    if ew1 >= 0 and ew1 < buf_cap:
                                        buf[ew1] = u8(101)
                                        wlen = wlen + 1
                                elif e1 == e2 and (
                                    e2 == u8(98)
                                    or e2 == u8(100)
                                    or e2 == u8(102)
                                    or e2 == u8(103)
                                    or e2 == u8(109)
                                    or e2 == u8(110)
                                    or e2 == u8(112)
                                    or e2 == u8(114)
                                    or e2 == u8(116)
                                ):
                                    wlen = wlen - 1
                                else:
                                    if r1 >= wlen:
                                        is_short: i64 = 0
                                        if wlen == 2:
                                            c0: u8 = buf[off]
                                            c1: u8 = buf[off + 1]
                                            v0: i64 = 0
                                            v1: i64 = 0
                                            if c0 == u8(97) or c0 == u8(101) or c0 == u8(105) or c0 == u8(111) or c0 == u8(117) or c0 == u8(121):
                                                v0 = 1
                                            if c1 == u8(97) or c1 == u8(101) or c1 == u8(105) or c1 == u8(111) or c1 == u8(117) or c1 == u8(121):
                                                v1 = 1
                                            if v0 == 1 and v1 == 0:
                                                is_short = 1
                                        elif wlen >= 3 and off + wlen - 3 >= 0:
                                            s_a: u8 = buf[off + wlen - 3]
                                            s_b: u8 = buf[off + wlen - 2]
                                            s_c: u8 = buf[off + wlen - 1]
                                            va: i64 = 0
                                            vb: i64 = 0
                                            vc: i64 = 0
                                            if s_a == u8(97) or s_a == u8(101) or s_a == u8(105) or s_a == u8(111) or s_a == u8(117) or s_a == u8(121):
                                                va = 1
                                            if s_b == u8(97) or s_b == u8(101) or s_b == u8(105) or s_b == u8(111) or s_b == u8(117) or s_b == u8(121):
                                                vb = 1
                                            if s_c == u8(97) or s_c == u8(101) or s_c == u8(105) or s_c == u8(111) or s_c == u8(117) or s_c == u8(121):
                                                vc = 1
                                            if va == 0 and vb == 1 and vc == 0 and s_c != u8(119) and s_c != u8(120) and s_c != u8(89):
                                                is_short = 1
                                        ew2: i64 = off + wlen
                                        if is_short == 1:
                                            if ew2 >= 0 and ew2 < buf_cap:
                                                buf[ew2] = u8(101)
                                                wlen = wlen + 1

                # 5. Step 1c: replace suffix y or Y by i if preceded by non-vowel which is not first letter
                if is_exc2 == 0 and wlen > 2 and off + wlen - 2 >= 0 and off + wlen <= buf_cap:
                    last_c: u8 = buf[off + wlen - 1]
                    if last_c == u8(121) or last_c == u8(89):
                        prev_l: u8 = buf[off + wlen - 2]
                        if (
                            prev_l != u8(97)
                            and prev_l != u8(101)
                            and prev_l != u8(105)
                            and prev_l != u8(111)
                            and prev_l != u8(117)
                            and prev_l != u8(121)
                        ):
                            buf[off + wlen - 1] = u8(105)

                # 6. Steps 2, 3, and 4: unified table-driven suffix replacement
                for st in range(0, 3):
                    lo_r: i64 = 0
                    hi_r: i64 = s2_end
                    if st == 1:
                        lo_r = s2_end
                        hi_r = s3_end
                    elif st == 2:
                        lo_r = s3_end
                        hi_r = s4_end
                    step_done: i64 = is_exc2
                    for ri in range(lo_r, hi_r):
                        if step_done == 0 and ri >= 0 and ri < s4_end:
                            pl: i64 = p_len[ri]
                            po: i64 = p_off[ri]
                            if pl >= 1 and pl <= 16:
                                if po >= 0 and po <= 4096 and po <= pb_cap - pl:
                                    if wlen >= pl and wlen <= 256:
                                        base_pos: i64 = wlen - pl
                                        off_base: i64 = off + base_pos
                                        if off_base < 0:
                                            off_base = 0
                                        if off_base > buf_cap:
                                            off_base = buf_cap
                                        matched: i64 = 1
                                        for j in range(0, pl):
                                            bi: i64 = off_base + j
                                            pi: i64 = po + j
                                            if bi >= 0 and bi < buf_cap and pi >= 0 and pi < pb_cap:
                                                if buf[bi] != p_bytes[pi]:
                                                    matched = 0
                                            else:
                                                matched = 0
                                        if matched == 1:
                                            step_done = 1
                                            fl: i64 = r_flag[ri]
                                            ok: i64 = 0
                                            if fl == 0:
                                                if base_pos >= r1:
                                                    ok = 1
                                            elif fl == 1:
                                                if base_pos >= r2:
                                                    ok = 1
                                            elif fl == 2:
                                                # ogi -> og if in R1 and preceded by 'l'
                                                if base_pos >= r1 and base_pos >= 1:
                                                    pc_i: i64 = off + base_pos - 1
                                                    if pc_i >= 0 and pc_i < buf_cap:
                                                        if buf[pc_i] == u8(108):
                                                            ok = 1
                                            elif fl == 3:
                                                # li -> '' if in R1 and preceded by cdeghkmnrt
                                                if base_pos >= r1 and base_pos >= 1:
                                                    pc_l: i64 = off + base_pos - 1
                                                    if pc_l >= 0 and pc_l < buf_cap:
                                                        pcl: u8 = buf[pc_l]
                                                        if (
                                                            pcl == u8(99)
                                                            or pcl == u8(100)
                                                            or pcl == u8(101)
                                                            or pcl == u8(103)
                                                            or pcl == u8(104)
                                                            or pcl == u8(107)
                                                            or pcl == u8(109)
                                                            or pcl == u8(110)
                                                            or pcl == u8(114)
                                                            or pcl == u8(116)
                                                        ):
                                                            ok = 1
                                            elif fl == 4:
                                                # ion -> '' if in R2 and preceded by 's' or 't'
                                                if base_pos >= r2 and base_pos >= 1:
                                                    pc_s: i64 = off + base_pos - 1
                                                    if pc_s >= 0 and pc_s < buf_cap:
                                                        pcs: u8 = buf[pc_s]
                                                        if pcs == u8(115) or pcs == u8(116):
                                                            ok = 1
                                            if ok == 1:
                                                rl: i64 = r_len[ri]
                                                ro: i64 = r_off[ri]
                                                if rl >= 0 and rl <= 16:
                                                    if ro >= 0 and ro <= 4096 and ro <= rb_cap - rl:
                                                        for j in range(0, rl):
                                                            wi_dst: i64 = off_base + j
                                                            ri_src: i64 = ro + j
                                                            if wi_dst >= 0 and wi_dst < buf_cap and ri_src >= 0 and ri_src < rb_cap:
                                                                buf[wi_dst] = r_bytes[ri_src]
                                                        wlen = base_pos + rl

                # 7. Step 5: remove final 'e' if in R2 (or R1 and not short); 'll' -> 'l' in R2
                if is_exc2 == 0 and wlen > 1 and off + wlen - 1 >= 0 and off + wlen <= buf_cap:
                    if buf[off + wlen - 1] == u8(101):
                        if wlen - 1 >= r2:
                            wlen = wlen - 1
                        elif wlen - 1 >= r1:
                            not_short: i64 = 1
                            if wlen >= 4 and off + wlen - 4 >= 0:
                                q_a: u8 = buf[off + wlen - 4]
                                q_b: u8 = buf[off + wlen - 3]
                                q_c: u8 = buf[off + wlen - 2]
                                qa_v: i64 = 0
                                qb_v: i64 = 0
                                qc_v: i64 = 0
                                if q_a == u8(97) or q_a == u8(101) or q_a == u8(105) or q_a == u8(111) or q_a == u8(117) or q_a == u8(121):
                                    qa_v = 1
                                if q_b == u8(97) or q_b == u8(101) or q_b == u8(105) or q_b == u8(111) or q_b == u8(117) or q_b == u8(121):
                                    qb_v = 1
                                if q_c == u8(97) or q_c == u8(101) or q_c == u8(105) or q_c == u8(111) or q_c == u8(117) or q_c == u8(121):
                                    qc_v = 1
                                if qa_v == 0 and qb_v == 1 and qc_v == 0 and q_c != u8(119) and q_c != u8(120) and q_c != u8(89):
                                    not_short = 0
                            elif wlen == 3 and off + 1 < buf_cap:
                                q_0: u8 = buf[off]
                                q_1: u8 = buf[off + 1]
                                q0_v: i64 = 0
                                q1_v: i64 = 0
                                if q_0 == u8(97) or q_0 == u8(101) or q_0 == u8(105) or q_0 == u8(111) or q_0 == u8(117) or q_0 == u8(121):
                                    q0_v = 1
                                if q_1 == u8(97) or q_1 == u8(101) or q_1 == u8(105) or q_1 == u8(111) or q_1 == u8(117) or q_1 == u8(121):
                                    q1_v = 1
                                if q0_v == 1 and q1_v == 0:
                                    not_short = 0
                            if not_short == 1:
                                wlen = wlen - 1
                    elif buf[off + wlen - 1] == u8(108) and wlen - 1 >= r2 and wlen >= 2 and off + wlen - 2 >= 0:
                        if buf[off + wlen - 2] == u8(108):
                            wlen = wlen - 1

                # 8. Restore 'Y' -> 'y'
                for k in range(0, wlen):
                    rk: i64 = off + k
                    if rk >= 0 and rk < buf_cap:
                        if buf[rk] == u8(89):
                            buf[rk] = u8(121)

                out_lengths[wi] = wlen
        return n_words

    return stdlib_porter2_batch_u8


def stem_english_batch(words: Sequence[str]) -> list[str]:
    """Stem a batch of lowercase ASCII English words using verified C11 Porter2."""
    n = len(words)
    if n == 0:
        return []
    out = [""] * n
    run_idx: list[int] = []
    chunks: list[bytes] = []
    offsets: list[int] = []
    lengths: list[int] = []
    cur = 0
    for i, w in enumerate(words):
        ex = _EXCEPTIONS_EXACT.get(w)
        if ex is not None:
            out[i] = ex
        elif len(w) <= 2 or len(w) > 256 or not w.isascii():
            out[i] = w
        else:
            b = w.encode("ascii")
            run_idx.append(i)
            chunks.append(b)
            offsets.append(cur)
            lengths.append(len(b))
            cur += len(b)
    if not run_idx:
        return out
    packed = bytearray(b"".join(chunks))
    p_bytes, p_off, p_len, r_bytes, r_off, r_len, r_flag, s2_end, s3_end, s4_end = _PACKED_RULES
    if np is not None:
        buf_arr = np.frombuffer(packed, dtype=np.uint8)
        off_arr = np.array(offsets, dtype=np.int64)
        len_arr = np.array(lengths, dtype=np.int64)
        out_len_arr = np.empty(len(run_idx), dtype=np.int64)
        get_porter2_batch_u8()(
            buf_arr, off_arr, len_arr, out_len_arr,
            p_bytes, p_off, p_len, r_bytes, r_off, r_len, r_flag,
            s2_end, s3_end, s4_end,
        )
        for k, idx in enumerate(run_idx):
            o = offsets[k]
            ol = int(out_len_arr[k])
            out[idx] = packed[o : o + ol].decode("ascii")
        return out
    off_p = array("q", offsets)
    len_p = array("q", lengths)
    out_len_p = array("q", [0] * len(run_idx))
    get_porter2_batch_u8()(
        packed, off_p, len_p, out_len_p,
        p_bytes, p_off, p_len, r_bytes, r_off, r_len, r_flag,
        s2_end, s3_end, s4_end,
    )
    for k, idx in enumerate(run_idx):
        o = offsets[k]
        ol = int(out_len_p[k])
        out[idx] = packed[o : o + ol].decode("ascii")
    return out


def stem_english(word: str) -> str:
    """Stem a single lowercase ASCII English word using verified C11 Porter2."""
    return stem_english_batch((word,))[0]


SSE_COMPLETE = 0
SSE_INCOMPLETE = 1
SSE_UNSUPPORTED_CRLF = 2
SSE_UNSUPPORTED_META = 3
SSE_CAPACITY_FULL = 4


@lru_cache(maxsize=1)
def get_scan_sse_lf_batch_u8() -> Any:
    """Verified single-pass incremental SSE LF `data:` batch boundary scanner (issue #50).

    Scans `buf[start_pos:len(buf)]` for complete LF-delimited SSE events composed solely of
    `data:` lines terminated by a blank line (`\\n\\n`). Writes `(event_start, event_end)` byte
    offsets into `out_offsets` (`len(out_offsets) >= 2 * max_events`) and returns
    `(status, bytes_consumed, num_events)` where:
      - `0` (`SSE_COMPLETE`): entire buffer consumed cleanly.
      - `1` (`SSE_INCOMPLETE`): complete events up to `bytes_consumed` emitted; trailing partial event left for caller.
      - `2` (`SSE_UNSUPPORTED_CRLF`): `\\r` found after `bytes_consumed`; caller handles unsupported event & resumes cleanly.
      - `3` (`SSE_UNSUPPORTED_META`): non-`data:` line found after `bytes_consumed`; clean boundary handoff.
      - `4` (`SSE_CAPACITY_FULL`): `max_events` filled up to `bytes_consumed` and input remains, which was
        not scanned; caller drains & resumes.
    """

    @verified
    def stdlib_scan_sse_lf_batch_u8(
        buf: Slice[u8],
        start_pos: i64,
        out_offsets: MutSlice[i64],
        max_events: i64,
    ) -> Tuple[i64, i64, i64]:
        requires(len(buf) >= 1)
        requires(start_pos >= 0)
        requires(start_pos <= len(buf))
        requires(max_events >= 1)
        requires(max_events <= 1048576)
        requires(len(out_offsets) >= max_events * 2)
        ensures(result[0] >= 0)
        ensures(result[0] <= 4)
        ensures(result[1] >= start_pos)
        ensures(result[1] <= len(buf))
        ensures(result[2] >= 0)
        ensures(result[2] <= max_events)

        n: i64 = len(buf)
        pos: i64 = start_pos
        consumed: i64 = start_pos
        n_events: i64 = 0
        status: i64 = 0

        # States inside an event:
        #   0 = at start of event (expecting `data:` or empty `\n`)
        #   1 = inside event at start of next line (expecting `data:` or blank `\n` to end event)
        ev_start: i64 = pos
        in_event: i64 = 0

        while pos < n:
            b0: u8 = buf[pos]
            if b0 == u8(13):
                status = 2
                break
            if b0 == u8(10):
                if in_event == 1:
                    ev_end: i64 = pos
                    slot0: i64 = n_events * 2
                    slot1: i64 = slot0 + 1
                    if slot0 >= 0 and slot1 < len(out_offsets):
                        out_offsets[slot0] = ev_start
                        out_offsets[slot1] = ev_end
                    n_events += 1
                    pos += 1
                    consumed = pos
                    in_event = 0
                    ev_start = pos
                    if n_events >= max_events:
                        # Stop at once: what follows belongs to the next call.
                        if pos < n:
                            status = 4
                        break
                else:
                    # Empty separator line between events
                    pos += 1
                    consumed = pos
                    ev_start = pos
            else:
                # Check if we have a full `data:` prefix (bytes: 100, 97, 116, 97, 58)
                rem: i64 = n - pos
                if rem < 5:
                    # Could be truncated `data:` prefix or unsupported meta
                    is_pref: i64 = 1
                    if rem >= 1:
                        if buf[pos] != u8(100):
                            is_pref = 0
                    if rem >= 2:
                        p1: i64 = pos + 1
                        if p1 >= 0 and p1 < n:
                            if buf[p1] != u8(97):
                                is_pref = 0
                    if rem >= 3:
                        p2: i64 = pos + 2
                        if p2 >= 0 and p2 < n:
                            if buf[p2] != u8(116):
                                is_pref = 0
                    if rem >= 4:
                        p3: i64 = pos + 3
                        if p3 >= 0 and p3 < n:
                            if buf[p3] != u8(97):
                                is_pref = 0
                    if is_pref == 1:
                        status = 1
                    else:
                        status = 3
                    break

                p1_ok: i64 = pos + 1
                p2_ok: i64 = pos + 2
                p3_ok: i64 = pos + 3
                p4_ok: i64 = pos + 4
                is_data: i64 = 0
                if p4_ok < n:
                    if (
                        buf[pos] == u8(100)
                        and buf[p1_ok] == u8(97)
                        and buf[p2_ok] == u8(116)
                        and buf[p3_ok] == u8(97)
                        and buf[p4_ok] == u8(58)
                    ):
                        is_data = 1
                if is_data == 0:
                    status = 3
                    break

                if in_event == 0:
                    ev_start = pos
                    in_event = 1

                # Scan to end of `data:` line looking for `\n` or `\r`
                pos += 5
                found_nl: i64 = 0
                found_cr: i64 = 0
                while pos < n:
                    c: u8 = buf[pos]
                    if c == u8(10):
                        found_nl = 1
                        pos += 1
                        break
                    if c == u8(13):
                        found_cr = 1
                        break
                    pos += 1
                if found_cr == 1:
                    status = 2
                    break
                if found_nl == 0:
                    status = 1
                    break

        if status == 0 and in_event == 1:
            status = 1
        return status, consumed, n_events

    return stdlib_scan_sse_lf_batch_u8


def scan_sse_lf_batch_u8(
    buf: Any,
    out_offsets: Any,
    *,
    start_pos: int = 0,
    max_events: Optional[int] = None,
) -> Tuple[int, int, int]:
    """Scan LF-delimited `data:` SSE events into reusable `out_offsets` (`int64` buffer).

    Returns `(status, bytes_consumed, num_events)` where `status` is one of
    `SSE_COMPLETE (0)`, `SSE_INCOMPLETE (1)`, `SSE_UNSUPPORTED_CRLF (2)`,
    `SSE_UNSUPPORTED_META (3)`, `SSE_CAPACITY_FULL (4)`. Offsets and `bytes_consumed` count from the
    start of `buf`. Scanning stops as soon as `out_offsets` is full. A `start_pos` past the end
    returns `(SSE_COMPLETE, len(buf), 0)`.
    """
    n = len(buf)
    if start_pos >= n:
        return SSE_COMPLETE, n, 0
    cap = (len(out_offsets) // 2) if max_events is None else int(max_events)
    if cap < 1:
        return SSE_CAPACITY_FULL, start_pos, 0
    st, consumed, cnt = get_scan_sse_lf_batch_u8()(buf, int(start_pos), out_offsets, cap)
    return int(st), int(consumed), int(cnt)


# ---------------------------------------------------------------------------
# Zero-Allocation UTF-8 Word Counter (Exact Python `decode('utf-8','ignore').split()`)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_count_words_utf8_u8() -> Any:
    """Verified zero-allocation UTF-8 word counter matching `len(b.decode('utf-8','ignore').split())`.

    Handles all 10 ASCII Python whitespace bytes (`0x09..0x0D`, `0x1C..0x20`), full
    RFC 3629 UTF-8 decoding (silently skipping invalid bytes without altering word
    state), and all 20 non-ASCII Unicode whitespace codepoints.
    """

    @verified
    def stdlib_count_words_utf8_u8(src: Slice[u8]) -> i64:
        requires(len(src) >= 0)
        requires(len(src) <= 1000000000)
        ensures(result >= 0)
        ensures(result <= len(src))

        n: i64 = len(src)
        words: i64 = 0
        in_word: i64 = 0
        pos: i64 = 0

        for _step in range(0, n):
            if pos >= n:
                break
            b0: i64 = i64(src[pos])
            if b0 < 128:
                # ASCII fast path: Python `chr(b).isspace()` is True for 9..13, 28..32
                if b0 == 32 or (b0 >= 9 and b0 <= 13) or (b0 >= 28 and b0 <= 31):
                    in_word = 0
                else:
                    if in_word == 0:
                        words = words + 1
                        in_word = 1
                pos = pos + 1
            elif b0 >= 0xC2 and b0 <= 0xDF:
                # 2-byte UTF-8 sequence
                if pos + 1 < n:
                    b1: i64 = i64(src[pos + 1])
                    if (b1 & 0xC0) == 0x80:
                        cp: i64 = ((b0 & 0x1F) << 6) | (b1 & 0x3F)
                        if cp == 0x85 or cp == 0xA0:
                            in_word = 0
                        else:
                            if in_word == 0:
                                words = words + 1
                                in_word = 1
                        pos = pos + 2
                    else:
                        pos = pos + 1
                else:
                    pos = pos + 1
            elif b0 >= 0xE0 and b0 <= 0xEF:
                # 3-byte UTF-8 sequence (RFC 3629: no overlongs, no UTF-16 surrogates)
                if pos + 2 < n:
                    b1_3: i64 = i64(src[pos + 1])
                    b2_3: i64 = i64(src[pos + 2])
                    valid3: i64 = 0
                    if (b1_3 & 0xC0) == 0x80 and (b2_3 & 0xC0) == 0x80:
                        if b0 == 0xE0:
                            if b1_3 >= 0xA0:
                                valid3 = 1
                        elif b0 == 0xED:
                            if b1_3 <= 0x9F:
                                valid3 = 1
                        else:
                            valid3 = 1
                    if valid3 == 1:
                        cp3: i64 = ((b0 & 0x0F) << 12) | ((b1_3 & 0x3F) << 6) | (b2_3 & 0x3F)
                        if (
                            cp3 == 0x1680
                            or (cp3 >= 0x2000 and cp3 <= 0x200A)
                            or cp3 == 0x2028
                            or cp3 == 0x2029
                            or cp3 == 0x202F
                            or cp3 == 0x205F
                            or cp3 == 0x3000
                        ):
                            in_word = 0
                        else:
                            if in_word == 0:
                                words = words + 1
                                in_word = 1
                        pos = pos + 3
                    else:
                        pos = pos + 1
                else:
                    pos = pos + 1
            elif b0 >= 0xF0 and b0 <= 0xF4:
                # 4-byte UTF-8 sequence (no Unicode whitespace exists in U+10000..U+10FFFF)
                if pos + 3 < n:
                    b1_4: i64 = i64(src[pos + 1])
                    b2_4: i64 = i64(src[pos + 2])
                    b3_4: i64 = i64(src[pos + 3])
                    valid4: i64 = 0
                    if (b1_4 & 0xC0) == 0x80 and (b2_4 & 0xC0) == 0x80 and (b3_4 & 0xC0) == 0x80:
                        if b0 == 0xF0:
                            if b1_4 >= 0x90:
                                valid4 = 1
                        elif b0 == 0xF4:
                            if b1_4 <= 0x8F:
                                valid4 = 1
                        else:
                            valid4 = 1
                    if valid4 == 1:
                        if in_word == 0:
                            words = words + 1
                            in_word = 1
                        pos = pos + 4
                    else:
                        pos = pos + 1
                else:
                    pos = pos + 1
            else:
                # Invalid lead/continuation byte: ignored under errors="ignore"
                pos = pos + 1

        return words

    return stdlib_count_words_utf8_u8


def _as_bytes_view(data: Any) -> memoryview:
    """The memory of `data` as contiguous bytes. Copies only a strided view."""
    mv = memoryview(data)
    if not mv.c_contiguous or mv.nbytes == 0:
        return memoryview(mv.tobytes())
    return mv.cast("B")


def count_words_utf8_u8(data: Any) -> int:
    """Count whitespace-delimited words in raw UTF-8 bytes with zero allocations.

    100% exact parity with `len(data.decode("utf-8", errors="ignore").split())`.
    Accepts `bytes`, `bytearray`, `memoryview`, or `numpy.ndarray(uint8)`. Only a non-contiguous view is copied.
    """
    if isinstance(data, (bytes, bytearray, memoryview)):
        mv = _as_bytes_view(data)
        if len(mv) == 0:
            return 0
        return int(get_count_words_utf8_u8()(mv))
    if np is not None:
        arr = np.ascontiguousarray(data, dtype=np.uint8).ravel()
        if arr.size == 0:
            return 0
        return int(get_count_words_utf8_u8()(arr))
    b = bytes(data)
    if not b:
        return 0
    return int(get_count_words_utf8_u8()(memoryview(b)))


# ---------------------------------------------------------------------------
# Jaro, Jaro-Winkler & Damerau-Levenshtein <= 1 (Zero-rapidfuzz Exact Metrics)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_jaro_winkler_pair_u8() -> Any:
    """Verified Jaro / Jaro-Winkler normalized similarity on ASCII byte slices (len <= 512)."""

    @verified
    def stdlib_jaro_winkler_pair_u8(
        a: Slice[u8],
        b: Slice[u8],
        winkler: i64,
    ) -> f64:
        requires(len(a) >= 0)
        requires(len(a) <= 512)
        requires(len(b) >= 0)
        requires(len(b) <= 512)
        requires(winkler >= 0)
        requires(winkler <= 1)
        ensures(result >= 0.0)
        ensures(result <= 1.0)

        la: i64 = len(a)
        lb: i64 = len(b)
        if la == 0 and lb == 0:
            return 1.0
        if la == 0 or lb == 0:
            return 0.0

        max_len: i64 = la
        if lb > max_len:
            max_len = lb
        match_dist: i64 = (max_len // 2) - 1
        if match_dist < 0:
            match_dist = 0

        a_m: LocalArray[u8, 512] = local_array(u8, 512)
        b_m: LocalArray[u8, 512] = local_array(u8, 512)
        for i in range(0, la):
            a_m[i] = u8(0)
        for j in range(0, lb):
            b_m[j] = u8(0)

        matches: i64 = 0
        for i in range(0, la):
            lo: i64 = i - match_dist
            if lo < 0:
                lo = 0
            hi: i64 = i + match_dist + 1
            if hi > lb:
                hi = lb
            ci: u8 = a[i]
            for j in range(lo, hi):
                if b_m[j] == u8(0) and b[j] == ci:
                    a_m[i] = u8(1)
                    b_m[j] = u8(1)
                    matches = matches + 1
                    break

        if matches == 0:
            return 0.0

        t: i64 = 0
        k: i64 = 0
        for i in range(0, la):
            if a_m[i] != u8(0):
                for _scan in range(0, lb):
                    if k >= lb:
                        break
                    if b_m[k] != u8(0):
                        break
                    k = k + 1
                if k < lb:
                    if a[i] != b[k]:
                        t = t + 1
                    k = k + 1

        laf: f64 = f64(la)
        lbf: f64 = f64(lb)
        mf: f64 = f64(matches)
        if laf <= 0.0 or lbf <= 0.0 or mf <= 0.0:
            return 0.0
        half_t: f64 = f64(t // 2)
        jaro: f64 = (mf / laf + mf / lbf + (mf - half_t) / mf) / 3.0
        if jaro < 0.0:
            jaro = 0.0
        if jaro > 1.0:
            jaro = 1.0

        if winkler == 1 and jaro >= 0.7:
            pref: i64 = 0
            plim: i64 = la
            if lb < plim:
                plim = lb
            if plim > 4:
                plim = 4
            for pi in range(0, plim):
                if a[pi] == b[pi]:
                    pref = pref + 1
                else:
                    break
            jw: f64 = jaro + f64(pref) * 0.1 * (1.0 - jaro)
            if jw < 0.0:
                jw = 0.0
            if jw > 1.0:
                jw = 1.0
            return jw

        return jaro

    return stdlib_jaro_winkler_pair_u8


@lru_cache(maxsize=1)
def get_jaro_winkler_pair_i32() -> Any:
    """Verified Jaro / Jaro-Winkler normalized similarity on Unicode codepoint slices (len <= 512)."""

    @verified
    def stdlib_jaro_winkler_pair_i32(
        a: Slice[i32],
        b: Slice[i32],
        winkler: i64,
    ) -> f64:
        requires(len(a) >= 0)
        requires(len(a) <= 512)
        requires(len(b) >= 0)
        requires(len(b) <= 512)
        requires(winkler >= 0)
        requires(winkler <= 1)
        ensures(result >= 0.0)
        ensures(result <= 1.0)

        la: i64 = len(a)
        lb: i64 = len(b)
        if la == 0 and lb == 0:
            return 1.0
        if la == 0 or lb == 0:
            return 0.0

        max_len: i64 = la
        if lb > max_len:
            max_len = lb
        match_dist: i64 = (max_len // 2) - 1
        if match_dist < 0:
            match_dist = 0

        a_m: LocalArray[u8, 512] = local_array(u8, 512)
        b_m: LocalArray[u8, 512] = local_array(u8, 512)
        for i in range(0, la):
            a_m[i] = u8(0)
        for j in range(0, lb):
            b_m[j] = u8(0)

        matches: i64 = 0
        for i in range(0, la):
            lo: i64 = i - match_dist
            if lo < 0:
                lo = 0
            hi: i64 = i + match_dist + 1
            if hi > lb:
                hi = lb
            ci: i32 = a[i]
            for j in range(lo, hi):
                if b_m[j] == u8(0) and b[j] == ci:
                    a_m[i] = u8(1)
                    b_m[j] = u8(1)
                    matches = matches + 1
                    break

        if matches == 0:
            return 0.0

        t: i64 = 0
        k: i64 = 0
        for i in range(0, la):
            if a_m[i] != u8(0):
                for _scan in range(0, lb):
                    if k >= lb:
                        break
                    if b_m[k] != u8(0):
                        break
                    k = k + 1
                if k < lb:
                    if a[i] != b[k]:
                        t = t + 1
                    k = k + 1

        laf: f64 = f64(la)
        lbf: f64 = f64(lb)
        mf: f64 = f64(matches)
        if laf <= 0.0 or lbf <= 0.0 or mf <= 0.0:
            return 0.0
        half_t: f64 = f64(t // 2)
        jaro: f64 = (mf / laf + mf / lbf + (mf - half_t) / mf) / 3.0
        if jaro < 0.0:
            jaro = 0.0
        if jaro > 1.0:
            jaro = 1.0

        if winkler == 1 and jaro >= 0.7:
            pref: i64 = 0
            plim: i64 = la
            if lb < plim:
                plim = lb
            if plim > 4:
                plim = 4
            for pi in range(0, plim):
                if a[pi] == b[pi]:
                    pref = pref + 1
                else:
                    break
            jw: f64 = jaro + f64(pref) * 0.1 * (1.0 - jaro)
            if jw < 0.0:
                jw = 0.0
            if jw > 1.0:
                jw = 1.0
            return jw

        return jaro

    return stdlib_jaro_winkler_pair_i32


@lru_cache(maxsize=1)
def get_jaro_winkler_batch_u8() -> Any:
    """Verified parallel batch Jaro / Jaro-Winkler over packed ASCII string pairs."""

    @verified
    def stdlib_jaro_winkler_batch_u8(
        data: Slice[u8],
        starts: Slice[i64],
        lengths: Slice[i64],
        pair_a: Slice[i64],
        pair_b: Slice[i64],
        pair_winkler: Slice[u8],
        out_scores: MutSlice[f64],
    ) -> i64:
        requires(len(data) >= 1)
        requires(len(data) <= 500000000)
        requires(len(starts) >= 1)
        requires(len(starts) <= 2000000)
        requires(len(lengths) == len(starts))
        requires(len(pair_a) >= 1)
        requires(len(pair_a) <= 10000000)
        requires(len(pair_b) == len(pair_a))
        requires(len(pair_winkler) == len(pair_a))
        requires(len(out_scores) == len(pair_a))
        ensures(result == len(pair_a))

        n_pairs: i64 = len(pair_a)
        n_strs: i64 = len(starts)
        n_data: i64 = len(data)

        for pi in prange(0, n_pairs):
            ia: i64 = pair_a[pi]
            ib: i64 = pair_b[pi]
            if ia < 0 or ia >= n_strs or ib < 0 or ib >= n_strs:
                out_scores[pi] = 0.0
                continue
            sa: i64 = starts[ia]
            la: i64 = lengths[ia]
            sb: i64 = starts[ib]
            lb: i64 = lengths[ib]
            if la == 0 and lb == 0:
                out_scores[pi] = 1.0
                continue
            if la <= 0 or lb <= 0:
                out_scores[pi] = 0.0
                continue
            if la > 512 or lb > 512:
                out_scores[pi] = -1.0
                continue
            if sa < 0 or sa > n_data or sb < 0 or sb > n_data:
                out_scores[pi] = 0.0
                continue
            if sa + la > n_data or sb + lb > n_data:
                out_scores[pi] = 0.0
                continue

            max_len: i64 = la
            if lb > max_len:
                max_len = lb
            match_dist: i64 = (max_len // 2) - 1
            if match_dist < 0:
                match_dist = 0

            a_m: LocalArray[u8, 512] = local_array(u8, 512)
            b_m: LocalArray[u8, 512] = local_array(u8, 512)
            for i in range(0, la):
                a_m[i] = u8(0)
            for j in range(0, lb):
                b_m[j] = u8(0)

            matches: i64 = 0
            for i in range(0, la):
                lo: i64 = i - match_dist
                if lo < 0:
                    lo = 0
                hi: i64 = i + match_dist + 1
                if hi > lb:
                    hi = lb
                ci: u8 = data[sa + i]
                for j in range(lo, hi):
                    if b_m[j] == u8(0) and data[sb + j] == ci:
                        a_m[i] = u8(1)
                        b_m[j] = u8(1)
                        matches = matches + 1
                        break

            if matches == 0:
                out_scores[pi] = 0.0
                continue

            t: i64 = 0
            k: i64 = 0
            for i in range(0, la):
                if a_m[i] != u8(0):
                    for _scan in range(0, lb):
                        if k >= lb:
                            break
                        if b_m[k] != u8(0):
                            break
                        k = k + 1
                    if k < lb:
                        if data[sa + i] != data[sb + k]:
                            t = t + 1
                        k = k + 1

            laf: f64 = f64(la)
            lbf: f64 = f64(lb)
            mf: f64 = f64(matches)
            if laf <= 0.0 or lbf <= 0.0 or mf <= 0.0:
                out_scores[pi] = 0.0
                continue
            jaro: f64 = (mf / laf + mf / lbf + (mf - f64(t // 2)) / mf) / 3.0
            if jaro < 0.0:
                jaro = 0.0
            if jaro > 1.0:
                jaro = 1.0

            if pair_winkler[pi] != u8(0) and jaro >= 0.7:
                pref: i64 = 0
                plim: i64 = la
                if lb < plim:
                    plim = lb
                if plim > 4:
                    plim = 4
                for pk in range(0, plim):
                    if data[sa + pk] == data[sb + pk]:
                        pref = pref + 1
                    else:
                        break
                jw: f64 = jaro + f64(pref) * 0.1 * (1.0 - jaro)
                if jw > 1.0:
                    jw = 1.0
                out_scores[pi] = jw
            else:
                out_scores[pi] = jaro

        return n_pairs

    return stdlib_jaro_winkler_batch_u8


@lru_cache(maxsize=1)
def get_damerau_levenshtein_le1_u8() -> Any:
    """Verified O(L) exact check for Damerau-Levenshtein distance <= 1 on equal-length ASCII."""

    @verified
    def stdlib_damerau_levenshtein_le1_u8(a: Slice[u8], b: Slice[u8]) -> i64:
        requires(len(a) >= 0)
        requires(len(a) <= 1000000)
        requires(len(b) >= 0)
        requires(len(b) <= 1000000)
        ensures(result >= 0)
        ensures(result <= 1)

        la: i64 = len(a)
        lb: i64 = len(b)
        if la != lb:
            return 0
        mismatches: i64 = 0
        first_idx: i64 = -1
        second_idx: i64 = -1
        for i in range(0, la):
            if a[i] != b[i]:
                mismatches = mismatches + 1
                if mismatches == 1:
                    first_idx = i
                elif mismatches == 2:
                    second_idx = i
                else:
                    return 0
        if mismatches <= 1:
            return 1
        if second_idx == first_idx + 1 and first_idx >= 0 and second_idx < la:
            if a[first_idx] == b[second_idx] and a[second_idx] == b[first_idx]:
                return 1
        return 0

    return stdlib_damerau_levenshtein_le1_u8


def _jaro_winkler_py_fallback(a: str, b: str, winkler: bool) -> float:
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    match_dist = max(0, max(la, lb) // 2 - 1)
    a_m = [False] * la
    b_m = [False] * lb
    matches = 0
    for i in range(la):
        lo = max(0, i - match_dist)
        hi = min(lb, i + match_dist + 1)
        ci = a[i]
        for j in range(lo, hi):
            if not b_m[j] and b[j] == ci:
                a_m[i] = True
                b_m[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    t = 0
    k = 0
    for i in range(la):
        if a_m[i]:
            while not b_m[k]:
                k += 1
            if a[i] != b[k]:
                t += 1
            k += 1
    jaro = (matches / la + matches / lb + (matches - (t // 2)) / matches) / 3.0
    if winkler and jaro >= 0.7:
        pref = 0
        for ca, cb in zip(a[:4], b[:4]):
            if ca == cb:
                pref += 1
            else:
                break
        return min(1.0, jaro + pref * 0.1 * (1.0 - jaro))
    return jaro


def jaro_similarity(a: str, b: str) -> float:
    """Normalized Jaro similarity in `[0.0, 1.0]` (exact parity with `rapidfuzz.distance.Jaro`)."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    if la > 512 or lb > 512:
        return _jaro_winkler_py_fallback(a, b, False)
    if a.isascii() and b.isascii():
        return float(get_jaro_winkler_pair_u8()(memoryview(a.encode("ascii")), memoryview(b.encode("ascii")), 0))
    arr_a = array("i", (ord(ch) for ch in a))
    arr_b = array("i", (ord(ch) for ch in b))
    return float(get_jaro_winkler_pair_i32()(memoryview(arr_a), memoryview(arr_b), 0))


def jaro_winkler_similarity(a: str, b: str) -> float:
    """Normalized Jaro-Winkler similarity in `[0.0, 1.0]` (exact parity with `rapidfuzz.distance.JaroWinkler`)."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 1.0
    if la == 0 or lb == 0:
        return 0.0
    if la > 512 or lb > 512:
        return _jaro_winkler_py_fallback(a, b, True)
    if a.isascii() and b.isascii():
        return float(get_jaro_winkler_pair_u8()(memoryview(a.encode("ascii")), memoryview(b.encode("ascii")), 1))
    arr_a = array("i", (ord(ch) for ch in a))
    arr_b = array("i", (ord(ch) for ch in b))
    return float(get_jaro_winkler_pair_i32()(memoryview(arr_a), memoryview(arr_b), 1))


def damerau_levenshtein_le1(a: str, b: str) -> bool:
    """Return True iff `len(a) == len(b)` and Damerau-Levenshtein distance <= 1."""
    if len(a) != len(b):
        return False
    if a == b:
        return True
    if a.isascii() and b.isascii():
        return bool(get_damerau_levenshtein_le1_u8()(memoryview(a.encode("ascii")), memoryview(b.encode("ascii"))))
    mismatches: list[int] = []
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            mismatches.append(i)
            if len(mismatches) > 2:
                return False
    if len(mismatches) <= 1:
        return True
    i0, i1 = mismatches
    return i1 == i0 + 1 and a[i0] == b[i1] and a[i1] == b[i0]


def jaro_winkler_batch(
    strings: Sequence[str],
    pair_a: Sequence[int],
    pair_b: Sequence[int],
    pair_winkler: Sequence[int],
) -> Any:
    """Batch Jaro / Jaro-Winkler over indexed string pairs (parallel C11 for ASCII <= 512)."""
    n_pairs = len(pair_a)
    if n_pairs == 0:
        return np.empty(0, dtype=np.float64) if np is not None else array("d")
    all_ascii = all(s.isascii() for s in strings)
    if all_ascii:
        encoded = [s.encode("ascii") for s in strings]
        buf = b"".join(encoded)
        if len(buf) > 0:
            starts = array("q")
            lengths = array("q")
            off = 0
            for bs in encoded:
                starts.append(off)
                lengths.append(len(bs))
                off += len(bs)
            if np is not None:
                out = np.empty(n_pairs, dtype=np.float64)
                get_jaro_winkler_batch_u8()(
                    np.frombuffer(buf, dtype=np.uint8),
                    np.frombuffer(starts, dtype=np.int64),
                    np.frombuffer(lengths, dtype=np.int64),
                    np.ascontiguousarray(pair_a, dtype=np.int64),
                    np.ascontiguousarray(pair_b, dtype=np.int64),
                    np.ascontiguousarray(pair_winkler, dtype=np.uint8),
                    out,
                )
                for i in range(n_pairs):
                    if out[i] < 0.0:
                        out[i] = _jaro_winkler_py_fallback(
                            strings[int(pair_a[i])], strings[int(pair_b[i])], bool(pair_winkler[i])
                        )
                return out
            pa = array("q", pair_a)
            pb = array("q", pair_b)
            pw = bytearray(1 if x else 0 for x in pair_winkler)
            out_a = array("d", [0.0]) * n_pairs
            get_jaro_winkler_batch_u8()(
                memoryview(buf), memoryview(starts), memoryview(lengths),
                memoryview(pa), memoryview(pb), memoryview(pw), memoryview(out_a),
            )
            for i in range(n_pairs):
                if out_a[i] < 0.0:
                    out_a[i] = _jaro_winkler_py_fallback(
                        strings[int(pair_a[i])], strings[int(pair_b[i])], bool(pair_winkler[i])
                    )
            return out_a
    res = [
        (jaro_winkler_similarity if pair_winkler[i] else jaro_similarity)(strings[int(pair_a[i])], strings[int(pair_b[i])])
        for i in range(n_pairs)
    ]
    return np.asarray(res, dtype=np.float64) if np is not None else array("d", res)


@lru_cache(maxsize=1)
def get_jaro_winkler_cdist_u8() -> Any:
    """Return Z3-verified 64-bit bitmask parallel all-pairs ASCII (<=64 B) Jaro-Winkler kernel."""
    from nytro import (
        MutSlice2D,
        cols,
        decreases,
        f64,
        i32,
        invariant,
        prange,
        rows,
        u64,
    )

    @verified
    def stdlib_jaro_winkler_cdist_u8(
        buf_q: Slice[u8],
        starts_q: Slice[i64],
        lens_q: Slice[i64],
        buf_r: Slice[u8],
        starts_r: Slice[i64],
        lens_r: Slice[i64],
        out: MutSlice2D[f64],
        nq: i32,
        nr: i32,
    ):
        requires(nq >= 0)
        requires(nr >= 0)
        requires(nq <= 100000)
        requires(nr <= 100000)
        requires(len(buf_q) >= 1)
        requires(len(buf_r) >= 1)
        requires(len(starts_q) >= nq)
        requires(len(lens_q) >= nq)
        requires(len(starts_r) >= nr)
        requires(len(lens_r) >= nr)
        requires(rows(out) >= nq)
        requires(cols(out) >= nr)
        for qi in prange(0, nq):
            sq: i64 = starts_q[qi]
            lq: i64 = lens_q[qi]
            for rj in range(nr):
                sr: i64 = starts_r[rj]
                lr: i64 = lens_r[rj]
                if lq == 0 and lr == 0:
                    out[qi, rj] = 1.0
                elif lq == 0 or lr == 0:
                    out[qi, rj] = 0.0
                elif (
                    sq >= 0
                    and sq <= 1000000000
                    and lq > 0
                    and lq <= 64
                    and sr >= 0
                    and sr <= 1000000000
                    and lr > 0
                    and lr <= 64
                ):
                    if sq + lq <= len(buf_q) and sr + lr <= len(buf_r):
                        max_len: i64 = lq
                        if lr > max_len:
                            max_len = lr
                        match_dist: i64 = (max_len // 2) - 1
                        if match_dist < 0:
                            match_dist = 0
                        ma: u64 = u64(0)
                        mb: u64 = u64(0)
                        matches: i64 = 0
                        for i in range(lq):
                            lo: i64 = i - match_dist
                            if lo < 0:
                                lo = 0
                            hi: i64 = i + match_dist + 1
                            if hi > lr:
                                hi = lr
                            ch: u8 = buf_q[sq + i]
                            for k in range(lo, hi):
                                bit_k: u64 = u64(1) << u64(k & 63)
                                if (mb & bit_k) == u64(0) and ch == buf_r[sr + k]:
                                    ma = ma | (u64(1) << u64(i & 63))
                                    mb = mb | bit_k
                                    if matches < 64:
                                        matches += 1
                                    break
                        if matches == 0:
                            out[qi, rj] = 0.0
                        else:
                            t: i64 = 0
                            k_pos: i64 = 0
                            for i in range(lq):
                                if (ma & (u64(1) << u64(i & 63))) != u64(0):
                                    while k_pos < lr and (mb & (u64(1) << u64(k_pos & 63))) == u64(0):
                                        invariant(k_pos >= 0)
                                        invariant(k_pos <= lr)
                                        decreases(lr - k_pos)
                                        k_pos += 1
                                    if k_pos < lr:
                                        if buf_q[sq + i] != buf_r[sr + k_pos]:
                                            if t < 64:
                                                t += 1
                                        k_pos += 1
                            m_f: f64 = float(matches)
                            if m_f > 0.0:
                                jaro: f64 = (
                                    m_f / float(lq)
                                    + m_f / float(lr)
                                    + (m_f - float(t // 2)) / m_f
                                ) / 3.0
                                if jaro > 0.7:
                                    pref: i64 = 0
                                    max_p: i64 = 4
                                    if lq < max_p:
                                        max_p = lq
                                    if lr < max_p:
                                        max_p = lr
                                    for p in range(max_p):
                                        if buf_q[sq + p] == buf_r[sr + p]:
                                            pref += 1
                                        else:
                                            break
                                    out[qi, rj] = jaro + float(pref) * 0.1 * (1.0 - jaro)
                                else:
                                    out[qi, rj] = jaro
                            else:
                                out[qi, rj] = 0.0
                    else:
                        out[qi, rj] = -1.0
                else:
                    out[qi, rj] = -1.0

    return stdlib_jaro_winkler_cdist_u8


def jaro_winkler_cdist_u8(
    queries: Sequence[str],
    refs: Sequence[str],
    *,
    out: Optional[Any] = None,
) -> Any:
    """Compute the all-pairs Jaro-Winkler similarity matrix of ASCII strings in parallel C11.

    Pairs with a string over 64 bytes go through `jaro_winkler_similarity` one at a time.
    """
    if np is None:
        raise ImportError("jaro_winkler_cdist_u8 requires numpy")
    nq, nr = len(queries), len(refs)
    if nq == 0 or nr == 0:
        return np.empty((nq, nr), dtype=np.float64)

    def _pack(strs: Sequence[str]):
        enc = [s.encode("ascii") for s in strs]
        raw = b"".join(enc)
        if not raw:
            raw = b"\x00"
        buf = np.frombuffer(raw, dtype=np.uint8)
        lens = np.array([len(b) for b in enc], dtype=np.int64)
        starts = np.zeros(len(enc), dtype=np.int64)
        if len(enc) > 1:
            np.cumsum(lens[:-1], out=starts[1:])
        return buf, starts, lens

    bq, sq, lq = _pack(queries)
    br, sr, lr = _pack(refs)
    out_arr = np.empty((nq, nr), dtype=np.float64) if out is None else out
    get_jaro_winkler_cdist_u8()(bq, sq, lq, br, sr, lr, out_arr, nq, nr)
    if lq.max() > 64 or lr.max() > 64:
        # The kernel marks pairs with a string over 64 bytes with -1.0.
        for i, j in np.argwhere(np.asarray(out_arr)[:nq, :nr] < 0.0):
            out_arr[i, j] = jaro_winkler_similarity(queries[i], refs[j])
    return out_arr


@lru_cache(maxsize=1)
def get_collapse_ascii_ws_u8() -> Any:
    """Verified ASCII whitespace collapse kernel (`mode=0` display, `mode=1` matching)."""
    from nytro import MutSlice, decreases, i32, invariant, requires, u8, u64, verified

    @verified
    def stdlib_collapse_ascii_ws_u8(
        src: Slice[u8],
        out: MutSlice[u8],
        n: i32,
        mode: i32,
    ) -> i32:
        requires(n >= 0)
        requires(n <= 100000000)
        requires(len(src) >= n)
        requires(len(out) >= n)
        w: i32 = 0
        in_ws: i32 = 0
        seen_nonws: i32 = 0
        ws_mask: u64 = u64(4294981120)
        if mode != 0:
            ws_mask = u64(8321515008)
        i: i32 = 0
        while i < n:
            invariant(i >= 0)
            invariant(i <= n)
            invariant(w >= 0)
            invariant(w <= n)
            decreases(n - i)
            if i + 4 <= n:
                b0: u8 = src[i]
                b1: u8 = src[i + 1]
                b2: u8 = src[i + 2]
                b3: u8 = src[i + 3]
                if b0 > u8(32) and b1 > u8(32) and b2 > u8(32) and b3 > u8(32):
                    if in_ws != 0 and w < n:
                        if mode != 0 or seen_nonws != 0:
                            out[w] = u8(32)
                            w += 1
                    in_ws = 0
                    if w + 4 <= n:
                        out[w] = b0
                        out[w + 1] = b1
                        out[w + 2] = b2
                        out[w + 3] = b3
                        w += 4
                        seen_nonws = 1
                        i += 4
                        continue
                elif b0 == u8(32) and b1 == u8(32) and b2 == u8(32) and b3 == u8(32):
                    in_ws = 1
                    i += 4
                    continue
            b: u8 = src[i]
            is_ws: i32 = 0
            if b <= u8(32):
                if ((ws_mask >> (u64(b) & u64(63))) & u64(1)) != u64(0):
                    is_ws = 1
            if is_ws != 0:
                in_ws = 1
            else:
                if in_ws != 0 and w < n:
                    if mode != 0 or seen_nonws != 0:
                        out[w] = u8(32)
                        w += 1
                in_ws = 0
                if w < n:
                    out[w] = b
                    w += 1
                    seen_nonws = 1
            i += 1
        if mode != 0 and in_ws != 0 and w < n:
            out[w] = u8(32)
            w += 1
        return w

    return stdlib_collapse_ascii_ws_u8


_WS_DISP_BYTES_RE = re.compile(rb"[ \t\n\r\f]+")
_WS_MATCH_BYTES_RE = re.compile(rb"[ \t\n\r\f\v\x1c-\x1f]+")


def collapse_ascii_ws_u8(data: bytes | bytearray | memoryview, *, mode: int = 0) -> bytes:
    """Collapse ASCII whitespace runs to a single space (`mode=0` display, `mode=1` matching)."""
    mv = _as_bytes_view(data)
    n = len(mv)
    if n == 0:
        return b""
    if n > 100_000_000:
        raise ValueError(f"collapse_ascii_ws_u8: input length {n} exceeds verified limit 100,000,000")
    if n < 64 or np is None:
        raw_b = bytes(mv)
        if mode == 0:
            return _WS_DISP_BYTES_RE.sub(b" ", raw_b).strip(b" \t\n\r\f")
        return _WS_MATCH_BYTES_RE.sub(b" ", raw_b)
    raw = np.frombuffer(mv, dtype=np.uint8)
    out = np.empty(n, dtype=np.uint8)
    used = int(get_collapse_ascii_ws_u8()(raw, out, n, int(mode)))
    return out[:used].tobytes()


@lru_cache(maxsize=1)
def get_json_object_span_u8() -> Any:
    """Verified bytes-first first-JSON-object span scanner with explicit escape policy."""
    from nytro import LocalArray, Tuple, decreases, i64, invariant, local_array, requires, u8, verified

    @verified
    def stdlib_json_object_span_u8(
        src: Slice[u8],
        mode: i64,
    ) -> Tuple[i64, i64]:
        requires(len(src) >= 0)
        requires(len(src) <= 1000000000)
        lut: LocalArray[u8, 256] = local_array(u8, 256)
        for k in range(256):
            lut[k] = u8(0)
        lut[34] = u8(1)
        lut[92] = u8(1)
        lut[123] = u8(1)
        lut[125] = u8(1)
        start: i64 = -1
        end: i64 = -1
        depth: i64 = 0
        quoted: i64 = 0
        esc: i64 = 0
        n: i64 = len(src)
        i: i64 = 0
        while i < n:
            invariant(i >= 0)
            invariant(i <= n)
            decreases(n - i)
            if esc == 0 and i + 8 <= n:
                sp: u8 = (
                    lut[i64(src[i])]
                    | lut[i64(src[i + 1])]
                    | lut[i64(src[i + 2])]
                    | lut[i64(src[i + 3])]
                    | lut[i64(src[i + 4])]
                    | lut[i64(src[i + 5])]
                    | lut[i64(src[i + 6])]
                    | lut[i64(src[i + 7])]
                )
                if sp == u8(0):
                    i += 8
                    continue
            c: i64 = i64(src[i])
            if esc == 1:
                esc = 0
            elif c == 92 and (mode == 1 or quoted == 1):
                esc = 1
            elif c == 34:
                if quoted == 0:
                    quoted = 1
                else:
                    quoted = 0
            elif quoted == 0:
                if c == 123:
                    if depth == 0:
                        start = i
                    if depth < 1000000000:
                        depth += 1
                elif c == 125:
                    if depth > 0:
                        depth -= 1
                        if depth == 0 and start != -1:
                            end = i + 1
                            break
            i += 1
        if end < 0:
            return -1, -1
        return start, end

    return stdlib_json_object_span_u8


def json_object_span_u8(data: bytes | bytearray | memoryview, *, mode: int = 1) -> tuple[int, int]:
    """Return `(start, end)` byte offsets of first balanced `{...}` object, or `(-1, -1)`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"json_object_span_u8 expects bytes-like object, got {type(data).__name__}")
    mv_b = _as_bytes_view(data)
    n = len(mv_b)
    if n == 0:
        return -1, -1
    if n > 1_000_000_000:
        raise ValueError(f"json_object_span_u8: input length {n} exceeds verified limit 1,000,000,000")
    fn = get_json_object_span_u8()
    m = int(mode)
    if n > 512:
        s, e = fn(mv_b[:512], m)
        if e >= 0:
            return int(s), int(e)
    s, e = fn(mv_b, m)
    return int(s), int(e)


_NORM_DISP_STR_RE = re.compile(r"[ \t\n\r\f]+")
_NORM_MATCH_STR_RE = re.compile(r"[ \t\n\r\f\v\x1c-\x1f]+")


def normalize_text(data: str | bytes | bytearray | memoryview, *, mode: int = 0) -> str | bytes:
    """Generalized best-of-both whitespace normalizer (`mode=0` display, `mode=1` matching).

    Uses zero-overhead regex for short/non-ASCII inputs and the Z3-verified
    ``collapse_ascii_ws_u8`` kernel for ASCII buffers >= 64 bytes.
    """
    if isinstance(data, str):
        if len(data) < 64 or not data.isascii():
            rx = _NORM_DISP_STR_RE if mode == 0 else _NORM_MATCH_STR_RE
            out = rx.sub(" ", data)
            return out.strip(" \t\n\r\f") if mode == 0 else out
        return collapse_ascii_ws_u8(data.encode("ascii"), mode=mode).decode("ascii")
    return collapse_ascii_ws_u8(data, mode=mode)


def extract_first_json_object(
    data: str | bytes | bytearray | memoryview,
    *,
    mode: int = 1,
    max_bytes: int = 250_000_000,
) -> tuple[int, int, Any]:
    """Generalized best-of-both first-JSON-object extractor.

    Tries ``json.JSONDecoder.raw_decode`` on clean short-prefix ``str`` inputs
    (zero encode copy for early hits), and falls back to the Z3-verified
    ``json_object_span_u8`` bytes scanner for fenced, truncated, quoted-prose,
    long-prefix, or raw ``bytes`` inputs.

    Returns ``(start, end, parsed_or_none)`` or ``(-1, -1, None)``.
    """
    import json

    if isinstance(data, str):
        n = len(data)
        if n == 0:
            return -1, -1, None
        start = data.find("{")
        if 0 <= start <= 512:
            prefix = data[:start]
            if "}" not in prefix and '"' not in prefix and "\\" not in prefix:
                try:
                    parsed, end = json.JSONDecoder().raw_decode(data, start)
                    if isinstance(parsed, dict):
                        return start, end, parsed
                except (ValueError, RecursionError):
                    pass
        if n > max_bytes:
            return -1, -1, None
        raw = data.encode("utf-8", errors="surrogatepass")
        s, e = json_object_span_u8(raw, mode=mode)
        if e < 0:
            return -1, -1, None
        if data.isascii():
            return s, e, None
        # Convert byte offsets back to str offsets for non-ASCII input
        s_str = len(raw[:s].decode("utf-8", errors="surrogatepass"))
        e_str = s_str + len(raw[s:e].decode("utf-8", errors="surrogatepass"))
        return s_str, e_str, None

    s, e = json_object_span_u8(data, mode=mode)
    return s, e, None


__all__ = [
    "SSE_CAPACITY_FULL",
    "SSE_COMPLETE",
    "SSE_INCOMPLETE",
    "SSE_UNSUPPORTED_CRLF",
    "SSE_UNSUPPORTED_META",
    "collapse_ascii_ws_u8",
    "count_words_utf8_u8",
    "damerau_levenshtein_le1",
    "extract_first_json_object",
    "get_collapse_ascii_ws_u8",
    "get_count_words_utf8_u8",
    "get_damerau_levenshtein_le1_u8",
    "get_jaro_winkler_batch_u8",
    "get_jaro_winkler_pair_i32",
    "get_jaro_winkler_pair_u8",
    "get_jaro_winkler_cdist_u8",
    "get_json_object_span_u8",
    "get_porter2_batch_u8",
    "get_scan_sse_lf_batch_u8",
    "has_supplementary",
    "has_supplementary_or",
    "jaro_similarity",
    "jaro_winkler_batch",
    "jaro_winkler_similarity",
    "jaro_winkler_cdist_u8",
    "json_object_span_u8",
    "normalize_text",
    "scan_sse_lf_batch_u8",
    "stem_english",
    "stem_english_batch",
]

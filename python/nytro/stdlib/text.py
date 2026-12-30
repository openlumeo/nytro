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
    MutSlice,
    Slice,
    Tuple as NytroTuple,
    ensures,
    i64,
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
      - `4` (`SSE_CAPACITY_FULL`): `max_events` filled up to `bytes_consumed`; caller drains & resumes.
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
                    if n_events >= max_events:
                        status = 4
                        break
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
    `SSE_UNSUPPORTED_META (3)`, `SSE_CAPACITY_FULL (4)`.
    """
    n = len(buf)
    if n == 0 or start_pos >= n:
        return SSE_COMPLETE, start_pos, 0
    cap = (len(out_offsets) // 2) if max_events is None else int(max_events)
    if cap < 1:
        return SSE_CAPACITY_FULL, start_pos, 0
    st, consumed, cnt = get_scan_sse_lf_batch_u8()(buf, int(start_pos), out_offsets, cap)
    return int(st), int(consumed), int(cnt)


__all__ = [
    "SSE_CAPACITY_FULL",
    "SSE_COMPLETE",
    "SSE_INCOMPLETE",
    "SSE_UNSUPPORTED_CRLF",
    "SSE_UNSUPPORTED_META",
    "get_porter2_batch_u8",
    "get_scan_sse_lf_batch_u8",
    "has_supplementary",
    "has_supplementary_or",
    "scan_sse_lf_batch_u8",
    "stem_english",
    "stem_english_batch",
]

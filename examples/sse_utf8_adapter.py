"""Reference SSE resume loop + zero-dependency UTF-8 adapter (#50, #56, #87).

Shows how to wrap `nytro.stdlib.text.scan_sse_lf_batch_u8` and
`nytro.stdlib.codecs.validate_utf8` with clean resume-offset handling,
single-shot batch decoding, and automatic fallback for CRLF / metadata /
incomplete chunks.
"""

from __future__ import annotations

import array
from typing import Iterator, Tuple

try:
    import numpy as _np  # type: ignore
except ImportError:
    _np = None  # type: ignore[assignment]

from nytro.stdlib import codecs as _codecs
from nytro.stdlib import text as _text


def validate_utf8_adapter(payload: bytes | bytearray | memoryview) -> Tuple[bool, int, int]:
    """Validate UTF-8 bytes without requiring NumPy.

    Returns ``(is_valid, codepoints_or_neg1, byte_pos)``.
    """
    if not payload:
        return True, 0, 0
    cps, pos = _codecs.validate_utf8(payload)
    return (cps >= 0, int(cps), int(pos))


def iter_sse_events_with_resume(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Yield complete raw SSE event blocks (`...\\n\\n`) with exact resume across chunks.

    Handles `SSE_CAPACITY_FULL` (resuming from `consumed`), `SSE_INCOMPLETE`
    (buffering until the next chunk arrives), and `SSE_UNSUPPORTED_CRLF` /
    `SSE_UNSUPPORTED_META` (falling back linearly to `bytes.find(b'\\n\\n')`).
    """
    buf = bytearray()
    offsets = _np.empty(1024, dtype=_np.int64) if _np is not None else array.array("q", [0]) * 1024

    for chunk in chunks:
        if not chunk:
            continue
        buf.extend(chunk)
        pos = 0
        n = len(buf)
        while pos < n:
            status, consumed, count = _text.scan_sse_lf_batch_u8(buf, offsets, start_pos=pos)
            if status in (_text.SSE_UNSUPPORTED_CRLF, _text.SSE_UNSUPPORTED_META):
                end = buf.find(b"\r\n\r\n", pos)
                if end < 0:
                    end = buf.find(b"\n\n", pos)
                    if end < 0:
                        break
                    yield bytes(buf[pos : end + 2])
                    pos = end + 2
                else:
                    yield bytes(buf[pos : end + 4])
                    pos = end + 4
                continue
            if count > 0:
                for i in range(count):
                    ev_start = int(offsets[i])
                    ev_end = int(offsets[i + 1]) if (i + 1 < count) else int(consumed)
                    yield bytes(buf[ev_start:ev_end])
                pos = int(consumed)
            if status == _text.SSE_CAPACITY_FULL:
                continue  # resume loop from updated `pos`
            if status in (_text.SSE_INCOMPLETE, _text.SSE_COMPLETE):
                break
        if pos > 0:
            del buf[:pos]


if __name__ == "__main__":
    raw = b'data: {"seq":0}\n\ndata: {"seq":1}\n\ndata: {"seq":2}\n\n'
    events = list(iter_sse_events_with_resume([raw[:10], raw[10:25], raw[25:]]))
    assert len(events) == 3, events
    ok, cps, pos = validate_utf8_adapter("hello नमस्ते 🚀".encode("utf-8"))
    assert ok and cps > 0 and pos > 0
    print(f"OK: {len(events)} resumed SSE events, utf8 valid={ok} cps={cps}")

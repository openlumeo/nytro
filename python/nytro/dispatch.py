"""Opt-in Adaptive Native Dispatch Helper (`nytro.dispatch`).

Addresses real-world mixed/fallback-heavy streaming workloads (see issue #50):
- Cheaply bypasses native calls when inputs are below `min_size` or when recent traffic
  exceeds `max_fallback_rate` (keeping fallback-heavy overhead near zero).
- Never permanently disables native acceleration: periodically re-probes every
  `reprobe_every` calls and resumes native acceleration immediately when eligible traffic returns.
- Tracks aggregate native hits, fallbacks, bypasses, reprobes, and fallback reasons with
  zero external dependencies.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional


class FallbackSignal(Exception):
    """Lightweight exception or sentinel indicating a native call declined an input."""

    def __init__(self, reason: str = "unsupported") -> None:
        super().__init__(reason)
        self.reason = reason


class AdaptiveDispatcher:
    """Adaptive native-vs-Python dispatcher with bounded fallback overhead and auto-recovery.

    Usage:
        disp = AdaptiveDispatcher(
            native_fn=fast_native,
            fallback_fn=stock_python,
            min_size=64,
            size_fn=len,
        )
        out = disp(buf)
    """

    __slots__ = (
        "_native_fn",
        "_fallback_fn",
        "_size_fn",
        "_min_size",
        "_window",
        "_max_fallback_rate",
        "_reprobe_every",
        "_bypass_remaining",
        "_win_total",
        "_win_fallbacks",
        "_native_calls",
        "_fallback_calls",
        "_bypassed_calls",
        "_reprobes",
        "_early_returns",
        "_execution_errors",
        "_reasons",
    )

    def __init__(
        self,
        native_fn: Callable[..., Any],
        fallback_fn: Callable[..., Any],
        *,
        min_size: int = 0,
        size_fn: Optional[Callable[[Any], int]] = None,
        window: int = 16,
        max_fallback_rate: float = 0.5,
        reprobe_every: int = 32,
    ) -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        if reprobe_every < 1:
            raise ValueError("reprobe_every must be >= 1")
        if not (0.0 < max_fallback_rate <= 1.0):
            raise ValueError("max_fallback_rate must be in (0.0, 1.0]")
        self._native_fn = native_fn
        self._fallback_fn = fallback_fn
        self._size_fn = size_fn
        self._min_size = int(min_size)
        self._window = int(window)
        self._max_fallback_rate = float(max_fallback_rate)
        self._reprobe_every = int(reprobe_every)
        self._bypass_remaining = 0
        self._win_total = 0
        self._win_fallbacks = 0
        self._native_calls = 0
        self._fallback_calls = 0
        self._bypassed_calls = 0
        self._reprobes = 0
        self._early_returns = 0
        self._execution_errors = 0
        self._reasons: Dict[str, int] = {}

    def _record_reason(self, reason: str) -> None:
        self._reasons[reason] = self._reasons.get(reason, 0) + 1

    def _record_outcome(self, fell_back: bool, reason: Optional[str] = None) -> None:
        self._win_total += 1
        if fell_back:
            self._win_fallbacks += 1
            self._fallback_calls += 1
            if reason is not None:
                self._record_reason(reason)
        else:
            self._native_calls += 1

        if self._win_total >= self._window:
            rate = self._win_fallbacks / self._win_total
            self._win_total = 0
            self._win_fallbacks = 0
            if rate >= self._max_fallback_rate:
                self._bypass_remaining = self._reprobe_every
            else:
                self._bypass_remaining = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        # 1. Fastest path when adaptive bypass is armed (single int check, skips size/native overhead)
        rem = self._bypass_remaining
        if rem > 1:
            self._bypass_remaining = rem - 1
            self._bypassed_calls += 1
            return self._fallback_fn(*args, **kwargs)
        if rem == 1:
            self._bypass_remaining = 0
            self._reprobes += 1

        # 2. Cheap size guard (avoids marshalling overhead on tiny inputs)
        if self._min_size > 0 and args:
            sz_fn = self._size_fn
            sz = sz_fn(args[0]) if sz_fn is not None else len(args[0])
            if sz < self._min_size:
                self._bypassed_calls += 1
                self._early_returns += 1
                self._record_reason("below_min_size")
                return self._fallback_fn(*args, **kwargs)

        try:
            res = self._native_fn(*args, **kwargs)
        except FallbackSignal as sig:
            self._record_outcome(True, sig.reason)
            if rem == 1:
                # Re-probe still saw unsupported traffic: re-arm bypass immediately
                self._bypass_remaining = self._reprobe_every
            return self._fallback_fn(*args, **kwargs)
        except Exception:
            self._execution_errors += 1
            self._record_outcome(True, "execution_error")
            if rem == 1:
                self._bypass_remaining = self._reprobe_every
            raise

        if res is None:
            self._record_outcome(True, "returned_none")
            if rem == 1:
                # Re-probe still returned None: re-arm bypass immediately
                self._bypass_remaining = self._reprobe_every
            return self._fallback_fn(*args, **kwargs)

        self._record_outcome(False)
        return res

    def reset(self) -> None:
        """Reset adaptive bypass state and counters."""
        self._bypass_remaining = 0
        self._win_total = 0
        self._win_fallbacks = 0
        self._native_calls = 0
        self._fallback_calls = 0
        self._bypassed_calls = 0
        self._reprobes = 0
        self._early_returns = 0
        self._execution_errors = 0
        self._reasons.clear()

    def stats(self) -> Dict[str, Any]:
        """Return aggregate dispatch telemetry and fallback reason counts."""
        return {
            "native_calls": self._native_calls,
            "fallback_calls": self._fallback_calls,
            "bypassed_calls": self._bypassed_calls,
            "early_returns": self._early_returns,
            "execution_errors": self._execution_errors,
            "reprobes": self._reprobes,
            "bypass_active": self._bypass_remaining > 0,
            "reasons": dict(self._reasons),
        }


__all__ = ["AdaptiveDispatcher", "FallbackSignal"]

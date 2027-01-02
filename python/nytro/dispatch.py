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

import inspect
import threading
from typing import Any, Callable, Dict, Optional, Tuple


class FallbackSignal(Exception):
    """Raised or returned by a native function that declines an input. Returning `None` also declines."""

    def __init__(self, reason: str = "unsupported") -> None:
        super().__init__(reason)
        self.reason = reason


def _first_param(*fns: Callable[..., Any]) -> Optional[str]:
    """Name of the first parameter, from the first function with a readable signature."""
    for fn in fns:
        try:
            params = list(inspect.signature(fn).parameters.values())
        except (TypeError, ValueError):
            continue
        if params and params[0].kind is params[0].POSITIONAL_OR_KEYWORD:
            return params[0].name
    return None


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

    `min_size` applies to the first argument, passed by position or by keyword. An instance can be
    shared between threads.
    """

    __slots__ = (
        "_native_fn",
        "_fallback_fn",
        "_size_fn",
        "_first_param",
        "_lock",
        "_min_size",
        "_window",
        "_max_fallback_rate",
        "_reprobe_every",
        "_bypass_remaining",
        "_win_total",
        "_win_fallbacks",
        "_native_calls",
        "_fallback_calls",
        "_adaptive_bypasses",
        "_early_returns",
        "_execution_errors",
        "_reprobes",
        "_reasons",
        "_manifest_ok",
        "_manifest_reason",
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
        manifest: Optional[Dict[str, Any]] = None,
        manifest_base_dir: Optional[Any] = None,
        manifest_signing_key: Optional[bytes] = None,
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
        self._first_param = _first_param(native_fn, fallback_fn) if self._min_size > 0 else None
        self._lock = threading.Lock()
        self._window = int(window)
        self._max_fallback_rate = float(max_fallback_rate)
        self._reprobe_every = int(reprobe_every)
        self._bypass_remaining = 0
        self._win_total = 0
        self._win_fallbacks = 0
        self._native_calls = 0
        self._fallback_calls = 0
        self._adaptive_bypasses = 0
        self._early_returns = 0
        self._execution_errors = 0
        self._reprobes = 0
        self._reasons: Dict[str, int] = {}
        self._manifest_ok = True
        self._manifest_reason = "unverified"
        if manifest is not None:
            if manifest_base_dir is None:
                self._manifest_ok = False
                self._manifest_reason = "missing manifest_base_dir"
            else:
                from nytro.artifact_manifest import verify_artifact_manifest

                ok, reason = verify_artifact_manifest(
                    manifest,
                    manifest_base_dir,
                    signing_key=manifest_signing_key,
                )
                self._manifest_ok = ok
                self._manifest_reason = reason

    def _record_reason(self, reason: str) -> None:
        self._reasons[reason] = self._reasons.get(reason, 0) + 1

    def _record_outcome(self, reason: Optional[str], probe: bool) -> None:
        """Count one native attempt. `reason` is `None` on success. Call with the lock held."""
        self._win_total += 1
        if reason is not None:
            self._win_fallbacks += 1
            self._record_reason(reason)

        if self._win_total >= self._window:
            rate = self._win_fallbacks / self._win_total
            self._win_total = 0
            self._win_fallbacks = 0
            self._bypass_remaining = self._reprobe_every if rate >= self._max_fallback_rate else 0
        if probe and reason is not None:
            # The re-probe still saw unsupported traffic: re-arm the bypass at once.
            self._bypass_remaining = self._reprobe_every

    def _too_small(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
        """Apply `min_size` to the first argument, passed by position or by keyword."""
        if args:
            value = args[0]
        elif self._first_param in kwargs:
            value = kwargs[self._first_param]
        elif kwargs:
            value = next(iter(kwargs.values()))
            if self._size_fn is None and not hasattr(value, "__len__"):
                return False
        else:
            return False
        size = len(value) if self._size_fn is None else self._size_fn(value)
        return size < self._min_size

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if not self._manifest_ok:
            with self._lock:
                self._early_returns += 1
                self._record_reason("manifest_rejected")
            return self._fallback_fn(*args, **kwargs)

        # The lock guards only the counters. It is never held while a callback runs. The unlocked reads
        # of `_bypass_remaining` are hints that are checked again with the lock held.
        if self._bypass_remaining > 1:
            with self._lock:
                skip = self._take_bypass()
            if skip:
                return self._fallback_fn(*args, **kwargs)

        # Check the size before a scheduled re-probe is used up, so that a small input leaves it pending.
        if self._min_size > 0 and self._too_small(args, kwargs):
            with self._lock:
                self._early_returns += 1
                self._record_reason("below_min_size")
            return self._fallback_fn(*args, **kwargs)

        probe = False
        if self._bypass_remaining > 0:
            with self._lock:
                skip = self._take_bypass()
                if not skip and self._bypass_remaining == 1:
                    self._bypass_remaining = 0
                    self._reprobes += 1
                    probe = True
            if skip:
                return self._fallback_fn(*args, **kwargs)

        try:
            res = self._native_fn(*args, **kwargs)
        except FallbackSignal as sig:
            reason = str(sig.reason)
        except Exception:
            with self._lock:
                self._execution_errors += 1
                self._record_outcome("execution_error", probe)
            raise
        else:
            if res is None:
                reason = "returned_none"
            elif isinstance(res, FallbackSignal):
                reason = str(res.reason)
            elif res is FallbackSignal:
                reason = FallbackSignal().reason
            else:
                with self._lock:
                    self._native_calls += 1
                    if self._win_total + 1 < self._window:
                        self._win_total += 1
                    else:
                        self._record_outcome(None, probe)
                return res
        with self._lock:
            self._fallback_calls += 1
            self._record_outcome(reason, probe)
        return self._fallback_fn(*args, **kwargs)

    def _take_bypass(self) -> bool:
        """Use up one bypassed call, but not the last one: that is the re-probe. Call with the lock held."""
        if self._bypass_remaining <= 1:
            return False
        self._bypass_remaining -= 1
        self._adaptive_bypasses += 1
        return True

    def reset(self) -> None:
        """Reset adaptive bypass state and counters."""
        with self._lock:
            self._bypass_remaining = 0
            self._win_total = 0
            self._win_fallbacks = 0
            self._native_calls = 0
            self._fallback_calls = 0
            self._adaptive_bypasses = 0
            self._early_returns = 0
            self._execution_errors = 0
            self._reprobes = 0
            self._reasons.clear()

    def stats(self) -> Dict[str, Any]:
        """Return aggregate dispatch telemetry and fallback reason counts.

        `native_calls` counts successes, `fallback_calls` declined attempts and `reprobes` the scheduled
        attempts that ran. `execution_errors` counts exceptions from the native function, which reach the
        caller. `bypassed_calls` is `early_returns` plus `adaptive_bypasses`.
        """
        with self._lock:
            return {
                "native_calls": self._native_calls,
                "fallback_calls": self._fallback_calls,
                "bypassed_calls": self._early_returns + self._adaptive_bypasses,
                "early_returns": self._early_returns,
                "execution_errors": self._execution_errors,
                "adaptive_bypasses": self._adaptive_bypasses,
                "reprobes": self._reprobes,
                "bypass_active": self._bypass_remaining > 0,
                "manifest_ok": self._manifest_ok,
                "manifest_reason": self._manifest_reason,
                "reasons": dict(self._reasons),
            }


__all__ = ["AdaptiveDispatcher", "FallbackSignal"]

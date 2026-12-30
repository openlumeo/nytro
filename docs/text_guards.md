# Experimental text guards

`nytro.text_guards.compile_guards(source, filename="<nytro-text-guards>")` is an opt-in source compiler. It parses Python source, looks for a narrow, matcher-approved receipt shape, and returns a code object. It does not change normal imports or rewrite code that is compiled with Python's regular `compile` function.

The compiler may skip a marker membership test when the first character already proves that a later `any(ord(ch) > threshold for ch in text)` check on the same text will return the same rejection. The matcher requires a narrow control-flow shape: the marker membership is the final operand in an early rejection condition, followed by a matching later `any(ord(...))` rejection. If the shape does not match, or a runtime assumption is uncertain, execution falls through to the original membership expression. The emitted guard is ordinary Python. It is not a verified kernel and carries no Nytro proof or safety certificate.

## Small example

```python
from nytro.text_guards import compile_guards

source = '''\
def inspect_text(text):
    if "x" in text:
        return None
    if any(ord(ch) > 65535 for ch in text):
        return None
    return "ok"
'''

# Use one standard dict for both globals and locals.
namespace = {"__builtins__": __builtins__}
code = compile_guards(source, "<inspect-text>")
exec(code, namespace, namespace)

assert namespace["inspect_text"]("plain text") == "ok"
assert namespace["inspect_text"]("\U0001f642 and more text") is None
assert namespace["inspect_text"]("x in ordinary text") is None
```

The transformed shape is deliberately limited. The optional-namespace form is eligible only when the matcher proves an exact integer inequality and an optional nested `getattr` chain whose namespace is an exact `types.SimpleNamespace`, whose first key is absent, and whose second key has no descriptor on `NoneType`. The compiler checks the relevant class attributes before emitting the guard. Namespace subclasses, descriptors, unusual keys, and other uncertain shapes retain the original checks.

## Runtime and execution assumptions

For the supported execution model, run the returned code with the same standard dictionary as globals and locals, as in `exec(code, namespace, namespace)`. Separate globals and locals dictionaries do not satisfy the captured-global lookup model. The module import system must resolve `nytro.text_guards` to this package.

The guard checks at each call that `any`, `ord`, and `getattr` still resolve to the original standard builtins and that the caller has not overridden those names. If those checks fail, it uses the original expression. It also resolves a matched global namespace through the live module dictionary on each call, so ordinary rebinding remains visible.

Generated module identifiers are chosen to avoid names visible in the parsed source, including exception and match-pattern captures. Avoid dynamically manufacturing or rebinding those internal names, replacing the module's generated alias, or changing execution namespaces with a debugger or instrumentation tool. Source with dynamic scope manipulation, custom builtins, or an altered import system is outside the intended use. Keep the source trusted: `compile_guards` parses and compiles it, and the resulting code executes with the authority of the namespace supplied to `exec`.

## PyPy behavior

On PyPy, the implementation may use the internal `__pypy__.utf8content` interface to inspect the first UTF-8 byte for the U+FFFF threshold. This interface is optional and implementation-specific. If it is unavailable, the helper uses a portable first-character check. If the interface raises during a call, the helper declines the shortcut and falls through to the original expression; it does not retry that call through `ord`. It is not a public cross-implementation API and should not be used as a compatibility guarantee.

Run measurements without concurrent mutation of the source namespace, builtins, generated internal globals, or tested objects, and without tracing or debugger instrumentation. The benchmark records raw samples so a run with instrumentation or interference can be discarded.

## Reproducing the pinned receipt comparison

The benchmark compares the pinned original receipt with `compile_guards` applied to the same extracted source. It accepts only Orca revision `e931d284814a75741b1b1967e9026dbd41071251` with canonical-LF runtime SHA-256 `9dbdce2a0d881fa22702626f8d27bfc333001e8a2d8b5643223c82fc8cfad150`. In WSL, set `ORCA_RUNTIME` to the `runtime.py` from that revision and run from the Nytro checkout:

```bash
export ORCA_RUNTIME=/path/to/pinned/orca/native/computer-use-linux/runtime.py
python benchmarks/bench_legacy_receipt.py \
  --core-only \
  --runtime "$ORCA_RUNTIME" \
  --warmup 5000 \
  --rotate-fields \
  --blocks 30 \
  --iterations 2000 \
  --output /var/tmp/unicode-receipt/core-only.json
```

Use the runtime from the pinned Orca revision documented by the benchmark. `--core-only` does not need a bundle and does not load the legacy adapter or `nytro.stdlib.text`. The command performs parity checks before timing and writes raw block samples and environment metadata to the requested JSON file. Review those samples on the target runtime; this example makes no performance claim.

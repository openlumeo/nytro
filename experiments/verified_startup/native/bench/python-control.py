#!/usr/bin/python3.14 -ISB
"""Stage-local Python reference arm for the verified native ABI fixture."""
import sys

CLIENT_DIR = __file__.rsplit("/", 1)[0]
if not CLIENT_DIR.endswith("/client"):
    sys.stderr.write("python-control must be copied into the stage client directory\n")
    raise SystemExit(2)
STAGE_ROOT = CLIENT_DIR[:-len("/client")]
BUNDLE_PATH = STAGE_ROOT + "/proof/receipt_scan.nytro-bundle.json"
EXPECTED_FILE = STAGE_ROOT + "/proof/receipt_scan.abi3.so"
EXPECTED_MANIFEST = dict(
    module="receipt_scan",
    pyvir_sha256="a5f89de3c55d4209c39e30c11f844a6a316b2b0244903098cff64fb23a8cb418",
    cert_file="receipt_scan.pyrcert",
    functions="literal,supplementary",
    backend="c11",
)


def fail(message):
    sys.stderr.write(message + "\n")
    sys.stderr.flush()
    raise SystemExit(1)


def main():
    if CLIENT_DIR not in sys.path:
        sys.path.insert(0, CLIENT_DIR)
    import nytro_client

    mod = nytro_client.load_verified_bundle(BUNDLE_PATH, native=True, lean=True)
    if mod is None:
        fail("load_verified_bundle returned None")
    if getattr(mod, "__file__", None) != EXPECTED_FILE:
        fail(f"unexpected __file__: {getattr(mod, '__file__', None)!r}")

    manifest_fn = getattr(mod, "__nytro_manifest__", None)
    if not callable(manifest_fn):
        fail("__nytro_manifest__ is not callable")
    manifest = manifest_fn()
    if manifest != EXPECTED_MANIFEST:
        fail(f"unexpected __nytro_manifest__(): {manifest!r}")

    literal = getattr(mod, "literal", None)
    supplementary = getattr(mod, "supplementary", None)
    if not callable(literal) or not callable(supplementary):
        fail("expected native receipt_scan callable exports")
    print("READY", flush=True)

    emoji = "\U0001f600".encode("utf-8")
    cases = [
        ("literal:hello", literal, b"hello", 1),
        ("literal:empty", literal, b"", 1),
        ("literal:NUL", literal, b"\x00", 0),
        ("literal:31", literal, b"\x1f", 0),
        ("literal:space", literal, b" ", 1),
        ("literal:126", literal, b"~", 1),
        ("literal:127", literal, b"\x7f", 0),
        ("literal:128", literal, b"\x80", 1),
        ("literal:utf8 cafe", literal, "caf\u00e9".encode("utf-8"), 1),
        ("supplementary:empty", supplementary, b"", 0),
        ("supplementary:U+FFFF", supplementary, "\uffff".encode("utf-8"), 0),
        ("supplementary:U+10000", supplementary, "\U00010000".encode("utf-8"), 1),
        ("supplementary:emoji before 4095 a", supplementary, emoji + b"a" * 4095, 1),
        ("supplementary:emoji after 4095 a", supplementary, b"a" * 4095 + emoji, 1),
    ]
    for name, function, payload, expected in cases:
        got = function(payload)
        if type(got) is not int or got != expected:
            fail(f"case {name} failed: got {got!r}, expected {expected!r}")
    print("DONE 14", flush=True)


if __name__ == "__main__":
    main()

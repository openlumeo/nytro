# Nytro Homebrew Tap (`openlumeo/homebrew-tap`)

Install the standalone zero-dependency Nytro binaries (`nytro` compiler, 384 KiB `nytro-check` TCB proof auditor, and `nytro-mcp` AI coding agent server) on macOS Apple Silicon or Linux:

```bash
brew tap openlumeo/tap
brew install nytro
```

Verify installation:

```bash
nytro --help
nytro-check --help
```

## Release Maintainer Instructions

1. Build release tarballs on macOS `arm64`, Linux `x86_64`, and Linux `aarch64`:
   ```bash
   cargo build --release --workspace
   python3 scripts/build_homebrew_formula.py --out-dir dist
   ```
2. Upload `dist/nytro-cli-<version>-<target>.tar.gz` and `.sha256` to the GitHub Release `v<version>`.
3. Copy `packaging/homebrew/nytro.rb` (with populated SHA-256 digests) to `openlumeo/homebrew-tap/Formula/nytro.rb`.

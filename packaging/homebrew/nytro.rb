class Nytro < Formula
  desc "Formally verified Python-to-C11/Metal/PTX compiler, 384 KiB TCB checker & MCP server"
  homepage "https://nytro.openlumeo.com"
  version "4.5.0"
  license any_of: ["Apache-2.0", "MIT"]

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/openlumeo/nytro/releases/download/v4.5.0/nytro-cli-4.5.0-darwin-arm64.tar.gz"
      sha256 "REPLACE_WITH_DARWIN_ARM64_SHA256"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/openlumeo/nytro/releases/download/v4.5.0/nytro-cli-4.5.0-linux-aarch64.tar.gz"
      sha256 "REPLACE_WITH_LINUX_AARCH64_SHA256"
    else
      url "https://github.com/openlumeo/nytro/releases/download/v4.5.0/nytro-cli-4.5.0-linux-x86_64.tar.gz"
      sha256 "REPLACE_WITH_LINUX_X86_64_SHA256"
    end
  end

  def install
    bin.install "bin/nytro"
    bin.install "bin/nytro-check"
    bin.install "bin/nytro-mcp"
    doc.install "LICENSE" if File.exist?("LICENSE")
    doc.install "LICENSE-APACHE" if File.exist?("LICENSE-APACHE")
    doc.install "LICENSE-MIT" if File.exist?("LICENSE-MIT")
  end

  test do
    assert_match "nytro verify", shell_output("#{bin}/nytro --help 2>&1", 1)
    assert_match "nytro-check", shell_output("#{bin}/nytro-check --help 2>&1", 1)
  end
end

# `langchain-nytro`

Formally verified Nytro kernels exposed as LangChain tools (**No-Proof-No-Tool**).

- Independently audits every kernel's `.pyrcert` against frozen `.pyvir` via `nytro-check` before wrapping it as a tool.
- Auto-derives JSON `args_schema` with `x-nytro-pyvir-sha256` attestation metadata.

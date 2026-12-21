# `langchain-pyrattle`

Formally verified PyRattle kernels exposed as LangChain tools (**No-Proof-No-Tool**).

- Independently audits every kernel's `.pyrcert` against frozen `.pyvir` via `pyrattle-check` before wrapping it as a tool.
- Auto-derives JSON `args_schema` with `x-pyrattle-pyvir-sha256` attestation metadata.

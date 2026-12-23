# `nytro-vllm`

Formally verified Nytro out-of-tree `CustomOp` plugin for vLLM (`vllm.general_plugins`).

- **No-Proof-No-Register:** Independently runs `nytro-check` (`witnesses_bound=true`) before registering any op.
- **CUDA-Graph Safety Gate:** Refuses registration under `cudagraph_mode != "NONE"` unless preconditions are explicitly capture-fixed.

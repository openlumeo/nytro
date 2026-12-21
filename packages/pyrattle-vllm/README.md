# `pyrattle-vllm`

Formally verified PyRattle out-of-tree `CustomOp` plugin for vLLM (`vllm.general_plugins`).

- **No-Proof-No-Register:** Independently runs `pyrattle-check` (`witnesses_bound=true`) before registering any op.
- **CUDA-Graph Safety Gate:** Refuses registration under `cudagraph_mode != "NONE"` unless preconditions are explicitly capture-fixed.

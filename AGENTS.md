# 🤖 AGENTS.md — Development Manual & Execution Guardrails

Welcome, Developer Agent. You are tasked with constructing the **`recursivemas-gateway`** project. This file establishes your operational constraints, behavioral protocols, and step-by-step implementation roadmap. Read this file completely before touching any code.

---

## 🎯 Project Overview
We are building a highly specialized, OpenAI-compatible FastAPI gateway wrapping the official **RecursiveMAS** framework (`arxiv:2604.25917`). 

Instead of routing multiple distinct agent calls via slow, token-heavy text-mediated lines, this gateway encapsulates a heterogeneous multi-agent swarm (Planner $\rightarrow$ Critic $\rightarrow$ Solver) collaborating *entirely inside continuous latent spaces* via trained 13M-parameter `RecursiveLink` modules. To downstream orchestration layers (like `spine`), the gateway exposes a completely standard, drop-in `/v1/chat/completions` API endpoint.

---

## ⚠️ Unyielding Hardware & Architectural Guardrails

You are executing on a consumer multi-GPU workstation (Dual AMD RDNA 4 cards, ROCm, `amdsmi >= 0.20.0` stable). You must follow these hardware-level constraints explicitly:

*   **CRITICAL: PROHIBIT TENSOR PARALLELISM (`-tp 2`)**
    *   Do **NOT** write any initialization hooks that attempt to divide an individual layer matrix across both cards. 
    *   Cross-card `all-reduce` operations over consumer PCIe slots will trigger driver-level RCCL deadlocks.
*   **MANDATORY: INTER-MODEL PIPELINE PARALLELISM (Macro-PP)**
    *   Assign distinct models to whole, isolated CUDA devices inside the `device_map`.
    *   **GPU 0 (`cuda:0`):** Pin the analytical and feedback infrastructure here (e.g., `DeepSeek-R1-Distill-Qwen-14B`).
    *   **GPU 1 (`cuda:1`):** Pin the code synthesis and final decoding layer here (e.g., `Qwen-2.5-Coder-14B`).
    *   Cross-card communication must occur **exclusively** when the final continuous latent tensor passes over the PCIe bus via the `OuterLink` adapter from `cuda:0` to `cuda:1` at the end of a round.

---

## 🏗️ Project Architecture Directory Blueprint

Adhere strictly to this layout. Do not generate unmapped directory trees:

```text
recursivemas-gateway/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI Application & Lifespan Hooks
│   ├── config.py          # Pydantic Settings & Device Pinning Map
│   ├── schemas.py         # OpenAI-Compliant Pydantic Validation Models
│   └── engine.py          # Interface to recursivemas.system_loader
├── pyproject.toml         # Package & Environment Configuration
└── AGENTS.md              # This Instruction Set
```

---

## 🏃‍♂️ Chronological Step-by-Step Implementation Roadmap

Execute the development of this repository in three distinct, sequential phases:

### Phase 1: Environment & Schema Boundaries
1.  **Configure Dependencies:** Construct `pyproject.toml`. Ensure accurate targeting for `fastapi`, `uvicorn[standard]`, `pydantic-settings`, and proper CUDA/PyTorch-accelerated math backends required to inherit the underlying `RecursiveMAS` python paths.
2.  **Define Configuration Manifold (`app/config.py`):** Author a robust Pydantic `BaseSettings` object providing safe fallbacks for the system orchestration style (default to `sequential_scaled`), default weights paths, and explicit string mappings binding `planner` to `cuda:0` and `solver` to `cuda:1`.
3.  **Define Protocol Contracts (`app/schemas.py`):** Replicate the core OpenAI request-response schema structures. Include full definitions for `ChatCompletionRequest` (mapping messages, temperature, top_p) and `ChatCompletionResponse` (wrapping standard choice envelopes and usage metric tracking objects).

### Phase 2: Engine Integration & Extraction
1.  **Interface with `system_loader.py`:** Inside `app/engine.py`, build the pipeline initializer that loads the multi-agent system into memory using the configurations mapped in Phase 1. 
2.  **Author Prompt Flattening Filters:** Because `spine` uses atomic, execution-centric task dispatches rather than interactive conversational loops, write an extractor function that grabs instructions out of the incoming `system` prompt block and hooks relevant workspace code out of the `user` block into a singular sequence prompt string expected by the recursive backend.
3.  **Encapsulate Hidden Trajectories:** Expose an evaluation execution loop. Ensure intermediate latent rounds ($t < T$) route silently across the `cuda:0` and `cuda:1` embedding boundaries without invoking string decode hooks prematurely.

### Phase 3: Web Server & Gateway Activation
1.  **Write Server Lifespan Managers (`app/main.py`):** Use FastAPI's `lifespan` context manager to instantiate and pin the underlying multi-agent model blocks into VRAM on startup, and clean them down safely on termination.
2.  **Implement Route Dispatchers:** Stand up the `/v1/chat/completions` `POST` handler. Pass flat prompt data straight down to your Phase 2 engine wrapper, await the final decoded synthesis text block, and return a clean OpenAI JSON output.
3.  **Configure System Keep-Alives:** Because latent multi-agent routing calculations run recursively over continuous spaces without throwing active output strings, you must configure the Uvicorn runtime to set loose network keep-alives (`--timeout-keep-alive 60`) preventing the caller from treating a deep reasoning phase as a dropped connection.

---

## 📋 Operational Protocol for Code Modifications

*   **Atomic Refactoring:** Perform exactly one structural file update at a time. Validate syntax before saving.
*   **Logging Invariant:** Insert explicit server-side status logs (`loguru` or native `logging`) inside the engine block detailing every state shift (e.g., `[RecursiveMAS Engine] Processing Latent Sequence Round t=1 on cuda:0`).
*   **Frozen Weights Rule:** Ensure no operations attempt to append full fine-tuning routines or out-of-bounds weight manipulation parameters during inference dispatch loops.
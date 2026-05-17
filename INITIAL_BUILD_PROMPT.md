# System Directive: Build an OpenAI-Compatible API Wrapper for RecursiveMAS

 Your task is to initialize a new, production-ready Python project that wraps the official **RecursiveMAS (Recursive Multi-Agent Systems)** inference implementation inside a high-performance **FastAPI** application. 

This API must expose a drop-in, OpenAI-compatible `/v1/chat/completions` endpoint, transforming a continuous latent-space multi-agent swarm into a standard text/JSON utility for a downstream deep-agent harness (`spine`).

---

## 📋 Core Reference Documentation

Before writing code, use your web tools or internal knowledge to cross-reference the official architecture implementation details:
*   **Official Repository:** `https://github.com/RecursiveMAS/RecursiveMAS`
*   **Core Modules to Import/Leverage:** `system_loader.py` (specifically `load_multi_agent_system`), `modeling.py`, and `hf_resolver.py`.
*   **Official Paper:** *Recursive Multi-Agent Systems* (arXiv:2604.25917).
*   **Key Architectural Concept:** Heterogeneous LLM agents (e.g., Qwen, Llama) collaborate across $T$ recursion rounds entirely within continuous embedding space using trained 13M-parameter `RecursiveLink` modules. Only the final agent in the final round executes text token decoding.

---

## ⚙️ Target Hardware Infrastructure Context
The backend is running on a local desktop workstation with **dual discrete GPUs connected via standard PCIe slots** (AMD RDNA 4 architecture running ROCm, with `amdsmi >= 0.20.0` stable). 

*   **Strict Constraint:** **Do NOT use Tensor Parallelism (`-tp 2`).** Standard cross-card synchronous all-reduce operations will trigger driver/RCCL deadlocks over the PCIe bus.
*   **Required Architecture:** Implement **Inter-Model Pipeline Parallelism (Macro-PP)**. Whole models must be pinned to explicit, isolated CUDA devices. 
    *   **GPU 0 (`cuda:0`):** Ingestion, Planning, and Critique models (e.g., `DeepSeek-R1-Distill-Qwen-14B`).
    *   **GPU 1 (`cuda:1`):** Synthesis and Final Code Decoding models (e.g., `Qwen-2.5-Coder-14B`).
    *   The only cross-card communication occurs when the final continuous latent tensor passes over the PCIe bus via the `OuterLink` adapter from GPU 0 to GPU 1 at the end of a reasoning round.

---

## 🏗️ Technical Specification & Functional Requirements

### 1. Project Topology
Initialize a clean project directory structured as follows:
```text
recursivemas-gateway/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI entry point & lifespan management
│   ├── config.py          # Pydantic Settings (device mapping, model style selection)
│   ├── schemas.py         # Strict OpenAI request/response Pydantic models
│   └── engine.py          # Wrapper interfacing with recursivemas.system_loader
├── pyproject.toml         # Dependency management (FastAPI, Uvicorn, PyTorch, etc.)
└── README.md
```

### 2. Lifespan & Macro-Pipeline Device Mapping
Inside `app/main.py` and `app/engine.py`, use the FastAPI startup lifecycle to load the multi-agent system into VRAM once. 
*   Expose configuration variables to select the target collaboration style (default to `sequential_scaled`).
*   Explicitly pass a hardware device map to ensure `cuda:0` and `cuda:1` host their designated roles without automatic, chaotic VRAM balancing.

### 3. OpenAI Schema Mapping (`/v1/chat/completions`)
The endpoint must accept a standard `POST` request containing a `messages` array and output a valid OpenAI chat completion JSON payload.
*   **Input Handling:** Since the downstream engine executes atomic, single-pass tasks rather than multi-turn chat loops, write a utility to cleanly extract the initial orchestration instructions (from the `system` message) and concatenate context blocks (from the `user` message) into a singular prompt string expected by the RecursiveMAS engine.
*   **Output Handling:** Capture the final decoded text string returned by the Solver agent, validate that it complies with the structural format required, and wrap it inside the standard OpenAI `choices[0].message.content` envelope.

### 4. Non-Linear Inference Stream Mechanics
*   **The Latent Latency Wave:** Understand that during intermediate recursion rounds ($t < T$), the system will generate **zero tokens** while computing latent transitions across the cards. The endpoint will remain completely silent.
*   **The Decode Burst:** Once the final Solver head is triggered, text will decode rapidly.
*   **Implementation Requirement:** Set high socket read timeouts on the Uvicorn worker layer (`--timeout-keep-alive`) to ensure the downstream client does not drop the connection during the silent, deep latent-reasoning phases. Include structured server logging (`loguru` or standard `logging`) to output clear tracking messages indicating which latent round ($t$) the swarm is currently processing.

---

## 🚀 Execution Steps

1.  **Environment Setup:** Create a `pyproject.toml` or `requirements.txt` incorporating `fastapi`, `uvicorn`, `pydantic-settings`, and the exact dependencies required by the underlying `RecursiveMAS` repository (PyTorch, Transformers, accelerate).
2.  **Git Ingestion:** Write an initialization script to pull the specific version of the `RecursiveMAS` repository or configure the project to load its python modules in-path.
3.  **Engine Blueprinting:** Implement the FastAPI application ensuring strict schema separation, device pinning, and error boundaries around the cross-model tensor hands-off.

**Begin implementation now by structuring the codebase layout and initializing the configuration module.**
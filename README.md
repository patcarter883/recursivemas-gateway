# RecursiveMAS Gateway

OpenAI-compatible API wrapper for [RecursiveMAS](https://github.com/RecursiveMAS/RecursiveMAS) multi-agent inference with **Macro-Pipeline Parallelism** across dual GPUs.

## Architecture

This gateway wraps the official RecursiveMAS inference engine inside a FastAPI application, exposing a drop-in `/v1/chat/completions` endpoint for downstream agent harnesses (e.g., SPINE).

### Macro-Pipeline Parallelism (Macro-PP)

**No tensor parallelism.** Each LLM agent is pinned to a dedicated, isolated GPU. Cross-card communication occurs **only** at the `OuterLink` boundary — when the continuous latent tensor passes over the PCIe bus between reasoning rounds.

| GPU | Agents | Example Models |
|-----|--------|----------------|
| `cuda:0` | Planner, Critic | Gemma3-4B, Llama3.2-3B |
| `cuda:1` | Solver | Qwen3.5-4B |

### Recursive Latent Inference

During intermediate rounds (t < T), the system generates **zero tokens** — only continuous latent transitions. The connection remains silent. Once the final Solver head triggers, text decodes rapidly.

Clients **must** set adequate socket read timeouts (5+ minutes recommended) to survive the latent wave.

## Setup

### 1. Clone the RecursiveMAS repository

```bash
bash scripts/setup_repo.sh
```

### 2. Install dependencies

```bash
pip install -e .
```

> **Note:** PyTorch must be installed separately for your ROCm/CUDA version.

### 3. Configure

Key configuration (override via `MAS_` prefixed env vars):

| Variable | Default | Description |
|----------|---------|-------------|
| `MAS_MAS_STYLE` | `sequential_scaled` | Collaboration style |
| `MAS_NUM_RECURSIVE_ROUNDS` | `3` | Number of recursion rounds (T) |
| `MAS_LATENT_LENGTH` | `32` | Latent tokens per round |
| `MAS_MAX_NEW_TOKENS` | `2000` | Max tokens for final decode |
| `MAS_TEMPERATURE` | `0.6` | Sampling temperature |
| `MAS_DEVICE_MAP__PLANNER` | `cuda:0` | GPU for planner agent |
| `MAS_DEVICE_MAP__CRITIC` | `cuda:0` | GPU for critic agent |
| `MAS_DEVICE_MAP__SOLVER` | `cuda:1` | GPU for solver agent |
| `MAS_TIMEOUT_KEEP_ALIVE` | `300` | Uvicorn keep-alive (seconds) |

## Running

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --timeout-keep-alive 300
```

## API Usage

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "recursivemas",
    "messages": [
      {"role": "system", "content": "Solve the following math problem step by step."},
      {"role": "user", "content": "What is the value of x if 3x + 7 = 22?"}
    ],
    "temperature": 0.6
  }'
```

Response format is identical to OpenAI's `chat.completion` object.

### Health Check

```bash
curl http://localhost:8000/health
```

## Supported Styles

| Style | Family | Agents |
|-------|--------|--------|
| `sequential_light` | sequential | Planner (Qwen3-1.7B), Critic (Llama3.2-1B), Solver (Qwen2.5-Math-1.5B) |
| `sequential_scaled` | sequential | Planner (Gemma3-4B), Critic (Llama3.2-3B), Solver (Qwen3.5-4B) |
| `mixture` | mixture | Math, Code, Science, Summarizer |
| `distillation` | distillation | Expert, Learner |
| `deliberation` | deliberation | Reflector, ToolCaller |

> **Note:** Macro-PP is currently implemented only for the `sequential` family. Other styles fall back to single-device inference.

## Project Structure

```
recursivemas-gateway/
├── app/
│   ├── __init__.py      # Package version
│   ├── main.py          # FastAPI entry point & lifespan
│   ├── config.py        # Pydantic Settings
│   ├── schemas.py       # OpenAI request/response models
│   └── engine.py        # RecursiveMAS wrapper with Macro-PP
├── scripts/
│   └── setup_repo.sh    # Clone RecursiveMAS repo
├── pyproject.toml
└── README.md
```

## Reference

- **Repository:** https://github.com/RecursiveMAS/RecursiveMAS
- **Paper:** *Recursive Multi-Agent Systems* (arXiv:2604.25917)
- **Key Concept:** Heterogeneous LLM agents collaborate across T recursion rounds in continuous embedding space via trained 13M-parameter `RecursiveLink` modules. Only the final agent in the final round decodes text.

## License

MIT

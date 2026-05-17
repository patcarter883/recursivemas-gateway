from __future__ import annotations

from typing import Dict

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Gateway configuration. Override via MAS_ prefixed environment variables.

    Example: MAS_MAS_STYLE=sequential_light MAS_NUM_RECURSIVE_ROUNDS=2
    """

    # --- RecursiveMAS style selection ---
    mas_style: str = "sequential_scaled"
    # Valid: sequential_light, sequential_scaled, mixture, distillation, deliberation

    # --- Dataset for adapter selection ---
    # Determines which inner/outer adapters to load (math500, medqa, gpqa, mbppplus).
    # The gateway is general-purpose but adapter weights are task-specific.
    dataset: str = "math500"

    # --- Macro-PP device map (Inter-Model Pipeline Parallelism) ---
    # Maps agent ROLE to CUDA device. NO tensor parallelism.
    # Each whole model on an explicit, isolated device.
    device_map: Dict[str, str] = {
        "planner": "cuda:0",
        "critic": "cuda:0",
        "solver": "cuda:1",
    }

    # --- Recursive inference parameters ---
    num_recursive_rounds: int = 3  # must be >= 1
    latent_length: int = 32
    max_new_tokens: int = 2000
    temperature: float = 0.6
    top_p: float = 0.95

    # --- Uvicorn / networking ---
    host: str = "0.0.0.0"
    port: int = 8000
    timeout_keep_alive: int = 300  # 5 min -- tolerate silent latent rounds
    request_timeout: float = 600.0  # max seconds for a single inference request

    # --- HuggingFace ---
    hf_cache_dir: str | None = None
    trust_remote_code: bool = True

    model_config = {
        "env_prefix": "MAS_",
        "env_file": ".env",
        "env_nested_delimiter": "__",
        "extra": "ignore",
    }

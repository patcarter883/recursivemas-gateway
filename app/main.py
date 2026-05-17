"""FastAPI application for RecursiveMAS Gateway.

Exposes a drop-in OpenAI-compatible /v1/chat/completions endpoint that
transforms a continuous latent-space multi-agent swarm into a standard
text utility for downstream deep-agent harnesses (e.g. SPINE).

Key design choices:
  - Models loaded once at startup (FastAPI lifespan)
  - Per-request settings passed as immutable snapshots (no shared mutation)
  - High timeout-keep-alive to tolerate silent latent rounds
  - Structured logging of each recursive round
"""

from __future__ import annotations

# ── ROCm / AMD optimization env vars ─────────────────────────────────
# MUST be set before torch is imported.  These tune memory allocation,
# BLAS library selection, and precision for RDNA4 GPUs.
import os as _os

_os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF",
                        "garbage_collection_threshold:0.8,max_split_size_mb:128")
_os.environ.setdefault("HSA_ENABLE_SDMA", "0")
_os.environ.setdefault("TORCH_BLAS_PREFER_CUBLASLT", "1")
_os.environ.setdefault("HIP_ALLOW_FP16_REDUCTION", "1")
_os.environ.setdefault("MIOPEN_DISABLE", "1")
_os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
_os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from loguru import logger

from app.config import Settings
from app.engine import MASPipeline
from app.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    ChoiceMessage,
    ModelListResponse,
    ModelObject,
    UsageInfo,
    extract_prompt,
)

# ── Shared state ────────────────────────────────────────────────────────

settings = Settings()
pipeline = MASPipeline(settings)


# ── Lifespan ────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load MAS models at startup; release at shutdown."""
    logger.info("Loading RecursiveMAS system...")
    pipeline.load()
    logger.info("System ready -- accepting requests")
    yield
    logger.info("Shutting down -- releasing VRAM")
    pipeline.unload()
    logger.info("VRAM released")


# ── App ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RecursiveMAS Gateway",
    version="0.1.0",
    description=(
        "OpenAI-compatible API for RecursiveMAS multi-agent inference "
        "with Macro-Pipeline Parallelism across dual GPUs."
    ),
    lifespan=lifespan,
)


# ── Middleware: request timeout ─────────────────────────────────────────


@app.middleware("http")
async def request_timeout_middleware(request: Request, call_next):
    """Enforce a per-request timeout to prevent hung inference from
    holding connections indefinitely."""
    timeout = settings.request_timeout
    try:
        result = await asyncio.wait_for(call_next(request), timeout=timeout)
        return result
    except asyncio.TimeoutError:
        logger.warning(f"Request timed out after {timeout}s: {request.url}")
        from fastapi.responses import JSONResponse

        return JSONResponse(
            status_code=504,
            content={"error": {"message": f"Request timed out after {timeout}s", "type": "timeout"}},
        )


# ── Endpoints ───────────────────────────────────────────────────────────


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completion endpoint.

    The request messages are flattened into a single prompt for atomic
    inference. During latent rounds the connection will be silent --
    clients MUST set adequate read timeouts.
    """
    if not pipeline.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if request.stream:
        raise HTTPException(
            status_code=501,
            detail="Streaming is not yet supported",
        )

    # Build per-request settings snapshot -- NEVER mutate pipeline or
    # the module-level settings object.  This prevents race conditions
    # under concurrent requests.
    overrides = {
        k: v
        for k, v in [
            ("temperature", request.temperature),
            ("top_p", request.top_p),
            ("max_new_tokens", request.max_tokens),
        ]
        if v is not None
    }
    request_settings = settings.model_copy(update=overrides)

    prompt = extract_prompt(request.messages)
    t0 = time.perf_counter()

    try:
        result = pipeline.infer(prompt, settings=request_settings)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=str(exc))

    elapsed = time.perf_counter() - t0
    logger.info(f"Inference completed in {elapsed:.1f}s")

    return ChatCompletionResponse(
        model=request.model,
        choices=[
            Choice(
                message=ChoiceMessage(content=result.text),
                finish_reason=result.finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=result.prompt_token_count,
            completion_tokens=result.completion_token_count,
            total_tokens=result.prompt_token_count + result.completion_token_count,
        ),
    )


# ── Models endpoint (OpenAI client compat) ─────────────────────────────


@app.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    """List available models. Returns the configured MAS style as a model."""
    model_id = pipeline.style or settings.mas_style
    return ModelListResponse(
        data=[
            ModelObject(
                id=model_id,
                owned_by="recursivemas",
            )
        ]
    )


# ── Health ───────────────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": pipeline.is_loaded}

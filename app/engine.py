"""RecursiveMAS inference engine with Macro-Pipeline Parallelism.

Wraps the official RecursiveMAS implementation with explicit per-agent
device pinning.  Only the sequential family (sequential_light,
sequential_scaled) is supported for Macro-PP in this initial release.

Architecture:
  GPU 0 (cuda:0): Planner + Critic models + their adapters
  GPU 1 (cuda:1): Solver model + its adapters
  Cross-card transfer: only the latent tensor at the OuterLink boundary
  (planner->critic->solver forward, solver->planner feedback).
"""

from __future__ import annotations

import os
import sys
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
from loguru import logger

from app.config import Settings

# ── RecursiveMAS repo on sys.path ──────────────────────────────────────
REPO_DIR = Path(__file__).resolve().parent.parent / "RecursiveMAS"
if REPO_DIR.is_dir() and str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

# Environment patches required by RecursiveMAS
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MAS_FORCE_DISABLE_TORCHVISION", "1")

# ── Suppress CUDA-only fast-path warnings on ROCm ──────────────────────
# causal-conv1d and flash-linear-attention have no ROCm builds; the
# torch fallback is correct and functional.  Filter the noise.
_CUDA_ONLY_FASTPATH_PATTERNS = (
    "fast path is not available",
    "fast path for",
)


class _ROCmFastPathFilter(logging.Filter):
    """Blocks transformers fast-path warnings that are irrelevant on ROCm."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(p in msg for p in _CUDA_ONLY_FASTPATH_PATTERNS)


for _name in ("transformers", "transformers.models"):
    _logger = logging.getLogger(_name)
    _logger.addFilter(_ROCmFastPathFilter())

from system_loader import (  # noqa: E402
    LoadedAgent,
    LoadedMASSystem,
    ResolvedMASPaths,
    resolve_mas_paths,
    INNER_ADAPTER_TYPE_FALLBACK,
    OUTER_ADAPTER_TYPE_FALLBACK,
    _AGENT_LAYOUTS,
    _OUTER_LAYOUTS,
)
from inference_utils import inference_mas as base  # noqa: E402
from prompts import (  # noqa: E402
    PLANNER_SLOT,
    REFINED_SLOT,
    FEEDBACK_SLOT,
    build_math_planner_prompt,
    build_math_planner_prompt_with_feedback_slot,
    build_math_refiner_prompt_with_slot,
    build_math_solver_prompt_with_slots,
)

logging.basicConfig(level=logging.INFO)


@dataclass
class InferenceResult:
    """Structured result from a single inference call."""

    text: str
    finish_reason: Literal["stop", "length"]
    prompt_token_count: int  # exact token count from tokenizer
    completion_token_count: int  # exact token count from tokenizer


class MASPipeline:
    """RecursiveMAS engine with per-agent device pinning (Macro-PP).

    Device layout is driven by Settings.device_map:
        {"planner": "cuda:0", "critic": "cuda:0", "solver": "cuda:1"}
    No tensor parallelism -- whole models on explicit, isolated devices.

    Thread-safety: ``infer()`` receives its own ``Settings`` snapshot per
    call so concurrent requests never share mutable state.
    """

    def __init__(self, settings: Settings) -> None:
        self._base_settings = settings
        self._agents: Dict[str, LoadedAgent] = {}
        self._outer_adapters: Dict[str, Any] = {}
        self._paths: Optional[ResolvedMASPaths] = None
        self._family: Optional[str] = None
        self._style: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        return bool(self._agents)

    @property
    def style(self) -> Optional[str]:
        return self._style

    # ── Lifecycle ─────────────────────────────────────────────────────

    def _load_agent_on_device(
        self,
        role: str,
        repo_key: str,
        device: torch.device,
        paths: ResolvedMASPaths,
        s: Settings,
    ) -> LoadedAgent:
        """Load a single agent model with SDPA attention on the given device."""
        resolved_path = str(paths.repo_paths[repo_key])
        resolved_path = base.resolve_local_pretrained_path(resolved_path)
        tokenizer = base.load_agent_tokenizer(
            model_name_or_path=resolved_path,
            trust_remote_code=s.trust_remote_code,
            agent_name=role,
        )

        # ── SDPA attention ────────────────────────────────────────────
        # Use PyTorch's built-in scaled-dot-product attention (AOTriton /
        # CK flash attention on ROCm).  Falls back gracefully if the
        # model doesn't support the "sdpa" dispatch.
        try:
            model = AutoModelForCausalLM.from_pretrained(
                resolved_path,
                torch_dtype="auto",
                trust_remote_code=s.trust_remote_code,
                attn_implementation="sdpa",
            )
            logger.info(f"  {role}: loaded with attn_implementation='sdpa'")
        except (ValueError, NotImplementedError) as exc:
            logger.warning(
                f"  {role}: sdpa not supported ({exc}); falling back to eager"
            )
            model = AutoModelForCausalLM.from_pretrained(
                resolved_path,
                torch_dtype="auto",
                trust_remote_code=s.trust_remote_code,
            )
        model.to(device)
        model.eval()

        hidden_size = int(model.get_input_embeddings().weight.size(-1))
        inner_adapter = base.load_inner_adapter_module(
            adapter_path=str(paths.inner_adapter_paths[repo_key]),
            hidden_size=hidden_size,
            device=device,
            dtype="auto",
            fallback_adapter_type=INNER_ADAPTER_TYPE_FALLBACK,
        )
        return LoadedAgent(
            role=role,
            repo_id=paths.repo_ids[repo_key],
            repo_path=paths.repo_paths[repo_key],
            model=model,
            tokenizer=tokenizer,
            inner_adapter_path=paths.inner_adapter_paths[repo_key],
            inner_adapter=inner_adapter,
            hidden_size=hidden_size,
        )

    def load(self) -> None:
        """Load all models into VRAM with Macro-PP device mapping."""
        s = self._base_settings
        logger.info(f"Resolving MAS paths for style={s.mas_style} dataset={s.dataset}")
        paths = resolve_mas_paths(style=s.mas_style, dataset=s.dataset)
        self._paths = paths
        self._family = paths.family
        self._style = s.mas_style

        if self._family != "sequential":
            raise NotImplementedError(
                f"Macro-PP currently supports only the 'sequential' family. "
                f"Got '{self._family}' from style '{s.mas_style}'."
            )

        device_map = s.device_map

        # ── BLAS and precision tuning ─────────────────────────────────
        try:
            import torch.backends.cuda as cuda_backends
            cuda_backends.matmul.allow_fp16_reduced_precision_reduction = True
            cuda_backends.matmul.allow_bf16_reduced_precision_reduction = True
            fa_avail = cuda_backends.is_flash_attention_available()
            ck_avail = cuda_backends.is_ck_sdpa_available()
            logger.info(
                f"BLAS: hipBLASLt preferred | "
                f"FP16/BF16 reduction: enabled | "
                f"Flash attention available: {fa_avail} | "
                f"CK SDPA available: {ck_avail}"
            )
        except Exception as exc:
            logger.warning(f"BLAS tuning skipped: {exc}")

        # ── Load each agent on its designated GPU ──────────────────────
        role_to_repo = _AGENT_LAYOUTS[self._family]
        for role, repo_key in role_to_repo.items():
            device_str = device_map.get(role, "cuda:0")
            device = torch.device(device_str)
            logger.info(
                f"Loading agent '{role}' -> {device_str}  "
                f"({paths.repo_ids[repo_key]})"
            )
            self._agents[role] = self._load_agent_on_device(
                role=role,
                repo_key=repo_key,
                device=device,
                paths=paths,
                s=s,
            )

        # ── Load outer adapters with dimension validation ──────────────
        for outer_key, (src_role, dst_role) in _OUTER_LAYOUTS[self._family].items():
            outer_path = paths.outer_adapter_paths[outer_key]
            out_dim = base.infer_outer_adapter_out_dim_from_file(str(outer_path))
            src_device = torch.device(device_map.get(src_role, "cuda:0"))

            # Validate adapter output dim matches target agent hidden size
            expected_target_dim = self._agents[dst_role].hidden_size
            if out_dim != expected_target_dim:
                raise RuntimeError(
                    f"Outer adapter '{outer_key}' dimension mismatch: "
                    f"output_dim={out_dim}, target_role={dst_role}, "
                    f"target_hidden_size={expected_target_dim}. "
                    f"Check that the style and dataset match the adapter weights."
                )

            logger.info(
                f"Loading outer adapter '{outer_key}' -> {src_device}  "
                f"({src_role} [{self._agents[src_role].hidden_size}d] -> "
                f"{dst_role} [{out_dim}d])"
            )
            self._outer_adapters[outer_key] = base.load_outer_adapter_module(
                adapter_path=str(outer_path),
                in_dim=self._agents[src_role].hidden_size,
                out_dim=out_dim,
                adapter_type=OUTER_ADAPTER_TYPE_FALLBACK,
                device=src_device,
                dtype="auto",
            )

        logger.info("MAS system loaded -- Macro-PP device mapping active")

    def unload(self) -> None:
        """Release all GPU resources."""
        modules: list[Any] = []
        for agent in self._agents.values():
            modules.extend([agent.model, agent.tokenizer, agent.inner_adapter])
        modules.extend(self._outer_adapters.values())
        base.release_resources(*modules)
        self._agents.clear()
        self._outer_adapters.clear()
        self._paths = None
        self._family = None
        self._style = None
        logger.info("MAS system unloaded -- VRAM released")

    # ── Inference ─────────────────────────────────────────────────────

    @torch.no_grad()
    def infer(self, question: str, *, settings: Settings) -> InferenceResult:
        """Run the recursive latent inference loop.

        Parameters
        ----------
        question : str
            The raw question / prompt from the user.
        settings : Settings
            Per-request settings snapshot (temperature, top_p, etc.).
            NOT read from self -- this ensures thread-safety under
            concurrent requests.

        Returns
        -------
        InferenceResult
            Structured result with text, finish_reason, and token counts.
        """
        if not self._agents:
            raise RuntimeError("System not loaded -- call .load() first")

        if settings.num_recursive_rounds < 1:
            raise ValueError(
                f"num_recursive_rounds must be >= 1, got {settings.num_recursive_rounds}"
            )

        planner = self._agents["planner"]
        critic = self._agents["critic"]
        solver = self._agents["solver"]

        outer_12 = self._outer_adapters["outer_12"]  # planner -> critic
        outer_23 = self._outer_adapters["outer_23"]  # critic -> solver
        outer_31 = self._outer_adapters["outer_31"]  # solver -> planner (feedback)

        planner_device = planner.model.device
        critic_device = critic.model.device
        solver_device = solver.model.device

        planner_embed_layer = planner.model.get_input_embeddings()
        critic_embed_layer = critic.model.get_input_embeddings()
        solver_embed_layer = solver.model.get_input_embeddings()

        planner_dtype = planner_embed_layer.weight.dtype
        critic_dtype = critic_embed_layer.weight.dtype
        solver_dtype = solver_embed_layer.weight.dtype

        feedback_to_planner: Optional[torch.Tensor] = None

        # Count prompt tokens via the planner tokenizer (the first tokenization
        # in the pipeline, so representative of what the model actually sees).
        prompt_token_ids = base.render_chat_prompt_ids(
            planner.tokenizer,
            build_math_planner_prompt(question),
            enable_thinking=False,
        )
        prompt_token_count = len(prompt_token_ids)

        for round_idx in range(settings.num_recursive_rounds):
            is_final = round_idx == settings.num_recursive_rounds - 1
            phase = "FINAL DECODE" if is_final else "latent transition"
            logger.info(
                f"Round {round_idx + 1}/{settings.num_recursive_rounds} -- {phase}"
            )

            # ═══════════════════════════════════════════════════════════
            # PLANNER STAGE
            # ═══════════════════════════════════════════════════════════
            if round_idx == 0:
                # First round: standard planner prompt, tokenized
                planner_prompt = build_math_planner_prompt(question)
                prompt_ids = base.render_chat_prompt_ids(
                    planner.tokenizer, planner_prompt, enable_thinking=False,
                )
                input_ids, attn_mask = base.pad_left_ids(
                    [prompt_ids], planner.tokenizer.pad_token_id, planner_device,
                )
                input_embeds = planner_embed_layer(input_ids).to(planner_dtype)
            else:
                # Subsequent rounds: inject feedback latents into planner prompt
                if feedback_to_planner is None:
                    raise RuntimeError(
                        f"Missing feedback latents for planner round {round_idx + 1}"
                    )
                planner_prompt = build_math_planner_prompt_with_feedback_slot(
                    question,
                )
                segments = base.split_prompt_ids_by_slots(
                    planner.tokenizer,
                    planner_prompt,
                    [FEEDBACK_SLOT],
                    enable_thinking=False,
                )
                seg_prefix, seg_suffix = segments[0], segments[1]
                prefix_embeds = base.token_ids_to_embeds(
                    planner_embed_layer, seg_prefix,
                    device=planner_device, dtype=planner_dtype,
                )
                suffix_embeds = base.token_ids_to_embeds(
                    planner_embed_layer, seg_suffix,
                    device=planner_device, dtype=planner_dtype,
                )
                fb = feedback_to_planner.to(
                    device=planner_device, dtype=planner_dtype,
                )
                # fb shape: [latent_steps, planner_hidden_size]
                full_seq = torch.cat([prefix_embeds, fb, suffix_embeds], dim=0)
                embed_seqs = [full_seq]
                input_embeds, attn_mask = base.pad_left_embeds(
                    embed_seqs, device=planner_device,
                )

            # Run planner latent rollout
            planner_hidden = base.autoregressive_latent_rollout(
                model=planner.model,
                rollout_inner_adapter=planner.inner_adapter,
                input_embeds=input_embeds,
                attention_mask=attn_mask,
                latent_steps=settings.latent_length,
            )
            # planner_hidden: [1, latent_steps, planner_hidden_size]

            planner_self = base.run_inner_adapter(
                planner.inner_adapter, planner_hidden,
                output_dtype=planner_dtype,
            )
            planner_to_critic = base.run_outer_adapter(
                outer_12, planner_self, output_dtype=planner_dtype,
            )
            # Cross-card transfer: move latent to critic device
            planner_to_critic = planner_to_critic.to(
                device=critic_device, dtype=critic_dtype,
            )

            # ═══════════════════════════════════════════════════════════
            # CRITIC / REFINER STAGE
            # ═══════════════════════════════════════════════════════════
            refiner_prompt = build_math_refiner_prompt_with_slot(question)
            refiner_segments = base.split_prompt_ids_by_slots(
                critic.tokenizer,
                refiner_prompt,
                [PLANNER_SLOT],
                enable_thinking=False,
            )
            r_prefix, r_suffix = refiner_segments[0], refiner_segments[1]
            r_prefix_embeds = base.token_ids_to_embeds(
                critic_embed_layer, r_prefix,
                device=critic_device, dtype=critic_dtype,
            )
            r_suffix_embeds = base.token_ids_to_embeds(
                critic_embed_layer, r_suffix,
                device=critic_device, dtype=critic_dtype,
            )
            # planner_to_critic: [1, latent_steps, critic_hidden_size]
            p2c_latents = planner_to_critic.squeeze(0)  # [latent_steps, critic_hidden_size]
            r_full_seq = torch.cat(
                [r_prefix_embeds, p2c_latents, r_suffix_embeds], dim=0,
            )
            r_embed_seqs = [r_full_seq]
            r_input_embeds, r_attn_mask = base.pad_left_embeds(
                r_embed_seqs, device=critic_device,
            )

            # Run critic latent rollout
            critic_hidden = base.autoregressive_latent_rollout(
                model=critic.model,
                rollout_inner_adapter=critic.inner_adapter,
                input_embeds=r_input_embeds,
                attention_mask=r_attn_mask,
                latent_steps=settings.latent_length,
            )

            critic_self = base.run_inner_adapter(
                critic.inner_adapter, critic_hidden, output_dtype=critic_dtype,
            )
            critic_to_solver = base.run_outer_adapter(
                outer_23, critic_self, output_dtype=critic_dtype,
            )
            # Cross-card transfer: move latent to solver device
            critic_to_solver = critic_to_solver.to(
                device=solver_device, dtype=solver_dtype,
            )

            # ═══════════════════════════════════════════════════════════
            # SOLVER STAGE
            # ═══════════════════════════════════════════════════════════
            solver_prompt = build_math_solver_prompt_with_slots(
                question, mas_shape="chain",
            )
            solver_segments = base.split_prompt_ids_by_slots(
                solver.tokenizer,
                solver_prompt,
                [REFINED_SLOT],
                enable_thinking=False,
            )
            s_prefix, s_suffix = solver_segments[0], solver_segments[1]
            s_prefix_embeds = base.token_ids_to_embeds(
                solver_embed_layer, s_prefix,
                device=solver_device, dtype=solver_dtype,
            )
            s_suffix_embeds = base.token_ids_to_embeds(
                solver_embed_layer, s_suffix,
                device=solver_device, dtype=solver_dtype,
            )
            c2s_latents = critic_to_solver.squeeze(0)  # [latent_steps, solver_hidden_size]
            s_full_seq = torch.cat(
                [s_prefix_embeds, c2s_latents, s_suffix_embeds], dim=0,
            )
            s_embed_seqs = [s_full_seq]
            s_input_embeds, s_attn_mask = base.pad_left_embeds(
                s_embed_seqs, device=solver_device,
            )

            if is_final:
                # ── FINAL DECODE: generate text tokens ────────────────
                logger.info("Solver final decode -- generating text")
                do_sample = settings.temperature > 0
                gen_kwargs = base.build_generation_kwargs(
                    solver.tokenizer,
                    max_new_tokens=settings.max_new_tokens,
                    do_sample=do_sample,
                    temperature=settings.temperature,
                    top_p=settings.top_p,
                )
                generated = solver.model.generate(
                    inputs_embeds=s_input_embeds,
                    attention_mask=s_attn_mask,
                    **gen_kwargs,
                )
                prompt_len = s_attn_mask.size(1)
                gen_ids = generated[:, prompt_len:]
                output_text = solver.tokenizer.decode(
                    gen_ids[0], skip_special_tokens=True,
                ).strip()

                # Determine finish_reason: "length" if max_new_tokens was
                # hit without producing an EOS token, "stop" otherwise.
                eos_id = solver.tokenizer.eos_token_id
                if (
                    gen_ids.shape[1] >= settings.max_new_tokens
                    and gen_ids[0, -1].item() != eos_id
                ):
                    finish_reason = "length"
                else:
                    finish_reason = "stop"

                # Exact completion token count
                completion_token_count = gen_ids.shape[1]

                logger.info(f"Solver output ({len(output_text)} chars)")
                return InferenceResult(
                    text=output_text,
                    finish_reason=finish_reason,
                    prompt_token_count=prompt_token_count,
                    completion_token_count=completion_token_count,
                )
            else:
                # ── FEEDBACK: produce latents for next planner round ───
                logger.info(
                    "Solver feedback stage -- producing feedback latents"
                )
                solver_hidden = base.autoregressive_latent_rollout(
                    model=solver.model,
                    rollout_inner_adapter=solver.inner_adapter,
                    input_embeds=s_input_embeds,
                    attention_mask=s_attn_mask,
                    latent_steps=settings.latent_length,
                )
                solver_self = base.run_inner_adapter(
                    solver.inner_adapter, solver_hidden,
                    output_dtype=solver_dtype,
                )
                feedback_latents = base.run_outer_adapter(
                    outer_31, solver_self, output_dtype=solver_dtype,
                )
                # Cross-card transfer: move feedback to planner device
                # Shape: [1, latent_steps, planner_hidden_size]
                # -> [latent_steps, planner_hidden_size]
                feedback_to_planner = feedback_latents.to(
                    device=planner_device, dtype=planner_dtype,
                ).squeeze(0)

        # Should not reach here
        raise RuntimeError("Inference loop exited without producing output")

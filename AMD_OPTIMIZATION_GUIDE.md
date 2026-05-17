# PyTorch AMD ROCm Optimization Guide

**Target**: Dual RX 9070 (gfx1201, RDNA4), ROCm 7.2.2, PyTorch 2.12.0+rocm7.2
**Date**: May 2026

---

## 1. Flash Attention / SDPA

### Built-in PyTorch SDPA (recommended first step)

PyTorch 2.12 ships with **two ROCm flash attention backends**:

| Backend | Default? | gfx1201 Support | Source |
|---------|----------|-----------------|--------|
| AOTriton | Yes | Partial (0.11.2b has gfx120x) | Bundled in PyTorch wheel |
| CK (Composable Kernel) | No | Limited (gfx942/gfx950 primarily) | `TORCH_ROCM_FA_PREFER_CK=1` |

**Critical**: The CK SDPA backend auto-disables for non-gfx942/gfx950 archs in PyTorch's CMake. So on RDNA4, AOTriton is your only built-in flash attention path.

**How to enable in transformers**:

```python
model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    torch_dtype="auto",
    trust_remote_code=True,
    attn_implementation="sdpa",  # <-- THIS IS THE KEY LINE
)
```

Without `attn_implementation="sdpa"`, transformers may default to `eager` attention (full O(n^2) materialization, no flash kernel). This is the **single biggest performance win** available.

**Switch between AOTriton and CK**:

```python
# Check what's available
torch.backends.cuda.is_flash_attention_available()  # Is FA built?
torch.backends.cuda.is_ck_sdpa_available()           # Is CK SDPA available?

# Prefer CK over AOTriton (if available for your arch)
torch.backends.cuda.preferred_rocm_fa_library("ck")
# Or via env var:
# TORCH_ROCM_FA_PREFER_CK=1
```

### ROCm/flash-attention package (separate install)

The AMD fork of flash-attention (github.com/ROCm/flash-attention) supports RDNA3/4 via PR #2400 (merged). Two backends:

- **CK backend** (default): Uses Composable Kernel. Forward pass works on RDNA4, backward only with `deterministic=False`. Requires CK branch `streamhpc/fmha-wmma`.
- **Triton backend**: `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE pip install flash-attn --no-build-isolation`. Requires `triton==3.5.1`.

**Verdict**: The separate flash-attn package is harder to build on RDNA4 and may not offer significant advantage over PyTorch's built-in AOTriton SDPA. Try the built-in path first.

### AOTriton versions

- `aotriton-0.11.2b` has gfx120x support (released Jan 2025)
- Active development in github.com/ROCm/aotriton with regular gfx1201 fixes
- Bundled in the ROCm PyTorch wheels -- no separate install needed

---

## 2. torch.compile

**Status**: Works for inference with `mode="reduce-overhead"`, `dynamic=False`.

**Known issues on ROCm**:
- SDPA backend eligibility check fails under `fullgraph=True` (issue #182684)
- Dynamic shapes with `torch.compile(dynamic=True)` can fail (issue #183696)
- First call triggers JIT compilation -- can take 30-60s per model

**Recommended usage**:

```python
model = torch.compile(model, mode="reduce-overhead", dynamic=False)
```

**For RecursiveMAS specifically**: The `autoregressive_latent_rollout()` has growing sequence lengths (dynamic shapes), which defeats graph caching. Only worth compiling the final `model.generate()` call. The latent rollout would need padding to fixed lengths to benefit from compile.

**Expected gain**: 10-20% on fixed-shape inference. Less for dynamic-shape latent rollout.

---

## 3. BLAS Libraries

PyTorch ROCm supports multiple BLAS backends:

```python
torch.backends.cuda.preferred_blas_library("hipblaslt")  # or "ck" or "hipblas"
```

| Backend | Use Case | gfx1201 |
|---------|----------|---------|
| hipblas | Default, stable | Works |
| hipblaslt | Tuned GEMMs, split-K | Works (PR #2230 fixed OOB for gfx1201) |
| ck | Composable Kernel GEMMs | Partial (grouped GEMM added PR #3619) |

**Environment variable**:
```bash
export TORCH_BLAS_PREFER_CUBLASLT=1  # Prefer hipBLASLt over hipBLAS
```

**cuBLAS settings for reduced precision**:
```python
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
```

---

## 4. Memory Allocation

```bash
# Reduce fragmentation -- critical for models near VRAM limits
export PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:128"

# Alternative with expandable segments (PyTorch 2.8+)
export PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"
```

Parameters:
- `garbage_collection_threshold:0.8` -- trigger GC when 80% of allocated memory is freed
- `max_split_size_mb:128` -- don't split allocations >128MB (prevents fragmentation)
- `expandable_segments:True` -- allow CUDA segments to grow (reduces overall allocation)

---

## 5. KV Cache

The RecursiveMAS gateway's `autoregressive_latent_rollout()` currently sets `use_cache=False`. This means every latent step recomputes the full prefix.

**Impact**: With 32 latent steps on a 4B model with ~500 token prompts, the latent phase does 32 full-sequence forward passes. KV cache would reduce this to 32 single-token passes (after the initial full pass).

**How to add KV cache**:

```python
# Current (no KV cache):
outputs = model(inputs_embeds=input_embeds, attention_mask=attention_mask,
                use_cache=False, output_hidden_states=True)

# With KV cache:
past_kv = None
for step in range(latent_steps):
    outputs = model(
        inputs_embeds=next_embed if past_kv is not None else input_embeds,
        attention_mask=attention_mask,
        use_cache=True,
        past_key_values=past_kv,
        output_hidden_states=True,
    )
    past_kv = outputs.past_key_values
    next_embed = run_inner_adapter(adapter, outputs.hidden_states[-1][:, -1:, :])
    attention_mask = torch.cat([attention_mask, torch.ones(..., device=...)], dim=-1)
```

**Expected gain**: ~40-50% reduction in latent phase compute.

---

## 6. Environment Variables

### Essential (already in your setup)

```bash
export CUDA_VISIBLE_DEVICES=0,1     # Avoid APU (7800X3D dev2 SIGSEGV)
export HSA_ENABLE_SDMA=0            # Prevents hangs on some RDNA setups
```

### Recommended for performance

```bash
# Memory
export PYTORCH_HIP_ALLOC_CONF="garbage_collection_threshold:0.8,max_split_size_mb:128"

# BLAS
export TORCH_BLAS_PREFER_CUBLASLT=1                # Prefer hipBLASLt
export HIP_ALLOW_FP16_REDUCTION=1                   # Allow FP16 GEMM reductions

# Flash Attention backend
# export TORCH_ROCM_FA_PREFER_CK=1                  # Try CK instead of AOTriton (may not work on gfx1201)

# Disable unused libraries
export MIOPEN_DISABLE=1                              # Not used for LLM inference
export TOKENIZERS_PARALLELISM=false                  # Avoid fork issues

# ROCm runtime
export HSA_OVERRIDE_GFX_VERSION=12.0.0              # Sometimes needed for unrecognized archs
export GPU_MAX_HEAP_SIZE=100                         # %
export GPU_MAX_ALLOC_PERCENT=100
```

### Debugging

```bash
export TORCH_SHOW_CPP_STACKTRACES=1                  # Better error traces
export TORCH_COMPILE_DEBUG=1                         # torch.compile debug output
export PYTORCH_JIT_LOG_LEVEL=debug                   # JIT compilation logging
```

---

## 7. Radeon-Specific PyTorch Wheels

AMD publishes **Radeon-optimized wheels** separate from the standard ROCm wheels:

```bash
# Standard ROCm wheels (what you currently use)
pip install torch --index-url https://download.pytorch.org/whl/rocm7.2

# Radeon-specific wheels (may include AOTriton with gfx120x support)
pip install torch --index-url https://repo.radeon.com/pytorch/latest/rocm7.2.1/linux/navi4x/
```

The Radeon-specific wheels from `repo.radeon.com` may include pre-built AOTriton kernels for gfx1201 that the standard ROCm wheels don't. **Worth testing if AOTriton doesn't work with the standard wheel.**

---

## 8. bitsandbytes

**Status**: v0.49.2+ works on ROCm 7.2 / RDNA4.

```bash
pip install bitsandbytes  # PyPI wheel works
```

**Gotchas**:
- Set `BNB_DISABLE_GPU_ARCH_CHECK=1` if it complains about unsupported arch
- 8-bit and 4-bit quantization both functional
- NF4/INT4 kernels use Triton fallback (slower than CUDA native)
- No FP4 support on RDNA4 (requires WMMA MFMA instructions)

---

## 9. What Does NOT Work on RDNA4

| Feature | Reason | Works On |
|---------|--------|----------|
| MFMA (Matrix Fused Multiply-Add) | No matrix cores in RDNA | CDNA (MI300/MI250) |
| Flash Attention 3 | Requires MFMA | CDNA |
| CK SDPA (built-in PyTorch) | Auto-disabled for non-gfx942/950 | MI300, MI355 |
| FP4/INT4 WMMA | gfx950 (CDNA4) only | MI355 |
| AITER library | MI300-only optimizations | MI300 |
| FlexAttention | No ROCm support yet | CUDA only |
| INT8 WMMA GEMM in PyTorch | RDNA4 has wmma_i8 but PyTorch doesn't use it | Untapped opportunity |

---

## 10. Optimization Priority for RecursiveMAS Gateway

| # | Change | Expected Gain | Effort | Risk |
|---|--------|---------------|--------|------|
| 1 | `attn_implementation="sdpa"` on model load | 2-4x attention speedup, 50%+ VRAM savings | 1 line | Low |
| 2 | KV cache in `autoregressive_latent_rollout` | ~50% latent phase speedup | Medium | Medium |
| 3 | `PYTORCH_HIP_ALLOC_CONF` env var | Reduced OOMs, less fragmentation | 1 line | Low |
| 4 | `allow_fp16/bf16_reduced_precision_reduction` | 5-15% GEMM speedup | 2 lines | Low |
| 5 | `TORCH_BLAS_PREFER_CUBLASLT=1` | May improve GEMM perf | 1 line | Low |
| 6 | `torch.compile` on `model.generate()` | 10-20% final decode speedup | Low | Medium |
| 7 | Test Radeon-specific PyTorch wheels | May unlock AOTriton gfx120x kernels | Medium | Low |
| 8 | `torch.compile` on latent rollout (with padding) | 10-15% if shapes are fixed | High | High |

---

## References

- PyTorch ROCm SDPA: `torch/backends/cuda/__init__.py` (preferred_rocm_fa_library, is_ck_sdpa_available)
- ROCm flash-attention: github.com/ROCm/flash-attention (PR #2400: RDNA3/4 support)
- AOTriton: github.com/ROCm/aotriton (0.11.2b: gfx120x support)
- hipBLASLt gfx1201 fixes: PR #2230/#2229
- CK grouped GEMM RDNA4: PR #3619
- AMD Radeon ROCm docs: rocm.docs.amd.com/projects/radeon-ryzen/

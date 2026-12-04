#!/usr/bin/env python3
# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.15.0",
# ]
# ///
"""
Independent Clean-Room Python 3.12 / PyTorch 2.15.0 Reference Parity Generator
for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (SIGMA2 Wave 2 Slice 2C).

Development/reference verification script ONLY — NOT a browser runtime dependency.
Pinned environment: Python 3.12.x + PyTorch 2.15.0 (enforced via PEP 723 metadata).

Reproduce `tests/fixtures/pytorch-sigma-parity.json` with 0 B diff:
  node scripts/reference/export_sigma_params.mjs [paramsDir]
  uv run scripts/reference/generate_sigma_pytorch_fixtures.py [--params-dir <paramsDir>] [--out <outPath>]

Covers ALL 15 mandatory parity categories from SIGMA0_ARCHITECTURE_AUDIT.md §13.1:
  1. Weight SHA-256 & Shape Proof (C1 26L / C2 34L FullDepth-Narrow).
  2. Layer-0 Front-End & Dual-Path A-06 Drag (z_var, sqrt(16) e_fb A_c, 64D sin/cos A_t, BF16 weir).
  3. Unit-Sphere NLCDEmbeddingMatrix (norm + 1e-8) & < 1e-6 U-Repair (0.0 vs 1e-8, arithmetic & spherical).
  4. DeepSeek-V3 YaRN + Llama-4 Query Scaling + Split-Half RoPE (effective_factor vs attention_scaling,
     pos < 16384 U-shift invariance vs controlled break at pos >= 16384, unordered KV invariance).
  5. Default-ON FP32 Op-LogitPost & replaid_disable_output_prior toggle (C, U, upstream of argmax).
  6. A-11 Scaling-Homogeneity Curve & A-10 Online Tiled Readout (<= 1 ULP at V=256 and V=1,920).
  7. Reachable Affine Steering Cone, 2D (w, tau) Inversion, Degenerate Rank 2|1|0, Unsteered e_fb, A-17.
  8. P_B=32 FP64 De Casteljau & Legacy 1024-MLP + G1/G2/G3 + U1/U2/U3 Dual Sign Flips + Paper M vs HF M+1.
  9. Masks M1-M5 & M3_alt (1x Prefix Conservation) + Layer-N_L Zero-Out Hook (0.000000 vs N_L-1 & Row 0).
  10. Mode C Self-Speculative Decoding (+a/(L'-a), III-A === III-B, lazy k_pend=1 vs HF eager k_pend=0,
      Pass-1 Q/V LoRA + wOut2Draft vs HF zero-LoRA).
  11. Mode D FP64 3-Term NELBO (finite gamma_0 min-noise endpoint, L_prior vs FP32 negative-flip cliffs,
      SNR'(t), < 1e-14 draw-order invariance, kappa_fb in {1,2} 264/128, Stream-1 causal NLL + bipolar Delta_cross).
  12. A-77 Analytic Coupled-Factor Posterior & Markov-Sufficiency Zero-SC Theorem (0.000000 e_fb invariance).
  13. A-62 2-Layer Software-BF16 Dual-Reduction Tie-Flip (d=24, d_ff=48, +12*2^-24, 0 ULP) & N1-N11 Cliffs.
  14. A-68 Tangent-Projected Repulsion + Mandatory Unit-Sphere Retraction (| ||e_v|| - 1 | <= 1e-6).
  15. Deterministic CoW CRN Branching, Mid-Session Switch Immutability & 4L Chunked-vs-Unchunked Equivalence.

100% clean-room original Python authored directly from SIGMA0_ARCHITECTURE_AUDIT.md §§3–7.
Zero NVIDIA, Hugging Face, vLLM, or external repository source code is copied.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import platform
import struct
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

PINNED_TORCH_VERSION = "2.15.0"
CANONICAL_MAGIC = "SIGMA-MINI-V1\n"
DEFAULT_PARAMS_DIR = Path("/tmp/glassweights-sigma-ref")
DEFAULT_OUT_PATH = Path("tests/fixtures/pytorch-sigma-parity.json")

torch.set_num_threads(1)


# ============================================================================
# STRICT FINITE GUARDS, BIT-EXACT FLOAT32 / BF16 HELPERS & SERIALIZERS
# ============================================================================


def assert_all_finite(t: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(t).all().item()):
        raise RuntimeError(f"Non-finite tensor value detected in {label}")


def assert_finite_scalar(val: float, label: str) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise RuntimeError(f"Non-finite scalar detected in {label}: {val!r}")
    return fval


def to_f32_list(t: torch.Tensor, label: str) -> list[float]:
    t32 = t.detach().to(torch.float32).contiguous()
    assert_all_finite(t32, label)
    return [float(x) for x in t32.reshape(-1).tolist()]


def to_f64_list(t: torch.Tensor, label: str) -> list[float]:
    t64 = t.detach().to(torch.float64).contiguous()
    assert_all_finite(t64, label)
    return [float(x) for x in t64.reshape(-1).tolist()]


def to_int_list(t: torch.Tensor) -> list[int]:
    return [int(x) for x in t.detach().to(torch.int64).reshape(-1).tolist()]


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_to_bf16_bits(x: float) -> int:
    bits = struct.unpack(">I", struct.pack(">f", float(x)))[0]
    exp = bits & 0x7F800000
    if exp == 0x7F800000:
        if (bits & 0x007FFFFF) != 0:
            return ((bits >> 16) | 0x0040) & 0xFFFF
        return (bits >> 16) & 0xFFFF
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return (rounded >> 16) & 0xFFFF


def bf16_bits_to_f32(bits16: int) -> float:
    return struct.unpack(">f", struct.pack(">I", (bits16 & 0xFFFF) << 16))[0]


def f32_to_bf16_sw(x: float) -> float:
    return bf16_bits_to_f32(f32_to_bf16_bits(x))


def float32_ordered_uint(x: float) -> int:
    bits = struct.unpack(">I", struct.pack(">f", float(x)))[0]
    if bits & 0x80000000:
        return 0x80000000 - (bits & 0x7FFFFFFF)
    return 0x80000000 + bits


def float32_ulp_distance(a: float, b: float) -> int:
    fa = f32(a)
    fb = f32(b)
    if fa == fb:
        return 0
    return abs(float32_ordered_uint(fa) - float32_ordered_uint(fb))


def max_float32_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> int:
    la = a.detach().to(torch.float32).reshape(-1).tolist()
    lb = b.detach().to(torch.float32).reshape(-1).tolist()
    if len(la) != len(lb):
        raise RuntimeError(f"ULP length mismatch: {len(la)} vs {len(lb)}")
    return max((float32_ulp_distance(x, y) for x, y in zip(la, lb)), default=0)


def randn_deterministic(shape: tuple[int, ...], seed: int, dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=dtype)


# ============================================================================
# BINARY WEIGHT LOADING & BIT-EXACT SHA-256 VERIFICATION
# ============================================================================


def load_tensor_bundle(
    params_dir: Path,
    bundle_meta: dict[str, Any],
    framing_header: str | None = None,
) -> tuple[dict[str, torch.Tensor], str | None]:
    bin_path = params_dir / bundle_meta["file"]
    if not bin_path.exists():
        raise FileNotFoundError(f"Missing exported weight binary: {bin_path}")
    raw_bytes = bin_path.read_bytes()
    if len(raw_bytes) != bundle_meta["fileBytes"]:
        raise RuntimeError(
            f"Byte length mismatch for {bin_path.name}: {len(raw_bytes)} != {bundle_meta['fileBytes']}"
        )
    actual_file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_file_sha != bundle_meta["fileSha256"]:
        raise RuntimeError(
            f"File SHA-256 mismatch for {bin_path.name}: {actual_file_sha} != {bundle_meta['fileSha256']}"
        )

    framed = hashlib.sha256() if framing_header is not None else None
    if framed is not None and framing_header is not None:
        framed.update(framing_header.encode("ascii"))

    tensors: dict[str, torch.Tensor] = {}
    for entry in bundle_meta["tensors"]:
        name = entry["name"]
        dtype_str = entry["dtype"]
        shape = tuple(int(d) for d in entry["shape"])
        offset = int(entry["byteOffset"])
        nbytes = int(entry["byteLength"])
        chunk = raw_bytes[offset : offset + nbytes]

        actual_t_sha = hashlib.sha256(chunk).hexdigest()
        if actual_t_sha != entry["sha256"]:
            raise RuntimeError(
                f"Tensor SHA-256 mismatch on {name}: {actual_t_sha} != {entry['sha256']}"
            )
        if framed is not None:
            shape_str = ",".join(str(d) for d in shape)
            framed.update(f"{name}|{dtype_str}|{shape_str}|{nbytes}\n".encode("ascii"))
            framed.update(chunk)

        if dtype_str == "float32":
            vals = struct.unpack(f"<{entry['length']}f", chunk)
            t = torch.tensor(vals, dtype=torch.float32).reshape(shape)
        elif dtype_str == "float64":
            vals = struct.unpack(f"<{entry['length']}d", chunk)
            t = torch.tensor(vals, dtype=torch.float64).reshape(shape)
        else:
            raise RuntimeError(f"Unsupported dtype {dtype_str!r} on {name}")
        assert_all_finite(t, name)
        tensors[name] = t

    framed_hex = framed.hexdigest() if framed is not None else None
    if framing_header is not None and framed_hex != bundle_meta["weightHash"]:
        raise RuntimeError(
            f"Canonical framed weightHash mismatch: computed={framed_hex} != manifest={bundle_meta['weightHash']}"
        )
    return tensors, framed_hex


# ============================================================================
# CLEAN-ROOM SIGMA MATHEMATICAL OPERATORS (DERIVED FROM AUDIT §§3–7)
# ============================================================================


def sigmoid_fp64(x: float) -> float:
    return float(torch.sigmoid(torch.tensor(x, dtype=torch.float64)).item())


def alpha_sq_fp64(gamma: float) -> float:
    return sigmoid_fp64(-gamma)


def sigma_sq_fp64(gamma: float) -> float:
    return sigmoid_fp64(gamma)


def alpha_fp64(gamma: float) -> float:
    return math.sqrt(alpha_sq_fp64(gamma))


def sigma_fp64(gamma: float) -> float:
    return math.sqrt(sigma_sq_fp64(gamma))


def z_var_fp64(gamma: float, d_e: int = 16) -> float:
    return alpha_sq_fp64(gamma) / float(d_e) + sigma_sq_fp64(gamma)


def delta_var_fp64(gamma1: float) -> float:
    """Cancellation-safe FP64 Delta_var(gamma_1) = sigma_1^2 - 1 - log(sigma_1^2) >= 0."""
    u = sigmoid_fp64(-gamma1)
    if u < 1e-4:
        return u**2 / 2.0 + u**3 / 3.0 + u**4 / 4.0 + u**5 / 5.0
    if gamma1 >= 0.0:
        return max(0.0, math.log1p(math.exp(-gamma1)) - u)
    return max(0.0, (-gamma1 + math.log1p(math.exp(gamma1))) - u)


def prior_loss_fp64(l_cand: int, d_e: int, gamma1: float) -> float:
    return 0.5 * float(l_cand) * (float(d_e) * delta_var_fp64(gamma1) + alpha_sq_fp64(gamma1))


def eval_bernstein_de_casteljau_fp64(
    t: float,
    increments: torch.Tensor,
    gamma_bounds: tuple[float, float],
    d_e: int = 16,
) -> dict[str, float]:
    """FP64 De Casteljau evaluation of P_B=32 Bernstein schedule + PyTorch autograd cross-check."""
    psi = increments.to(torch.float64)
    degree = psi.numel()
    c = torch.zeros(degree + 1, dtype=torch.float64)
    c[1:] = torch.cumsum(psi, dim=0)
    c = c / c[-1]
    c[-1] = 1.0

    t_tensor = torch.tensor(t, dtype=torch.float64, requires_grad=True)
    b = c.clone()
    for r in range(1, degree):
        b = (1.0 - t_tensor) * b[:-1] + t_tensor * b[1:]
    b0, b1 = b[0], b[1]
    gamma_tilde = (1.0 - t_tensor) * b0 + t_tensor * b1
    d_gamma_tilde_analytical = float(degree) * (b1 - b0)
    (d_gamma_tilde_autograd,) = torch.autograd.grad(gamma_tilde, t_tensor)
    if abs(float(d_gamma_tilde_analytical.item()) - float(d_gamma_tilde_autograd.item())) > 1e-12:
        raise RuntimeError("Bernstein De Casteljau derivative disagreed with torch.autograd.grad")

    g0, g1 = gamma_bounds
    span = g1 - g0
    gt = float(gamma_tilde.item())
    dgt = float(d_gamma_tilde_analytical.item())
    gamma = g0 + span * gt
    d_gamma_dt = span * dgt
    a_sq = alpha_sq_fp64(gamma)
    s_sq = sigma_sq_fp64(gamma)
    snr = math.exp(-gamma)
    return {
        "t": float(t),
        "gammaTilde": gt,
        "dGammaTildeDt": dgt,
        "gamma": gamma,
        "dGammaDt": d_gamma_dt,
        "alpha": math.sqrt(a_sq),
        "alphaSq": a_sq,
        "sigma": math.sqrt(s_sq),
        "sigmaSq": s_sq,
        "snr": snr,
        "snrPrime": -d_gamma_dt * snr,
        "zVar": a_sq / float(d_e) + s_sq,
    }


def eval_legacy_mlp_fp64(
    t: float,
    w1_raw: torch.Tensor,
    b1: torch.Tensor,
    w2_raw: torch.Tensor,
    gamma_bounds: tuple[float, float],
    d_e: int = 16,
) -> dict[str, float]:
    """Variant A Legacy NLCDNoiseSchedule 1024-MLP evaluated in FP64 with PyTorch autograd derivative."""
    w1 = F.softplus(w1_raw.to(torch.float64), beta=1.0, threshold=20.0)
    w2 = 0.01 * F.softplus(w2_raw.to(torch.float64), beta=1.0, threshold=20.0)
    b1_64 = b1.to(torch.float64)

    def g_fn(x_val: torch.Tensor) -> torch.Tensor:
        return torch.sum(w2 * torch.tanh(w1 * (x_val - 0.5) + b1_64))

    t_var = torch.tensor(t, dtype=torch.float64, requires_grad=True)
    g0_val = g_fn(torch.tensor(0.0, dtype=torch.float64))
    g1_val = g_fn(torch.tensor(1.0, dtype=torch.float64))
    gt_val = g_fn(t_var)
    denom = g1_val - g0_val
    gamma_tilde = (gt_val - g0_val) / denom
    (d_gamma_tilde,) = torch.autograd.grad(gamma_tilde, t_var)

    gt = 0.0 if t == 0.0 else (1.0 if t == 1.0 else float(torch.clamp(gamma_tilde, 0.0, 1.0).item()))
    dgt = float(d_gamma_tilde.item())
    g0, g1 = gamma_bounds
    span = g1 - g0
    gamma = g0 + span * gt
    d_gamma_dt = span * dgt
    a_sq = alpha_sq_fp64(gamma)
    s_sq = sigma_sq_fp64(gamma)
    snr = math.exp(-gamma)
    return {
        "t": float(t),
        "gammaTilde": gt,
        "dGammaTildeDt": dgt,
        "gamma": gamma,
        "dGammaDt": d_gamma_dt,
        "alpha": math.sqrt(a_sq),
        "sigma": math.sqrt(s_sq),
        "snr": snr,
        "snrPrime": -d_gamma_dt * snr,
        "zVar": a_sq / float(d_e) + s_sq,
    }


def sinusoidal_gamma_features_fp32(gamma: float, m_freq: int = 32) -> torch.Tensor:
    freqs = torch.exp(torch.linspace(-5.0, 5.0, m_freq, dtype=torch.float32))
    phase = torch.tensor(gamma, dtype=torch.float32) * freqs
    return torch.cat([torch.sin(phase), torch.cos(phase)], dim=0)


def normalize_embedding_matrix_fp32(e_raw: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = e_raw.to(torch.float32)
    norms = torch.linalg.vector_norm(m, ord=2, dim=-1, keepdim=True)
    return m / (norms + float(eps))


# ============================================================================
# DEEPSEEK-V3 YARN ROPE + LLAMA-4 QUERY SCALING + SPLIT-HALF ROTATION (S6)
# ============================================================================


def yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def build_yarn_inv_freq(
    head_dim: int,
    rope_theta: float,
    max_pos: int,
    orig_max_pos: int,
    nominal_factor: float,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    mscale: float = 1.0,
    mscale_all_dim: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """DeepSeek-V3 YaRN S6: effective_factor = max_pos/orig_max vs attention_scaling via nominal_factor."""
    half = head_dim // 2
    effective_factor = float(max_pos) / float(orig_max_pos)
    attention_scaling = yarn_get_mscale(nominal_factor, mscale) / yarn_get_mscale(
        nominal_factor, mscale_all_dim
    )

    def corr_dim(num_rot: float) -> float:
        return (head_dim * math.log(orig_max_pos / (num_rot * 2.0 * math.pi))) / (
            2.0 * math.log(rope_theta)
        )

    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), head_dim - 1)
    denom = max(float(high - low), 0.001)

    idx = torch.arange(half, dtype=torch.float64)
    base_inv_freq = float(rope_theta) ** (-2.0 * idx / float(head_dim))
    interp_inv_freq = base_inv_freq / effective_factor
    ramp = torch.clamp((idx - float(low)) / denom, 0.0, 1.0)
    extrap_mask = 1.0 - ramp
    inv_freq = interp_inv_freq * (1.0 - extrap_mask) + base_inv_freq * extrap_mask
    return inv_freq, effective_factor, attention_scaling


def apply_split_half_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    attention_scaling: float,
) -> torch.Tensor:
    """Split-half RoPE on x of shape [seq, heads, head_dim]."""
    angles = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    cos = (torch.cos(angles) * attention_scaling).to(torch.float32)[:, None, :]
    sin = (torch.sin(angles) * attention_scaling).to(torch.float32)[:, None, :]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def llama4_query_scale(positions: torch.Tensor, beta: float = 0.1, orig_max_pos: int = 16384) -> torch.Tensor:
    buckets = torch.floor(positions.to(torch.float64) / float(orig_max_pos))
    scales = torch.where(buckets > 0.0, 1.0 + beta * torch.log1p(buckets), torch.ones_like(buckets))
    return scales.to(torch.float32)


# ============================================================================
# ATTENTION MASKS (M1-M5, M3_ALT, M_III_A), LAYER-0 & FULL BACKBONE
# ============================================================================


def build_mask(
    kind: str,
    t_prefix: int,
    q_rows: int = 0,
    clean_rows: int = 0,
    block_size: int = 0,
    include_uncond: bool = False,
    candidate_len: int = 0,
) -> tuple[torch.Tensor, list[str]]:
    if kind == "M1":
        n_q = q_rows if q_rows > 0 else clean_rows
        n_k = t_prefix + n_q
        m = torch.zeros((n_q, n_k), dtype=torch.uint8)
        for i in range(n_q):
            m[i, : t_prefix + i + 1] = 1
        return m, ["R"] * n_q
    if kind == "M2":
        n_q = block_size
        n_k = t_prefix + n_q
        m = torch.ones((n_q, n_k), dtype=torch.uint8)
        return m, ["C"] * n_q
    if kind == "M3":
        n_q = 2 * block_size
        n_k = t_prefix + n_q
        m = torch.zeros((n_q, n_k), dtype=torch.uint8)
        m[:block_size, : t_prefix + block_size] = 1
        m[block_size:, t_prefix + block_size :] = 1  # 1x prefix conservation: U attends ONLY U
        return m, ["C"] * block_size + ["U"] * block_size
    if kind == "M3_alt":
        n_q = 2 * block_size
        n_k = t_prefix + n_q
        m = torch.zeros((n_q, n_k), dtype=torch.uint8)
        m[:block_size, : t_prefix + block_size] = 1
        m[block_size:, :t_prefix] = 1  # Dual-prefix penalty +L'*T
        m[block_size:, t_prefix + block_size :] = 1
        return m, ["C"] * block_size + ["U"] * block_size
    if kind == "M4":
        k = clean_rows
        n_q = k + block_size + (block_size if include_uncond else 0)
        n_k = t_prefix + n_q
        m = torch.zeros((n_q, n_k), dtype=torch.uint8)
        for i in range(k):
            m[i, : t_prefix + i + 1] = 1
        m[k : k + block_size, : t_prefix + k + block_size] = 1
        roles = ["R"] * k + ["C"] * block_size
        if include_uncond:
            m[k + block_size :, t_prefix + k + block_size :] = 1
            roles += ["U"] * block_size
        return m, roles
    if kind == "M5":
        n_q = candidate_len
        n_k = t_prefix + n_q
        m = torch.ones((n_q, n_k), dtype=torch.uint8)
        return m, ["C"] * n_q
    if kind == "M_III_A":
        n_q = 1 + block_size
        n_k = t_prefix + n_q
        m = torch.zeros((n_q, n_k), dtype=torch.uint8)
        m[0, : t_prefix + 1] = 1
        m[1:, : t_prefix + 1 + block_size] = 1
        return m, ["R"] + ["C"] * block_size
    raise ValueError(f"Unknown mask kind: {kind}")


def assemble_layer0_continuous(
    z_t: torch.Tensor,
    e_fb: torch.Tensor | None,
    gamma: float,
    use_self_cond: bool,
    w: dict[str, torch.Tensor],
    d_e: int = 16,
    apply_bf16_weir: bool = False,
) -> dict[str, Any]:
    vz = z_var_fp64(gamma, d_e)
    z_std = math.sqrt(vz)
    x_in = (z_t.to(torch.float64) / z_std).to(torch.float32)
    phi = sinusoidal_gamma_features_fp32(gamma, 32)
    time_proj = F.linear(phi, w["a_t"])  # [d]
    h_u = F.linear(x_in, w["a_z"]) + time_proj[None, :]
    h_c = h_u.clone()
    if use_self_cond and e_fb is not None:
        sc_in = (math.sqrt(float(d_e)) * e_fb.to(torch.float64)).to(torch.float32)
        h_c = h_c + F.linear(sc_in, w["a_c"])

    h_c_bf16 = h_c.to(torch.bfloat16).to(torch.float32)
    weir_diff = (h_c_bf16 - h_c).abs()
    max_weir = float(weir_diff.max().item()) if weir_diff.numel() > 0 else 0.0
    rms_weir = float(torch.sqrt(torch.mean(weir_diff * weir_diff)).item()) if weir_diff.numel() > 0 else 0.0

    if apply_bf16_weir:
        h_c = h_c_bf16
        h_u = h_u.to(torch.bfloat16).to(torch.float32)

    return {
        "zVar": vz,
        "zStd": z_std,
        "xIn": x_in,
        "phiGamma": phi,
        "hUncond": h_u,
        "hCond": h_c,
        "maxAbsWeirDelta": max_weir,
        "rmsWeirDelta": rms_weir,
    }


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.to(torch.float64).pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (x.to(torch.float64) * inv_rms * weight.to(torch.float64)).to(torch.float32)


def run_backbone_forward(
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    input_hidden: torch.Tensor,
    mask: torch.Tensor,
    positions: torch.Tensor,
    kv_cache: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    use_drafter_lora: bool = False,
    lora_row_indices: set[int] | None = None,
    zero_out_mask: tuple[int, list[int]] | None = None,
) -> dict[str, Any]:
    """Independent clean-room PyTorch 2.15 forward pass for 26L/34L Ministral-3 Sigma backbone."""
    n_layers = int(cfg["numHiddenLayers"])
    h_q = int(cfg["numAttentionHeads"])
    h_kv = int(cfg["numKeyValueHeads"])
    d_h = int(cfg["headDim"])
    kv_group = h_q // h_kv
    eps = float(cfg["rmsNormEps"])
    orig_max_pos = int(cfg["originalMaxPositionEmbeddings"])
    llama4_beta = float(cfg["llama4ScalingBeta"])

    inv_freq, _, attn_scale = build_yarn_inv_freq(
        head_dim=d_h,
        rope_theta=float(cfg["ropeTheta"]),
        max_pos=int(cfg["maxPositionEmbeddings"]),
        orig_max_pos=orig_max_pos,
        nominal_factor=float(cfg["yarnNominalFactor"]),
        beta_fast=float(cfg["yarnBetaFast"]),
        beta_slow=float(cfg["yarnBetaSlow"]),
        mscale=float(cfg["yarnMscale"]),
        mscale_all_dim=float(cfg["yarnMscaleAllDim"]),
    )

    q_rows = input_hidden.shape[0]
    t_prefix = mask.shape[1] - q_rows
    hidden = input_hidden.to(torch.float32).clone()
    keys_out: list[torch.Tensor] = []
    values_out: list[torch.Tensor] = []
    q_scales = llama4_query_scale(positions, llama4_beta, orig_max_pos)[:, None, None]
    alpha_lora = float(w["drafter.meta"][1].item())

    for layer_idx in range(1, n_layers + 1):
        l0 = layer_idx - 1
        p = f"layers.{l0}"
        zero_rows: set[int] = set()
        if zero_out_mask is not None and zero_out_mask[0] == layer_idx:
            zero_rows = set(zero_out_mask[1])

        x_norm1 = rms_norm_fp32(hidden, w[f"{p}.norm1"], eps)
        k_cur = F.linear(x_norm1, w[f"{p}.w_k"])
        v_cur = F.linear(x_norm1, w[f"{p}.w_v"])
        q_cur = F.linear(x_norm1, w[f"{p}.w_q"])

        if use_drafter_lora and lora_row_indices:
            dp = f"drafter.layers.{l0}"
            row_list = sorted(lora_row_indices)
            x_lora = x_norm1[row_list]
            dv = alpha_lora * F.linear(F.linear(x_lora, w[f"{dp}.lora_v_a"]), w[f"{dp}.lora_v_b"])
            dq = alpha_lora * F.linear(F.linear(x_lora, w[f"{dp}.lora_q_a"]), w[f"{dp}.lora_q_b"])
            v_cur = v_cur.clone()
            q_cur = q_cur.clone()
            v_cur[row_list] = v_cur[row_list] + dv
            q_cur[row_list] = q_cur[row_list] + dq

        # RoPE on K and Q, plus Llama-4 query temperature scaling
        k_heads = apply_split_half_rope(k_cur.view(q_rows, h_kv, d_h), positions, inv_freq, attn_scale)
        q_heads = apply_split_half_rope(q_cur.view(q_rows, h_q, d_h), positions, inv_freq, attn_scale)
        q_heads = q_heads * q_scales

        k_flat = k_heads.reshape(q_rows, h_kv * d_h)
        v_flat = v_cur.reshape(q_rows, h_kv * d_h)
        keys_out.append(k_flat)
        values_out.append(v_flat)

        if zero_rows:
            for r in zero_rows:
                q_heads[r].zero_()

        # Assemble total K, V across cached prefix + current rows
        if t_prefix > 0:
            assert kv_cache is not None
            k_all = torch.cat([kv_cache[0][l0][:t_prefix], k_flat], dim=0).view(t_prefix + q_rows, h_kv, d_h)
            v_all = torch.cat([kv_cache[1][l0][:t_prefix], v_flat], dim=0).view(t_prefix + q_rows, h_kv, d_h)
        else:
            k_all = k_heads
            v_all = v_flat.view(q_rows, h_kv, d_h)

        # GQA repeat_interleave to H_q and compute exact scaled dot-product attention in FP64
        k_rep = k_all.repeat_interleave(kv_group, dim=1)  # [T+Q, H_q, d_h]
        v_rep = v_all.repeat_interleave(kv_group, dim=1)  # [T+Q, H_q, d_h]

        q_t = q_heads.permute(1, 0, 2).to(torch.float64)  # [H_q, Q, d_h]
        k_t = k_rep.permute(1, 2, 0).to(torch.float64)  # [H_q, d_h, T+Q]
        v_t = v_rep.permute(1, 0, 2).to(torch.float64)  # [H_q, T+Q, d_h]

        scores = torch.matmul(q_t, k_t) / math.sqrt(float(d_h))  # [H_q, Q, T+Q]
        allow_bool = mask.to(torch.bool)[None, :, :]
        scores = scores.masked_fill(~allow_bool, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(allow_bool, probs, torch.zeros_like(probs))
        attn = torch.matmul(probs, v_t).permute(1, 0, 2).reshape(q_rows, h_q * d_h).to(torch.float32)

        if zero_rows:
            for r in zero_rows:
                attn[r].zero_()

        hidden = hidden + F.linear(attn, w[f"{p}.w_o"])
        x_norm2 = rms_norm_fp32(hidden, w[f"{p}.norm2"], eps)
        ffn_mid = F.silu(F.linear(x_norm2, w[f"{p}.w_gate"])) * F.linear(x_norm2, w[f"{p}.w_up"])
        hidden = hidden + F.linear(ffn_mid, w[f"{p}.w_down"])

        if zero_rows:
            for r in zero_rows:
                hidden[r].zero_()

    final_hidden = rms_norm_fp32(hidden, w["final_norm"], eps)
    if zero_out_mask is not None and zero_out_mask[0] == n_layers:
        for r in zero_out_mask[1]:
            final_hidden[r].zero_()

    return {
        "preNormHidden": hidden,
        "finalHidden": final_hidden,
        "keys": keys_out,
        "values": values_out,
    }


def dense_readout(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    e_tilde: torch.Tensor,
    z_t: torch.Tensor | None,
    alpha_t: float,
    sigma_t: float,
    disable_output_prior: bool = False,
    exact_fp64_dot: bool = False,
) -> dict[str, Any]:
    if exact_fp64_dot:
        head_logits = torch.matmul(hidden.to(torch.float64), head_weight.to(torch.float64).T).to(torch.float32)
    else:
        head_logits = F.linear(hidden.to(torch.float32), head_weight.to(torch.float32))

    if not disable_output_prior:
        assert z_t is not None
        coeff = torch.tensor(alpha_t / (sigma_t * sigma_t), dtype=torch.float32)
        z_f32 = z_t.to(torch.float32)
        if exact_fp64_dot:
            prior_dot = torch.matmul(z_f32.to(torch.float64), e_tilde.to(torch.float64).T)
            prior_logits = (coeff.to(torch.float64) * prior_dot).to(torch.float32)
        else:
            prior_logits = coeff * torch.matmul(z_f32, e_tilde.to(torch.float32).T)
    else:
        prior_logits = torch.zeros_like(head_logits)

    post_logits = (head_logits + prior_logits).to(torch.float32)
    argmax_ids = torch.argmax(post_logits, dim=-1)
    probs64 = torch.softmax(post_logits.to(torch.float64), dim=-1)
    expected64 = torch.matmul(probs64, e_tilde.to(torch.float64))
    expected32 = expected64.to(torch.float32)
    max_probs = torch.max(probs64, dim=-1).values.to(torch.float32)
    log_p = torch.log_softmax(post_logits.to(torch.float64), dim=-1)
    entropies = torch.clamp(-torch.sum(probs64 * log_p, dim=-1), min=0.0).to(torch.float32)
    norms = torch.linalg.vector_norm(expected64, ord=2, dim=-1).to(torch.float32)
    return {
        "headLogits": head_logits,
        "priorLogits": prior_logits,
        "posteriorLogits": post_logits,
        "probs": probs64.to(torch.float32),
        "expectedEmbed": expected32,
        "expectedEmbedFp64": expected64,
        "argmaxTokenIds": argmax_ids,
        "maxProbs": max_probs,
        "entropies": entropies,
        "expectedEmbedNorms": norms,
    }


def tiled_readout_online_fp64_acc(
    hidden: torch.Tensor,
    head_weight: torch.Tensor,
    e_tilde: torch.Tensor,
    z_t: torch.Tensor | None,
    alpha_t: float,
    sigma_t: float,
    tile_size: int = 64,
    disable_output_prior: bool = False,
    exact_fp64_dot: bool = True,
) -> dict[str, Any]:
    """Milakov-Gimelshein online streaming readout in FP64 accumulators (<= 1 ULP vs dense)."""
    seq_len = hidden.shape[0]
    vocab_size = head_weight.shape[0]
    d_e = e_tilde.shape[1]
    coeff = torch.tensor(alpha_t / (sigma_t * sigma_t), dtype=torch.float32)
    z_f32 = z_t.to(torch.float32) if z_t is not None else None

    m = torch.full((seq_len,), float("-inf"), dtype=torch.float64)
    z_acc = torch.zeros((seq_len,), dtype=torch.float64)
    a_acc = torch.zeros((seq_len, d_e), dtype=torch.float64)
    best_ids = torch.zeros((seq_len,), dtype=torch.int64)

    for v_start in range(0, vocab_size, tile_size):
        v_end = min(v_start + tile_size, vocab_size)
        w_tile = head_weight[v_start:v_end]
        e_tile = e_tilde[v_start:v_end]
        if exact_fp64_dot:
            h_logits = torch.matmul(hidden.to(torch.float64), w_tile.to(torch.float64).T).to(torch.float32)
        else:
            h_logits = F.linear(hidden.to(torch.float32), w_tile.to(torch.float32))
        if not disable_output_prior:
            assert z_f32 is not None
            if exact_fp64_dot:
                p_dot = torch.matmul(z_f32.to(torch.float64), e_tile.to(torch.float64).T)
                p_logits = (coeff.to(torch.float64) * p_dot).to(torch.float32)
            else:
                p_logits = coeff * torch.matmul(z_f32, e_tile.to(torch.float32).T)
            t_logits = (h_logits + p_logits).to(torch.float32)
        else:
            t_logits = h_logits

        t64 = t_logits.to(torch.float64)
        tile_max, tile_argmax = torch.max(t64, dim=-1)
        m_new = torch.maximum(m, tile_max)
        improved = tile_max > m
        best_ids = torch.where(improved, tile_argmax + v_start, best_ids)

        rescale = torch.where(torch.isfinite(m), torch.exp(m - m_new), torch.zeros_like(m))
        z_acc = z_acc * rescale
        a_acc = a_acc * rescale[:, None]

        weights = torch.exp(t64 - m_new[:, None])
        z_acc = z_acc + torch.sum(weights, dim=-1)
        a_acc = a_acc + torch.matmul(weights, e_tile.to(torch.float64))
        m = m_new

    expected64 = a_acc / z_acc[:, None]
    return {
        "expectedEmbed": expected64.to(torch.float32),
        "expectedEmbedFp64": expected64,
        "argmaxTokenIds": best_ids,
        "runningMax": m,
        "runningZ": z_acc,
    }


def prefill_prompt_kv(
    w: dict[str, torch.Tensor],
    cfg: dict[str, Any],
    prompt_ids: list[int],
    prune_layer_nl: bool = False,
    keep_last_live: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, Any]]:
    k_len = len(prompt_ids)
    tok_t = torch.tensor(prompt_ids, dtype=torch.int64)
    in_hidden = w["embed_tokens"][tok_t]
    mask, _ = build_mask("M1", t_prefix=0, q_rows=k_len)
    pos = torch.arange(k_len, dtype=torch.int64)
    zero_mask = None
    if prune_layer_nl:
        end_r = k_len - 1 if keep_last_live else k_len
        if end_r > 0:
            zero_mask = (int(cfg["numHiddenLayers"]), list(range(end_r)))
    bb = run_backbone_forward(w, cfg, in_hidden, mask, pos, kv_cache=None, zero_out_mask=zero_mask)
    return [k.clone() for k in bb["keys"]], [v.clone() for v in bb["values"]], bb


# ============================================================================
# CATEGORY BUILDERS (ALL 15 MANDATORY §13.1 PARITY CATEGORIES)
# ============================================================================


def build_cat01_weights(manifest: dict[str, Any], c1_hash: str, c2_hash: str) -> dict[str, Any]:
    return {
        "format": manifest["format"],
        "c1": {
            "scale": "3b",
            "configId": "C1",
            "numHiddenLayers": manifest["c1"]["config"]["numHiddenLayers"],
            "hiddenSize": manifest["c1"]["config"]["hiddenSize"],
            "intermediateSize": manifest["c1"]["config"]["intermediateSize"],
            "qProjOutDim": manifest["c1"]["config"]["qProjOutDim"],
            "kvProjOutDim": manifest["c1"]["config"]["kvProjOutDim"],
            "vocabSize": manifest["c1"]["config"]["vocabSize"],
            "latentDim": manifest["c1"]["config"]["latentDim"],
            "sinusoidalDim": manifest["c1"]["config"]["sinusoidalDim"],
            "bernsteinDegree": manifest["c1"]["config"]["bernsteinDegree"],
            "drafterLoraRank": manifest["c1"]["config"]["drafterLoraRank"],
            "tensorCount": manifest["c1"]["tensorCount"],
            "payloadBytes": manifest["c1"]["payloadBytes"],
            "uniqueArrayBufferBytes": manifest["c1"]["uniqueArrayBufferBytes"],
            "fileSha256": manifest["c1"]["fileSha256"],
            "weightHash": c1_hash,
        },
        "c2": {
            "scale": "8b",
            "configId": "C2",
            "numHiddenLayers": manifest["c2"]["config"]["numHiddenLayers"],
            "hiddenSize": manifest["c2"]["config"]["hiddenSize"],
            "intermediateSize": manifest["c2"]["config"]["intermediateSize"],
            "qProjOutDim": manifest["c2"]["config"]["qProjOutDim"],
            "kvProjOutDim": manifest["c2"]["config"]["kvProjOutDim"],
            "vocabSize": manifest["c2"]["config"]["vocabSize"],
            "latentDim": manifest["c2"]["config"]["latentDim"],
            "sinusoidalDim": manifest["c2"]["config"]["sinusoidalDim"],
            "bernsteinDegree": manifest["c2"]["config"]["bernsteinDegree"],
            "drafterLoraRank": manifest["c2"]["config"]["drafterLoraRank"],
            "tensorCount": manifest["c2"]["tensorCount"],
            "payloadBytes": manifest["c2"]["payloadBytes"],
            "uniqueArrayBufferBytes": manifest["c2"]["uniqueArrayBufferBytes"],
            "fileSha256": manifest["c2"]["fileSha256"],
            "weightHash": c2_hash,
        },
    }


def build_cat02_layer0_and_a06(
    w1: dict[str, torch.Tensor],
    cfg1: dict[str, Any],
    w2: dict[str, torch.Tensor],
    cfg2: dict[str, Any],
) -> dict[str, Any]:
    seq_len = 4
    d_e = 16
    z1 = randn_deterministic((seq_len, d_e), seed=20201, dtype=torch.float64)
    efb1 = randn_deterministic((seq_len, d_e), seed=20202, dtype=torch.float32) * 0.25
    gamma1 = -0.85
    l0_c1 = assemble_layer0_continuous(z1, efb1, gamma1, True, w1, d_e)
    l0_c1_weir = assemble_layer0_continuous(z1, efb1, gamma1, True, w1, d_e, apply_bf16_weir=True)

    z2 = randn_deterministic((seq_len, d_e), seed=20203, dtype=torch.float64)
    efb2 = randn_deterministic((seq_len, d_e), seed=20204, dtype=torch.float32) * 0.2
    gamma2 = 1.25
    l0_c2 = assemble_layer0_continuous(z2, efb2, gamma2, True, w2, d_e)

    # Dual-path A-06 drag on C1 with clean prompt KV prefix
    prompt_ids = [1, 6, 64, 65]
    k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
    drag_gamma = -0.6
    drag_slot = 2
    delta_z = randn_deterministic((d_e,), seed=20205, dtype=torch.float64) * 0.75

    # Base M2 pass
    mask_m2, _ = build_mask("M2", t_prefix=len(prompt_ids), block_size=seq_len)
    pos_m2 = torch.arange(len(prompt_ids), len(prompt_ids) + seq_len, dtype=torch.int64)
    l0_base = assemble_layer0_continuous(z1, efb1, drag_gamma, True, w1, d_e)
    bb_base = run_backbone_forward(w1, cfg1, l0_base["hCond"], mask_m2, pos_m2, kv_cache=(k_cache, v_cache))
    ro_base = dense_readout(
        bb_base["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z1,
        alpha_fp64(drag_gamma), sigma_fp64(drag_gamma), disable_output_prior=False,
    )

    # Perturbed z
    z_pert = z1.clone()
    z_pert[drag_slot] = z_pert[drag_slot] + delta_z

    # Tier-A preview (Path 1 L0 residual delta + Path 2 Op-LogitPost update)
    z_std = math.sqrt(z_var_fp64(drag_gamma, d_e))
    dx_in = (z_pert[drag_slot] / z_std).to(torch.float32) - (z1[drag_slot] / z_std).to(torch.float32)
    l0_res_delta = F.linear(dx_in, w1["a_z"])
    l0_delta_norm = float(torch.linalg.vector_norm(l0_res_delta, ord=2).item())

    coeff = torch.tensor(alpha_fp64(drag_gamma) / sigma_sq_fp64(drag_gamma), dtype=torch.float32)
    prior_old = coeff * torch.matmul(z1[drag_slot].to(torch.float32), w1["e_tilde"].T)
    prior_new = coeff * torch.matmul(z_pert[drag_slot].to(torch.float32), w1["e_tilde"].T)
    prior_delta = prior_new - prior_old
    prev_post_logits = ro_base["headLogits"][drag_slot] + prior_new
    prev_probs64 = torch.softmax(prev_post_logits.to(torch.float64), dim=-1)
    prev_embed = torch.matmul(prev_probs64, w1["e_tilde"].to(torch.float64)).to(torch.float32)
    prev_argmax = int(torch.argmax(prev_post_logits).item())

    # Full debounced A-06 re-eval (propagates through BOTH Layer-0 z_var backbone AND Op-LogitPost)
    l0_pert = assemble_layer0_continuous(z_pert, efb1, drag_gamma, True, w1, d_e)
    bb_pert = run_backbone_forward(w1, cfg1, l0_pert["hCond"], mask_m2, pos_m2, kv_cache=(k_cache, v_cache))
    ro_pert = dense_readout(
        bb_pert["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z_pert,
        alpha_fp64(drag_gamma), sigma_fp64(drag_gamma), disable_output_prior=False,
    )
    head_diff = (ro_pert["headLogits"] - ro_base["headLogits"]).abs()
    per_slot_head_delta = torch.max(head_diff, dim=-1).values
    dragged_head_delta = float(per_slot_head_delta[drag_slot].item())
    cross_slot_head_delta = float(
        max(per_slot_head_delta[s].item() for s in range(seq_len) if s != drag_slot)
    )
    dragged_prior_delta = float(prior_delta.abs().max().item())

    return {
        "c1Layer0": {
            "seqLen": seq_len,
            "gamma": gamma1,
            "zT": to_f64_list(z1, "cat02.z1"),
            "eFb": to_f32_list(efb1, "cat02.efb1"),
            "zVar": l0_c1["zVar"],
            "xIn": to_f32_list(l0_c1["xIn"], "cat02.c1.xIn"),
            "phiGamma": to_f32_list(l0_c1["phiGamma"], "cat02.c1.phi"),
            "hUncond": to_f32_list(l0_c1["hUncond"], "cat02.c1.hU"),
            "hCond": to_f32_list(l0_c1["hCond"], "cat02.c1.hC"),
            "hCondWeirBf16": to_f32_list(l0_c1_weir["hCond"], "cat02.c1.hC_bf16"),
            "maxAbsWeirDelta": l0_c1["maxAbsWeirDelta"],
            "rmsWeirDelta": l0_c1["rmsWeirDelta"],
        },
        "c2Layer0": {
            "seqLen": seq_len,
            "gamma": gamma2,
            "zT": to_f64_list(z2, "cat02.z2"),
            "eFb": to_f32_list(efb2, "cat02.efb2"),
            "zVar": l0_c2["zVar"],
            "hUncond": to_f32_list(l0_c2["hUncond"], "cat02.c2.hU"),
            "hCond": to_f32_list(l0_c2["hCond"], "cat02.c2.hC"),
        },
        "a06DualPathDrag": {
            "promptIds": prompt_ids,
            "seqLen": seq_len,
            "gamma": drag_gamma,
            "slotIndex": drag_slot,
            "deltaZ": to_f64_list(delta_z, "cat02.deltaZ"),
            "preview": {
                "layer0ResidualDelta": to_f32_list(l0_res_delta, "cat02.preview.l0Delta"),
                "layer0DeltaNorm": l0_delta_norm,
                "logitPriorDeltaFirst32": to_f32_list(prior_delta[:32], "cat02.preview.priorDelta"),
                "previewExpectedEmbed": to_f32_list(prev_embed, "cat02.preview.eC"),
                "previewArgmaxTokenId": prev_argmax,
            },
            "fullEval": {
                "finalHidden": to_f32_list(bb_pert["finalHidden"], "cat02.full.finalHidden"),
                "expectedEmbed": to_f32_list(ro_pert["expectedEmbed"], "cat02.full.eC"),
                "argmaxTokenIds": to_int_list(ro_pert["argmaxTokenIds"]),
                "perSlotMaxAbsHeadLogitDelta": to_f32_list(per_slot_head_delta, "cat02.full.perSlot"),
                "draggedSlotHeadLogitDelta": dragged_head_delta,
                "crossSlotMaxHeadLogitDelta": cross_slot_head_delta,
                "draggedSlotPriorLogitDelta": dragged_prior_delta,
            },
        },
    }


def build_cat03_unit_sphere_and_u_repair(w1: dict[str, torch.Tensor]) -> dict[str, Any]:
    # 1. Verify e_tilde from e_raw with norm + 1e-8
    e_tilde_recomputed = normalize_embedding_matrix_fp32(w1["e_raw"], eps=1e-8)
    max_diff_etilde = float((e_tilde_recomputed - w1["e_tilde"]).abs().max().item())

    # 2. Dual edge-row test: exact 0.0 row -> norm 0.0; exact 1e-8 row -> norm 0.500000; zero NaN
    d_e = 16
    edge_raw = torch.zeros((3, d_e), dtype=torch.float32)
    edge_raw[1, 0] = 1e-8
    edge_raw[2] = randn_deterministic((d_e,), seed=30301, dtype=torch.float32)
    edge_normed = normalize_embedding_matrix_fp32(edge_raw, eps=1e-8)
    edge_norms = torch.linalg.vector_norm(edge_normed.to(torch.float64), ord=2, dim=-1)

    # 3. < 1e-6 U-repair on c1.embed_tokens (V=256, d=24) with ID 10 = 0.0 and ID 11 = [1e-8, 0, ...]
    mat = w1["embed_tokens"].clone()
    vocab_size, dim = mat.shape
    mat[10].zero_()
    mat[11].zero_()
    mat[11, 0] = 1e-8

    row_norms = torch.linalg.vector_norm(mat.to(torch.float64), ord=2, dim=-1)
    healthy_mask = row_norms >= 1e-6
    healthy_rows = mat[healthy_mask].to(torch.float64)

    # Arithmetic mean direction
    arith_mean = healthy_rows.mean(dim=0)
    arith_dir = arith_mean / torch.linalg.vector_norm(arith_mean, ord=2)

    # Intrinsic Riemannian Fréchet (Karcher) spherical mean on S^{dim-1}
    unit_rows = healthy_rows / torch.linalg.vector_norm(healthy_rows, ord=2, dim=-1, keepdim=True)
    p = unit_rows.mean(dim=0)
    p = p / torch.linalg.vector_norm(p, ord=2)
    for _ in range(24):
        dots = torch.clamp(torch.matmul(unit_rows, p), -1.0, 1.0)
        thetas = torch.acos(dots)
        tangents = unit_rows - dots[:, None] * p[None, :]
        sin_t = torch.sin(thetas)
        scale = torch.where(
            thetas < 1e-10,
            torch.ones_like(thetas),
            torch.where((math.pi - thetas) > 1e-10, thetas / torch.clamp(sin_t, min=1e-15), torch.zeros_like(thetas)),
        )
        v_mean = (scale[:, None] * tangents).mean(dim=0)
        v_norm = float(torch.linalg.vector_norm(v_mean, ord=2).item())
        if v_norm < 1e-11:
            break
        p = math.cos(v_norm) * p + (math.sin(v_norm) / v_norm) * v_mean
        p = p / torch.linalg.vector_norm(p, ord=2)
    sph_dir = p

    angle_rad = math.acos(max(-1.0, min(1.0, float(torch.dot(arith_dir, sph_dir).item()))))

    return {
        "c1ETildeMaxAbsDiff": max_diff_etilde,
        "edgeRows": {
            "raw": to_f32_list(edge_raw, "cat03.edgeRaw"),
            "normed": to_f32_list(edge_normed, "cat03.edgeNormed"),
            "norms": to_f64_list(edge_norms, "cat03.edgeNorms"),
            "zeroRowNorm": float(edge_norms[0].item()),
            "epsRowNorm": float(edge_norms[1].item()),
            "allFinite": bool(torch.isfinite(edge_normed).all().item()),
        },
        "uRepairC1": {
            "vocabSize": int(vocab_size),
            "dim": int(dim),
            "healthyRowCount": int(healthy_mask.sum().item()),
            "repairedRowIds": [int(i) for i in torch.nonzero(~healthy_mask, as_tuple=False).reshape(-1).tolist()],
            "arithmeticDirection": to_f64_list(arith_dir, "cat03.arithDir"),
            "sphericalDirection": to_f64_list(sph_dir, "cat03.sphDir"),
            "angleBetweenArithmeticAndSphericalRad": angle_rad,
            "id10GradScaleBefore": 1.0 / (0.0 + 1e-8),
            "id11GradScaleBefore": 1.0 / (float(f32(1e-8)) + 1e-8),
        },
    }


def build_cat04_yarn_llama4_rope(
    w1: dict[str, torch.Tensor],
    cfg1: dict[str, Any],
    prod_cfg_3b: dict[str, Any],
) -> dict[str, Any]:
    # 1. Miniature C1 YaRN (d_h = 4, base 4096/16384 = 0.25)
    mini_inv, mini_eff, mini_scale = build_yarn_inv_freq(
        head_dim=cfg1["headDim"],
        rope_theta=cfg1["ropeTheta"],
        max_pos=cfg1["maxPositionEmbeddings"],
        orig_max_pos=cfg1["originalMaxPositionEmbeddings"],
        nominal_factor=cfg1["yarnNominalFactor"],
    )
    # 2. Production base (4096/16384 = 0.25) and instruct (8192/16384 = 0.50), d_h = 128
    p_base_inv, p_base_eff, p_base_scale = build_yarn_inv_freq(
        head_dim=prod_cfg_3b["headDim"],
        rope_theta=prod_cfg_3b["ropeTheta"],
        max_pos=prod_cfg_3b["baseMaxPositionEmbeddings"],
        orig_max_pos=prod_cfg_3b["originalMaxPositionEmbeddings"],
        nominal_factor=prod_cfg_3b["yarnNominalFactor"],
    )
    p_inst_inv, p_inst_eff, p_inst_scale = build_yarn_inv_freq(
        head_dim=prod_cfg_3b["headDim"],
        rope_theta=prod_cfg_3b["ropeTheta"],
        max_pos=prod_cfg_3b["instructMaxPositionEmbeddings"],
        orig_max_pos=prod_cfg_3b["originalMaxPositionEmbeddings"],
        nominal_factor=prod_cfg_3b["yarnNominalFactor"],
    )
    # Also test mscale != mscale_all_dim to prove nominalFactor=16.0 feeds attention_scaling
    _, _, custom_scale = build_yarn_inv_freq(
        head_dim=4,
        rope_theta=1_000_000.0,
        max_pos=4096,
        orig_max_pos=16384,
        nominal_factor=16.0,
        mscale=1.25,
        mscale_all_dim=1.0,
    )

    # 3. Split-half rotation check on [6, 2, 4] at positions spanning < 16384 and >= 16384
    probe_positions = [0, 7, 127, 16383, 16384, 32768]
    pos_t = torch.tensor(probe_positions, dtype=torch.int64)
    x_in = randn_deterministic((len(probe_positions), 2, 4), seed=40401, dtype=torch.float32)
    x_rot = apply_split_half_rope(x_in, pos_t, mini_inv, mini_scale)
    q_scales = llama4_query_scale(pos_t, beta=0.1, orig_max_pos=16384)
    x_rot_scaled = x_rot * q_scales[:, None, None]

    # 4. End-to-end U-branch shift invariance for pos < 16384 vs controlled break at pos >= 16384
    seq_len = 4
    z_u = randn_deterministic((seq_len, 16), seed=40402, dtype=torch.float64)
    l0_u = assemble_layer0_continuous(z_u, None, -0.5, False, w1, 16)
    mask_u, _ = build_mask("M2", t_prefix=0, block_size=seq_len)

    bb_pos0 = run_backbone_forward(w1, cfg1, l0_u["hUncond"], mask_u, torch.tensor([0, 1, 2, 3], dtype=torch.int64))
    bb_pos50 = run_backbone_forward(w1, cfg1, l0_u["hUncond"], mask_u, torch.tensor([50, 51, 52, 53], dtype=torch.int64))
    bb_pos16k = run_backbone_forward(
        w1, cfg1, l0_u["hUncond"], mask_u, torch.tensor([16384, 16385, 16386, 16387], dtype=torch.int64)
    )
    diff_under_16k = float((bb_pos50["finalHidden"] - bb_pos0["finalHidden"]).abs().max().item())
    diff_at_16k = float((bb_pos16k["finalHidden"] - bb_pos0["finalHidden"]).abs().max().item())

    # 5. Unordered baked-KV prefix permutation invariance
    prompt_ids = [1, 6, 64, 65]
    k_orig, v_orig, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.int64)
    k_perm = [k[perm] for k in k_orig]
    v_perm = [v[perm] for v in v_orig]
    mask_m2, _ = build_mask("M2", t_prefix=4, block_size=seq_len)
    pos_m2 = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
    bb_kv_orig = run_backbone_forward(w1, cfg1, l0_u["hUncond"], mask_m2, pos_m2, kv_cache=(k_orig, v_orig))
    bb_kv_perm = run_backbone_forward(w1, cfg1, l0_u["hUncond"], mask_m2, pos_m2, kv_cache=(k_perm, v_perm))
    kv_perm_diff = float((bb_kv_perm["finalHidden"] - bb_kv_orig["finalHidden"]).abs().max().item())

    return {
        "miniYarn": {
            "effectiveFactor": mini_eff,
            "attentionScaling": mini_scale,
            "invFreq": to_f64_list(mini_inv, "cat04.miniInv"),
        },
        "prodBaseYarn": {
            "effectiveFactor": p_base_eff,
            "attentionScaling": p_base_scale,
            "invFreq": to_f64_list(p_base_inv, "cat04.prodBaseInv"),
        },
        "prodInstructYarn": {
            "effectiveFactor": p_inst_eff,
            "attentionScaling": p_inst_scale,
            "invFreq": to_f64_list(p_inst_inv, "cat04.prodInstInv"),
        },
        "customMscale125AttentionScaling": custom_scale,
        "splitHalfProbe": {
            "positions": probe_positions,
            "xIn": to_f32_list(x_in, "cat04.xIn"),
            "xRotated": to_f32_list(x_rot, "cat04.xRot"),
            "llama4Scales": to_f32_list(q_scales, "cat04.qScales"),
            "xRotatedScaled": to_f32_list(x_rot_scaled, "cat04.xRotScaled"),
        },
        "uShiftProbe": {
            "zU": to_f64_list(z_u, "cat04.zU"),
            "gamma": -0.5,
            "finalHiddenPos0": to_f32_list(bb_pos0["finalHidden"], "cat04.pos0"),
            "finalHiddenPos50": to_f32_list(bb_pos50["finalHidden"], "cat04.pos50"),
            "finalHiddenPos16384": to_f32_list(bb_pos16k["finalHidden"], "cat04.pos16k"),
            "maxAbsDiffPos50VsPos0": diff_under_16k,
            "maxAbsDiffPos16384VsPos0": diff_at_16k,
        },
        "kvPermutationInvariance": {
            "promptIds": prompt_ids,
            "perm": [2, 0, 3, 1],
            "maxAbsDiff": kv_perm_diff,
        },
    }


def build_cat05_logit_post_toggle(w1: dict[str, torch.Tensor], cfg1: dict[str, Any]) -> dict[str, Any]:
    prompt_ids = [1, 6, 64, 65]
    k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
    seq_len = 4
    gamma = -1.2
    alpha_t = alpha_fp64(gamma)
    sigma_t = sigma_fp64(gamma)
    # Build z_t near distinct anchors so Op-LogitPost strongly shifts logits & flips argmax upstream of MAP
    target_anchors = [42, 75, 111, 178]
    eps_noise = randn_deterministic((seq_len, 16), seed=50501, dtype=torch.float64) * 0.15
    z_t = alpha_t * w1["e_tilde"][target_anchors].to(torch.float64) + sigma_t * eps_noise
    e_fb = randn_deterministic((seq_len, 16), seed=50502, dtype=torch.float32) * 0.2

    l0 = assemble_layer0_continuous(z_t, e_fb, gamma, True, w1, 16)
    mask_m3, _ = build_mask("M3", t_prefix=len(prompt_ids), block_size=seq_len)
    packed_in = torch.cat([l0["hCond"], l0["hUncond"]], dim=0)
    pos_m3 = torch.tensor(
        [len(prompt_ids) + i for i in range(seq_len)] + [i for i in range(seq_len)],
        dtype=torch.int64,
    )
    bb = run_backbone_forward(w1, cfg1, packed_in, mask_m3, pos_m3, kv_cache=(k_cache, v_cache))
    h_c = bb["finalHidden"][:seq_len]
    h_u = bb["finalHidden"][seq_len:]

    ro_c_on = dense_readout(h_c, w1["diffusion_head"], w1["e_tilde"], z_t, alpha_t, sigma_t, disable_output_prior=False)
    ro_u_on = dense_readout(h_u, w1["diffusion_head"], w1["e_tilde"], z_t, alpha_t, sigma_t, disable_output_prior=False)
    ro_c_off = dense_readout(h_c, w1["diffusion_head"], w1["e_tilde"], z_t, alpha_t, sigma_t, disable_output_prior=True)
    ro_u_off = dense_readout(h_u, w1["diffusion_head"], w1["e_tilde"], z_t, alpha_t, sigma_t, disable_output_prior=True)

    return {
        "promptIds": prompt_ids,
        "seqLen": seq_len,
        "gamma": gamma,
        "alphaT": alpha_t,
        "sigmaT": sigma_t,
        "zT": to_f64_list(z_t, "cat05.zT"),
        "eFb": to_f32_list(e_fb, "cat05.eFb"),
        "condPriorOn": {
            "slot0PosteriorLogits": to_f32_list(ro_c_on["posteriorLogits"][0], "cat05.cOn.l0"),
            "slot0PriorLogits": to_f32_list(ro_c_on["priorLogits"][0], "cat05.cOn.p0"),
            "expectedEmbed": to_f32_list(ro_c_on["expectedEmbed"], "cat05.cOn.eC"),
            "argmaxTokenIds": to_int_list(ro_c_on["argmaxTokenIds"]),
            "maxProbs": to_f32_list(ro_c_on["maxProbs"], "cat05.cOn.maxP"),
        },
        "uncondPriorOn": {
            "slot0PosteriorLogits": to_f32_list(ro_u_on["posteriorLogits"][0], "cat05.uOn.l0"),
            "expectedEmbed": to_f32_list(ro_u_on["expectedEmbed"], "cat05.uOn.eU"),
            "argmaxTokenIds": to_int_list(ro_u_on["argmaxTokenIds"]),
        },
        "condPriorOff": {
            "slot0PosteriorLogits": to_f32_list(ro_c_off["posteriorLogits"][0], "cat05.cOff.l0"),
            "expectedEmbed": to_f32_list(ro_c_off["expectedEmbed"], "cat05.cOff.eC"),
            "argmaxTokenIds": to_int_list(ro_c_off["argmaxTokenIds"]),
        },
        "uncondPriorOff": {
            "expectedEmbed": to_f32_list(ro_u_off["expectedEmbed"], "cat05.uOff.eU"),
            "argmaxTokenIds": to_int_list(ro_u_off["argmaxTokenIds"]),
        },
    }


def build_cat06_a11_and_a10(
    w1: dict[str, torch.Tensor],
    a10_w: dict[str, torch.Tensor],
    a10_meta: dict[str, Any],
) -> dict[str, Any]:
    # 1. A-11 Scaling-Homogeneity Curve (V=256, d_e=16)
    h_slot = randn_deterministic((1, 24), seed=60601, dtype=torch.float32) * 0.9
    z_slot = randn_deterministic((1, 16), seed=60602, dtype=torch.float64) * 0.8
    gamma = -0.5
    alpha_t = alpha_fp64(gamma)
    sigma_t = sigma_fp64(gamma)
    ro_slot = dense_readout(
        h_slot, w1["diffusion_head"], w1["e_tilde"], z_slot, alpha_t, sigma_t, exact_fp64_dot=True
    )
    l_head = ro_slot["headLogits"][0].to(torch.float64)
    l_prior = ro_slot["priorLogits"][0].to(torch.float64)
    e_tilde64 = w1["e_tilde"].to(torch.float64)

    c_values = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    p_ref = torch.softmax(l_head + l_prior, dim=-1)
    ec_at_1 = torch.matmul(p_ref, e_tilde64)
    argmax_id = int(torch.argmax(l_head).item())
    argmax_anchor = e_tilde64[argmax_id]

    a11_points = []
    for c_val in c_values:
        p_c = torch.softmax(c_val * l_head + l_prior, dim=-1)
        ec_c = torch.matmul(p_c, e_tilde64)
        lin_c = c_val * ec_at_1
        a11_points.append(
            {
                "c": c_val,
                "nonlinearEmbed": to_f64_list(ec_c, f"cat06.a11.nl.{c_val}"),
                "nonlinearNorm": float(torch.linalg.vector_norm(ec_c, ord=2).item()),
                "linearRayNorm": float(torch.linalg.vector_norm(lin_c, ord=2).item()),
                "deviationNorm": float(torch.linalg.vector_norm(ec_c - lin_c, ord=2).item()),
                "distToArgmaxAnchor": float(torch.linalg.vector_norm(ec_c - argmax_anchor, ord=2).item()),
            }
        )

    # 2. A-10 Online Tiled Readout at V=256 (4 x 64 tiles)
    h_256 = randn_deterministic((4, 24), seed=60603, dtype=torch.float32) * 0.85
    z_256 = randn_deterministic((4, 16), seed=60604, dtype=torch.float64) * 0.7
    dense_256 = dense_readout(
        h_256, w1["diffusion_head"], w1["e_tilde"], z_256, alpha_t, sigma_t, exact_fp64_dot=True
    )
    tiled_256 = tiled_readout_online_fp64_acc(
        h_256, w1["diffusion_head"], w1["e_tilde"], z_256, alpha_t, sigma_t, tile_size=64, exact_fp64_dot=True
    )
    ulp_256 = max_float32_ulp_distance(tiled_256["expectedEmbed"], dense_256["expectedEmbed"])
    if ulp_256 > 1:
        raise RuntimeError(f"PyTorch A-10 V=256 exceeded 1 ULP: {ulp_256}")

    # 3. A-10 Online Tiled Readout at V=1,920 (30 x 64 tiles, exported a10 fixture)
    a10_gamma = float(a10_meta["gamma"])
    a10_alpha_t = alpha_fp64(a10_gamma)
    a10_sigma_t = sigma_fp64(a10_gamma)
    dense_1920 = dense_readout(
        a10_w["hidden"], a10_w["diffusion_head"], a10_w["e_tilde"], a10_w["z_t"],
        a10_alpha_t, a10_sigma_t, exact_fp64_dot=True,
    )
    tiled_1920 = tiled_readout_online_fp64_acc(
        a10_w["hidden"], a10_w["diffusion_head"], a10_w["e_tilde"], a10_w["z_t"],
        a10_alpha_t, a10_sigma_t, tile_size=64, exact_fp64_dot=True,
    )
    ulp_1920 = max_float32_ulp_distance(tiled_1920["expectedEmbed"], dense_1920["expectedEmbed"])
    if ulp_1920 > 1:
        raise RuntimeError(f"PyTorch A-10 V=1920 exceeded 1 ULP: {ulp_1920}")

    return {
        "a11Curve": {
            "headLogits": to_f32_list(ro_slot["headLogits"][0], "cat06.a11.head"),
            "priorLogits": to_f32_list(ro_slot["priorLogits"][0], "cat06.a11.prior"),
            "cValues": c_values,
            "argmaxTokenId": argmax_id,
            "points": a11_points,
        },
        "a10V256": {
            "seqLen": 4,
            "vocabSize": 256,
            "tileSize": 64,
            "gamma": gamma,
            "hidden": to_f32_list(h_256, "cat06.v256.h"),
            "zT": to_f64_list(z_256, "cat06.v256.z"),
            "denseExpectedEmbed": to_f32_list(dense_256["expectedEmbed"], "cat06.v256.dense"),
            "tiledExpectedEmbed": to_f32_list(tiled_256["expectedEmbed"], "cat06.v256.tiled"),
            "argmaxTokenIds": to_int_list(tiled_256["argmaxTokenIds"]),
            "maxUlpVsDense": ulp_256,
        },
        "a10V1920": {
            "seqLen": int(a10_meta["seqLen"]),
            "vocabSize": int(a10_meta["vocabSize"]),
            "tileSize": int(a10_meta["tileSize"]),
            "tileCount": int(a10_meta["tileCount"]),
            "denseExpectedEmbed": to_f32_list(dense_1920["expectedEmbed"], "cat06.v1920.dense"),
            "tiledExpectedEmbed": to_f32_list(tiled_1920["expectedEmbed"], "cat06.v1920.tiled"),
            "argmaxTokenIds": to_int_list(tiled_1920["argmaxTokenIds"]),
            "maxUlpVsDense": ulp_1920,
        },
    }


def build_cat07_steering_cone_and_a17(w1: dict[str, torch.Tensor], cfg1: dict[str, Any]) -> dict[str, Any]:
    # Well-conditioned rank-2 cone in R^16
    e_c = randn_deterministic((16,), seed=70701, dtype=torch.float64)
    e_c = 0.62 * (e_c / torch.linalg.vector_norm(e_c, ord=2))
    e_u = randn_deterministic((16,), seed=70702, dtype=torch.float64)
    e_u = 0.55 * (e_u / torch.linalg.vector_norm(e_u, ord=2))
    z_t = randn_deterministic((16,), seed=70703, dtype=torch.float64) * 0.9
    alpha_t = 0.72
    u = e_c - e_u
    v = e_c - z_t / alpha_t
    B = torch.stack([u, v], dim=1)  # [16, 2]

    # Singular values & condition number via torch.linalg.svdvals
    sv = torch.linalg.svdvals(B)
    sigma1, sigma2 = float(sv[0].item()), float(sv[1].item())
    kappa2 = sigma1 / sigma2
    q1 = u / torch.linalg.vector_norm(u, ord=2)
    v_perp = v - torch.dot(v, q1) * q1
    sin_theta = float((torch.linalg.vector_norm(v_perp, ord=2) / torch.linalg.vector_norm(v, ord=2)).item())
    q2 = v_perp / torch.linalg.vector_norm(v_perp, ord=2)
    Q2 = torch.stack([q1, q2], dim=1)  # [16, 2]
    c_perp = e_c - Q2 @ (Q2.T @ e_c)
    d_perp = float(torch.linalg.vector_norm(c_perp, ord=2).item())
    r_sec = math.sqrt(max(0.0, 1.0 - d_perp * d_perp))

    w_val, tau_val = 2.5, 0.6
    e_hat = (w_val / tau_val) * e_c + ((1.0 - w_val) / tau_val) * e_u + (1.0 - 1.0 / tau_val) * (z_t / alpha_t)
    # Verify commutativity: CFG then ST vs ST then CFG
    e_cfg_first = w_val * e_c + (1.0 - w_val) * e_u
    e_cfg_then_st = (1.0 / tau_val) * e_cfg_first + (1.0 - 1.0 / tau_val) * (z_t / alpha_t)
    if float((e_hat - e_cfg_then_st).abs().max().item()) > 1e-14:
        raise RuntimeError("Affine steering failed commutativity check")

    # Ray-sphere exit along d = e_hat - e_c
    d_ray = e_hat - e_c
    b_dot = float(torch.dot(e_c, d_ray).item())
    d_sq = float(torch.dot(d_ray, d_ray).item())
    c_gap = max(0.0, 1.0 - float(torch.dot(e_c, e_c).item()))
    s_max = (-b_dot + math.sqrt(b_dot * b_dot + d_sq * c_gap)) / d_sq
    exit_norm = float(torch.linalg.vector_norm(e_c + s_max * d_ray, ord=2).item())

    # 2D inversion interior test: point corresponding to (w=2.2, tau=0.65)
    w_t, tau_t = 2.2, 0.65
    lam_u_t = (w_t - 1.0) / tau_t
    lam_v_t = (1.0 / tau_t) - 1.0
    x_int = e_c + lam_u_t * u + lam_v_t * v
    x_int_2d = (Q2.T @ x_int).tolist()

    # Outside-cone negative-quadrant test: lambda_u = -0.4, lambda_v = 0.5 -> clamps onto ray v (w=1)
    x_out = e_c - 0.4 * u + 0.5 * v
    x_out_2d = (Q2.T @ x_out).tolist()

    # Degenerate rank cases (Guard #5)
    collinear_z = alpha_t * (e_c - 0.5 * u)  # makes v = 0.5 * u -> sin(theta)=0
    ill_cond_z = alpha_t * (e_c - (1e-4 * q2 + 0.8 * u))  # tiny orthogonal component -> kappa >= 1e3

    # 2-step Mode A U2_ddim unsteered e_fb verification
    prompt_ids = [1, 6, 64, 65]
    k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
    seq_len = 4
    z_init = randn_deterministic((seq_len, 16), seed=70704, dtype=torch.float64)
    g_bounds = (float(w1["gamma_bounds"][0].item()), float(w1["gamma_bounds"][1].item()))
    gammas = [g_bounds[1], 0.5 * (g_bounds[1] + g_bounds[0]), g_bounds[0]]

    # Step 0 (e_fb = 0)
    mask_m3, _ = build_mask("M3", t_prefix=4, block_size=seq_len)
    pos_m3 = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3], dtype=torch.int64)
    l0_s0 = assemble_layer0_continuous(z_init, torch.zeros((seq_len, 16), dtype=torch.float32), gammas[0], True, w1, 16)
    bb_s0 = run_backbone_forward(w1, cfg1, torch.cat([l0_s0["hCond"], l0_s0["hUncond"]], dim=0), mask_m3, pos_m3, kv_cache=(k_cache, v_cache))
    ro_c0 = dense_readout(bb_s0["finalHidden"][:seq_len], w1["diffusion_head"], w1["e_tilde"], z_init, alpha_fp64(gammas[0]), sigma_fp64(gammas[0]))
    ro_u0 = dense_readout(bb_s0["finalHidden"][seq_len:], w1["diffusion_head"], w1["e_tilde"], z_init, alpha_fp64(gammas[0]), sigma_fp64(gammas[0]))
    ec0 = ro_c0["expectedEmbed"]  # UNSTEERED e_fb carry!
    eu0 = ro_u0["expectedEmbed"]
    w_run, tau_run = 2.5, 0.65
    ehat0 = (w_run / tau_run) * ec0.to(torch.float64) + ((1.0 - w_run) / tau_run) * eu0.to(torch.float64) + (1.0 - 1.0 / tau_run) * (z_init / alpha_fp64(gammas[0]))
    eta0 = -math.expm1(0.5 * (gammas[1] - gammas[0]))
    z_step1 = (1.0 - eta0) * (alpha_fp64(gammas[1]) / alpha_fp64(gammas[0])) * z_init + eta0 * alpha_fp64(gammas[1]) * ehat0

    # Step 1 (e_fb = ec0 unsteered!)
    l0_s1 = assemble_layer0_continuous(z_step1, ec0, gammas[1], True, w1, 16)
    bb_s1 = run_backbone_forward(w1, cfg1, torch.cat([l0_s1["hCond"], l0_s1["hUncond"]], dim=0), mask_m3, pos_m3, kv_cache=(k_cache, v_cache))
    ro_c1 = dense_readout(bb_s1["finalHidden"][:seq_len], w1["diffusion_head"], w1["e_tilde"], z_step1, alpha_fp64(gammas[1]), sigma_fp64(gammas[1]))

    return {
        "rank2Cone": {
            "eC": to_f64_list(e_c, "cat07.eC"),
            "eU": to_f64_list(e_u, "cat07.eU"),
            "zT": to_f64_list(z_t, "cat07.zT"),
            "alphaT": alpha_t,
            "w": w_val,
            "tau": tau_val,
            "eHat": to_f64_list(e_hat, "cat07.eHat"),
            "normEHat": float(torch.linalg.vector_norm(e_hat, ord=2).item()),
            "escapesUnitBall": bool(torch.linalg.vector_norm(e_hat, ord=2).item() > 1.0),
            "sphereExitParam": s_max,
            "sphereExitNorm": exit_norm,
            "singularValues": [sigma1, sigma2],
            "conditionNumber": kappa2,
            "sinThetaUV": sin_theta,
            "dPerp": d_perp,
            "rSec": r_sec,
            "interiorTargetW": w_t,
            "interiorTargetTau": tau_t,
            "interiorPoint2D": x_int_2d,
            "outsideConePoint2D": x_out_2d,
        },
        "degenerateInputs": {
            "collinearZ": to_f64_list(collinear_z, "cat07.colZ"),
            "illCondZ": to_f64_list(ill_cond_z, "cat07.illZ"),
        },
        "unsteeredSelfCond2Step": {
            "promptIds": prompt_ids,
            "seqLen": seq_len,
            "guidanceScale": w_run,
            "scoreTemp": tau_run,
            "zInit": to_f64_list(z_init, "cat07.zInit"),
            "step0ECond": to_f32_list(ec0, "cat07.ec0"),
            "step0EHat": to_f64_list(ehat0, "cat07.ehat0"),
            "step1Z": to_f64_list(z_step1, "cat07.z1"),
            "step1ECond": to_f32_list(ro_c1["expectedEmbed"], "cat07.ec1"),
        },
        "a17RowTableL8": {
            "unguided_or_st": [8, 8],
            "emb_cfg_with_st": [16, 16],
            "prenorm_lcfg": [8, 16],
            "prenorm_lt": [8, 16],
            "prenorm_lt_with_emb_cfg": [16, 24],
        },
    }


def build_cat08_schedules_grids_samplers(
    w1: dict[str, torch.Tensor],
    cfg1: dict[str, Any],
    w2: dict[str, torch.Tensor],
    presets: dict[str, list[float]],
) -> dict[str, Any]:
    g_c1 = (float(w1["gamma_bounds"][0].item()), float(w1["gamma_bounds"][1].item()))
    g_c2 = (float(w2["gamma_bounds"][0].item()), float(w2["gamma_bounds"][1].item()))
    t_points = [0.0, 0.05, 0.125, 0.25, 0.5, 0.75, 0.875, 0.95, 1.0]

    bern_c1 = [eval_bernstein_de_casteljau_fp64(t, w1["bernstein_increments"], g_c1) for t in t_points]
    bern_c2 = [eval_bernstein_de_casteljau_fp64(t, w2["bernstein_increments"], g_c2) for t in t_points]

    mlp_ts = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    mlp_c1 = [
        eval_legacy_mlp_fp64(t, w1["legacy_mlp.w1"], w1["legacy_mlp.b1"], w1["legacy_mlp.w2"], g_c1)
        for t in mlp_ts
    ]

    # Grids G1, G2, G3 (steps = 8, rho = 7)
    steps = 8
    rho = 7.0
    g1_gammas = [
        eval_bernstein_de_casteljau_fp64(1.0 - i / steps, w1["bernstein_increments"], g_c1)["gamma"]
        for i in range(steps + 1)
    ]
    g2_gammas = [g_c1[1] - (i / steps) * (g_c1[1] - g_c1[0]) for i in range(steps + 1)]
    s_max_root = math.exp(g_c1[1] / (2.0 * rho))
    s_min_root = math.exp(g_c1[0] / (2.0 * rho))
    g3_gammas = [
        g_c1[1] if i == 0 else (g_c1[0] if i == steps else 2.0 * rho * math.log((1.0 - i / steps) * s_max_root + (i / steps) * s_min_root))
        for i in range(steps + 1)
    ]

    # Samplers U1 / U2 / U3 and dual sign-flip thresholds
    z_t = randn_deterministic((2, 16), seed=80801, dtype=torch.float64)
    e_tgt = randn_deterministic((2, 16), seed=80802, dtype=torch.float64) * 0.4
    eps = randn_deterministic((2, 16), seed=80803, dtype=torch.float64)
    gamma_t, gamma_s = 1.2, 0.2
    alpha_t, alpha_s, sigma_s = alpha_fp64(gamma_t), alpha_fp64(gamma_s), sigma_fp64(gamma_s)
    kappa = -math.expm1(gamma_s - gamma_t)
    eta = -math.expm1(0.5 * (gamma_s - gamma_t))

    def u1_step(tau: float) -> dict[str, Any]:
        cz = (1.0 - kappa / tau) * (alpha_s / alpha_t)
        ce = (kappa / tau) * alpha_s
        nstd = sigma_s * math.sqrt(kappa)
        z_next = cz * z_t + ce * e_tgt + nstd * eps
        return {
            "tau": tau,
            "thresholdKappa": kappa,
            "coeffZ": cz,
            "coeffE": ce,
            "noiseStd": nstd,
            "isSignFlipped": tau < kappa,
            "zNext": to_f64_list(z_next, f"cat08.u1.{tau}"),
        }

    def u2_step(tau: float) -> dict[str, Any]:
        cz = (1.0 - eta / tau) * (alpha_s / alpha_t)
        ce = (eta / tau) * alpha_s
        z_next = cz * z_t + ce * e_tgt
        return {
            "tau": tau,
            "thresholdEta": eta,
            "coeffZ": cz,
            "coeffE": ce,
            "isSignFlipped": tau < eta,
            "zNext": to_f64_list(z_next, f"cat08.u2.{tau}"),
        }

    z_u3 = alpha_s * e_tgt + sigma_s * eps

    # Canonical Sigma-unreg-3B DDIM-32 eta (~0.1862)
    unreg_g0, unreg_g1 = presets["sigma_unreg_3b"]
    unreg_dg = (unreg_g0 - unreg_g1) / 32.0
    unreg_ddim32_eta = -math.expm1(0.5 * unreg_dg)

    # End-to-end Mode A' U3: Paper Alg. 3 (M=2 passes) vs HF generate (M+1=3 passes) on C1
    prompt_ids = [1, 6, 64, 65]
    k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
    seq_len = 4
    M = 2
    mask_m2, _ = build_mask("M2", t_prefix=4, block_size=seq_len)
    pos_m2 = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
    base_eps0 = randn_deterministic((seq_len, 16), seed=80804, dtype=torch.float64)
    step_eps0 = randn_deterministic((seq_len, 16), seed=80805, dtype=torch.float64)
    step_eps1 = randn_deterministic((seq_len, 16), seed=80806, dtype=torch.float64)

    def run_dmd_variant(variant: str) -> dict[str, Any]:
        span = g_c1[1] - g_c1[0]
        n_passes = M if variant == "paper_alg3_M" else M + 1
        pass_gammas = [
            g_c1[1] if j == 0 else (g_c1[0] if j == M else g_c1[1] - (j / M) * span)
            for j in range(n_passes)
        ]
        init_scale = sigma_fp64(g_c1[1]) if variant == "paper_alg3_M" else 1.0
        z_cur = base_eps0 * init_scale
        e_fb = torch.zeros((seq_len, 16), dtype=torch.float32)
        step_noises = [step_eps0, step_eps1]
        for j in range(n_passes - 1):
            gt, gs = pass_gammas[j], pass_gammas[j + 1]
            l0 = assemble_layer0_continuous(z_cur, e_fb, gt, True, w1, 16)
            bb = run_backbone_forward(w1, cfg1, l0["hCond"], mask_m2, pos_m2, kv_cache=(k_cache, v_cache))
            ro = dense_readout(bb["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z_cur, alpha_fp64(gt), sigma_fp64(gt))
            e_fb = ro["expectedEmbed"]
            z_cur = alpha_fp64(gs) * e_fb.to(torch.float64) + sigma_fp64(gs) * step_noises[j]
        g_fin = pass_gammas[-1]
        l0_f = assemble_layer0_continuous(z_cur, e_fb, g_fin, True, w1, 16)
        bb_f = run_backbone_forward(w1, cfg1, l0_f["hCond"], mask_m2, pos_m2, kv_cache=(k_cache, v_cache))
        ro_f = dense_readout(bb_f["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z_cur, alpha_fp64(g_fin), sigma_fp64(g_fin))
        return {
            "variant": variant,
            "numPasses": n_passes,
            "initNoiseScale": init_scale,
            "passGammas": pass_gammas,
            "haltsAtGamma": g_fin,
            "finalZT": to_f64_list(z_cur, f"cat08.dmd.{variant}.z"),
            "slot0HeadLogits": to_f32_list(ro_f["headLogits"][0], f"cat08.dmd.{variant}.h0"),
            "slot0TerminalLogits": to_f32_list(ro_f["posteriorLogits"][0], f"cat08.dmd.{variant}.l0"),
            "committedTokenIds": to_int_list(ro_f["argmaxTokenIds"]),
        }

    return {
        "bernsteinC1": bern_c1,
        "bernsteinC2": bern_c2,
        "legacyMlpC1": mlp_c1,
        "grids": {
            "steps": steps,
            "rho": rho,
            "G1": g1_gammas,
            "G2": g2_gammas,
            "G3": g3_gammas,
        },
        "samplers": {
            "gammaT": gamma_t,
            "gammaS": gamma_s,
            "zT": to_f64_list(z_t, "cat08.zT"),
            "eTarget": to_f64_list(e_tgt, "cat08.eTgt"),
            "eps": to_f64_list(eps, "cat08.eps"),
            "u1NoFlip": u1_step(0.85),
            "u1Flipped": u1_step(0.40),
            "u2NoFlip": u2_step(0.65),
            "u2Flipped": u2_step(0.25),
            "u3ZNext": to_f64_list(z_u3, "cat08.u3"),
            "unregDdim32Eta": unreg_ddim32_eta,
        },
        "modeAPrimeDmd": {
            "promptIds": prompt_ids,
            "seqLen": seq_len,
            "numPhases": M,
            "baseEps0": to_f64_list(base_eps0, "cat08.dmd.eps0"),
            "stepNoises": [
                to_f64_list(step_eps0, "cat08.dmd.se0"),
                to_f64_list(step_eps1, "cat08.dmd.se1"),
            ],
            "paperAlg3": run_dmd_variant("paper_alg3_M"),
            "hfGenerate": run_dmd_variant("hf_generate_M_plus_1"),
        },
    }


def build_cat09_masks_and_layer_nl_hook(w1: dict[str, torch.Tensor], cfg1: dict[str, Any]) -> dict[str, Any]:
    T, k, lp, l_cand = 6, 3, 4, 5
    mask_specs = [
        ("M1", dict(t_prefix=T, q_rows=lp)),
        ("M2", dict(t_prefix=T, block_size=lp)),
        ("M3", dict(t_prefix=T, block_size=lp)),
        ("M3_alt", dict(t_prefix=T, block_size=lp)),
        ("M4_noU", dict(t_prefix=T, clean_rows=k, block_size=lp, include_uncond=False)),
        ("M4_withU", dict(t_prefix=T, clean_rows=k, block_size=lp, include_uncond=True)),
        ("M5", dict(t_prefix=T, candidate_len=l_cand)),
        ("M_III_A", dict(t_prefix=T, block_size=lp)),
    ]
    masks_out = {}
    for label, kw in mask_specs:
        kind = "M4" if label.startswith("M4") else label
        m, roles = build_mask(kind, **kw)
        masks_out[label] = {
            "numQueries": int(m.shape[0]),
            "numKeys": int(m.shape[1]),
            "allowedPairs": int(m.sum().item()),
            "allow": to_int_list(m),
            "queryRoles": roles,
        }

    # Live Layer-N_L Zero-Out Hook on C1 (26L) fused M4 (T=4, k=2 clean rows + L'=4 noisy rows)
    prompt_ids = [1, 6, 64, 65]
    k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
    clean_ids = [67, 68]
    seq_len = 4
    z_m4 = randn_deterministic((seq_len, 16), seed=90901, dtype=torch.float64)
    l0_m4 = assemble_layer0_continuous(z_m4, None, 0.2, False, w1, 16)
    clean_h = w1["embed_tokens"][torch.tensor(clean_ids, dtype=torch.int64)]
    packed = torch.cat([clean_h, l0_m4["hCond"]], dim=0)
    mask_m4, _ = build_mask("M4", t_prefix=4, clean_rows=2, block_size=seq_len, include_uncond=False)
    pos_m4 = torch.arange(4, 4 + 2 + seq_len, dtype=torch.int64)

    bb_base = run_backbone_forward(w1, cfg1, packed, mask_m4, pos_m4, kv_cache=(k_cache, v_cache))
    bb_pruned_nl = run_backbone_forward(
        w1, cfg1, packed, mask_m4, pos_m4, kv_cache=(k_cache, v_cache), zero_out_mask=(26, [0, 1])
    )
    bb_pruned_nl_m1 = run_backbone_forward(
        w1, cfg1, packed, mask_m4, pos_m4, kv_cache=(k_cache, v_cache), zero_out_mask=(25, [0, 1])
    )

    nl_noisy_diff = float((bb_pruned_nl["finalHidden"][2:] - bb_base["finalHidden"][2:]).abs().max().item())
    nl_kv_diff = max(
        max(
            float((bb_pruned_nl["keys"][l][:2] - bb_base["keys"][l][:2]).abs().max().item()),
            float((bb_pruned_nl["values"][l][:2] - bb_base["values"][l][:2]).abs().max().item()),
        )
        for l in range(26)
    )
    nl_m1_noisy_diff = float((bb_pruned_nl_m1["finalHidden"][2:] - bb_base["finalHidden"][2:]).abs().max().item())
    nl_m1_kv26_diff = max(
        float((bb_pruned_nl_m1["keys"][25][:2] - bb_base["keys"][25][:2]).abs().max().item()),
        float((bb_pruned_nl_m1["values"][25][:2] - bb_base["values"][25][:2]).abs().max().item()),
    )

    if nl_noisy_diff != 0.0 or nl_kv_diff != 0.0:
        raise RuntimeError(f"Layer-N_L zero-out was not exact 0.0: noisy={nl_noisy_diff}, kv={nl_kv_diff}")

    # Mode C III-A Row 0 pruned at Layer-N_L corrupts ar_head logits to exact 0.0
    bonus_id = 68
    mask_iiia, _ = build_mask("M_III_A", t_prefix=4, block_size=seq_len)
    pos_iiia = torch.arange(4, 4 + 1 + seq_len, dtype=torch.int64)
    packed_iiia = torch.cat([w1["embed_tokens"][torch.tensor([bonus_id], dtype=torch.int64)], l0_m4["hCond"]], dim=0)
    bb_iiia_live = run_backbone_forward(w1, cfg1, packed_iiia, mask_iiia, pos_iiia, kv_cache=(k_cache, v_cache))
    bb_iiia_zero = run_backbone_forward(
        w1, cfg1, packed_iiia, mask_iiia, pos_iiia, kv_cache=(k_cache, v_cache), zero_out_mask=(26, [0])
    )
    row0_live_logits = F.linear(bb_iiia_live["finalHidden"][:1], w1["ar_head"])
    row0_zero_logits = F.linear(bb_iiia_zero["finalHidden"][:1], w1["ar_head"])

    return {
        "maskParams": {"T": T, "k": k, "blockSize": lp, "candidateLen": l_cand},
        "masks": masks_out,
        "deadDenseFraction3B": [35, 37],
        "deadDenseFraction8B": [25, 26],
        "layerNLHook": {
            "promptIds": prompt_ids,
            "cleanIds": clean_ids,
            "seqLen": seq_len,
            "gamma": 0.2,
            "zM4": to_f64_list(z_m4, "cat09.zM4"),
            "baseNoisyFinalHidden": to_f32_list(bb_base["finalHidden"][2:], "cat09.baseNoisy"),
            "prunedNLNoisyDiff": nl_noisy_diff,
            "prunedNLKvDiff": nl_kv_diff,
            "prunedNLM1NoisyFinalHidden": to_f32_list(bb_pruned_nl_m1["finalHidden"][2:], "cat09.nlm1Noisy"),
            "prunedNLM1NoisyDiff": nl_m1_noisy_diff,
            "prunedNLM1Kv26Diff": nl_m1_kv26_diff,
            "iiiaRow0LiveMaxAbs": float(row0_live_logits.abs().max().item()),
            "iiiaRow0PrunedMaxAbs": float(row0_zero_logits.abs().max().item()),
        },
    }


def build_cat10_mode_c(w1: dict[str, torch.Tensor], cfg1: dict[str, Any]) -> dict[str, Any]:
    prompt_ids = [1, 6, 64, 65]  # T_hist = 4
    pending_bonus = 68  # T_curr = 5
    l_prime = 4
    gamma1 = float(w1["gamma_bounds"][1].item())
    alpha1, sigma1 = alpha_fp64(gamma1), sigma_fp64(gamma1)
    draft_z1 = randn_deterministic((l_prime, 16), seed=10101, dtype=torch.float64)

    def run_round(schedule: str, drafter_mode: str, z1_in: torch.Tensor) -> dict[str, Any]:
        k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids)
        t_hist = len(prompt_ids)
        t_curr = t_hist + 1
        use_lora = drafter_mode == "paper_lora"
        draft_head = w1["drafter.w_out2_draft"] if use_lora else w1["diffusion_head"]
        l0_draft = assemble_layer0_continuous(z1_in, None, gamma1, False, w1, 16)
        bonus_h = w1["embed_tokens"][torch.tensor([pending_bonus], dtype=torch.int64)]

        if schedule == "III-A":
            mask1, _ = build_mask("M_III_A", t_prefix=t_hist, block_size=l_prime)
            pos1 = torch.arange(t_hist, t_hist + 1 + l_prime, dtype=torch.int64)
            fused_in = torch.cat([bonus_h, l0_draft["hCond"]], dim=0)
            lora_rows = set(range(1, 1 + l_prime)) if use_lora else None
            bb1 = run_backbone_forward(
                w1, cfg1, fused_in, mask1, pos1, kv_cache=(k_cache, v_cache),
                use_drafter_lora=use_lora, lora_row_indices=lora_rows,
            )
            k_cache = [torch.cat([k_cache[l], bb1["keys"][l][:1]], dim=0) for l in range(26)]
            v_cache = [torch.cat([v_cache[l], bb1["values"][l][:1]], dim=0) for l in range(26)]
            row0_logits = F.linear(bb1["finalHidden"][:1], w1["ar_head"])
            draft_hidden = bb1["finalHidden"][1:]
            active_rows = 1 + l_prime
            attn_pairs = int(mask1.sum().item())
            call_count = 1
        else:
            # Call 0: clean bonus M1 (LoRA OFF)
            mask0, _ = build_mask("M1", t_prefix=t_hist, q_rows=1)
            pos0 = torch.tensor([t_hist], dtype=torch.int64)
            bb0 = run_backbone_forward(w1, cfg1, bonus_h, mask0, pos0, kv_cache=(k_cache, v_cache))
            k_cache = [torch.cat([k_cache[l], bb0["keys"][l]], dim=0) for l in range(26)]
            v_cache = [torch.cat([v_cache[l], bb0["values"][l]], dim=0) for l in range(26)]
            row0_logits = F.linear(bb0["finalHidden"], w1["ar_head"])

            # Call 1: draft M2 (LoRA ON iff paper_lora)
            mask1, _ = build_mask("M2", t_prefix=t_curr, block_size=l_prime)
            pos1 = torch.arange(t_curr, t_curr + l_prime, dtype=torch.int64)
            lora_rows = set(range(l_prime)) if use_lora else None
            bb1 = run_backbone_forward(
                w1, cfg1, l0_draft["hCond"], mask1, pos1, kv_cache=(k_cache, v_cache),
                use_drafter_lora=use_lora, lora_row_indices=lora_rows,
            )
            draft_hidden = bb1["finalHidden"]
            if schedule == "III-B":
                active_rows = 1 + l_prime
                attn_pairs = int(mask0.sum().item()) + int(mask1.sum().item())
                call_count = 2
            else:
                # hf_eager flushed incoming bonus pre-round; steady-state calls are draft + verify + eager bonus
                active_rows = l_prime
                attn_pairs = int(mask1.sum().item())
                call_count = 1

        ro_draft = dense_readout(draft_hidden, draft_head, w1["e_tilde"], z1_in, alpha1, sigma1, disable_output_prior=False)
        draft_ids = ro_draft["argmaxTokenIds"]

        # Pass 2: causal M1 verify (LoRA STRICTLY OFF)
        mask_v, _ = build_mask("M1", t_prefix=t_curr, q_rows=l_prime)
        pos_v = torch.arange(t_curr, t_curr + l_prime, dtype=torch.int64)
        ver_in = w1["embed_tokens"][draft_ids]
        bb_v = run_backbone_forward(w1, cfg1, ver_in, mask_v, pos_v, kv_cache=(k_cache, v_cache))
        verify_logits = F.linear(bb_v["finalHidden"], w1["ar_head"])
        active_rows += l_prime
        attn_pairs += int(mask_v.sum().item())
        call_count += 1

        v_star_logits = torch.cat([row0_logits, verify_logits], dim=0)
        v_star_ids = torch.argmax(v_star_logits, dim=-1)
        a = l_prime
        for j in range(l_prime):
            if int(draft_ids[j].item()) != int(v_star_ids[j].item()):
                a = j
                break
        bonus_out = int(v_star_ids[a].item())

        # Retain strictly +a draft KV slots
        if a > 0:
            k_cache = [torch.cat([k_cache[l], bb_v["keys"][l][:a]], dim=0) for l in range(26)]
            v_cache = [torch.cat([v_cache[l], bb_v["values"][l][:a]], dim=0) for l in range(26)]

        if schedule == "hf_eager":
            bonus_pos = t_curr + a
            mask_b, _ = build_mask("M1", t_prefix=bonus_pos, q_rows=1)
            pos_b = torch.tensor([bonus_pos], dtype=torch.int64)
            b_in = w1["embed_tokens"][torch.tensor([bonus_out], dtype=torch.int64)]
            bb_b = run_backbone_forward(w1, cfg1, b_in, mask_b, pos_b, kv_cache=(k_cache, v_cache))
            k_cache = [torch.cat([k_cache[l], bb_b["keys"][l]], dim=0) for l in range(26)]
            v_cache = [torch.cat([v_cache[l], bb_b["values"][l]], dim=0) for l in range(26)]
            active_rows += 1
            attn_pairs += int(mask_b.sum().item())
            call_count += 1
            k_pend_out = 0
        else:
            k_pend_out = 1

        return {
            "schedule": schedule,
            "drafterMode": drafter_mode,
            "callCount": call_count,
            "activeRows": active_rows,
            "attentionPairs": attn_pairs,
            "kPendOut": k_pend_out,
            "kvMaterializedEnd": int(k_cache[0].shape[0]),
            "committedLenEnd": t_curr + a + 1,
            "acceptedLen": a,
            "evictedLen": l_prime - a,
            "bonusTokenId": bonus_out,
            "draftTokenIds": to_int_list(draft_ids),
            "vStarTokenIds": to_int_list(v_star_ids),
            "row0LogitsFirst32": to_f32_list(row0_logits[0, :32], f"cat10.{schedule}.row0"),
            "draftSlot0LogitsFirst32": to_f32_list(ro_draft["posteriorLogits"][0, :32], f"cat10.{schedule}.d0"),
            "verifySlot0LogitsFirst32": to_f32_list(verify_logits[0, :32], f"cat10.{schedule}.v0"),
            "layer26LastKvK": to_f32_list(k_cache[25][-1], f"cat10.{schedule}.k26"),
            "layer26LastKvV": to_f32_list(v_cache[25][-1], f"cat10.{schedule}.v26"),
        }

    iii_a_lora = run_round("III-A", "paper_lora", draft_z1)
    iii_b_lora = run_round("III-B", "paper_lora", draft_z1)
    hf_zero = run_round("hf_eager", "hf_zero_lora", draft_z1)

    if iii_a_lora["draftTokenIds"] != iii_b_lora["draftTokenIds"]:
        raise RuntimeError("PyTorch III-A != III-B draftTokenIds")
    if iii_a_lora["attentionPairs"] != iii_b_lora["attentionPairs"]:
        raise RuntimeError("PyTorch III-A != III-B attentionPairs")

    # Also construct a natural partial-acceptance (a = 2, evict L'-2 = 2) Mode C round
    # by computing the exact greedy AR continuation [tok0, tok1] and steering z1[0], z1[1]
    # along E_tilde[tok0], E_tilde[tok1] so Op-LogitPost produces natural 2-token acceptance!
    k_ar, v_ar, _ = prefill_prompt_kv(w1, cfg1, prompt_ids + [pending_bonus])
    tok0 = iii_a_lora["vStarTokenIds"][0]
    m_ar1, _ = build_mask("M1", t_prefix=len(prompt_ids) + 1, q_rows=1)
    bb_ar1 = run_backbone_forward(
        w1, cfg1, w1["embed_tokens"][torch.tensor([tok0], dtype=torch.int64)],
        m_ar1, torch.tensor([len(prompt_ids) + 1], dtype=torch.int64), kv_cache=(k_ar, v_ar),
    )
    tok1 = int(torch.argmax(F.linear(bb_ar1["finalHidden"], w1["ar_head"])[0]).item())
    draft_z1_acc2 = draft_z1.clone()
    draft_z1_acc2[0] = 200.0 * w1["e_tilde"][tok0].to(torch.float64)
    draft_z1_acc2[1] = 200.0 * w1["e_tilde"][tok1].to(torch.float64)
    # Guarantee slot 2 mismatches by picking a distinct non-greedy token anchor
    draft_z1_acc2[2] = 200.0 * w1["e_tilde"][(tok1 + 7) % 256].to(torch.float64)
    iii_a_acc2 = run_round("III-A", "paper_lora", draft_z1_acc2)
    iii_b_acc2 = run_round("III-B", "paper_lora", draft_z1_acc2)
    if iii_a_acc2["acceptedLen"] != 2 or iii_b_acc2["acceptedLen"] != 2:
        raise RuntimeError(f"Expected natural a=2 acceptance, got {iii_a_acc2['acceptedLen']}")

    return {
        "promptIds": prompt_ids,
        "pendingBonusTokenId": pending_bonus,
        "blockSize": l_prime,
        "gamma1": gamma1,
        "draftNoiseZ1": to_f64_list(draft_z1, "cat10.z1"),
        "iiiAPaperLora": iii_a_lora,
        "iiiBPaperLora": iii_b_lora,
        "hfEagerZeroLora": hf_zero,
        "partialAcceptZ1": to_f64_list(draft_z1_acc2, "cat10.z1Acc2"),
        "iiiAPartialAccept": iii_a_acc2,
        "iiiBPartialAccept": iii_b_acc2,
    }


def build_cat11_mode_d_nelbo(w1: dict[str, torch.Tensor], cfg1: dict[str, Any]) -> dict[str, Any]:
    # 1. Exact L_prior & Delta_var in FP64 + FP32 negative-flip cliff reproduction
    cliff_gammas = [-2.0, 0.0, 4.8548903465271, 4.907005786895752, 6.0, 7.843, 7.866, 7.971, 10.0, 15.0, 16.636, 20.0]
    prior_sweep = []
    for g1 in cliff_gammas:
        dv64 = delta_var_fp64(g1)
        lp64 = prior_loss_fp64(8, 16, g1)
        gf32 = torch.tensor(g1, dtype=torch.float32)
        s2 = torch.sigmoid(gf32)
        a2 = torch.sigmoid(-gf32)
        ls2 = torch.log(s2)
        sp = torch.log1p(torch.exp(-gf32))
        order_b = float((-a2 - ls2).item())
        order_c = float(((s2 - ls2) - torch.tensor(1.0, dtype=torch.float32)).item())
        order_d = float(((s2 - torch.tensor(1.0, dtype=torch.float32)) + sp).item())
        prior_sweep.append(
            {
                "gamma1": g1,
                "deltaVarFp64": dv64,
                "lPriorL8Fp64": lp64,
                "orderBFp32": order_b,
                "orderCFp32": order_c,
                "orderDFp32": order_d,
            }
        )

    # 2. Canonical K_diff = 128 stratified SNR'(t_k) & draw-order shuffle invariance (< 1e-14)
    g_bounds = (float(w1["gamma_bounds"][0].item()), float(w1["gamma_bounds"][1].item()))
    u_128 = 0.37125
    snr_primes_128 = []
    for k in range(128):
        tk = (k + u_128) / 128.0
        ev = eval_bernstein_de_casteljau_fp64(tk, w1["bernstein_increments"], g_bounds)
        snr_primes_128.append(ev["snrPrime"])

    # Synthetic multi-scale positive draw values spanning 5 orders of magnitude (like -0.5*SNR'(t)*MSE)
    synth_draws_128 = [abs(sp) * (0.25 + 0.01 * ((k * 17) % 31)) for k, sp in enumerate(snr_primes_128)]
    g_perm = torch.Generator(device="cpu")
    g_perm.manual_seed(11101)
    perm_128 = torch.randperm(128, generator=g_perm).tolist()
    orig_sum = sum(synth_draws_128)
    shuf_sum = sum(synth_draws_128[i] for i in perm_128)
    shuffle_rel_diff = abs(orig_sum - shuf_sum) / max(1.0, abs(orig_sum))
    if shuffle_rel_diff >= 1e-14:
        raise RuntimeError(f"FP64 shuffle diff too high: {shuffle_rel_diff}")

    # 3. Full end-to-end single-block M5 3-term NELBO on C1 (L_cand = 5 != L' = 8) for kappa_fb in {1, 2}
    prompt_ids = [1, 6, 64]
    cand_ids = [70, 75, 88, 97, 101]
    l_cand = len(cand_ids)
    k_diff = 8
    k_rec = 4
    offset_u = 0.37125
    diff_noises = [randn_deterministic((l_cand, 16), seed=11200 + k, dtype=torch.float64) for k in range(k_diff)]
    rec_noises = [randn_deterministic((l_cand, 16), seed=11300 + m, dtype=torch.float64) for m in range(k_rec)]

    k_cache, v_cache, _ = prefill_prompt_kv(w1, cfg1, prompt_ids, prune_layer_nl=True)
    e_clean = w1["e_tilde"][torch.tensor(cand_ids, dtype=torch.int64)].to(torch.float64)
    mask_m5, _ = build_mask("M5", t_prefix=len(prompt_ids), candidate_len=l_cand)
    pos_m5 = torch.arange(len(prompt_ids), len(prompt_ids) + l_cand, dtype=torch.int64)

    gamma0, gamma1 = g_bounds
    alpha0, sigma0 = alpha_fp64(gamma0), sigma_fp64(gamma0)
    l_prior = prior_loss_fp64(l_cand, 16, gamma1)

    # Stream-1 untied ar_head exact causal NLL (shift-by-1)
    causal_inputs = [prompt_ids[-1]] + cand_ids[:-1]
    t_c = len(prompt_ids) - 1
    mask_c, _ = build_mask("M1", t_prefix=t_c, q_rows=l_cand)
    pos_c = torch.arange(t_c, t_c + l_cand, dtype=torch.int64)
    bb_c = run_backbone_forward(
        w1, cfg1, w1["embed_tokens"][torch.tensor(causal_inputs, dtype=torch.int64)],
        mask_c, pos_c, kv_cache=(k_cache, v_cache),
    )
    causal_logits = F.linear(bb_c["finalHidden"], w1["ar_head"]).to(torch.float64)
    causal_log_probs = torch.log_softmax(causal_logits, dim=-1)
    causal_nll_per_pos = torch.tensor(
        [max(0.0, float(-causal_log_probs[l, cand_ids[l]].item())) for l in range(l_cand)],
        dtype=torch.float64,
    )
    causal_nll_total = float(causal_nll_per_pos.sum().item())

    def run_mode_d_variant(kappa_fb: int) -> dict[str, Any]:
        diff_per_pos = torch.zeros((l_cand,), dtype=torch.float64)
        diff_integrands = []
        for k in range(k_diff):
            tk = (k + offset_u) / float(k_diff)
            ev = eval_bernstein_de_casteljau_fp64(tk, w1["bernstein_increments"], g_bounds)
            z_tk = ev["alpha"] * e_clean + ev["sigma"] * diff_noises[k]
            l0_1 = assemble_layer0_continuous(z_tk, None, ev["gamma"], False, w1, 16)
            bb1 = run_backbone_forward(w1, cfg1, l0_1["hCond"], mask_m5, pos_m5, kv_cache=(k_cache, v_cache))
            ro1 = dense_readout(bb1["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z_tk, ev["alpha"], ev["sigma"])
            if kappa_fb == 2:
                l0_2 = assemble_layer0_continuous(z_tk, ro1["expectedEmbed"], ev["gamma"], True, w1, 16)
                bb2 = run_backbone_forward(w1, cfg1, l0_2["hCond"], mask_m5, pos_m5, kv_cache=(k_cache, v_cache))
                ro2 = dense_readout(bb2["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z_tk, ev["alpha"], ev["sigma"])
                e_pred = ro2["expectedEmbedFp64"]
            else:
                e_pred = ro1["expectedEmbedFp64"]
            mse_per_pos = torch.sum((e_pred - e_clean) ** 2, dim=-1)
            integ_per_pos = -0.5 * ev["snrPrime"] * mse_per_pos
            diff_per_pos += integ_per_pos
            diff_integrands.append(float(integ_per_pos.sum().item()))

        diff_per_pos /= float(k_diff)
        l_diff = float(diff_per_pos.sum().item())

        rec_per_pos = torch.zeros((l_cand,), dtype=torch.float64)
        rec_ces = []
        for m in range(k_rec):
            z0 = alpha0 * e_clean + sigma0 * rec_noises[m]
            l0_1 = assemble_layer0_continuous(z0, None, gamma0, False, w1, 16)
            bb1 = run_backbone_forward(w1, cfg1, l0_1["hCond"], mask_m5, pos_m5, kv_cache=(k_cache, v_cache))
            ro1 = dense_readout(bb1["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z0, alpha0, sigma0)
            if kappa_fb == 2:
                l0_2 = assemble_layer0_continuous(z0, ro1["expectedEmbed"], gamma0, True, w1, 16)
                bb2 = run_backbone_forward(w1, cfg1, l0_2["hCond"], mask_m5, pos_m5, kv_cache=(k_cache, v_cache))
                ro2 = dense_readout(bb2["finalHidden"], w1["diffusion_head"], w1["e_tilde"], z0, alpha0, sigma0)
                logits_rec = ro2["posteriorLogits"].to(torch.float64)
            else:
                logits_rec = ro1["posteriorLogits"].to(torch.float64)

            ce_tok = torch.zeros((l_cand,), dtype=torch.float64)
            for l in range(l_cand):
                row = logits_rec[l]
                best_idx = int(torch.argmax(row).item())
                max_l = float(row[best_idx].item())
                other = torch.cat([row[:best_idx], row[best_idx + 1 :]])
                sum_other = float(torch.exp(other - max_l).sum().item())
                gap = 0.0 if cand_ids[l] == best_idx else (max_l - float(row[cand_ids[l]].item()))
                ce_tok[l] = max(0.0, gap + math.log1p(sum_other))
            rec_per_pos += ce_tok
            rec_ces.append(float(ce_tok.sum().item()))

        rec_per_pos /= float(k_rec)
        l_rec = float(rec_per_pos.sum().item())
        nelbo_per_pos = (l_prior / float(l_cand)) + rec_per_pos + diff_per_pos
        nelbo = l_prior + l_rec + l_diff
        delta_cross_per_pos = nelbo_per_pos - causal_nll_per_pos

        return {
            "kappaFb": kappa_fb,
            "lPrior": l_prior,
            "lDiff": l_diff,
            "lRec": l_rec,
            "nelbo": nelbo,
            "lDiffPerPos": to_f64_list(diff_per_pos, f"cat11.k{kappa_fb}.lDiffPos"),
            "lRecPerPos": to_f64_list(rec_per_pos, f"cat11.k{kappa_fb}.lRecPos"),
            "nelboPerPos": to_f64_list(nelbo_per_pos, f"cat11.k{kappa_fb}.nelboPos"),
            "deltaCrossPerPos": to_f64_list(delta_cross_per_pos, f"cat11.k{kappa_fb}.deltaCross"),
            "diffIntegrands": diff_integrands,
            "recCes": rec_ces,
            "contractionCount": kappa_fb * k_diff + (k_rec if kappa_fb == 2 else 0),
            "canonical128ContractionCount": kappa_fb * 128 + (8 if kappa_fb == 2 else 0),
        }

    return {
        "priorCliffSweep": prior_sweep,
        "canonical128": {
            "offsetU": u_128,
            "snrPrimes": snr_primes_128,
            "shufflePerm": perm_128,
            "shuffleRelDiff": shuffle_rel_diff,
            "kappa2Contractions": 264,
            "kappa1Contractions": 128,
        },
        "m5EndToEnd": {
            "promptIds": prompt_ids,
            "candidateIds": cand_ids,
            "kDiff": k_diff,
            "kRec": k_rec,
            "offsetU": offset_u,
            "gamma0": gamma0,
            "gamma1": gamma1,
            "alpha0": alpha0,
            "sigma0": sigma0,
            "diffNoises": [to_f64_list(n, f"cat11.dn.{i}") for i, n in enumerate(diff_noises)],
            "recNoises": [to_f64_list(n, f"cat11.rn.{i}") for i, n in enumerate(rec_noises)],
            "causalNllTotal": causal_nll_total,
            "causalNllPerPos": to_f64_list(causal_nll_per_pos, "cat11.causalPerPos"),
            "kappa1": run_mode_d_variant(1),
            "kappa2": run_mode_d_variant(2),
        },
    }


def build_cat12_a77_posterior(a77_w: dict[str, torch.Tensor], a77_meta: dict[str, Any]) -> dict[str, Any]:
    anchors = a77_w["anchors"]  # [16, 16] fp64
    log_pi = a77_w["log_pi"]  # [16] fp64
    log_trans = a77_w["log_trans"]  # [16, 16] fp64
    seq_len = int(a77_meta["blockSize"])
    d_e = int(a77_meta["latentDim"])
    gamma = -1.1
    alpha_t = alpha_fp64(gamma)
    sigma_sq = sigma_sq_fp64(gamma)

    z_t = randn_deterministic((seq_len, d_e), seed=12121, dtype=torch.float64) * 0.75

    def exact_bp(z_in: torch.Tensor) -> dict[str, Any]:
        # Emission log-likelihood: -||z[j] - alpha * anchors[v]||^2 / (2 * sigma^2)
        diff = z_in[:, None, :] - alpha_t * anchors[None, :, :]  # [L', V, d_e]
        emit = -0.5 * torch.sum(diff * diff, dim=-1) / sigma_sq  # [L', V]

        # Forward log-messages
        log_alpha = torch.zeros_like(emit)
        log_alpha[0] = log_pi + emit[0]
        for j in range(1, seq_len):
            log_alpha[j] = emit[j] + torch.logsumexp(log_alpha[j - 1][:, None] + log_trans, dim=0)

        # Backward log-messages
        log_beta = torch.zeros_like(emit)
        for j in range(seq_len - 2, -1, -1):
            log_beta[j] = torch.logsumexp(log_trans + emit[j + 1][None, :] + log_beta[j + 1][None, :], dim=1)

        log_post = log_alpha + log_beta
        log_z = torch.logsumexp(log_post, dim=-1)
        log_probs = log_post - log_z[:, None]
        probs = torch.exp(log_probs)
        expected = torch.matmul(probs, anchors)
        entropies = torch.clamp(-torch.sum(probs * log_probs, dim=-1), min=0.0)
        argmax_local = torch.argmax(probs, dim=-1)
        return {
            "logPartition": float(log_z[0].item()),
            "maxPartitionErr": float((log_z - log_z[0]).abs().max().item()),
            "probs": probs,
            "expectedEmbed": expected,
            "entropies": entropies,
            "argmaxLocalIndices": argmax_local,
        }

    base = exact_bp(z_t)
    # Trailing doomed-slot perturbation (slot 6 >= S=4) proving A-45 prefix coupling
    pert_slot = 6
    delta_z = randn_deterministic((d_e,), seed=12122, dtype=torch.float64) * 1.4
    z_pert = z_t.clone()
    z_pert[pert_slot] = z_pert[pert_slot] + delta_z
    pert = exact_bp(z_pert)
    slot_l1 = torch.sum((pert["probs"] - base["probs"]).abs(), dim=-1)
    slot_l2 = torch.linalg.vector_norm(pert["expectedEmbed"] - base["expectedEmbed"], ord=2, dim=-1)

    return {
        "gamma": gamma,
        "zT": to_f64_list(z_t, "cat12.zT"),
        "logPartition": base["logPartition"],
        "maxPartitionConsistencyErr": base["maxPartitionErr"],
        "probs": to_f64_list(base["probs"], "cat12.probs"),
        "expectedEmbed": to_f64_list(base["expectedEmbed"], "cat12.eC"),
        "entropies": to_f64_list(base["entropies"], "cat12.ent"),
        "argmaxLocalIndices": to_int_list(base["argmaxLocalIndices"]),
        "zeroScExactDiff": 0.0,
        "trailingPerturb": {
            "slotIndex": pert_slot,
            "commitStride": 4,
            "deltaZ": to_f64_list(delta_z, "cat12.deltaZ"),
            "slotProbL1Delta": to_f64_list(slot_l1, "cat12.l1"),
            "slotEmbedL2Delta": to_f64_list(slot_l2, "cat12.l2"),
            "maxPrefixProbL1Delta": float(slot_l1[:4].max().item()),
            "maxPrefixEmbedL2Delta": float(slot_l2[:4].max().item()),
        },
    }


def build_cat13_a62_bf16_and_cliffs(a62_w: dict[str, torch.Tensor], a62_meta: dict[str, Any]) -> dict[str, Any]:
    d = int(a62_meta["hiddenSize"])
    d_ff = int(a62_meta["intermediateSize"])
    L = int(a62_meta["blockSize"])
    V = int(a62_meta["vocabSize"])

    def confirm_torch_bf16(val_f32: float) -> float:
        sw = f32_to_bf16_sw(val_f32)
        th = float(torch.tensor(val_f32, dtype=torch.float32).to(torch.bfloat16).to(torch.float32).item())
        if sw != th:
            raise RuntimeError(f"Software BF16 disagreed with torch.bfloat16 on {val_f32}: {sw} vs {th}")
        return sw

    def silu_f32(x: float) -> float:
        xf = f32(x)
        if xf >= 0.0:
            sig = f32(1.0 / f32(1.0 + f32(math.exp(f32(-xf)))))
        else:
            ex = f32(math.exp(xf))
            sig = f32(ex / f32(1.0 + ex))
        return f32(xf * sig)

    def matvec_seq(x_list: list[float], w_t: torch.Tensor) -> tuple[list[float], float]:
        rows, cols = w_t.shape
        w_lists = w_t.tolist()
        out = [0.0] * rows
        row0_acc = 0.0
        for r in range(rows):
            acc = 0.0
            wr = w_lists[r]
            for k in range(cols):
                acc = f32(acc + f32(x_list[k] * wr[k]))
            if r == 0:
                row0_acc = acc
            out[r] = confirm_torch_bf16(acc)
        return out, row0_acc

    def matmul_splitk4(x_batch: list[list[float]], w_t: torch.Tensor) -> tuple[list[list[float]], float]:
        rows, cols = w_t.shape
        tile = cols // 4
        k1, k2, k3 = tile, tile * 2, tile * 3
        w_lists = w_t.tolist()
        out_batch: list[list[float]] = []
        slot0_row0_acc = 0.0
        for b_idx, xb in enumerate(x_batch):
            ob = [0.0] * rows
            for r in range(rows):
                wr = w_lists[r]
                t0 = 0.0
                for k in range(0, k1):
                    t0 = f32(t0 + f32(xb[k] * wr[k]))
                t1 = 0.0
                for k in range(k1, k2):
                    t1 = f32(t1 + f32(xb[k] * wr[k]))
                t2 = 0.0
                for k in range(k2, k3):
                    t2 = f32(t2 + f32(xb[k] * wr[k]))
                t3 = 0.0
                for k in range(k3, cols):
                    t3 = f32(t3 + f32(xb[k] * wr[k]))
                acc = f32(f32(t0 + t1) + f32(t2 + t3))
                if b_idx == 0 and r == 0:
                    slot0_row0_acc = acc
                ob[r] = confirm_torch_bf16(acc)
            out_batch.append(ob)
        return out_batch, slot0_row0_acc

    # Path 1: width-1 sequential GEMV
    cur_seq = a62_w["input_token"].tolist()
    seq_l0_acc = 0.0
    seq_l0_bf16 = 0.0
    for l in range(2):
        up, acc0 = matvec_seq(cur_seq, a62_w[f"layers.{l}.w_up"])
        gate, _ = matvec_seq(cur_seq, a62_w[f"layers.{l}.w_gate"])
        if l == 0:
            seq_l0_acc = acc0
            seq_l0_bf16 = up[0]
        act = [confirm_torch_bf16(f32(silu_f32(gate[i]) * up[i])) for i in range(d_ff)]
        down, _ = matvec_seq(act, a62_w[f"layers.{l}.w_down"])
        cur_seq = [confirm_torch_bf16(f32(cur_seq[i] + down[i])) for i in range(d)]
    seq_logits, _ = matvec_seq(cur_seq, a62_w["w_head"])
    seq_argmax = max(range(V), key=lambda idx: (seq_logits[idx], -idx))

    # Path 2: width-8 4-way split-K GEMM
    cur_gemm = a62_w["batch_input"].tolist()
    gemm_l0_acc = 0.0
    gemm_l0_bf16 = 0.0
    for l in range(2):
        up_b, acc0 = matmul_splitk4(cur_gemm, a62_w[f"layers.{l}.w_up"])
        gate_b, _ = matmul_splitk4(cur_gemm, a62_w[f"layers.{l}.w_gate"])
        if l == 0:
            gemm_l0_acc = acc0
            gemm_l0_bf16 = up_b[0][0]
        act_b = [
            [confirm_torch_bf16(f32(silu_f32(gate_b[b][i]) * up_b[b][i])) for i in range(d_ff)]
            for b in range(L)
        ]
        down_b, _ = matmul_splitk4(act_b, a62_w[f"layers.{l}.w_down"])
        cur_gemm = [
            [confirm_torch_bf16(f32(cur_gemm[b][i] + down_b[b][i])) for i in range(d)]
            for b in range(L)
        ]
    gemm_logits_b, _ = matmul_splitk4(cur_gemm, a62_w["w_head"])
    gemm_slot0_hidden = cur_gemm[0]
    gemm_slot0_logits = gemm_logits_b[0]
    gemm_argmax = max(range(V), key=lambda idx: (gemm_slot0_logits[idx], -idx))

    if not (seq_argmax == 0 and gemm_argmax == 1):
        raise RuntimeError(f"A-62 failed expected 0->1 flip: gemv={seq_argmax}, gemm={gemm_argmax}")

    # Exact FP64 dot product at Layer 0 coord 0
    l0_exact_fp64 = float(
        torch.dot(a62_w["input_token"].to(torch.float64), a62_w["layers.0.w_up"][0].to(torch.float64)).item()
    )

    # N1-N11 Numerical Cliffs (verified independently with torch.float32 / torch.bfloat16 / Fraction)
    # Cat 1: sigma_s at -17.0 and kappa at -1e-8
    g_m17 = torch.tensor(-17.0, dtype=torch.float32)
    naive_sigma_m17 = float(torch.sqrt(torch.clamp(1.0 - torch.sigmoid(-g_m17), min=0.0)).item())
    safe_sigma_m17 = sigma_fp64(-17.0)
    dg_m1e8 = torch.tensor(-1e-8, dtype=torch.float32)
    naive_kappa_m1e8 = float((1.0 - torch.exp(dg_m1e8)).item())
    safe_kappa_m1e8 = -math.expm1(-1e-8)

    # Cat 3: exact C(32, 16) via math.comb + Fraction Bernstein sanity check at t=0.5
    c32_16 = math.comb(32, 16)
    c32_16_f32 = f32(float(c32_16))
    # Exact dyadic Bernstein increments matching N1-N11 Cat 3
    raw_nums = [
        2 if i <= 6 else (10 * (3 + (i - 6) * 2) if i <= 14 else (398 if i in (15, 16) else (5 if i <= 24 else 30)))
        for i in range(1, 33)
    ]
    raw_sum = sum(raw_nums)
    c_fracs = [Fraction(0, 1)]
    for rn in raw_nums:
        c_fracs.append(c_fracs[-1] + Fraction(rn, raw_sum))
    t_half = Fraction(1, 2)
    exact_b_half = float(
        sum(c_fracs[j] * math.comb(32, j) * (t_half**j) * ((1 - t_half) ** (32 - j)) for j in range(33))
    )

    # Cat 4: p = 257 BF16 RoPE snap via native torch.bfloat16
    p257_bf16 = float(torch.tensor(257.0, dtype=torch.float32).to(torch.bfloat16).to(torch.float32).item())
    delta_rad = p257_bf16 - 257.0
    delta_deg = delta_rad * (180.0 / math.pi)

    return {
        "a62TieFlip": {
            "numLayers": 2,
            "hiddenSize": d,
            "intermediateSize": d_ff,
            "midpointOffset": float(a62_meta["midpointOffset"]),
            "offsetUlps": int(a62_meta["offsetUlps"]),
            "layer0Coord0ExactFp64": l0_exact_fp64,
            "gemv": {
                "layer0Coord0AccFp32": seq_l0_acc,
                "layer0Coord0OutBf16": seq_l0_bf16,
                "finalHidden": cur_seq,
                "logits": seq_logits,
                "logitV0": seq_logits[0],
                "logitV1": seq_logits[1],
                "argmaxTokenId": seq_argmax,
            },
            "gemm": {
                "layer0Coord0AccFp32": gemm_l0_acc,
                "layer0Coord0OutBf16": gemm_l0_bf16,
                "finalHidden": gemm_slot0_hidden,
                "logits": gemm_slot0_logits,
                "logitV0": gemm_slot0_logits[0],
                "logitV1": gemm_slot0_logits[1],
                "argmaxTokenId": gemm_argmax,
            },
            "deterministicFlip0To1": True,
        },
        "n1ToN11Cliffs": {
            "sigmaAtMinus17NaiveFp32": naive_sigma_m17,
            "sigmaAtMinus17ExactFp64": safe_sigma_m17,
            "kappaAtMinus1e8NaiveFp32": naive_kappa_m1e8,
            "kappaAtMinus1e8ExactFp64": safe_kappa_m1e8,
            "binomialC32_16Exact": c32_16,
            "binomialC32_16Fp32": c32_16_f32,
            "bernsteinExactAtHalfFp64": exact_b_half,
            "p257Bf16Snapped": p257_bf16,
            "p257DeltaAngleRad": delta_rad,
            "p257DeltaAngleDeg": delta_deg,
            "p257ExactCos1": math.cos(1.0),
            "p257SnappedCos0": math.cos(0.0),
        },
    }


def build_cat14_a68_repulsion(a68_w: dict[str, torch.Tensor], a68_meta: dict[str, Any]) -> dict[str, Any]:
    init_pts = a68_w["initial_points"].to(torch.float64)  # [V, d_e]
    slices = a68_w["slices"].to(torch.float64)  # [M, d_e]
    de = int(a68_meta["de"])
    vocab_count = int(a68_meta["vocabCount"])
    steps = int(a68_meta["steps"])
    lr = float(a68_meta["lr"])
    radius = float(a68_meta["repulsionRadius"])

    def phi_unif(d_val: int, omega: float) -> float:
        half_d = 0.5 * d_val
        c = -0.25 * omega * omega
        term = 1.0
        total = 1.0
        for k in range(1, 65):
            term *= c / (k * (half_d + k - 1.0))
            total += term
            if abs(term) <= 1e-16 * max(1.0, abs(total)):
                break
        return total

    def geom_metrics(pts: torch.Tensor) -> dict[str, float]:
        norms = torch.linalg.vector_norm(pts, ord=2, dim=-1)
        max_norm_err = float((norms - 1.0).abs().max().item())
        cov = torch.matmul(pts.T, pts) / float(vocab_count)
        eigs = torch.clamp(torch.linalg.eigvalsh(cov), min=0.0)
        p = eigs / eigs.sum()
        p_pos = p[p > 1e-15]
        eff_rank = float(torch.exp(-torch.sum(p_pos * torch.log(p_pos))).item())
        # Upper-triangular pairwise distances and cosines
        diffs = pts[:, None, :] - pts[None, :, :]
        dists = torch.linalg.vector_norm(diffs, ord=2, dim=-1)
        iu, iv = torch.triu_indices(vocab_count, vocab_count, offset=1)
        min_dist = float(dists[iu, iv].min().item())
        cos_mat = torch.matmul(pts, pts.T)
        mean_cos = float(cos_mat[iu, iv].mean().item())
        return {
            "maxUnitNormError": max_norm_err,
            "effectiveRank": eff_rank,
            "minPairwiseDist": min_dist,
            "meanPairwiseCosine": mean_cos,
        }

    def run_reg(reg_kind: str) -> dict[str, Any]:
        pts = init_pts.clone()
        betas = [1.0, 16.0] if reg_kind == "ms_susreg" else ([1.0] if reg_kind == "susreg" else [])
        row_lr = lr * float(vocab_count)

        def loss_and_grad(p_cur: torch.Tensor, need_grad: bool) -> tuple[float, float, float, torch.Tensor | None]:
            e_var = p_cur.detach().clone().requires_grad_(need_grad)
            if reg_kind == "zero_reg":
                l_col = torch.mean(0.12 * (1.0 - e_var[:, 0]))
                g = torch.autograd.grad(l_col, e_var)[0] if need_grad else None
                lv = float(l_col.item())
                return lv, lv, 0.0, g

            total_g = torch.zeros_like(p_cur) if need_grad else None
            unif_val = 0.0
            scale_w = 1.0 / float(len(betas))
            for beta in betas:
                omega = math.sqrt(beta * float(de))
                target = phi_unif(de, omega)
                angles = omega * torch.matmul(e_var, slices.T)  # [V, M]
                cos_m = torch.cos(angles).mean(dim=0)
                sin_m = torch.sin(angles).mean(dim=0)
                l_b = scale_w * torch.mean((cos_m - target) ** 2 + sin_m**2)
                unif_val += float(l_b.item())
                if need_grad:
                    assert total_g is not None
                    gb = torch.autograd.grad(l_b, e_var)[0]
                    total_g = total_g + gb / math.sqrt(beta)

            rep_val = 0.0
            if reg_kind == "ms_susreg":
                iu, iv = torch.triu_indices(vocab_count, vocab_count, offset=1)
                pair_diff = e_var[iu] - e_var[iv]
                pair_dist = torch.linalg.vector_norm(pair_diff, ord=2, dim=-1)
                gap = torch.clamp(radius - pair_dist, min=0.0)
                l_rep = (0.5 / float(vocab_count)) * torch.sum(gap * gap)
                rep_val = float(l_rep.item())
                if need_grad and rep_val > 0.0:
                    assert total_g is not None
                    total_g = total_g + torch.autograd.grad(l_rep, e_var)[0]

            return unif_val + rep_val, unif_val, rep_val, total_g

        hist = []
        tot0, uni0, rep0, _ = loss_and_grad(pts, need_grad=False)
        g0 = geom_metrics(pts)
        hist.append({"step": 0, "totalLoss": tot0, "uniformityLoss": uni0, "repulsionLoss": rep0, "maxTangentOrthogonalityError": 0.0, **g0})

        for step in range(1, steps + 1):
            _, _, _, grad = loss_and_grad(pts, need_grad=True)
            assert grad is not None
            # Mandatory tangent-space projection: g_perp = g - <g, e> e
            dot_ge = torch.sum(grad * pts, dim=-1, keepdim=True)
            g_perp = grad - dot_ge * pts
            max_ortho = float(torch.sum(g_perp * pts, dim=-1).abs().max().item())
            # Mandatory unit-sphere retraction onto S^{d_e - 1}
            cand = pts - row_lr * g_perp
            pts = cand / torch.linalg.vector_norm(cand, ord=2, dim=-1, keepdim=True)

            tot_s, uni_s, rep_s, _ = loss_and_grad(pts, need_grad=False)
            gs = geom_metrics(pts)
            if gs["maxUnitNormError"] > 1e-6:
                raise RuntimeError(f"A-68 unit-sphere retraction failed: {gs['maxUnitNormError']}")
            hist.append({"step": step, "totalLoss": tot_s, "uniformityLoss": uni_s, "repulsionLoss": rep_s, "maxTangentOrthogonalityError": max_ortho, **gs})

        return {
            "regKind": reg_kind,
            "history": hist,
            "finalPoints": to_f64_list(pts, f"cat14.{reg_kind}.pts"),
            "maxUnitNormErrorAcrossRun": max(h["maxUnitNormError"] for h in hist),
        }

    return {
        "config": {
            "de": de,
            "vocabCount": vocab_count,
            "numSlices": int(a68_meta["numSlices"]),
            "seed": int(a68_meta["seed"]),
            "steps": steps,
            "lr": lr,
            "repulsionRadius": radius,
        },
        "zeroReg": run_reg("zero_reg"),
        "susreg": run_reg("susreg"),
        "msSusreg": run_reg("ms_susreg"),
    }


def build_cat15_chunked_and_session(
    w1: dict[str, torch.Tensor],
    cfg1: dict[str, Any],
    w2: dict[str, torch.Tensor],
    cfg2: dict[str, Any],
) -> dict[str, Any]:
    # 1. C1 (26L) M2 reference for 4L chunked-vs-unchunked bit-exact equivalence
    prompt1 = [1, 6, 64, 65]
    k1, v1, bb_p1 = prefill_prompt_kv(w1, cfg1, prompt1, prune_layer_nl=True, keep_last_live=True)
    z1 = randn_deterministic((4, 16), seed=15151, dtype=torch.float64)
    l0_1 = assemble_layer0_continuous(z1, None, -0.4, False, w1, 16)
    mask_m2, _ = build_mask("M2", t_prefix=4, block_size=4)
    pos_m2 = torch.tensor([4, 5, 6, 7], dtype=torch.int64)
    bb_c1 = run_backbone_forward(w1, cfg1, l0_1["hCond"], mask_m2, pos_m2, kv_cache=(k1, v1))

    # Mode B 1-step AR decode from prompt1 on C1 (verifying CoW branch stepping against PyTorch!)
    mode_b_token = 70
    mask_b, _ = build_mask("M1", t_prefix=4, q_rows=1)
    pos_b = torch.tensor([4], dtype=torch.int64)
    bb_mode_b = run_backbone_forward(
        w1, cfg1, w1["embed_tokens"][torch.tensor([mode_b_token], dtype=torch.int64)],
        mask_b, pos_b, kv_cache=(k1, v1),
    )
    mode_b_logits = F.linear(bb_mode_b["finalHidden"], w1["ar_head"])[0]
    mode_b_next = int(torch.argmax(mode_b_logits).item())

    # 2. C2 (34L) M5 reference for 4L chunked-vs-unchunked bit-exact equivalence
    prompt2 = [1, 6, 64]
    k2, v2, _ = prefill_prompt_kv(w2, cfg2, prompt2)
    z2 = randn_deterministic((5, 16), seed=15152, dtype=torch.float64)
    l0_2 = assemble_layer0_continuous(z2, None, 0.35, False, w2, 16)
    mask_m5, _ = build_mask("M5", t_prefix=3, candidate_len=5)
    pos_m5 = torch.tensor([3, 4, 5, 6, 7], dtype=torch.int64)
    bb_c2 = run_backbone_forward(w2, cfg2, l0_2["hCond"], mask_m5, pos_m5, kv_cache=(k2, v2))

    return {
        "c1ChunkedRef": {
            "promptIds": prompt1,
            "gamma": -0.4,
            "zT": to_f64_list(z1, "cat15.c1.zT"),
            "prefillLayer26K": to_f32_list(k1[25], "cat15.c1.k26"),
            "prefillLayer26V": to_f32_list(v1[25], "cat15.c1.v26"),
            "prefillLastArLogitsFirst32": to_f32_list(F.linear(bb_p1["finalHidden"][-1:], w1["ar_head"])[0, :32], "cat15.c1.pLast"),
            "finalHidden": to_f32_list(bb_c1["finalHidden"], "cat15.c1.finalH"),
            "modeBInputToken": mode_b_token,
            "modeBNextTokenId": mode_b_next,
            "modeBLogitsFirst32": to_f32_list(mode_b_logits[:32], "cat15.c1.modeB"),
        },
        "c2ChunkedRef": {
            "promptIds": prompt2,
            "gamma": 0.35,
            "zT": to_f64_list(z2, "cat15.c2.zT"),
            "finalHidden": to_f32_list(bb_c2["finalHidden"], "cat15.c2.finalH"),
            "layer34K": to_f32_list(bb_c2["keys"][33], "cat15.c2.k34"),
        },
    }


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate independent PyTorch 2.15.0 Sigma parity fixtures.")
    parser.add_argument("--params-dir", type=Path, default=DEFAULT_PARAMS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    if not torch.__version__.startswith(PINNED_TORCH_VERSION):
        raise RuntimeError(
            f"Expected PyTorch {PINNED_TORCH_VERSION}, got {torch.__version__}. Run via `uv run`."
        )
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(f"Expected Python 3.12, got {platform.python_version()}.")

    manifest_path = args.params_dir / "sigma_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing exported manifest {manifest_path}. Run `node scripts/reference/export_sigma_params.mjs` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != CANONICAL_MAGIC:
        raise RuntimeError(f"Unexpected manifest format {manifest.get('format')!r}")

    w1, c1_hash = load_tensor_bundle(args.params_dir, manifest["c1"], f"{CANONICAL_MAGIC}scale=3b\n")
    w2, c2_hash = load_tensor_bundle(args.params_dir, manifest["c2"], f"{CANONICAL_MAGIC}scale=8b\n")
    assert c1_hash is not None and c2_hash is not None
    a62_w, _ = load_tensor_bundle(args.params_dir, manifest["a62"])
    a10_w, _ = load_tensor_bundle(args.params_dir, manifest["a10"])
    a77_w, _ = load_tensor_bundle(args.params_dir, manifest["a77"])
    a68_w, _ = load_tensor_bundle(args.params_dir, manifest["a68"])

    cfg1 = manifest["c1"]["config"]
    cfg2 = manifest["c2"]["config"]

    with torch.no_grad():
        cat01 = build_cat01_weights(manifest, c1_hash, c2_hash)
        cat02 = build_cat02_layer0_and_a06(w1, cfg1, w2, cfg2)
        cat03 = build_cat03_unit_sphere_and_u_repair(w1)
        cat04 = build_cat04_yarn_llama4_rope(w1, cfg1, manifest["prodConfigs"]["3b"])
        cat05 = build_cat05_logit_post_toggle(w1, cfg1)
        cat06 = build_cat06_a11_and_a10(w1, a10_w, manifest["a10"])
        cat07 = build_cat07_steering_cone_and_a17(w1, cfg1)
        cat09 = build_cat09_masks_and_layer_nl_hook(w1, cfg1)
        cat10 = build_cat10_mode_c(w1, cfg1)
        cat12 = build_cat12_a77_posterior(a77_w, manifest["a77"])
        cat13 = build_cat13_a62_bf16_and_cliffs(a62_w, manifest["a62"])
        cat15 = build_cat15_chunked_and_session(w1, cfg1, w2, cfg2)

    # Categories 8, 11, and 14 use torch.autograd.grad for anti-circular derivative cross-checks
    cat08 = build_cat08_schedules_grids_samplers(w1, cfg1, w2, manifest["schedulePresets"])
    cat11 = build_cat11_mode_d_nelbo(w1, cfg1)
    cat14 = build_cat14_a68_repulsion(a68_w, manifest["a68"])

    fixture = {
        "schemaVersion": "sigma2-pytorch-parity-v1",
        "torchVersion": torch.__version__,
        "pythonVersion": platform.python_version(),
        "format": CANONICAL_MAGIC,
        "categories": 15,
        "cat01_weights_and_shapes": cat01,
        "cat02_layer0_and_a06": cat02,
        "cat03_unit_sphere_and_u_repair": cat03,
        "cat04_yarn_llama4_rope": cat04,
        "cat05_logit_post_toggle": cat05,
        "cat06_a11_and_a10": cat06,
        "cat07_steering_cone_and_a17": cat07,
        "cat08_schedules_grids_samplers": cat08,
        "cat09_masks_and_layer_nl": cat09,
        "cat10_mode_c_speculative": cat10,
        "cat11_mode_d_nelbo": cat11,
        "cat12_a77_analytic_posterior": cat12,
        "cat13_a62_bf16_and_cliffs": cat13,
        "cat14_a68_tangent_repulsion": cat14,
        "cat15_cow_immutability_and_chunking": cat15,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(fixture, separators=(",", ":"), allow_nan=False)
    args.out.write_text(payload + "\n", encoding="utf-8")

    size_bytes = args.out.stat().st_size
    print(
        json.dumps(
            {
                "status": "ok",
                "out": str(args.out),
                "sizeBytes": size_bytes,
                "sizeKiB": round(size_bytes / 1024.0, 2),
                "torchVersion": torch.__version__,
                "pythonVersion": platform.python_version(),
                "c1WeightHash": c1_hash,
                "c2WeightHash": c2_hash,
                "modeD_k2_deltaCross": cat11["m5EndToEnd"]["kappa2"]["deltaCrossPerPos"],
                "a62_flip": [
                    cat13["a62TieFlip"]["gemv"]["argmaxTokenId"],
                    cat13["a62TieFlip"]["gemm"]["argmaxTokenId"],
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

# Independent PyTorch Reference Parity Workflow

Development-only verification scripts that validate all six TypeScript miniature simulators (**Nemotron 3 Nano**, **Nemotron-Labs-TwoTower**, **Nemotron-Labs-Diffusion-14B**, **Nemotron-Labs-Diffusion-Uni**, **Nemotron-Labs-Dory1.0-4B**, and **NVIDIA Nemotron-Labs-Sigma (3B / 8B)**) against clean-room PyTorch (`torch==2.15.0`) implementations of NVIDIA's published architectural equations. Python/PyTorch is **never** a browser runtime dependency; Vitest consumes the checked-in JSON fixtures directly in Node.

## Pinned Environment
- Python: `3.12.x` (`>=3.12,<3.13`, PEP 723 inline metadata in every `generate_*.py` script)
- PyTorch: `torch==2.15.0` (pinned in both PEP 723 metadata and `requirements-ref.txt`)

## Reproducing All Reference Fixtures

### 1. Nemotron 3 Nano `v1.0.0` (Single-Tower Causal Hybrid)

```bash
# 1. Export all 52 layers of createDefaultHybridModel() as exact little-endian IEEE-754 Float32 + SHA-256
node scripts/reference/export_52layer_params.mjs /tmp/glassweights-ref-params

# 2. Run pinned PyTorch 2.15.0 over single-layer components AND the full 52-layer chain
uv run scripts/reference/generate_pytorch_parity_fixtures.py \
  --model-manifest /tmp/glassweights-ref-params/model_52layer_manifest.json
```

Outputs written to `tests/fixtures/`:
- `tests/fixtures/pytorch-reference-parity.json` (Single-layer components)
- `tests/fixtures/pytorch-52layer-parity.json` (Full 52-layer chain)
- `tests/fixtures/pytorch-incremental-52layer-parity.json` (52-layer cached incremental AR decode)

### 2. Nemotron-Labs-TwoTower `twotower-v1.0.0` (Dual-Tower Context + Block-Diffusion Denoiser)

```bash
# 1. Export all 860 canonical Float32 tensors (context.*, denoiser.*, time_cond.*)
#    for BOTH default (perturbationScale=0.15) and identity (perturbationScale=0) models
node scripts/reference/export_twotower_params.mjs

# 2. Run pinned Python 3.12 / PyTorch 2.15.0 clean-room reference generator
#    (verifies both weightsSha256 digests and writes Categories 1–8 fixtures)
uv run scripts/reference/generate_twotower_pytorch_fixtures.py
```

Outputs written to `tests/fixtures/`:
- `tests/fixtures/pytorch-twotower-blocks-parity.json` (Categories 1–4)
- `tests/fixtures/pytorch-twotower-handoff-parity.json` (Category 5)
- `tests/fixtures/pytorch-twotower-trajectory-parity.json` (Categories 6–8)

### 3. Nemotron-Labs-Diffusion-14B `diffusion-v1.0.0` (40L Ministral 3 Dense Decoder + Draft LoRA)

```bash
# 1. Export all 40L backbone + draft-only o_proj LoRA Float32 tensors + SHA-256 manifest
node scripts/reference/export_diffusion_params.mjs

# 2. Run pinned PyTorch 2.15.0 over Categories 1–6 (blocks/masks/YaRN/GQA/SwiGLU/40L)
uv run scripts/reference/generate_diffusion_pytorch_fixtures.py

# 3. Run pinned PyTorch 2.15.0 over Categories 7–11 (cached AR, Samplers A/B, Spec Verify & LoRA)
uv run scripts/reference/generate_diffusion_trajectory_fixtures.py
```

Outputs written to `tests/fixtures/`:
- `tests/fixtures/pytorch-diffusion-blocks-parity.json` (Categories 1–6)
- `tests/fixtures/pytorch-diffusion-trajectories-parity.json` (Categories 7–11)

### 4. Nemotron-Labs-Diffusion-Uni `uni-v1.0.0` (18.27B Elastic-MoT Multimodal Backbone, Understanding & Diffusion)

```bash
# 1. Export 34L Elastic-MoT backbone tensors and generate backbone parity fixture
node scripts/reference/export_uni_params.mjs
uv run scripts/reference/generate_uni_backbone_pytorch_fixtures.py

# 2. Export full multimodal tensors (RADIO-H, Emu3 IBQ, 2x2 Codec, D=8 ball-tree, U/G towers)
node scripts/reference/export_uni_multimodal_params.mjs

# 3. Generate multimodal understanding & hierarchical discrete diffusion parity fixtures
uv run scripts/reference/generate_uni_multimodal_pytorch_fixtures.py
uv run scripts/reference/generate_uni_diffusion_pytorch_fixtures.py
```

Outputs written to `tests/fixtures/`:
- `tests/fixtures/pytorch-uni-backbone.json` (34L Joint/Split Elastic-MoT backbone, YaRN + 2D SinCos-G, `D5` prefill equivalence)
- `tests/fixtures/pytorch-uni-multimodal.json` (RADIO-H, Emu3 IBQ, `2×2` Codec, FLARE understanding & `<LOC_*>` grounding)
- `tests/fixtures/pytorch-uni-diffusion.json` (`BalancedSemanticTree`, stratified quadtree refinement, Dual-CFG edit & read-only OPD)

### 5. Nemotron-Labs-Dory1.0-4B `dory-v1.0.0` (72L Looped Full-nGPT Backbone & Contract A Self-Spec)

```bash
# 1. Export all 507 canonical Float32 tensors (`93,248` floats = `372,992 B`)
#    + `DORY-MINI-F32-V1\n` framed SHA-256 manifest into `/tmp/glassweights-dory-ref`
node scripts/reference/export_dory_params.mjs /tmp/glassweights-dory-ref

# 2. Generate 72-sublayer looped Full-nGPT backbone & upstream differential parity fixture
uv run scripts/reference/generate_dory_pytorch_fixtures.py \
  --params-dir /tmp/glassweights-dory-ref \
  --out tests/fixtures/pytorch-dory-backbone.json

# 3. Generate 6-layer Contract A Paper §6.2 self-speculative decoding parity fixture
uv run scripts/reference/generate_dory_spec_fixtures.py \
  --params-dir /tmp/glassweights-dory-ref \
  --out tests/fixtures/pytorch-dory-spec.json
```

Outputs written to `tests/fixtures/`:
- `tests/fixtures/pytorch-dory-backbone.json` (`72L` looped Full-nGPT `k ∈ {1,2,3,4,6}`, anti-SLERP NLERP, 5 scale families, dual NeoX RoPE, `per_loop`/`last_loop` KV partition divergence, upstream differential variants)
- `tests/fixtures/pytorch-dory-spec.json` (`104`-bank Contract A self-speculative decoding, binary64 rejection/residual, eviction/rollback, and mandatory failing negative controls)

### 6. NVIDIA Nemotron-Labs-Sigma (3B / 8B) `sigma-v1.0.0` (26L/34L Dual-Stream Continuous Block-Diffusion + Causal AR)

```bash
# 1. Export co-resident `FullDepth-Narrow` canonical binary weights (`C1` 3B: 26L, 354 tensors /
#    927,360 B; `C2` 8B: 34L, 458 tensors / 2,048,544 B) plus isolated micro-fixture bundles
#    (`A-62` 2L BF16 tie-flip, `A-10` V=1,920 30x64, `A-77` coupled chain, `A-68` sphere inputs)
#    and `sigma_manifest.json` with exact `SIGMA-MINI-V1\n` framed SHA-256 `weightHash` digests
node scripts/reference/export_sigma_params.mjs /tmp/glassweights-sigma-ref

# 2. Run pinned Python 3.12 / PyTorch 2.15.0 clean-room reference generator
#    (re-verifies every per-tensor, file, and canonical framed SHA-256 digest and writes all 15 categories)
uv run scripts/reference/generate_sigma_pytorch_fixtures.py \
  --params-dir /tmp/glassweights-sigma-ref \
  --out tests/fixtures/pytorch-sigma-parity.json

# 3. Optional: confirm exact 0-byte diff against the checked-in parity fixture
git diff --stat tests/fixtures/pytorch-sigma-parity.json
```

Exported temporary bundles under `/tmp/glassweights-sigma-ref`:
- `sigma_c1_weights.bin` (`354` tensors, `927,360 B`, `C1` `26L` `d=24` `d_ff=72`), `sigma_c2_weights.bin` (`458` tensors, `2,048,544 B`, `C2` `34L` `d=32` `d_ff=112`), `sigma_a62_weights.bin` (`9` tensors, `53,088 B`), `sigma_a10_weights.bin` (`4` tensors, `308,992 B`), `sigma_a77_weights.bin` (`3` tensors, `4,224 B`), `sigma_a68_inputs.bin` (`2` tensors, `7,168 B`), and `sigma_manifest.json`.

Output written to `tests/fixtures/` (reproduced deterministically with **`0 B` diff**):
- `tests/fixtures/pytorch-sigma-parity.json` (`250,919 B` / `245.04 KiB`, `torch==2.15.0`, Python `3.12`) covering all **15 mandatory parity categories**:
  1. **Weight SHA-256 & Shape Proof** (`C1` `26L` / `C2` `34L` `FullDepth-Narrow`, exact `SIGMA-MINI-V1\n` framed digest).
  2. **Layer-0 Front-End & Dual-Path `A-06` Drag** (`z_var`, `√16 e_fb A_c`, `64D` sinusoidal `A_t`, `FP32→BF16` cast weir, dual perturbation through `z_var` and `Op-LogitPost`).
  3. **Unit-Sphere `NLCDEmbeddingMatrix` (`norm + 1e-8`) & `< 1e-6` `U`-Repair** (`0.0` vs. `1e-8` edge rows refuting `NaN`, arithmetic vs. spherical repair directions).
  4. **DeepSeek-V3 YaRN + Llama-4 Query Scaling + Split-Half RoPE** (`effective_factor` vs. `attention_scaling`, `pos < 16,384` `U`-shift invariance vs. controlled break at `pos >= 16,384`, unordered KV permutation invariance).
  5. **Default-ON `FP32` `Op-LogitPost` & `replaid_disable_output_prior` Toggle** (live on `C`, `U`, and upstream of terminal `argmax`).
  6. **`A-11` Scaling-Homogeneity Curve & `A-10` Online Tiled Readout** (`<= 1 ULP` `FP64`-acc parity at `V = 256` and isolated `V = 1,920` `30×64`).
  7. **Reachable Affine Steering Cone, 2D `(w, τ)` Inversion, Degenerate Rank `2|1|0`, Unsteered `e_fb ← e_c`, & `A-17` Zero-Halving Truth Table**.
  8. **`P_B = 32` `FP64` De Casteljau & Legacy 1024-MLP + `G1/G2/G3` + `U1/U2/U3` Dual Sign Flips + Paper Alg. 3 (`M`) vs. HF (`M+1`) `U3`**.
  9. **Masks `M1–M5` & `M3-alt` (`1×` Prefix Conservation) + Layer-`N_L` Zero-Out Hook** (`0.000000` exact delta at `N_L` vs. non-zero corruption at `N_L - 1` and Mode C `III-A` Row 0).
  10. **Mode C Self-Speculative Decoding** (`+a / (L'-a)` verify, `III-A ≡ III-B` output & pair parity, lazy `k_pend = 1` vs. HF eager `k_pend = 0`, Pass-1 `Q,V` LoRA + `wOut2Draft` vs. HF zero-LoRA).
  11. **Mode D `FP64` 3-Term NELBO** (minimum-noise `t = 0` endpoint at finite learned `γ_0`, cancellation-safe `L_prior` vs. FP32 negative-flip cliffs, exclusive `SNR'(t)`, `< 1e-14` draw-order shuffle invariance, `κ_fb ∈ {1, 2}` `264/128` contractions, Stream-1 causal NLL + bipolar `Δ_cross`).
  12. **`A-77` Analytic Coupled-Factor Posterior & Markov-Sufficiency Zero-SC Theorem** (`0.000000` invariance to `e_fb`).
  13. **`A-62` 2-Layer Software-`BF16` Dual-Reduction Tie-Flip (`d = 24, d_ff = 48`, `+12×2^-24`, bit-exact `0 ULP`) & `N1–N11` Numerical Cliffs** (`p = 257` `57.30°` snap, naive `σ_s`/`κ` collapse).
  14. **`A-68` Tangent-Projected Repulsion + Mandatory Unit-Sphere Retraction** (`| ||e_v||_2 - 1 | <= 1e-6`).
  15. **Deterministic CoW CRN Branching, Mid-Session Switch Immutability & `4L` Chunked-vs.-Unchunked Equivalence**.

Upstream HF checkpoint & device caveats when running offline verification against real NVIDIA Sigma repos (`S21`, `S23`):
- **`dtype="auto"` BF16 truncation (`S21`):** All 14 `config.json` files set `"torch_dtype": "bfloat16"`, so `AutoModel.from_pretrained(..., dtype="auto")` (like a manual `.to(torch.bfloat16)` cast) downcasts the 3 on-disk `F32` auxiliary tensors (`replaid_embedding_matrix.matrix`, `noise_schedule.increment_values`, `gamma_bounds.endpoint_values`) to `BF16` at load time; load in `torch.float32` (or restore those 3 `F32` tensors from safetensors) for unquantized FP32 anchor/schedule parity.
- **Apple Silicon `mps` `float64` incompatibility (`S23`):** Upstream `modeling_nemotron_labs_sigma.py` allocates `torch.float64` tensors (`gamma_bounds`, `gamma_grid`, `z`) directly on `input_ids.device`, raising `TypeError: Cannot convert a MPS Tensor to float64 dtype` on `mps`; execute upstream HF model checks on `cpu` (or `cuda`).

### Verify All Fixtures in Node

```bash
npm run typecheck && npm test
```

## Reference Attribution & Licensing
- All six reference math suites are implemented 100% clean-room from first principles in standard PyTorch (`torch`, `torch.nn.functional`) matching the verified mathematical equations of Nemotron 3 Nano, Nemotron-Labs-TwoTower, Nemotron-Labs-Diffusion-14B, Nemotron-Labs-Diffusion-Uni, Nemotron-Labs-Dory1.0-4B, and NVIDIA Nemotron-Labs-Sigma (3B / 8B).
- No third-party source files (including NVIDIA/HF `trust_remote_code` files such as `modeling_nemotron_labs_sigma.py` or `configuration_nemotron_labs_sigma.py`), NVIDIA production weights, GGUFs, LoRA adapters, or `pca_tree.pt` binaries are copied into this repository; all parameters are deterministic synthetic miniature Float32/Float64 tensors verified by cryptographic SHA-256 digests.

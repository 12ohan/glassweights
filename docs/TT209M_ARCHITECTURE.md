# Small TwoTower 209M (4+2 Arms) — Architecture & Verification Guide

This guide documents the pinned provenance, 4-tier epistemic governance rubric (`T1`, `T2`, `T3`, `T4` + `EXPLORATORY`), **`4+2`-arm** dual-tower experimental topology (`4` Core Phase-3 arms + `2` Bonus control/MBE arms over `2 × 24L` `Royer-209M` backbones), zero-weight-redistribution `< 0.05%` export contract, `TT209M_MINI_CONFIG` (`2L, d=16, 4H, d_h=4, d_ff=48, B=4, 2B=8, r=4, V=64`) FP32/FP64 simulator (default `4` steps with `4 / 16 / 32 / 40`-step live trajectory playback), `cat01..cat08` MLX `0.32.4` `mx.cpu` oracle & frozen-fixture parity suite (`15` tests), Hybrid `C+` 7-view architecture (`4` True-3D WebGL2 `384.00 KiB <= 512.00 KiB` + `3` Native-2D instruments), `<= 12.00 MiB` CoW session bounds, `TT1–TT20` findings ledger, and **7-way / 42-pair Topology A bundle-isolation architecture** for **Small TwoTower 209M** (`/tt209m/`).

For sibling architecture guides, see [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) (Nano `/`), [`docs/TWOTOWER_ARCHITECTURE.md`](TWOTOWER_ARCHITECTURE.md) (TwoTower 30B `/twotower/`), [`docs/DIFFUSION_ARCHITECTURE.md`](DIFFUSION_ARCHITECTURE.md) (Diffusion-14B `/diffusion/`), and [`docs/DORY_ARCHITECTURE.md`](DORY_ARCHITECTURE.md) (Dory1.0-4B `/dory/`).

---

## 1. Pinned Provenance, Epistemic Governance & Zero-Weight-Redistribution Contract

### Pinned Reference Identifiers (`T1` Zero-Byte-Diff Safetensors Audit)

All `9` real safetensors checkpoints (`3` frozen Tower A `Royer-209M` backbones + `6` trained Tower B Phase-3 / Bonus arms) were audited with `0 B` diff and `0` integrity errors (`allZeroByteDiff: true`, `totalIntegrityErrors: 0`).

| Role / Arm ID | Hugging Face Repository & File | Pinned Commit SHA | SHA-256 Prefix | Exact Params | File Size (`0 B` Diff) | License |
| --- | --- | --- | --- | ---: | ---: | --- |
| **Tower A (`softmax_rope`)** | `Royer-Research-Labs/softmax-209m-1k-rope-s1337` (`model.safetensors`) | `5bd1f41a9675f9bb390662bc4e371dd0ca7a8d1d` | `1bb5ef09cc99` | `208,540,416` (`170` F32) | `834,179,760 B` (`834.18 MB` / `795.54 MiB`) | Apache-2.0 |
| **Tower A (`softmax_nope`)** | `Royer-Research-Labs/softmax-209m-1k-nope-s1337` (`model.safetensors`) | `106883ac8ac4fc200429f6e25b9a20da247d7d30` | `3ef8052e6110` | `208,540,416` (`170` F32) | `834,179,760 B` (`834.18 MB` / `795.54 MiB`) | Apache-2.0 |
| **Tower A (`dilution_nope`)** | `Royer-Research-Labs/dilution-209m-1k-nope-s1337` (`model.safetensors`) | `86241fc864616ff72ff5d5702586b92748a02f5c` | `7a64448e4c09` | `208,540,416` (`170` F32) | `834,179,760 B` (`834.18 MB` / `795.54 MiB`) | Apache-2.0 |
| **Arm 1 (`arm1_rope`)** | `12ohan/twotower-small-checkpoints` (`phase3_arm1_rope_stage1_ema.safetensors`) | `49de1b537ac3eb3fe8f3787814612e133f98f2bb` | `07905d63e313` | `208,540,416` (`170` BF16) | `417,100,352 B` (`417.10 MB` / `397.78 MiB`) | Apache-2.0 deriv. |
| **Arm 2 (`arm2_nope`)** | `12ohan/twotower-small-checkpoints` (`phase3_arm2_nope_stage1_ema.safetensors`) | `35a94fff6515491a78869b90240e856399533dfb` | `0b7350a848cd` | `208,564,992` (`172`: `170` BF16 + `2` F32 `dct_slot`) | `417,198,816 B` (`417.20 MB` / `397.87 MiB`) | Apache-2.0 deriv. |
| **Arm 3 (`arm3_dilution`)** | `12ohan/twotower-small-checkpoints` (`phase3_arm3_dilution_stage1_ema.safetensors`) | `723ec1e900dc1a64811cf0283b27ad78014010ce` | `5b7152e89c8a` | `208,567,104` (`174`: `+dct_slot(17) +d4`) | `417,207,408 B` (`417.21 MB` / `397.88 MiB`) | Apache-2.0 deriv. |
| **Case B (`case_b`)** | `12ohan/twotower-small-checkpoints` (`phase3_case_b_stage1_ema.safetensors`) | `35a94fff6515491a78869b90240e856399533dfb` | `5edf032448ca` | `227,480,256` (`388`: `266` BF16 + `122` F32 incl. `216` bridge tensors) | `455,129,368 B` (`455.13 MB` / `434.05 MiB`) | Apache-2.0 deriv. |
| **Bonus Arm 2 (`arm2_nope_option2c`)** | `12ohan/twotower-small-checkpoints` (`phase3_arm2_nope_option2c_stage1_ema.safetensors`) | `08889097aaa585321fab78538fdd6b45a2576e09` | `af3e19c43213` | `208,566,528` (`172`: `+dct_slot(17)`) | `417,204,968 B` (`417.20 MB` / `397.88 MiB`) | Apache-2.0 deriv. |
| **Bonus Arm 3 (`arm3_b32_mbe`)** | `12ohan/twotower-small-checkpoints` (`phase3_arm3_b32_mbe_ema.safetensors`) | `85f72392c3f13084071cba298cec9268fa027897` | `985a87970156` | `208,591,680` (`174`: `+dct_slot(33) +d4`) | `417,305,712 B` (`417.31 MB` / `397.97 MiB`) | Apache-2.0 deriv. |

- **Step 1 Export Bundle Provenance & SHA-256 DAG Cross-Locks:** Generated at `2026-12-04T19:00:18Z` by `research/experiments/small_twotower/export_glassweights_bundle.py` (`gitCommit: e42fcec4098b`, branch `glassweights_model_rendering`, Python `3.12.15`, NumPy `2.5.5`, MLX `0.32.4`):
  - `src/tt209m/data/spec_and_telemetry.json` (`179,603 B`): SHA-256 `7ce0445b7b2d3a95a249e8ea4b7acb8236746bd542566491e36596c7bd895a9a` (statically imported).
  - `src/tt209m/data/traces.json` (`554,759 B`): SHA-256 `f15aa60851208660f2c95767a8043bf7d46d36fdb689b33fd4288133053e1d5c` (lazy dynamic import via `src/tt209m/data/tracesLoader.ts`, cross-locked in `spec.provenance.companionFiles.tracesSha256`).
  - `tests/fixtures/tt209m-reference-math-parity.json` (`66,390 B`): SHA-256 `dd1e82f8ad59ba78ac5a2743212e83949fdc278b82a0734f9211f26ed9e292a3` (test-only fixture, absent from `dist/`).
- **Zero-Weight-Redistribution Proof (`< 0.05%`):** Zero raw backbone matrices, embeddings, LM heads, tokenizer files, singular vectors (`U`/`V`), or safetensors payloads are shipped. Across `1,895,932,224` total unique parameters audited, only `14,815` diagnostic scalar telemetry entries (**`0.000781%`**) are bundled (`maxNumericArrayLength: 3,456`).
- **4-Tier Epistemic Governance Rubric (+ `EXPLORATORY`):**
  - **`T1`**: Exact architecture specs, pinned config equations, and `0 B` diff safetensors header audits.
  - **`T2`**: Analytically derived dual-unit memory figures (`BF16` KV `73,728 B/tok` = `72.0 MiB` at `1,024`, Dilution committed FP32 `1,152 B/tok`), exact DCT-II / D4 / MBE structure.
  - **`T3`**: Deterministic synthetic browser **FP32/FP64** miniature execution (`TT209M_MINI_CONFIG`: `2L, d=16, 4H, d_h=4, d_ff=48, B=4, 2B=8, r=4, V=64`) with canonical weight digests and live rollback/sampler verification.
  - **`T4`**: Real cached checkpoint forward traces & Stage D / E1b / E2a / E3a / E3b / MBE telemetry from the nominal `500M` denoiser-token Stage 1 checkpoints (`499,974,144` denoiser tokens on Arms 1–3 & Bonus Arm 2 Opt2C; `475,004,928` on Case B; `+150,011,904` continuation [`~650.0M` cumulative] on Bonus Arm 3 B=32 MBE) + Gate 0 `0.0` KV/logit/hidden proof (`0.015625` / `0.03125` BF16 shadow-observer disclosure).
  - **`EXPLORATORY`**: Tag-isolated Arm 1 WSD scaling scout (`1B–3B` tokens, `38,147` continuation steps / `45,776` cumulative steps), explicitly badged `EXPLORATORY` outside Stage D causal claims.

---

## 2. `4+2` Arm Topology & Miniature `TT209M_MINI_CONFIG` Geometry

Every arm pairs a frozen `24L` `Royer-209M` Tower A (`d=768, 12H, d_h=64, d_ff=2048` SwiGLU, bias-free `LayerNorm eps=1e-5`, tied `V=50,304` with `V_real=50,257`, `eotId=50,256`, `maskId=50,257`, `L=1,024`) with a trainable `24L` Tower B denoiser trained on `fineweb-edu` over a nominal `500M` denoiser-token Stage 1 budget (`499,974,144` denoiser tokens / `7,629` steps on Arms 1–3 & Bonus Arm 2 Opt2C; `475,004,928` denoiser tokens / `7,248` steps on Case B; plus `+150,011,904` continuation denoiser tokens / `2,289` steps [`~650.0M` cumulative] on Bonus Arm 3 B=32 MBE):

1. **`arm1_rope` (Core)**: Softmax RoPE (`Θ = 500,000`) A -> Softmax RoPE B, `unshifted` logits, `prerope_reindex` splicing (`208,540,416` params per tower; `11.54%` spliced chunk-start sink hijack).
2. **`arm2_nope` (Core)**: Softmax NoPE A -> Softmax NoPE B, `unshifted` logits, `16`-slot DCT-II residual slots (`naive_splice`).
3. **`arm3_dilution` (Core)**: DilutionAttention NoPE A -> DilutionAttention NoPE B + `D4` (`-beta * log1p(max(c_blk, 0) / tau)`) + `option2c` (`17`-slot DCT-II with shared `delta_prev`), dropping chunk-start sink hijack `26×` (`0.44%` vs `11.54%`) while more than doubling needle mass (`2.59%`).
4. **`case_b` (Core)**: Heterogeneous **Dilution NoPE Tower A -> Softmax RoPE (`Θ = 500,000`) Tower B** coupled by **per-layer rank-256 cross-attention bridges** (`a_k, b_k, a_v, b_v, gamma_k, gamma_v, tanh(alpha)`) + **12×12 Cross-D4 coupling `W_dil = softplus(u_dil)`** + optional `prior` (`227,480,256` Tower B params), exhibiting `2.88×` `ln_2` drift **vs Arm 1** (`6.67%` Case B vs its `softmax_rope` init compared with `2.32%` Arm 1 vs `softmax_rope`).
5. **`arm2_nope_option2c` (Bonus)**: Softmax NoPE + `Option 2C` (`17`-slot DCT-II) completing the `2×2` factorization against `arm2_nope` & `arm3_dilution`.
6. **`arm3_b32_mbe` (Bonus)**: Dilution NoPE + `D4` + native `33`-slot DCT-II (`B=32`) resolving Stage D tiled MBE collisions (`+19.0 pp` Stage D 100-pair / `0.0 pp` single-item trace vs `-75.0 pp` Arm 2, `-89.0 pp` Arm 3, and `-96.0 pp` Bonus Arm 2 Opt2C Stage D tiled; `-75.0 pp` Arm 3 single-item trace).

### Browser Miniature Simulator (`TT209M_MINI_CONFIG`) & MLX `0.32.4` `mx.cpu` Oracle Parity Coverage (`cat01..cat08`)

- **`TT209M_MINI_CONFIG`**: `nLayers=2`, `dModel=16`, `nHeads=4`, `headDim=4`, `ffnHidden=48`, `blockSize=4`, `mbeWindowSize=8`, `bridgeRank=4`, `vocabSize=64`, `vReal=60`, `eotId=59`, `maskId=60` (default `4` denoising steps with `4 / 16 / 32 / 40`-step live multi-block trajectory playback in the Research Drawer).
- **Verification (`tests/tt209m-reference-parity.test.ts`, `15` tests)**: Keeps Step 1's `tests/fixtures/tt209m-reference-math-parity.json` frozen (`0 B` diff, SHA-256 `dd1e82f8ad59`), reconstructs exact canonical producer inputs in `tests/tt209m-synthetic-v1.bin` (SHA-256 `b8350935376e`, locked via `tests/tt209m-synthetic-v1.py`), and certifies direct IEEE-754 FP32/FP64 parity against the native Apple Silicon **MLX `0.32.4` `mx.cpu` oracle** (`tests/tt209m-mlx-cpu-oracle-v1.json`) alongside the frozen Metal GPU fixture:
  - **`cat01` [Canonical Weight Bytes & Digest Perturbation]**: Matches `TT209M_MINI_CONFIG`, framing prefix `TT209M-MINI-F32-V1\n`, canonical tensor counts (`32/34/36/52` across the 4 core arms), exact SHA-256 digests against `tests/tt209m-synthetic-v1.bin` and `node:crypto`, plus digest-perturbation sensitivity.
  - **`cat02` [MLX-Vector Parity]**: `cond(Phi) = 1.0` DCT-II basis (`4, 9, 16, 17, 33`), `phi4` / `eSlot4` (`< 1e-6`), Option 2C anchor / zero-right-slot tail (`0.0`) / native slots, and tiled left/right slot cosine vs MLX.
  - **`cat03` [MLX-Vector Parity]**: Padding-safe Dilution Tower A prefill (`oA` `< 1.5e-3`) & exact per-block `c_blk` (`< 5e-4`) across contiguous and `2×4` spliced regimes vs MLX (`mx.gpu` 10-bit Metal matmul noise).
  - **`cat04` [MLX `0.32.4` `mx.cpu` Oracle + Metal Parity (D4 & D2-reg)]**: `D4` `beta = softplus(u_beta)`, `tau = exp(clip(u_tau, -6, 6))`, and per-block `D4` bias (`< 1e-5` vs MLX); nonzero `D2-reg` on exact producer inputs matches MLX `0.32.4` `mx.cpu` (`< 1e-6`) and frozen Metal GPU (`< 5e-4`), with independent `c` and `V` intervention checks plus row-sum `1.0` verification.
  - **`cat05` [MLX-Vector Parity]**: Case B rank-`4` bridge KV projection (`kTilde < 2e-3`, `vTilde < 5e-3`), `crossD4Bias` (`< 5e-3`), `gatedCrossWithPrior` (`< 5e-3`), and `has_prior=False` NaN guard (`0.0`) vs MLX (`mx.gpu` 10-bit Metal matmul noise).
  - **`cat06` [Exact Arm 3 Synthetic Rollback & Cache Firewall]**: Verifies read-only SHA-1 cache invariance, `max_kv_err === 0.0`, exact `prev_block_delta_c` rollback (`< 1e-5` vs `> 0.5` naive truncation gap) on both the canonical Arm 3 synthetic inputs and live TS miniature rollback.
  - **`cat07` [MLX `0.32.4` `mx.cpu` Oracle Parity (Samplers & Matched 4-Arm EDLM `k=8`)]**: `exactEntropyFp32` (`< 1e-5`), greedy & producer-tape `sampleCategoricalFp64` (`< 1e-6`), and FP64 `computeEdlmImportanceWeights` (`< 1e-12`); verifies producer-tape `static_t16`, `s2d2_reject_only`, `edlm_k4` (`17` NFEs, exact tokens, ESS `< 1e-5` vs `mx.cpu`), and **matched `edlm_k8` across all 4 core arms using the 33-draw tape (`seed+74`)** (`33` batch-equivalent NFEs = `8×4 + 1`, exact token match, and ESS `< 1e-5` vs `tests/tt209m-mlx-cpu-oracle-v1.json`).
  - **`cat08` [MLX `0.32.4` `mx.cpu` Oracle Parity (All 960 Real Logits Across 4 Arms)]**: Certifies all `4 × 4 × 60 = 960` finite real-vocab logits and ordered top-5 predictions across all 4 core arms (`arm1_rope`, `arm2_nope`, `arm3_dilution`, `case_b`) directly against `tests/tt209m-mlx-cpu-oracle-v1.json` (`max|TS - MLX_cpu| < 1e-6`), plus `0.0` repeat determinism.

---

## 3. Hybrid `C+` 7-View Architecture, Tour, Ledger & Memory Budget

- **4 True-3D `#F7F8FA` WebGL2 Views (`384.00 KiB <= 512.00 KiB` combined `RG32F` atlas, `src/tt209m/scene/`):**
  1. **`Macro 2×24L` (`macro`)**: `24L` frozen Tower A spine, `24L` read-only KV + D4 gate spine, `24L` trained Tower B spine with click-to-select layer, `RG32F` submodule drift heatmaps (with zero-upload `9×1` selected-layer floor slicing), and `Case B` `2.88×` `ln_2` drift vs Arm 1 toggle.
  2. **`Splicing & NIAH` (`splicing`)**: Unobstructed `4` prefix chunks + Denoiser Query in foreground with `24×12` per-layer chunk-start sink backdrop sheets comparing primary vs compare arm (`0.44%` Arm 3 vs `11.54%` Arm 1 = `26×` suppression), contiguous / `4×240` spliced / `0→2` reordered slabs, labeled `L0`/`L7`/`L15`/`L23` front landmark plates, and gated `E1b` `4×256` shadow-observer toggle.
  3. **`Bridge & DCT/D4` (`bridge_dct`)**: Dual submodes covering `Case B` rank-`256` per-layer SVD scree spectra (Layer 15 `M_k 204.8/256`, `M_v 228.2/256`; 24L means `222.3` / `224.4`), `24×12` `tanh(alpha)`, per-layer `12×12` `W_dil` (`L15 diag 0.0913 / off 0.0999`), `2.88×` `ln_2` drift vs Arm 1, and `cond(Phi) = 1.0` full `16`/`17`/`33`-slot DCT-II Gramians & layer-scrubbable `24×12` `D4` `beta`/`tau` sheets.
  4. **`MBE & Rollback` (`mbe_rollback`)**: Full `32`-slot `2B=32` confidence/entropy pillars & RG32F strips, collision (`max |cos| = 1.000`, `-75.0 pp` Arm 3 single-item trace / `-89.0 pp` Stage D) vs `zero_right_slot` (`+18.0 pp` Case B Stage D) & native `33`-slot (`+19.0 pp` Stage D / `0.0 pp` trace), grounded `3.814697e-6` / `7.629395e-6` exact `prev_block_delta_c` rollback vs `15.972` naive truncation pillars atop the SHA-1 firewall vault, and arm-synced live `T3` miniature rollback toggle.
- **3 Native-2D Instruments (`src/tt209m/app/charts2d.ts`, `rafActive === false`):**
  5. **`Bidir Repair` (`repair`)**: `E3a` causal-vs-bidir reversal (`+17.0 pp` Arm 1 to `+27.5 pp` Bonus Arm 2 Opt2C), honest per-item `T=16` unmasking (`#0` Fact Reversal) vs single-pass logits (`#100` Paired Tag), and `E3b` **Mini-CRB-Text (Plausible Corruption Repair)** mirroring CDLM `2512.15596` §6.4 (`AUROC 92.0–95.0%`).
  6. **`Samplers (256-tok)` (`samplers`)**: Scope-tagged (`Stage D E4 aggregate` vs `1-document, 256-token replay`) Static `T=16`, `S2D2` `reject_only` (**`CANARY`** `min H < 4.0` on `5/6` arms), `EDLM` `k=8` (`>= 4.0` on Core Arms 1–3, `< 4.0` on Case B / Arm 2 Opt2C / Arm 3 B=32), 16-block timeline playback (`▶ Play` / `▶ Replay` / `⏸ Pause` + opt-in `Loop`), and interactive `T3` miniature sampler execution (`k=8`, `33` batch-equivalent NFEs).
  7. **`Scoreboard & T1` (`scoreboard`)**: Complete Stage D `4+2` Arm comparative matrix (explicitly showing both `tiled` and `zero_right` MBE where applicable), unclipped `4..15` Y-ticked 64-pt Stage 1 loss curves, `EXPLORATORY` Arm 1 WSD `1B–3B` scaling scout (`38,147` continuation / `45,776` cumulative steps), and `T1` `0 B` diff safetensors + zero-weight-redistribution audit table.
- **Closed-by-Default Research Drawer (`Inspect`, `Ledger TT1–TT20`, `Mini Sim T3`), `4`-Act / `16`-Beat Tour & `<= 12.00 MiB` CoW Store:** Docked cleanly inside the stage viewport (zero topbar/armbar/dock overlap at `1440×900`, `1024×800`, and `390×844`), per-layer `relativeL2Delta` telemetry, dynamic ledger filter chips across all 10 groups with tag-mapped badges, bounded `<= 3` branches (`<= 12.00 MiB` RAM cap), full keyboard shortcuts (`1–7`, `T`, `←/→/Home/End`, `I`, `R`, drawer-first `Esc`), and Guided Tour restoring Free-Explore state identically on exit.

---

## 4. Measured 7-Way / 42-Pair Topology A Bundle Isolation (`npm run verify:isolation`)

- **`tt209m` transitive JS+CSS (`3` JS [`2` import edges], `2` CSS, all chunk sizes gzip-9 `KiB`):**
  - Root (`/`): `970,030 B` (`947.29 KiB`) raw | **`249,361 B` (`243.52 KiB`)** gzip-9 across `21` confirmed `src/tt209m/*` modules (`tt209m-*.js` `88.12 KiB` + lazy `tracesLoader-*.js` `126.60 KiB` + `tt209m-*.css` `2.66 KiB` + shared `atlasPacker-*.js` `24.99 KiB` + `atlasPacker-*.css` `1.15 KiB`).
  - Subpath (`/glassweights/`): `970,056 B` (`947.32 KiB`) raw | **`249,370 B` (`243.53 KiB`)** gzip-9.
- **Mutual isolation & Nano protection (`42` directional pairs):** **`0` source-map leaks**, `nanoUI = 0`, `nonHybridCore = 0`; Nano stays at **`212.31 KiB`** (`/`) / **`212.32 KiB`** (`/glassweights/`) gzip-9 vs `215.00 KiB` cap (`+2.69 KiB` / `+2.68 KiB` headroom).

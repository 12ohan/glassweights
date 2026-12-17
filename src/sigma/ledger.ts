/**
 * Numbered Discrepancy, Paper-vs.-HF Divergence, Release-Bug & Open-Switch Ledger
 * (`S1–S30`) for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/ledger.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§8.1–§8.4).
 *
 * Strict UI String Hygiene:
 *   Zero forbidden non-finite or missing-value tokens appear anywhere in user-facing
 *   ledger text so E2E `assertCleanUiStrings` passes unconditionally.
 *
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, ambient RNG, or sibling imports.
 */

import type {
  SigmaLedgerEntry,
  SigmaLedgerGroup,
  SigmaLedgerId,
} from './types';

// ============================================================================
// COMPLETE 30-ENTRY LEDGER (`S1–S30`, AUDIT §8.1–§8.4)
// ============================================================================

export const SIGMA_LEDGER_ENTRIES: readonly SigmaLedgerEntry[] = Object.freeze([
  // --------------------------------------------------------------------------
  // §8.1 Nine Formerly-Unspecified TeX Items Resolved in HF modeling.py (`S1–S9`)
  // --------------------------------------------------------------------------
  Object.freeze({
    id: 'S1',
    group: 'resolved_unspecified',
    title: 'Pre-RMSNorm residual wiring (FP32 rsqrt)',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Inherited from Ministral-3 backbone specification without explicit norm equation in arxiv.tex.',
    hfBehavior:
      'Computes FP32 rsqrt(mean(x^2) + 1e-5), casts normalized activations back to working dtype, and multiplies by learnable scale weight in Pre-RMSNorm residual blocks.',
    texCitation: 'arxiv.tex:1474',
    hfCitation: 'modeling_nemotron_labs_sigma.py:108-118, 221-226',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Locks exact Pre-RMSNorm residual precision order (FP32 variance reduction, eps = 1e-5) for every physical layer 1..N_L.',
  }),
  Object.freeze({
    id: 'S2',
    group: 'resolved_unspecified',
    title: 'Terminal encoder.norm RMSNorm before vocabulary heads',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Implicit in inherited Ministral-3 decoder stack prior to ar_head and diffusion_head projections.',
    hfBehavior:
      'Applies terminal encoder.norm RMSNorm (eps = 1e-5) to layer-N_L hidden states before both ar_head and diffusion_head linear readouts.',
    texCitation: 'arxiv.tex:1474 (Ministral-3 implicit)',
    hfCitation: 'modeling_nemotron_labs_sigma.py:236, 244',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Ensures both Stream-1 AR logits and Stream-2 diffusion logits consume terminal-normalized residual activations (Op 9 in Layer-N_L pruning audit).',
  }),
  Object.freeze({
    id: 'S3',
    group: 'resolved_unspecified',
    title: 'Zero-bias constraint across backbone, heads, and Layer-0 linears',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Explicitly specifies bias-free A_c and A_t on Layer 0; A_z bias omitted in TeX prose.',
    hfBehavior:
      'All backbone Q/K/V/O and SwiGLU linears, ar_head, diffusion_head, and Layer-0 projections A_z, A_c, A_t use bias=False (0 bias tensors across all 42 safetensors shards).',
    texCitation: 'arxiv.tex:1489, 1491 (A_z unspecified)',
    hfCitation: 'modeling_nemotron_labs_sigma.py:124-126, 182-185, 378, 391-401',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Eliminates all additive bias terms from FLOP counts, parameter totals, and Layer-0 / readout parity checks.',
  }),
  Object.freeze({
    id: 'S4',
    group: 'resolved_unspecified',
    title: 'Layer-0 input variance rescaling (z_var)',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Continuous noisy input scaling before A_z projection is omitted in arxiv.tex equations.',
    hfBehavior:
      'Rescales noisy latent state via z_var = alpha_sq / d_e + sigma_sq and x_in = (z / sqrt(z_var)).float() in FP32 prior to A_z multiplication.',
    texCitation: 'arxiv.tex (omitted)',
    hfCitation: 'modeling_nemotron_labs_sigma.py:471-473',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Stabilizes Layer-0 continuous input variance across all noise levels and forms Path 1 of dual-path A-06 3D drag propagation.',
  }),
  Object.freeze({
    id: 'S5',
    group: 'resolved_unspecified',
    title: 'Default-ON FP32 Op-LogitPost matched-filter output prior',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Named in prose and drawn in Fig. 2a, with explicit closed-form scaling omitted from arxiv.tex.',
    hfBehavior:
      'Adds FP32 (alpha / sigma_sq) * z_local @ E_tilde^T at unit weight 1.0 to diffusion_head logits on both C and U branches, upstream of terminal argmax (replaid_disable_output_prior: false on all 14 repos).',
    texCitation: 'arxiv.tex:230, 1495, Fig. 2a',
    hfCitation: 'modeling_nemotron_labs_sigma.py:489-494, 509, 527, 707-720, 874-884; config.json',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Default-ON across all 14 checkpoints and forms Path 2 of dual-path A-06 drag; controlled exclusively by real replaid_disable_output_prior toggle.',
  }),
  Object.freeze({
    id: 'S6',
    group: 'resolved_unspecified',
    title: 'DeepSeek-V3 YaRN effective factor, mscale, split-half RoPE & Llama-4 Q scaling',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'States RoPE base Theta = 1,000,000 and YaRN ramp shift 0.25 -> 0.50 during SFT; remaining rotary mechanics inherited.',
    hfBehavior:
      'Uses effective_factor = max_pos / orig_max (0.25 base, 0.50 instruct) for YaRN ramp while passing nominal factor = 16.0 to mscale/mscale == 1.0, split-half _rotate_half, and Llama-4 Q scaling 1 + 0.1 * log(1 + floor(pos / 16384)) (identity for pos < 16384).',
    texCitation: 'arxiv.tex:1478, 4301',
    hfCitation: 'modeling_nemotron_labs_sigma.py:34-100, 179-198',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Guarantees exact U-branch shift invariance strictly for storage positions below 16,384 and breaks cleanly at or above 16,384.',
  }),
  Object.freeze({
    id: 'S7',
    group: 'resolved_unspecified',
    title: 'Learned gamma_bounds endpoints vs. hardcoded (-3.0, 6.0) init',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Plots only Sigma-unreg-3B endpoints [-8.188, 5.000] in figures/gamma_vs_t.pdf; trained MS-SUSReg bounds omitted from text.',
    hfBehavior:
      'Initializes gamma_bounds to (-3.0, 6.0) in code, while provenance.json records exact trained MS-SUSReg FP64 endpoints [-5.4150390625, 4.8548903465271] (3B) and [-5.056530952453613, 4.907005786895752] (8B).',
    texCitation: 'arxiv.tex figures/gamma_vs_t.pdf',
    hfCitation: 'modeling_nemotron_labs_sigma.py:319-322, 331-335; provenance.json',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Sets realistic finite minimum noise sigma_0 (0.0666 for 3B, 0.0795 for 8B) and exposes the Bug-A fallback [-3.0, 6.0] (sigma_0 = 0.2178) as an explicit preset.',
  }),
  Object.freeze({
    id: 'S8',
    group: 'resolved_unspecified',
    title: 'Projected Bernstein P_B=32 De Casteljau vs. legacy 1024-MLP & unused inference schedule',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Defines degree-32 monotonic Bernstein schedule (simplex increments psi_i >= 1e-3/32) and cites inherited Plaid/RePlaid schedule without writing the legacy 1024-MLP.',
    hfBehavior:
      'Implements both FP64 De Casteljau NLCDBernsteinNoiseSchedule(degree=32) and legacy 1024-MLP NLCDNoiseSchedule; instantiates self.noise_schedule for checkpoint loading yet never evaluates it in generate() or generate_speculative() (G2/G3 grids only).',
    texCitation: 'arxiv.tex:239-244, 1485, 1613-1616',
    hfCitation: 'modeling_nemotron_labs_sigma.py:252-314, 382-389, 656, 675-678, 850',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Demonstrates shape-independence of G2/G3 sampling grids and explains why Mode D NELBO exclusively consumes d(gamma)/dt and SNR_prime(t).',
  }),
  Object.freeze({
    id: 'S9',
    group: 'resolved_unspecified',
    title: 'Carried FP64 z_t, FP32 self-conditioning, and norm + 1e-8 sphere projection',
    tag: 'VERIFIED-CANONICAL',
    paperBehavior:
      'Specifies FP64 schedule/NELBO arithmetic and unit-sphere normalized continuous embeddings E_tilde in S^15.',
    hfBehavior:
      'Maintains carried noisy state z in FP64, unsteered x_selfcond in FP32, and computes E_tilde via FP32 row normalization m / (norm + 1e-8).',
    texCitation: 'arxiv.tex:1495, 1530',
    hfCitation: 'modeling_nemotron_labs_sigma.py:353-355, 701-702, 727, 870-871',
    uiBadge: 'VERIFIED · RESOLVED',
    impact:
      'Locks carried FP64 state hygiene and proves zero-norm rows produce exact 0.0 (never not-a-number) under the additive 1e-8 denominator.',
  }),

  // --------------------------------------------------------------------------
  // §8.2 Seven Genuine Paper-vs.-HF Behavioral Divergences (`S10–S16`)
  // --------------------------------------------------------------------------
  Object.freeze({
    id: 'S10',
    group: 'paper_vs_hf_divergence',
    title: 'Mode A-prime Phased DMD (U3) initialization, step count, and block_length',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Algorithm 3 initializes z = sigma(gamma_1) * eps, runs exact M denoising passes on {gamma_bar_0 .. gamma_bar_{M-1}}, and halts at gamma_bar_{M-1} with block_size = 32.',
    hfBehavior:
      'generate() initializes unit-variance FP64 randn, runs M + 1 passes reaching gamma_0 (3/5/9/17 calls/block), and defaults non-native block_length = 64 vs. docstring 32; generate_speculative() loops range(1) stopping prior to gamma_0.',
    texCitation: 'arxiv.tex:3571-3591',
    hfCitation: 'modeling_nemotron_labs_sigma.py:602, 625-639, 662-663, 701-723, 850, 873-884',
    uiBadge: 'PAPER ALG. 3 (M) vs. HF (M+1)',
    impact:
      'Exposed as an explicit badged policy switch so callers can compare exact M-pass Algorithm 3 against HF M+1 fresh_x0 behavior.',
  }),
  Object.freeze({
    id: 'S11',
    group: 'paper_vs_hf_divergence',
    title: 'Mode C Pending Bonus Shuttle (lazy k_pend=1 vs. HF eager k_pend=0)',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Uses lazy k_pend = 1 Pending Bonus Shuttle where fused 2-call Schedule III-A (1 + L_prime Call 1, L_prime Call 2) matches decoupled 3-call Schedule III-B in exact active rows (2*L_prime + 1) and attention pairs.',
    hfBehavior:
      'December: Lazy pending bonus, two calls in a complete single-draft round. November: Runs eager k_pend = 0 committing the bonus token immediately via a separate 1-token _encode_clean(bonus) call (3 calls/round, always materialized before next draft).',
    texCitation: 'arxiv.tex:934, 4750, 4773',
    hfCitation: 'modeling_nemotron_labs_sigma.py:914-922',
    uiBadge: 'III-A (k_pend=1) vs. HF EAGER (k_pend=0)',
    impact:
      'Directly toggled in View 6 to contrast lazy Pending Bonus Shuttle fusion against HF eager bonus materialization.',
  }),
  Object.freeze({
    id: 'S12',
    group: 'paper_vs_hf_divergence',
    title: 'Layer-N_L clean-row dead-compute pruning (Ops 4-10)',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Derived Paper-optimal consumer-reachability pruning skips Ops 4-10 on appended clean rows R at final layer N_L (94.59% on 3B / 96.15% on 8B dead dense FLOPs) while keeping Mode C III-A Pass-1 Row 0 strictly live.',
    hfBehavior:
      'Eager _encode_clean() executes all N_L layers through full attention, SwiGLU FFN, and terminal encoder.norm on appended clean rows and then discards the hidden output.',
    texCitation: 'Audit §5.2 (consumer-reachability derivation)',
    hfCitation: 'modeling_nemotron_labs_sigma.py:416-434, 681, 776-782',
    uiBadge: 'PAPER PRUNED vs. HF EAGER',
    impact:
      'Verified by Live Zero-Out Ablation proving exact 0.000000 output delta at layer N_L on M4/M1 vs. immediate corruption at layer N_L - 1 or Mode C Row 0.',
  }),
  Object.freeze({
    id: 'S13',
    group: 'paper_vs_hf_divergence',
    title: 'Terminal MAP readout bypass & Mode C draft softmax @ E_tilde waste',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Runs single-branch conditional logits only (with Op-LogitPost) on terminal MAP argmax and Mode C draft, bypassing softmax, p @ E_tilde contraction, and unconditional U-branch evaluation.',
    hfBehavior:
      'December: Unguided final draft can skip expectation; generation still has a terminal readout. November: Eager _denoise_block() always computes and discards softmax @ E_tilde, and on terminal step i == steps with guidance_scale != 1.0 executes and discards an entire unconditional U-branch forward pass.',
    texCitation: 'arxiv.tex:504-530, 1433-1446',
    hfCitation: 'modeling_nemotron_labs_sigma.py:512, 515-530, 705-723, 873-884',
    uiBadge: 'MAP BYPASS SHUTTER vs. HF EAGER',
    impact:
      'Saves one full vocabulary contraction (and an entire U-branch pass under CFG) on every terminal block readout and Mode C draft.',
  }),
  Object.freeze({
    id: 'S14',
    group: 'paper_vs_hf_divergence',
    title: 'Packed M3 (1x prefix), fused M4 commit+denoise, and commit stride S < L_prime',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Uses packed M3 (1x clean prefix conservation for CFG), fused M4 piggybacking clean KV append onto the next noisy block, and arbitrary commit stride S <= L_prime with sacrificial lookahead.',
    hfBehavior:
      'Executes sequential 2-pass CFG, runs a separate _encode_clean() call after each block, and fixes commit stride to full block length S = L_prime.',
    texCitation: 'arxiv.tex:504, 569, 1430, 1449, 3054',
    hfCitation: 'modeling_nemotron_labs_sigma.py:501-531, 776-782',
    uiBadge: 'PACKED M3/M4 & STRIDE vs. HF SEQUENTIAL',
    impact:
      'Controls whether prefix attention is shared once per CFG step (doubling T_cross) and whether sacrificial lookahead stride S < L_prime is active.',
  }),
  Object.freeze({
    id: 'S15',
    group: 'paper_vs_hf_divergence',
    title: 'Mode C drafter parameterization (Paper Q,V LoRA + W_out,2^draft vs. HF zero-LoRA)',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Adds a trained Pass-1-only Q,V LoRA adapter (rank r = 128) plus dedicated draft readout head W_out,2^draft (440.14M params on 3B / 594.80M on 8B; disabled on Pass-2 verify and Row 0).',
    hfBehavior:
      'Ships acceptance-tuned distill-spec-* checkpoints with zero LoRA adapters and no separate draft head, reusing diffusion_head directly with a hard batch_size == 1 guard.',
    texCitation: 'arxiv.tex:4757',
    hfCitation: 'modeling_nemotron_labs_sigma.py:826-827; distill-spec-* safetensors headers',
    uiBadge: 'PAPER Q,V LORA + HEAD vs. HF ZERO-LORA',
    impact:
      'Toggled directly in Mode C to contrast exact AR-preserving Draft-Modifier LoRA against HF zero-LoRA acceptance-tuned checkpoints.',
  }),
  Object.freeze({
    id: 'S16',
    group: 'paper_vs_hf_divergence',
    title: 'Mode D Variational ELBO (Paper-only single-block M5 NELBO)',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Defines full single-block M5 3-term FP64 conditional variational NELBO over K_diff = 128 stratified interior draws plus K_rec = 8 minimum-noise t = 0 draws at finite learned gamma_0.',
    hfBehavior:
      'Completely absent from shipped HF code: forward() raises NotImplementedError and no generate_ar() or ELBO scoring method is implemented.',
    texCitation: 'arxiv.tex App. D:1742-1900',
    hfCitation: 'modeling_nemotron_labs_sigma.py:557-560',
    uiBadge: 'PAPER-ONLY (ABSENT IN HF)',
    impact:
      'Permanently badged PAPER-ONLY in View 7 so users know Mode D NELBO is implemented cleanly from App. D equations rather than HF runtime code.',
  }),

  // --------------------------------------------------------------------------
  // §8.3 Seven Independently Discovered HF Release Packaging Bugs (`S17–S23`)
  // --------------------------------------------------------------------------
  Object.freeze({
    id: 'S17',
    group: 'hf_release_bug',
    title: 'HF Bug A (Critical): Base/instruct config.json omits schedule_parameterization',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Trained MS-SUSReg 3B and 8B checkpoints use projected_bernstein (P_B = 32) with learned endpoints [-5.4150, 4.8549] (3B) and [-5.0565, 4.9070] (8B).',
    hfBehavior:
      'December: Native DMD sampling bounds [-3,6] are independent of Bug A and learned endpoints. November: All 4 base/instruct repos ship Bernstein tensors on disk yet omit schedule_parameterization in config.json; AutoModel.from_pretrained falls back to legacy, silently drops trained gamma_bounds.endpoint_values, and samples with hardcoded [-3.0, 6.0].',
    texCitation: 'arxiv.tex:1613-1616; provenance.json',
    hfCitation: 'configuration_nemotron_labs_sigma.py:81; modeling:382-389; 4 base/instruct config.json',
    uiBadge: 'HF BUG A · CRITICAL',
    impact:
      'Inflates minimum endpoint noise sigma_0 from 0.0666/0.0795 up to 0.2178 unless schedule_parameterization is patched to projected_bernstein.',
  }),
  Object.freeze({
    id: 'S18',
    group: 'hf_release_bug',
    title: 'HF Bug B (Critical): phased_dmd generate() leaks edm_sigma and score_temp=0.75',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Phased DMD distilled checkpoints require uniform log_snr grid (G2) and unit score temperature score_temp = 1.0.',
    hfBehavior:
      'December: Native DMD enforces NFE and defaults to fresh_x0 with unit temperature; grid defaults to log-SNR. November: generate() overrides steps, sampler="fresh_x0", and block_length=32 for native_family == "phased_dmd", but forgets to override time_schedule="edm_sigma" and score_temp=0.75.',
    texCitation: 'arxiv.tex:3521-3591; generation_config.json',
    hfCitation: 'modeling_nemotron_labs_sigma.py:573-575, 625-639, 734-758',
    uiBadge: 'HF BUG B · CRITICAL',
    impact:
      'Causes official README quickstart invocations on distill-*-nfe{2,4,8,16} to silently violate their documented log_snr + score_temp=1.0 contract.',
  }),
  Object.freeze({
    id: 'S19',
    group: 'hf_release_bug',
    title: 'HF Bug C (High): skip_special_tokens=True breaks stop_strings=["<|im_end|>"]',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Instruct ChatML sequences terminate cleanly on special stop token <|im_end|> (token ID 11).',
    hfBehavior:
      'Both generate() and generate_speculative() decode with skip_special_tokens=True before checking stop_strings, stripping <|im_end|> (marked special: true) before matching.',
    texCitation: 'tokenizer_config.json; special_tokens_map.json',
    hfCitation: 'modeling_nemotron_labs_sigma.py:766-771, 926-931',
    uiBadge: 'HF BUG C · HIGH',
    impact:
      'Prevents stop_strings=["<|im_end|>"] from ever terminating generation on 3B-instruct and 8B-instruct unless EOS token ID stopping is used or decoding is patched.',
  }),
  Object.freeze({
    id: 'S20',
    group: 'hf_release_bug',
    title: 'HF Bug D (Medium): distill-spec-* leaves replaid_selfcond=true despite self_conditioning="off"',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Two-phase SpecDec distilled checkpoints disable self-conditioning (I_fb = 0) per Appendix H.4.',
    hfBehavior:
      'distill-spec-3B and distill-spec-8B set replaid_selfcond: true in config.json and ship replaid_selfcond_linear.weight despite generation_config.json specifying self_conditioning: "off".',
    texCitation: 'arxiv.tex App. H.4:4909, 4966',
    hfCitation: 'distill-spec-* config.json & generation_config.json; modeling:475, 872',
    uiBadge: 'HF BUG D · MEDIUM',
    impact:
      'Harmless inside generate_speculative() (which zeroes feedback), but silently injects unintended self-conditioning if generate() is called on distill-spec-*.',
  }),
  Object.freeze({
    id: 'S21',
    group: 'hf_release_bug',
    title: 'HF Bug E & On-Disk Dtype Split: 3 F32 + 3 BF16 aux shards & README .to(bfloat16) cast',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Appendix C states MS-SUSReg stores all continuous auxiliary parameters (E, schedule, endpoints, A_z, A_c, A_t) in FP32.',
    hfBehavior:
      'All 42/42 safetensors shards store only 3 aux tensors (E, increment_values, endpoint_values = 2,097,186 params) in F32 while storing A_z, A_c, A_t in BF16 (upcast at Layer-0 forward); both AutoModel.from_pretrained(..., dtype="auto") (via config.json "torch_dtype": "bfloat16") and the README quickstart .to(torch.bfloat16) cast downcast those 3 F32 tensors to BF16 before runtime upcast.',
    texCitation: 'arxiv.tex App. C:1495',
    hfCitation: '42/42 safetensors headers; config.json ("torch_dtype": "bfloat16"); modeling:473, 477, 481; README.md',
    uiBadge: 'HF BUG E · DTYPE SPLIT',
    impact:
      'Reconciled explicitly in the Multi-Precision Stratigraphy Matrix; warns callers against whole-module BF16 casts that truncate FP32 sphere anchors and schedule endpoints.',
  }),
  Object.freeze({
    id: 'S22',
    group: 'hf_release_bug',
    title: '2VD base/instruct ar_head stripping & HF Bug F instruct EOS token ID mismatch',
    tag: 'IMPL-SPECIFIC',
    paperBehavior:
      'Unified dual-stream Sigma supports both Stream-1 AR (ar_head) and Stream-2 diffusion (diffusion_head), with instruct EOS = <|im_end|> (ID 11).',
    hfBehavior:
      'All 4 base/instruct repos strip ar_head.weight (2VD: 3.83B/8.49B, include_ar_head: false, ignoring ar_head.* at load) whereas all 10 distilled repos ship 3VD (4.24B/9.03B); instruct config.json retains eos_token_id = 2 vs. 11 in generation_config.json (Bug F).',
    texCitation: 'arxiv.tex:1478, 1482',
    hfCitation: '42/42 safetensors headers; config.json; generation_config.json; modeling:373',
    uiBadge: '2VD vs. 3VD & HF BUG F',
    impact:
      'Explains the exact 1-matrix size gap between base/instruct (2VD) and distilled (3VD) checkpoints and documents why Mode B/C require a 3VD checkpoint.',
  }),
  Object.freeze({
    id: 'S23',
    group: 'hf_release_bug',
    title: 'HF Bug G (Ecosystem): transformers >= 5 breaks rope_scaling / llama_4_scaling_beta',
    tag: 'SECONDARY',
    paperBehavior:
      'Requires valid DeepSeek-V3 YaRN rotary frequencies and finite Llama-4 query temperature scaling across all context positions.',
    hfBehavior:
      'December: Source includes rotary initialization repair; compatibility depends on device, loader and Transformers release. November: Under transformers 5.x (e.g., 5.23.0), rope_scaling / llama_4_scaling_beta compatibility breaks and emits non-finite / not-a-number activations; shipped trust_remote_code requires transformers >= 4.55 and < 5. Both revisions allocate torch.float64 schedule/latent tensors (gamma_bounds, gamma_grid, z) directly on input_ids.device, raising TypeError on Apple Silicon mps.',
    texCitation: 'Not applicable (serving ecosystem dependency)',
    hfCitation: 'configuration_nemotron_labs_sigma.py:8-11, 78-80; modeling_nemotron_labs_sigma.py:449, 884, 914; donvito/notebooks PR #77',
    uiBadge: 'SECONDARY · BUG G CAVEAT',
    impact:
      'Documented strictly as a secondary serving caveat in the Research Drawer ledger without treating third-party notebooks as canonical spec.',
  }),

  // --------------------------------------------------------------------------
  // §8.4 Open Unspecified Switches & Internal Paper Errata (`S24–S30`)
  // --------------------------------------------------------------------------
  Object.freeze({
    id: 'S24',
    group: 'open_switch_errata',
    title: 'Persistent KV storage byte width b_hist (unspecified in TeX)',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Reports persistent O(T) KV cache architecture without locking a single mandatory KV quantization byte width.',
    hfBehavior:
      'Defaults to BF16 (2 B/elem) persistent KV cache in PyTorch eager inference while FP8 (1 B) and FP32 (4 B) serving configurations remain valid.',
    texCitation: 'arxiv.tex (b_hist unspecified)',
    hfCitation: 'modeling_nemotron_labs_sigma.py (dtype-inherited DynamicCache)',
    uiBadge: 'OPEN SWITCH · C-5 (b_hist)',
    impact:
      'View 6 parameterizes KV-to-latent byte ratios explicitly across b_hist in {1, 2, 4} B (default 2 B) beside exact element ratios 3,328x / 4,352x.',
  }),
  Object.freeze({
    id: 'S25',
    group: 'open_switch_errata',
    title: 'Mode D self-conditioning pass multiplier kappa_fb in {1, 2}',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Section 3 validation prose enables self-conditioning (kappa_fb = 2 passes per draw), whereas Appendix D NELBO pseudocode omits the e_sc conditioning pass (kappa_fb = 1).',
    hfBehavior:
      'Mode D variational ELBO is absent from shipped HF code (S16), leaving kappa_fb open.',
    texCitation: 'arxiv.tex:269 vs. App. D:1830-1839',
    hfCitation: 'Absent in modeling_nemotron_labs_sigma.py',
    uiBadge: 'OPEN SWITCH · C-3 (kappa_fb)',
    impact:
      'Locked decision C-3 defaults Mode D to kappa_fb = 2 (264 p @ E_tilde contractions / 272 passes) with a 1-click toggle to kappa_fb = 1 (128 contractions / 136 passes).',
  }),
  Object.freeze({
    id: 'S26',
    group: 'open_switch_errata',
    title: 'Mode A-prime Phased DMD checkpoint self-conditioning flag I_fb in {0, 1}',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Splits Phased DMD self-conditioning across checkpoint families: Appendix F multi-step Sigma-distill uses I_fb = 1, whereas Appendix H.4 2-phase SpecDec uses I_fb = 0.',
    hfBehavior:
      'generation_config.json sets self_conditioning="on" on distill-*-nfe{2,4,8,16} and "off" on distill-spec-* (though Bug D leaves replaid_selfcond=true in config.json).',
    texCitation: 'arxiv.tex App. F:3584, 3925 vs. App. H.4:4909, 4966',
    hfCitation: '10 distilled generation_config.json files',
    uiBadge: 'OPEN SWITCH · I_fb IN {0, 1}',
    impact:
      'Matched to checkpoint preset (1 for multi-step DMD, 0 for 2-phase SpecDec) and explicitly badged on Mode A-prime controls.',
  }),
  Object.freeze({
    id: 'S27',
    group: 'open_switch_errata',
    title: 'SGLang Mode C serving schedule parity (III-A 2-call vs. III-B 3-call)',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Reports 3.0-3.5 AR decode steps per speculative round without specifying whether SGLang fuses the pending bonus row into Call 1 (III-A) or keeps 3 calls (III-B).',
    hfBehavior:
      'December: Lazy fused scheduling does not imply paper LoRA or paper generation. November: HF eager generate_speculative() uses 3 calls with k_pend = 0; no upstream SGLang Sigma PR exists.',
    texCitation: 'arxiv.tex:934, 4750, 4789',
    hfCitation: 'No upstream SGLang PR; modeling:825-935',
    uiBadge: 'OPEN SWITCH · III-A = III-B',
    impact:
      'View 6 provides an interactive III-A <-> III-B parity toggle proving exact work equivalence: 2*L_prime + 1 active rows and identical attention pair totals.',
  }),
  Object.freeze({
    id: 'S28',
    group: 'open_switch_errata',
    title: 'MS-SUSReg generative-evaluation auxiliary weight cast ambiguity (FP32 vs. BF16)',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Internal TeX tension between App. C (FP32 aux weights), line 2792 ("BF16 weights" at generative eval), and line 4768 ("FP32 diffusion params").',
    hfBehavior:
      'Controlled entirely by caller module dtype casting in HF PyTorch (where README .to(torch.bfloat16) downcasts the 3 on-disk F32 aux tensors).',
    texCitation: 'arxiv.tex:1495, 2792, 4768',
    hfCitation: 'README.md; 42/42 safetensors headers',
    uiBadge: 'UNRESOLVED · STRATIGRAPHY',
    impact:
      'Logged honestly in the Multi-Precision Stratigraphy Matrix; zero fabricated BF16 trajectory-divergence claims are permitted.',
  }),
  Object.freeze({
    id: 'S29',
    group: 'open_switch_errata',
    title: '< 1e-6 U-repair mean direction & post-hoc 0.9 never-stabilized rank fallback',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Neither arithmetic vs. spherical mean direction for < 1e-6 embedding repair (line 4268) nor rank handling for slots whose final probability stays below 0.9 (line 3439) is specified.',
    hfBehavior:
      'Neither training-time embedding repair nor post-hoc stabilization ranking appears in HF inference code.',
    texCitation: 'arxiv.tex:3439, 4268',
    hfCitation: 'Not implemented in modeling_nemotron_labs_sigma.py',
    uiBadge: 'OPEN SWITCH · C-5 & GUARD #1',
    impact:
      'A-64 defaults to normalized arithmetic mean with a spherical-mean toggle (C-5), and View 4 marks non-qualifying slots with an explicit NEVER >= 0.9 badge.',
  }),
  Object.freeze({
    id: 'S30',
    group: 'open_switch_errata',
    title: 'Internal arxiv.tex errata & Appendix C (line 1495) vs. Section 5.1 mis-citation',
    tag: 'UNRESOLVED-DISCREPANCY',
    paperBehavior:
      'Multi-precision stratigraphy resides in Appendix C (line 1495), not Section 5.1 (ODE Sampler, lines 863-885); TeX also contains minor notation typos at lines 3522 (t_{n-1} vs. t_{n+1}), 3590 (omitted e_SC), 3608 (e_eta vs. x_eta), 3911 (gamma_r/gamma_t vs. gamma_s), and 2263 ("3B" in an 8B caption).',
    hfBehavior:
      'HF modeling.py implements algebraically consistent indexing and variable naming rather than the TeX typographical slips.',
    texCitation: 'arxiv.tex:863-885, 1495, 2263, 3522, 3590, 3608, 3911',
    hfCitation: 'modeling_nemotron_labs_sigma.py (verified clean indexing)',
    uiBadge: 'PAPER ERRATA · AUDIT LOG',
    impact:
      'Prevents mis-citing Section 5.1 for precision stratigraphy and keeps every implementation aligned with algebraically verified equations.',
  }),
]);

// ============================================================================
// PRE-INDEXED LOOKUP MAPS & FROZEN COUNTS
// ============================================================================

const LEDGER_BY_ID: ReadonlyMap<SigmaLedgerId, SigmaLedgerEntry> = new Map(
  SIGMA_LEDGER_ENTRIES.map((entry) => [entry.id, entry] as const),
);

const LEDGER_BY_GROUP: Readonly<Record<SigmaLedgerGroup, readonly SigmaLedgerEntry[]>> =
  Object.freeze({
    resolved_unspecified: Object.freeze(
      SIGMA_LEDGER_ENTRIES.filter((entry) => entry.group === 'resolved_unspecified'),
    ),
    paper_vs_hf_divergence: Object.freeze(
      SIGMA_LEDGER_ENTRIES.filter((entry) => entry.group === 'paper_vs_hf_divergence'),
    ),
    hf_release_bug: Object.freeze(
      SIGMA_LEDGER_ENTRIES.filter((entry) => entry.group === 'hf_release_bug'),
    ),
    open_switch_errata: Object.freeze(
      SIGMA_LEDGER_ENTRIES.filter((entry) => entry.group === 'open_switch_errata'),
    ),
  });

export interface SigmaLedgerCounts {
  readonly resolved_unspecified: number;
  readonly paper_vs_hf_divergence: number;
  readonly hf_release_bug: number;
  readonly open_switch_errata: number;
  readonly total: number;
}

export const SIGMA_LEDGER_COUNTS: SigmaLedgerCounts = Object.freeze({
  resolved_unspecified: LEDGER_BY_GROUP.resolved_unspecified.length,
  paper_vs_hf_divergence: LEDGER_BY_GROUP.paper_vs_hf_divergence.length,
  hf_release_bug: LEDGER_BY_GROUP.hf_release_bug.length,
  open_switch_errata: LEDGER_BY_GROUP.open_switch_errata.length,
  total: SIGMA_LEDGER_ENTRIES.length,
});

// ============================================================================
// QUERY HELPERS
// ============================================================================

export function getSigmaLedgerByGroup(
  group: SigmaLedgerGroup,
): readonly SigmaLedgerEntry[] {
  return LEDGER_BY_GROUP[group];
}

export function getSigmaLedgerEntry(id: SigmaLedgerId): SigmaLedgerEntry {
  const entry = LEDGER_BY_ID.get(id);
  if (!entry) {
    throw new RangeError(`Unknown Sigma ledger entry ID: ${String(id)}`);
  }
  return entry;
}

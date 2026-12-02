/**
 * Headless Barrel for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/index.ts`)
 *
 * Pure headless TypeScript entry point re-exporting all `SIGMA1` core math / 5-mode
 * execution modules and `SIGMA2` micro-fixtures, architectural readouts, and stateful
 * session controller modules:
 *   - Shared contracts & 9-axis execution coordinates (`types`)
 *   - Production 3B/8B & `FullDepth-Narrow` C1/C2 specs, 14-checkpoint inventory,
 *     dual-scale disclosure & 256-token miniature vocabulary (`spec`)
 *   - `S1–S30` discrepancy, Paper-vs.-HF divergence & release-bug ledger (`ledger`)
 *   - Deterministic SplitMix32 / Xoshiro128** PRNG (`prng`)
 *   - Co-resident C1/C2 miniature weight builder & pure-TS SHA-256 (`parameters`)
 *   - `FP64` De Casteljau `P_B = 32` & legacy 1024-MLP schedules, `G1`/`G2`/`G3` grids,
 *     cancellation-safe `U1`/`U2`/`U3` samplers & Mode-D exclusive `SNR'(t)` (`schedule`)
 *   - Exact IEEE-754 `bfloat16`, DeepSeek-V3 YaRN RoPE (`S6`), Llama-4 Q-scaling &
 *     `p = 257` phase-snap probe (`rope`)
 *   - Dual-stream masks (`M1–M5`, `M3_alt`, `M_III_A`), GQA attention & Layer-`N_L` pruning (`attention`)
 *   - Non-collapsible `d -> V -> d_e` readout, default-ON `Op-LogitPost`, `A-10` online
 *     tiling (`<= 1 ULP`), `A-11` nonlinearity curve & `A-12` tail closure (`readout`)
 *   - 16D -> 3D `FP64` orthonormal `Q_3`, Reachable Affine Steering Cone, 2D `(w, tau)`
 *     Gram inversion with Guard #5 rank gate (`2 | 1 | 0`) & `A-17` truth table (`steering`)
 *   - Unified 26L/34L backbone, Layer-0 weir, resumable `4L` chunks, Live Layer-`N_L`
 *     Zero-Out hook, persistent `B = 1` KV slab, `A-06` dual-path drag, Modes A / A' / B
 *     & post-hoc `0.9` stabilization (`forward`)
 *   - Mode C self-speculative decoding (`III-A === III-B` vs. HF eager, Pass-1 Q/V LoRA,
 *     `+a / (L' - a)` verification & `A-54` mismatch scissor) (`modeC`)
 *   - Mode D Paper-only `FP64` single-block `M5` 3-term NELBO, cooperative `4L` runner,
 *     `requestGenId` cancellation, replicate SE & `A-59` ranker (`modeD`)
 *   - 4 separated micro-fixtures: quarantined `A-77` analytic coupled-factor posterior,
 *     `A-62` GB200-TC `BF16` tie-flip, `N1–N11` 4-category cliff oscilloscope, `A-64`
 *     dual `0.0` vs. `1e-8` `U`-repair, `A-68` high-`d_e` tangent-retracted packing,
 *     and `A-10` `V = 1,920` (`30 x 64`) online tiling diagnostic (`fixtures`)
 *   - Spec-scale 3B/8B formula engine, strictly linear 5-mode rooflines to `T = 65,536`,
 *     read-only `A-69` / `A-71` training cards & isolated `A-44` masked reference (`archReadouts`)
 *   - Stateful headless `SigmaSession`, bounded `<= 3` CoW CRN branching, mid-session
 *     immutability guards, 6 Crimson Fault Lab boundary breakers + Healthy Oracle,
 *     6-way `assertSpecInvariants()` & exact `<= 12 MiB` RAM auditor (`session`)
 *   - Headless `A-76` 5-Act, 20-Beat Guided Tour contracts, isolated session controller,
 *     and 20-beat walkthrough verification runner (`story/{types,guidedTour,walkthrough}`)
 *
 * Strictly zero DOM, WebGL, Node built-ins, ambient RNG, or sibling-app imports.
 */

export * from './types';
export * from './spec';
export { SIGMA_LAYER_NL_OPERATORS, buildSigmaA17RowContracts } from './spec';
export * from './ledger';
export * from './prng';
export * from './parameters';
export * from './schedule';
export * from './rope';
export * from './attention';
export * from './readout';
export * from './steering';
export * from './forward';
export * from './modeC';
export * from './modeD';
export * from './fixtures';
export * from './archReadouts';
export * from './session';
export * from './story/types';
export * from './story/guidedTour';
export {
  auditAllSigmaTourCopy,
  auditSigmaTourBeatStrings,
  runSigmaWalkthroughVerification,
} from './story/walkthrough';

/**
 * VP Noise Schedules (`P_B = 32` De Casteljau & Variant A Legacy MLP), Time Grids (`G1`/`G2`/`G3`),
 * Cancellation-Safe `FP64` Samplers (`U1`/`U2`/`U3`), Dual Sign-Flip Thresholds, `L_prior` / `Delta_var`,
 * Mode-D Exclusive `SNR'(t)`, and 64D Sinusoidal Log-NSR Features (`src/sigma/schedule.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§4.2, §4.5, §6.2, §7.2, §8.1–§8.2).
 *
 * Binding numerical invariants:
 *   - Direct `sigma(gamma) = sqrt(sigmoid(gamma))` in `FP64` (NEVER `sqrt(1 - alpha^2)`!).
 *   - `P_B = 32` Bernstein schedule evaluated strictly via `FP64` De Casteljau (`<= 2.22e-16` err),
 *     with exact derivative `d(gamma_tilde)/dt = P_B * (b_1 - b_0)`.
 *   - `G2_uniform_gamma` and `G3_edm_sigma` are strictly shape-independent of `bernsteinIncrements`.
 *   - `SNR'(t) = -dGammaDt * exp(-gamma) < 0` is enforced Mode-D exclusive via `computeModeDSnrPrimeFp64`.
 *   - Zero `Math.random()`, zero DOM/WebGL/Node built-ins.
 *
 * 100% clean-room original TypeScript.
 */

import type {
  SigmaDmdVariant,
  SigmaLegacyMlpWeights,
  SigmaMode,
  SigmaPrng,
  SigmaSamplerKind,
  SigmaSamplerStepResult,
  SigmaScheduleEval,
  SigmaScheduleKind,
  SigmaSignFlipStatus,
  SigmaTimeGridKind,
} from './types';

// ============================================================================
// CONSTANTS & CACHED SINUSOIDAL FREQUENCY TABLE
// ============================================================================

/** Canonical latent sphere dimension `d_e = 16`. */
export const SIGMA_SCHEDULE_DEFAULT_LATENT_DIM = 16 as const;

/** Canonical EDM discretization exponent `rho = 7` (`arxiv.tex:2762-2770`). */
export const SIGMA_DEFAULT_EDM_RHO = 7 as const;

/** Canonical log-spaced sinusoidal frequency count `m_f = 32` (`d_sin = 64`). */
export const SIGMA_DEFAULT_SINUSOIDAL_FREQ_COUNT = 32 as const;

/** Taylor switch threshold for cancellation-safe `Delta_var(gamma_1)` (`u = sigmoid(-gamma_1) < 1e-4`). */
const DELTA_VAR_TAYLOR_U_THRESHOLD = 1e-4;

/** Precomputed `omega_k = exp(linspace(-5, 5, 32))` in `FP32` matching `modeling:358–361`. */
const CACHED_SINUSOIDAL_FREQS_32_FP32: Float32Array = buildSinusoidalFrequenciesFp32(
  SIGMA_DEFAULT_SINUSOIDAL_FREQ_COUNT,
);

/**
 * Builds `omega_k = exp(linspace(-5, 5, mFreq))` in `FP64`.
 */
export function buildSinusoidalFrequenciesFp64(
  mFreq: number = SIGMA_DEFAULT_SINUSOIDAL_FREQ_COUNT,
): Float64Array {
  if (!Number.isInteger(mFreq) || mFreq < 1) {
    throw new RangeError(`Invalid sinusoidal frequency count ${String(mFreq)}: expected integer >= 1.`);
  }
  const freqs = new Float64Array(mFreq);
  if (mFreq === 1) {
    freqs[0] = Math.exp(-5.0);
    return freqs;
  }
  const denom = mFreq - 1;
  for (let k = 0; k < mFreq; k++) {
    const exponent = -5.0 + (10.0 * k) / denom;
    freqs[k] = Math.exp(exponent);
  }
  return freqs;
}

/**
 * Builds `omega_k = torch.linspace(-5.0, 5.0, mFreq, dtype=torch.float32).exp()` in `FP32`
 * (`modeling_nemotron_labs_sigma.py:358–361`).
 */
export function buildSinusoidalFrequenciesFp32(
  mFreq: number = SIGMA_DEFAULT_SINUSOIDAL_FREQ_COUNT,
): Float32Array {
  if (!Number.isInteger(mFreq) || mFreq < 1) {
    throw new RangeError(`Invalid sinusoidal frequency count ${String(mFreq)}: expected integer >= 1.`);
  }
  const freqs = new Float32Array(mFreq);
  if (mFreq === 1) {
    freqs[0] = Math.fround(Math.exp(-5.0));
    return freqs;
  }
  const denom = mFreq - 1;
  for (let k = 0; k < mFreq; k++) {
    const exponent =
      k === 0 ? -5.0 : k === denom ? 5.0 : Math.fround(-5.0 + (10.0 * k) / denom);
    freqs[k] = Math.fround(Math.exp(exponent));
  }
  return freqs;
}

// ============================================================================
// EXPORTED SCHEDULE GRID & SAMPLER OPTION INTERFACES
// ============================================================================

export interface SigmaTimeGrid {
  readonly kind: SigmaTimeGridKind;
  readonly steps: number;
  readonly rho: number | null;
  /** Length `steps + 1`: descending `FP64` log-NSR points from `gamma_1` (index 0) to `gamma_0` (index `steps`). */
  readonly gammas: Float64Array;
  /** Length `steps + 1`: descending normalized reverse progress `1 - i / steps` in `[0, 1]`. */
  readonly times: Float64Array;
  /** True strictly for `G1_uniform_t`; strictly `false` for shape-independent `G2` and `G3`. */
  readonly dependsOnScheduleShape: boolean;
}

export interface SigmaPhasedDmdGrid {
  readonly variant: SigmaDmdVariant;
  /** Number of distillation phases `M >= 1` (`2 | 4 | 8 | 16`). */
  readonly numPhases: number;
  /** Exact forward pass count: `M` for `paper_alg3_M` vs. `M + 1` for `hf_generate_M_plus_1`. */
  readonly numPasses: number;
  /** Log-NSR levels evaluated by each forward pass (length `numPasses`). */
  readonly passGammas: Float64Array;
  /** Target re-noising log-NSR levels after passes `0 .. numPasses - 2` (length `numPasses - 1`). */
  readonly reNoiseTargets: Float64Array;
  /** Initial noise std: `sigma(gamma_1)` for Paper Alg. 3 vs. `1.0` (`randn`) for HF `generate()`. */
  readonly initNoiseScale: number;
  /** Final log-NSR level where denoising halts (`bar_gamma_{M-1}` for Paper Alg. 3; `gamma_0` for HF). */
  readonly haltsAtGamma: number;
}

export interface SigmaSamplerStepOptions {
  /** Score temperature `tau in (0, 1]` (default `1.0`). */
  readonly tau?: number;
  /**
   * When `true`, `eTarget` already incorporates score temperature `tau` (e.g. output of
   * `computeAffineSteering`), so `tau` is NOT applied a second time to the linear update
   * while `signFlip` still reports the exact threshold status for `tau`. Default `false`.
   */
  readonly tauAlreadyApplied?: boolean;
  /** Latent dimension per token slot (default `16`). */
  readonly latentDim?: number;
  /** Optional explicit Gaussian noise buffer `eps ~ N(0, I)` (ideal for CRN & parity tests). */
  readonly noise?: Float64Array | Float32Array;
  /** Optional deterministic seeded PRNG used when `noise` is omitted on stochastic samplers. */
  readonly prng?: SigmaPrng;
}

// ============================================================================
// FUNDAMENTAL FP64 VP SCHEDULE PRIMITIVES
// ============================================================================

/**
 * Overflow-safe `FP64` logistic sigmoid `1 / (1 + exp(-x))`.
 */
export function sigmoidFp64(x: number): number {
  if (!Number.isFinite(x)) {
    if (Number.isNaN(x)) {
      throw new RangeError('sigmoidFp64 received NaN.');
    }
    return x > 0 ? 1.0 : 0.0;
  }
  if (x >= 0) {
    const expNeg = Math.exp(-x);
    return 1.0 / (1.0 + expNeg);
  }
  const expPos = Math.exp(x);
  return expPos / (1.0 + expPos);
}

/**
 * Signal variance `alpha(gamma)^2 = sigmoid(-gamma)` in `FP64`.
 */
export function alphaSqFromGammaFp64(gamma: number): number {
  return sigmoidFp64(-gamma);
}

/**
 * Direct noise variance `sigma(gamma)^2 = sigmoid(gamma)` in `FP64`
 * (NEVER `1 - alpha^2`, avoiding cancellation collapse at negative `gamma`).
 */
export function sigmaSqFromGammaFp64(gamma: number): number {
  return sigmoidFp64(gamma);
}

/**
 * Signal scale `alpha(gamma) = sqrt(sigmoid(-gamma))` in `FP64`.
 */
export function alphaFromGammaFp64(gamma: number): number {
  return Math.sqrt(sigmoidFp64(-gamma));
}

/**
 * Direct noise scale `sigma(gamma) = sqrt(sigmoid(gamma))` in `FP64`.
 * NEVER computed as `sqrt(1 - alpha^2)` (which collapses to exact `0.0` in FP32 at `gamma <= -16.635531`).
 */
export function sigmaFromGammaFp64(gamma: number): number {
  return Math.sqrt(sigmoidFp64(gamma));
}

/**
 * Signal-to-noise ratio `SNR(gamma) = exp(-gamma)` in `FP64`.
 */
export function snrFromGammaFp64(gamma: number): number {
  if (!Number.isFinite(gamma)) {
    throw new RangeError(`snrFromGammaFp64 requires finite gamma, got ${String(gamma)}.`);
  }
  return Math.exp(-gamma);
}

/**
 * Layer-0 input variance denominator `v_z = alpha^2 / d_e + sigma^2` (`S4`, Audit §4.2).
 */
export function computeZVarFp64(
  gamma: number,
  latentDim: number = SIGMA_SCHEDULE_DEFAULT_LATENT_DIM,
): number {
  if (!Number.isFinite(latentDim) || latentDim <= 0) {
    throw new RangeError(`Invalid latentDim ${String(latentDim)}: expected finite > 0.`);
  }
  return sigmoidFp64(-gamma) / latentDim + sigmoidFp64(gamma);
}

// ============================================================================
// INTERNAL VALIDATION & EVALUATION BUILDER
// ============================================================================

function validateGammaBounds(gammaBounds: readonly [number, number]): readonly [number, number] {
  const gamma0 = gammaBounds[0];
  const gamma1 = gammaBounds[1];
  if (!Number.isFinite(gamma0) || !Number.isFinite(gamma1)) {
    throw new RangeError(
      `Invalid gammaBounds [${String(gamma0)}, ${String(gamma1)}]: expected finite FP64 endpoints.`,
    );
  }
  if (gamma1 <= gamma0) {
    throw new RangeError(
      `Invalid gammaBounds [${gamma0}, ${gamma1}]: expected gamma_1 > gamma_0.`,
    );
  }
  return gammaBounds;
}

function validateNormalizedTime(t: number): number {
  if (!Number.isFinite(t) || t < 0.0 || t > 1.0) {
    throw new RangeError(`Invalid normalized time t=${String(t)}: expected finite value in [0, 1].`);
  }
  return t;
}

function finalizeScheduleEval(
  t: number,
  gammaTilde: number,
  dGammaTildeDt: number,
  gammaBounds: readonly [number, number],
  latentDim: number,
): SigmaScheduleEval {
  const gamma0 = gammaBounds[0];
  const gamma1 = gammaBounds[1];
  const span = gamma1 - gamma0;
  const gamma = gamma0 + span * gammaTilde;
  const dGammaDt = span * dGammaTildeDt;
  const alphaSq = sigmoidFp64(-gamma);
  const sigmaSq = sigmoidFp64(gamma);
  const alpha = Math.sqrt(alphaSq);
  const sigma = Math.sqrt(sigmaSq);
  const snr = Math.exp(-gamma);
  const snrPrime = -dGammaDt * snr;
  const zVar = alphaSq / latentDim + sigmaSq;

  return Object.freeze({
    t,
    gammaTilde,
    dGammaTildeDt,
    gamma,
    dGammaDt,
    alpha,
    alphaSq,
    sigma,
    sigmaSq,
    snr,
    snrPrime,
    zVar,
  });
}

// ============================================================================
// VARIANT B (`projected_bernstein`, P_B = 32) — FP64 DE CASTELJAU
// ============================================================================

/**
 * Exact `FP64` De Casteljau evaluation of the monotonic Bernstein schedule (`P_B = increments.length`,
 * canonically `32`) over cumulative simplex control points `c_0 = 0, c_j = sum_{i=1..j} psi_i`.
 *
 * Achieves `<= 2.22e-16` value accuracy and exact analytical derivative `d(gamma_tilde)/dt = P_B * (b_1 - b_0)`
 * without binomial overflow or alternating monomial cancellation.
 */
export function evalBernsteinDeCasteljauFp64(
  t: number,
  increments: Float64Array | readonly number[],
  gammaBounds: readonly [number, number],
  latentDim: number = SIGMA_SCHEDULE_DEFAULT_LATENT_DIM,
): SigmaScheduleEval {
  validateNormalizedTime(t);
  validateGammaBounds(gammaBounds);
  if (!Number.isFinite(latentDim) || latentDim <= 0) {
    throw new RangeError(`Invalid latentDim ${String(latentDim)}: expected finite > 0.`);
  }

  const degree = increments.length;
  if (degree < 1) {
    throw new RangeError('evalBernsteinDeCasteljauFp64 requires at least 1 simplex increment.');
  }

  // Build cumulative control points c_0 = 0, c_j = sum_{i=1..j} psi_i in FP64.
  const b = new Float64Array(degree + 1);
  b[0] = 0.0;
  let running = 0.0;
  for (let i = 0; i < degree; i++) {
    const psi = increments[i];
    if (!Number.isFinite(psi) || psi < 0.0) {
      throw new RangeError(
        `Invalid Bernstein increment at index ${i} (${String(psi)}): expected finite >= 0.`,
      );
    }
    running += psi;
    b[i + 1] = running;
  }
  if (running <= 0.0) {
    throw new RangeError('Bernstein increments must sum to a strictly positive value.');
  }

  // Normalize cumulative control points onto [0, 1] so c_{P_B} === 1.0 exactly
  // (bit-exact no-op when simplex increments already sum to 1.0).
  if (running !== 1.0) {
    const invSum = 1.0 / running;
    for (let j = 1; j < degree; j++) {
      b[j] *= invSum;
    }
  }
  b[degree] = 1.0;

  // De Casteljau recursion down to level degree - 1 (leaving b0, b1).
  const oneMinusT = 1.0 - t;
  for (let r = 1; r < degree; r++) {
    const count = degree - r;
    for (let j = 0; j <= count; j++) {
      b[j] = oneMinusT * b[j] + t * b[j + 1];
    }
  }

  const b0 = b[0];
  const b1 = b[1];
  const gammaTilde = oneMinusT * b0 + t * b1;
  const dGammaTildeDt = degree * (b1 - b0);

  return finalizeScheduleEval(t, gammaTilde, dGammaTildeDt, gammaBounds, latentDim);
}

// ============================================================================
// VARIANT A (LEGACY MONOTONIC 1024-MLP SCHEDULE) — FP64 + ANALYTICAL DERIVATIVE
// ============================================================================

/** Canonical output scaling factor `0.01` applied to `softplus(W2)` in `NLCDNoiseSchedule`. */
export const SIGMA_LEGACY_MLP_OUTPUT_SCALE = 0.01 as const;

/** Overflow-safe `FP64` `softplus(x) = ln(1 + exp(x))`. */
function softplusFp64(x: number): number {
  if (x > 0.0) {
    return x + Math.log1p(Math.exp(-x));
  }
  return Math.log1p(Math.exp(x));
}

/** Overflow- and cancellation-safe `FP64` `sech^2(x) = (2 * exp(-|x|) / (1 + exp(-2|x|)))^2`. */
function sechSqFp64(x: number): number {
  const e = Math.exp(-Math.abs(x));
  const sech = (2.0 * e) / (1.0 + e * e);
  return sech * sech;
}

/**
 * Exact `FP64` evaluation of canonical Variant A Legacy `NLCDNoiseSchedule` 1024-MLP
 * (`modeling_nemotron_labs_sigma.py:291–314`, `SIGMA0_ARCHITECTURE_AUDIT.md` §4.5, §8.1 S8):
 *
 *   w1_j = softplus(W1_j),   w2_j = 0.01 * softplus(W2_j)
 *   g(x) = sum_{j=0}^{H-1} w2_j * tanh(w1_j * (x - 0.5) + b1_j)   (zero linear skip term)
 *   gamma_tilde(t) = (g(t) - g(0)) / (g(1) - g(0)) in [0, 1]
 *   d(gamma_tilde)/dt = g'(t) / (g(1) - g(0)),
 *     g'(t) = sum_{j=0}^{H-1} w2_j * w1_j * sech^2(w1_j * (t - 0.5) + b1_j).
 *
 * Sums non-negative per-unit differences `w2_j * (tanh(a_t) - tanh(a_0))` directly so
 * `gamma_tilde(0) === 0`, `gamma_tilde(1) === 1`, and cross-unit cancellation is avoided.
 */
export function evalLegacyMlpScheduleFp64(
  t: number,
  legacyMlp: SigmaLegacyMlpWeights,
  gammaBounds: readonly [number, number],
  latentDim: number = SIGMA_SCHEDULE_DEFAULT_LATENT_DIM,
): SigmaScheduleEval {
  validateNormalizedTime(t);
  validateGammaBounds(gammaBounds);
  if (!Number.isFinite(latentDim) || latentDim <= 0) {
    throw new RangeError(`Invalid latentDim ${String(latentDim)}: expected finite > 0.`);
  }

  const h = legacyMlp.hiddenDim;
  if (
    !Number.isInteger(h) ||
    h < 1 ||
    legacyMlp.w1.length !== h ||
    legacyMlp.b1.length !== h ||
    legacyMlp.w2.length !== h
  ) {
    throw new RangeError(
      `Invalid SigmaLegacyMlpWeights dimensions: hiddenDim=${String(h)}, w1=${legacyMlp.w1.length}, b1=${legacyMlp.b1.length}, w2=${legacyMlp.w2.length}.`,
    );
  }

  const xT = t - 0.5;
  let deltaT = 0.0;
  let delta1 = 0.0;
  let gPrimeT = 0.0;

  for (let j = 0; j < h; j++) {
    const rawW1 = legacyMlp.w1[j];
    const b1 = legacyMlp.b1[j];
    const rawW2 = legacyMlp.w2[j];
    if (!Number.isFinite(rawW1) || !Number.isFinite(b1) || !Number.isFinite(rawW2)) {
      throw new RangeError(`SigmaLegacyMlpWeights contains non-finite entry at index ${j}.`);
    }

    const w1 = softplusFp64(rawW1);
    const w2 = SIGMA_LEGACY_MLP_OUTPUT_SCALE * softplusFp64(rawW2);

    const a0 = -0.5 * w1 + b1;
    const aT = w1 * xT + b1;
    const a1 = 0.5 * w1 + b1;

    const th0 = Math.tanh(a0);
    const thT = Math.tanh(aT);
    const th1 = Math.tanh(a1);

    deltaT += w2 * (thT - th0);
    delta1 += w2 * (th1 - th0);
    gPrimeT += w2 * w1 * sechSqFp64(aT);
  }

  if (!Number.isFinite(delta1) || delta1 <= 0.0) {
    throw new RangeError(
      `Legacy MLP schedule is non-monotonic or degenerate (g(1) - g(0) = ${String(delta1)}).`,
    );
  }

  const gammaTilde = t === 0.0 ? 0.0 : t === 1.0 ? 1.0 : Math.min(1.0, Math.max(0.0, deltaT / delta1));
  const dGammaTildeDt = gPrimeT / delta1;

  return finalizeScheduleEval(t, gammaTilde, dGammaTildeDt, gammaBounds, latentDim);
}

/**
 * Dispatches schedule evaluation between Variant B (`projected_bernstein`) and Variant A (`legacy_mlp`).
 */
export function evalScheduleFp64(
  kind: SigmaScheduleKind,
  t: number,
  params: {
    readonly bernsteinIncrements?: Float64Array | readonly number[];
    readonly legacyMlp?: SigmaLegacyMlpWeights;
  },
  gammaBounds: readonly [number, number],
  latentDim: number = SIGMA_SCHEDULE_DEFAULT_LATENT_DIM,
): SigmaScheduleEval {
  if (kind === 'projected_bernstein') {
    if (!params.bernsteinIncrements) {
      throw new RangeError('projected_bernstein schedule requires bernsteinIncrements.');
    }
    return evalBernsteinDeCasteljauFp64(t, params.bernsteinIncrements, gammaBounds, latentDim);
  }
  if (!params.legacyMlp) {
    throw new RangeError('legacy_mlp schedule requires legacyMlp weights.');
  }
  return evalLegacyMlpScheduleFp64(t, params.legacyMlp, gammaBounds, latentDim);
}

// ============================================================================
// MODE-D EXCLUSIVE `SNR'(t)` GUARD
// ============================================================================

/**
 * Computes exact `FP64` `SNR'(t) = d(exp(-gamma(t)))/dt = -dGammaDt * exp(-gamma(t)) < 0`.
 *
 * Enforces strict Mode-D exclusivity (`SIGMA0_ARCHITECTURE_AUDIT.md` §1.1, §4.5, §6.2):
 * throws an Error whenever invoked from any mode other than `'D'`.
 */
export function computeModeDSnrPrimeFp64(
  evalResult: Pick<SigmaScheduleEval, 'gamma' | 'dGammaDt'>,
  callerMode: SigmaMode,
): number {
  if (callerMode !== 'D') {
    throw new Error(
      `SNR'(t) is strictly exclusive to Mode D (variational NELBO); forbidden callerMode "${callerMode}".`,
    );
  }
  if (!Number.isFinite(evalResult.gamma) || !Number.isFinite(evalResult.dGammaDt)) {
    throw new RangeError('computeModeDSnrPrimeFp64 requires finite gamma and dGammaDt.');
  }
  if (evalResult.dGammaDt <= 0.0) {
    throw new RangeError(
      `computeModeDSnrPrimeFp64 requires strictly positive dGammaDt, got ${evalResult.dGammaDt}.`,
    );
  }
  return -evalResult.dGammaDt * Math.exp(-evalResult.gamma);
}

// ============================================================================
// REVERSE-DIFFUSION TIME GRIDS (`G1`, `G2`, `G3`)
// ============================================================================

/**
 * Constructs a reverse-diffusion log-NSR grid of `steps + 1` points from `gamma_1` down to `gamma_0`.
 *
 * - `G1_uniform_t`: uniform `t_i = 1 - i / steps` mapped through `evalBernsteinDeCasteljauFp64`.
 * - `G2_uniform_gamma`: uniform `gamma_i = gamma_1 - (i / steps) * (gamma_1 - gamma_0)`.
 *   MUST NOT read or evaluate `increments` (shape-independent of `gamma_tilde_psi`).
 * - `G3_edm_sigma`: Karras EDM discretization with exponent `rho` (default `7`) on
 *   `sigma_tilde = exp(gamma / 2)`. MUST NOT read or evaluate `increments` (shape-independent!).
 */
export function buildTimeGrid(
  kind: SigmaTimeGridKind,
  steps: number,
  increments: Float64Array | readonly number[] | null | undefined,
  gammaBounds: readonly [number, number],
  rho: number = SIGMA_DEFAULT_EDM_RHO,
): SigmaTimeGrid {
  if (!Number.isInteger(steps) || steps < 1) {
    throw new RangeError(`Invalid time-grid step count ${String(steps)}: expected integer >= 1.`);
  }
  const [gamma0, gamma1] = validateGammaBounds(gammaBounds);

  const count = steps + 1;
  const gammas = new Float64Array(count);
  const times = new Float64Array(count);

  if (kind === 'G1_uniform_t') {
    if (!increments || increments.length < 1) {
      throw new RangeError('G1_uniform_t requires non-empty bernsteinIncrements.');
    }
    for (let i = 0; i <= steps; i++) {
      const t = i === 0 ? 1.0 : i === steps ? 0.0 : 1.0 - i / steps;
      times[i] = t;
      gammas[i] = evalBernsteinDeCasteljauFp64(t, increments, gammaBounds).gamma;
    }
    return Object.freeze({
      kind,
      steps,
      rho: null,
      gammas,
      times,
      dependsOnScheduleShape: true,
    });
  }

  if (kind === 'G2_uniform_gamma') {
    // Strictly ignores `increments`: shape-independent of `gamma_tilde_psi`.
    const span = gamma1 - gamma0;
    for (let i = 0; i <= steps; i++) {
      times[i] = i === 0 ? 1.0 : i === steps ? 0.0 : 1.0 - i / steps;
      gammas[i] = i === 0 ? gamma1 : i === steps ? gamma0 : gamma1 - (i / steps) * span;
    }
    return Object.freeze({
      kind,
      steps,
      rho: null,
      gammas,
      times,
      dependsOnScheduleShape: false,
    });
  }

  // `G3_edm_sigma`: Strictly ignores `increments` (shape-independent of `gamma_tilde_psi`).
  if (!Number.isFinite(rho) || rho <= 0.0) {
    throw new RangeError(`Invalid EDM exponent rho=${String(rho)}: expected finite > 0.`);
  }
  const invTwoRho = 1.0 / (2.0 * rho);
  const sMaxRoot = Math.exp(gamma1 * invTwoRho);
  const sMinRoot = Math.exp(gamma0 * invTwoRho);
  const twoRho = 2.0 * rho;

  for (let i = 0; i <= steps; i++) {
    const u = i / steps;
    times[i] = i === 0 ? 1.0 : i === steps ? 0.0 : 1.0 - u;
    if (i === 0) {
      gammas[i] = gamma1;
    } else if (i === steps) {
      gammas[i] = gamma0;
    } else {
      const sRoot = (1.0 - u) * sMaxRoot + u * sMinRoot;
      gammas[i] = twoRho * Math.log(sRoot);
    }
  }

  return Object.freeze({
    kind,
    steps,
    rho,
    gammas,
    times,
    dependsOnScheduleShape: false,
  });
}

/**
 * Builds the uniform log-NSR grid for Mode A' Phased DMD (`U3`), explicitly distinguishing:
 * - `paper_alg3_M` (Paper Alg. 3): exact `M` passes on `{bar_gamma_0 .. bar_gamma_{M-1}}`,
 *   initializing `z = sigma(gamma_1) * eps` and halting at `bar_gamma_{M-1}`.
 * - `hf_generate_M_plus_1` (HF `generate()`): `M + 1` passes on `{bar_gamma_0 .. bar_gamma_M = gamma_0}`,
 *   initializing unit-variance `randn` (`initNoiseScale = 1.0`) and halting at `gamma_0`.
 */
export function buildPhasedDmdGrid(
  numPhases: number,
  gammaBounds: readonly [number, number],
  variant: SigmaDmdVariant,
): SigmaPhasedDmdGrid {
  if (!Number.isInteger(numPhases) || numPhases < 1) {
    throw new RangeError(`Invalid Phased DMD phase count M=${String(numPhases)}: expected integer >= 1.`);
  }
  const [gamma0, gamma1] = validateGammaBounds(gammaBounds);
  const span = gamma1 - gamma0;

  const numPasses = variant === 'paper_alg3_M' ? numPhases : numPhases + 1;
  const passGammas = new Float64Array(numPasses);
  for (let j = 0; j < numPasses; j++) {
    if (j === 0) {
      passGammas[j] = gamma1;
    } else if (j === numPhases) {
      passGammas[j] = gamma0;
    } else {
      passGammas[j] = gamma1 - (j / numPhases) * span;
    }
  }

  const reNoiseTargets = new Float64Array(Math.max(0, numPasses - 1));
  for (let j = 0; j < reNoiseTargets.length; j++) {
    reNoiseTargets[j] = passGammas[j + 1];
  }

  const initNoiseScale =
    variant === 'paper_alg3_M' ? sigmaFromGammaFp64(gamma1) : 1.0;

  return Object.freeze({
    variant,
    numPhases,
    numPasses,
    passGammas,
    reNoiseTargets,
    initNoiseScale,
    haltsAtGamma: passGammas[numPasses - 1],
  });
}

// ============================================================================
// CANCELLATION-SAFE COEFFICIENTS (`kappa`, `eta`, `Delta_var`, `L_prior`)
// ============================================================================

/**
 * Cancellation-safe `U1` (DDPM) step fraction `kappa = 1 - exp(gamma_s - gamma_t) = -expm1(gamma_s - gamma_t)`.
 */
export function computeKappaFp64(gammaS: number, gammaT: number): number {
  if (!Number.isFinite(gammaS) || !Number.isFinite(gammaT)) {
    throw new RangeError('computeKappaFp64 requires finite gammaS and gammaT.');
  }
  const kappa = -Math.expm1(gammaS - gammaT);
  return kappa === 0.0 ? 0.0 : kappa;
}

/**
 * Cancellation-safe `U2` (DDIM) step fraction `eta = 1 - exp(0.5 * (gamma_s - gamma_t)) = -expm1(0.5 * (gamma_s - gamma_t))`.
 */
export function computeEtaFp64(gammaS: number, gammaT: number): number {
  if (!Number.isFinite(gammaS) || !Number.isFinite(gammaT)) {
    throw new RangeError('computeEtaFp64 requires finite gammaS and gammaT.');
  }
  const eta = -Math.expm1(0.5 * (gammaS - gammaT));
  return eta === 0.0 ? 0.0 : eta;
}

/**
 * Cancellation-safe `FP64` prior variance-mismatch term:
 *
 *   Delta_var(gamma_1) = sigma_1^2 - 1 - log(sigma_1^2) = -log(1 - u) - u >= 0,
 *
 * where `u = sigmoid(-gamma_1) = alpha_1^2`.
 * - For `u < 1e-4`: exact 5th-order Taylor `u^2/2 + u^3/3 + u^4/4 + u^5/5` (`< 3.3e-17` rel err).
 * - For `u >= 1e-4` and `gamma_1 >= 0`: `log1p(exp(-gamma_1)) - u`.
 * - For `gamma_1 < 0`: overflow-safe `-gamma_1 + log1p(exp(gamma_1)) - u` (equivalent to `-log(sigmoid(gamma_1)) - u`).
 *
 * Strictly non-negative across all finite `gamma_1`, preventing the verified FP32 negative-flip cliffs
 * at `gamma_1 = 7.843` / `7.866` and non-Sterbenz zero cliff at `7.971`.
 */
export function computeDeltaVarFp64(gamma1: number): number {
  if (!Number.isFinite(gamma1)) {
    throw new RangeError(`computeDeltaVarFp64 requires finite gamma1, got ${String(gamma1)}.`);
  }
  const u = sigmoidFp64(-gamma1);
  if (u < DELTA_VAR_TAYLOR_U_THRESHOLD) {
    const u2 = u * u;
    const u3 = u2 * u;
    const u4 = u2 * u2;
    const u5 = u4 * u;
    return u2 * 0.5 + u3 / 3.0 + u4 * 0.25 + u5 * 0.2;
  }
  if (gamma1 >= 0.0) {
    return Math.max(0.0, Math.log1p(Math.exp(-gamma1)) - u);
  }
  // Equivalent to `-Math.log(sigmoidFp64(gamma1)) - u` without exp/log underflow for very negative gamma1.
  const negLogSigmaSq = -gamma1 + Math.log1p(Math.exp(gamma1));
  return Math.max(0.0, negLogSigmaSq - u);
}

/**
 * Closed-form Mode D prior KL term in `FP64`:
 *
 *   L_prior = 0.5 * L_cand * (d_e * Delta_var(gamma_1) + alpha_1^2) >= 0.
 */
export function computePriorLossFp64(
  candidateLen: number,
  latentDim: number,
  gamma1: number,
): number {
  if (!Number.isFinite(candidateLen) || candidateLen < 0.0) {
    throw new RangeError(`Invalid candidateLen ${String(candidateLen)}: expected finite >= 0.`);
  }
  if (!Number.isFinite(latentDim) || latentDim <= 0.0) {
    throw new RangeError(`Invalid latentDim ${String(latentDim)}: expected finite > 0.`);
  }
  const deltaVar = computeDeltaVarFp64(gamma1);
  const alpha1Sq = sigmoidFp64(-gamma1);
  return 0.5 * candidateLen * (latentDim * deltaVar + alpha1Sq);
}

// ============================================================================
// EXACT DUAL SIGN-FLIP THRESHOLD CHECK & FP64 SAMPLER UPDATES (`U1`/`U2`/`U3`)
// ============================================================================

/**
 * Computes exact reverse-step coefficients and dual sign-flip threshold status (`Audit §4.5`):
 * - `U1_ddpm`: `c_z < 0` iff `tau < kappa = -expm1(gamma_s - gamma_t)`.
 * - `U2_ddim`: `c_z < 0` iff `tau < eta = -expm1(0.5 * (gamma_s - gamma_t))`.
 * - `U3_phased_dmd`: never flips (`c_z = 0`, `c_e = alpha_s`, `noiseStd = sigma_s`).
 */
export function checkSignFlip(
  sampler: SigmaSamplerKind,
  gammaS: number,
  gammaT: number,
  tau: number,
): SigmaSignFlipStatus {
  if (!Number.isFinite(gammaS) || !Number.isFinite(gammaT)) {
    throw new RangeError('checkSignFlip requires finite gammaS and gammaT.');
  }
  if (!Number.isFinite(tau) || tau <= 0.0) {
    throw new RangeError(`Invalid score temperature tau=${String(tau)}: expected finite > 0.`);
  }

  const deltaGamma = gammaS - gammaT;
  const alphaS = alphaFromGammaFp64(gammaS);
  const alphaT = alphaFromGammaFp64(gammaT);
  const sigmaS = sigmaFromGammaFp64(gammaS);

  if (sampler === 'U3_phased_dmd') {
    return Object.freeze({
      sampler,
      deltaGamma,
      scoreTemp: tau,
      thresholdTau: 1.0,
      coeffZ: 0.0,
      coeffE: alphaS,
      noiseStd: sigmaS,
      isSignFlipped: false,
    });
  }

  if (gammaS > gammaT) {
    throw new RangeError(
      `Reverse sampler ${sampler} requires gammaS <= gammaT (got gammaS=${gammaS}, gammaT=${gammaT}).`,
    );
  }

  if (sampler === 'U1_ddpm') {
    const kappa = computeKappaFp64(gammaS, gammaT);
    const ratio = kappa / tau;
    const coeffZ = (1.0 - ratio) * (alphaS / alphaT);
    const coeffE = ratio * alphaS;
    const noiseStd = sigmaS * Math.sqrt(Math.max(0.0, kappa));
    const isSignFlipped = kappa > 0.0 && tau < kappa;
    return Object.freeze({
      sampler,
      deltaGamma,
      scoreTemp: tau,
      thresholdTau: kappa,
      coeffZ,
      coeffE,
      noiseStd,
      isSignFlipped,
    });
  }

  // `U2_ddim`
  const eta = computeEtaFp64(gammaS, gammaT);
  const ratio = eta / tau;
  const coeffZ = (1.0 - ratio) * (alphaS / alphaT);
  const coeffE = ratio * alphaS;
  const isSignFlipped = eta > 0.0 && tau < eta;
  return Object.freeze({
    sampler,
    deltaGamma,
    scoreTemp: tau,
    thresholdTau: eta,
    coeffZ,
    coeffE,
    noiseStd: 0.0,
    isSignFlipped,
  });
}

function resolveLatentShape(length: number, latentDim: number): number {
  if (!Number.isInteger(latentDim) || latentDim < 1) {
    throw new RangeError(`Invalid latentDim ${String(latentDim)}: expected positive integer.`);
  }
  if (length < latentDim || length % latentDim !== 0) {
    throw new RangeError(
      `Latent buffer length ${length} must be a positive multiple of latentDim=${latentDim}.`,
    );
  }
  return length / latentDim;
}

function resolveNoiseBuffer(
  length: number,
  noiseStd: number,
  options: SigmaSamplerStepOptions | undefined,
  sampler: SigmaSamplerKind,
): Float64Array | Float32Array | null {
  if (noiseStd === 0.0) {
    return null;
  }
  if (options?.noise) {
    if (options.noise.length !== length) {
      throw new RangeError(
        `${sampler} noise buffer length ${options.noise.length} does not match state length ${length}.`,
      );
    }
    return options.noise;
  }
  if (options?.prng) {
    const buf = new Float64Array(length);
    options.prng.fillGaussianF64(buf, 1.0);
    return buf;
  }
  throw new Error(
    `${sampler} requires an explicit noise buffer or seeded SigmaPrng (zero ambient RNG permitted).`,
  );
}

/**
 * Exact `FP64` `U1` (DDPM / ancestral) reverse transition (`arxiv.tex:1443-1446, 2639-2648`):
 *
 *   z_s = (1 - kappa / tau) * (alpha_s / alpha_t) * z_t
 *       + (kappa / tau) * alpha_s * e_cfg
 *       + sigma_s * sqrt(kappa) * eps
 *
 * When `options.tauAlreadyApplied === true` (caller passes already-steered `e_hat(w, tau)`),
 * uses algebraically equivalent `(1 - kappa)*(alpha_s/alpha_t)*z_t + kappa*alpha_s*e_hat + sigma_s*sqrt(kappa)*eps`
 * so `tau` is never double-applied while `signFlip` reflects the true `tau`.
 */
export function stepU1DdpmFp64(
  zT: Float64Array | Float32Array,
  eTarget: Float64Array | Float32Array,
  gammaT: number,
  gammaS: number,
  options?: SigmaSamplerStepOptions,
): SigmaSamplerStepResult {
  if (zT.length !== eTarget.length) {
    throw new RangeError(
      `stepU1DdpmFp64 length mismatch: zT=${zT.length}, eTarget=${eTarget.length}.`,
    );
  }
  const latentDim = options?.latentDim ?? SIGMA_SCHEDULE_DEFAULT_LATENT_DIM;
  const seqLen = resolveLatentShape(zT.length, latentDim);
  const tau = options?.tau ?? 1.0;
  const signFlip = checkSignFlip('U1_ddpm', gammaS, gammaT, tau);

  const effectiveStatus = options?.tauAlreadyApplied
    ? checkSignFlip('U1_ddpm', gammaS, gammaT, 1.0)
    : signFlip;

  const eps = resolveNoiseBuffer(zT.length, signFlip.noiseStd, options, 'U1_ddpm');
  const zNext = new Float64Array(zT.length);
  const cZ = effectiveStatus.coeffZ;
  const cE = effectiveStatus.coeffE;
  const std = signFlip.noiseStd;

  if (eps !== null) {
    for (let i = 0; i < zT.length; i++) {
      zNext[i] = cZ * zT[i] + cE * eTarget[i] + std * eps[i];
    }
  } else {
    for (let i = 0; i < zT.length; i++) {
      zNext[i] = cZ * zT[i] + cE * eTarget[i];
    }
  }

  return Object.freeze({
    sampler: 'U1_ddpm',
    gammaT,
    gammaS,
    zNext,
    signFlip,
    seqLen,
    latentDim,
  });
}

/**
 * Exact `FP64` `U2` (DDIM / deterministic) reverse transition (`arxiv.tex:1439-1441, 2653-2656`):
 *
 *   z_s = (1 - eta / tau) * (alpha_s / alpha_t) * z_t + (eta / tau) * alpha_s * e_cfg
 *
 * When `options.tauAlreadyApplied === true` (caller passes already-steered `e_hat(w, tau)`),
 * uses algebraically equivalent `(1 - eta)*(alpha_s/alpha_t)*z_t + eta*alpha_s*e_hat`
 * without double-applying `tau`.
 */
export function stepU2DdimFp64(
  zT: Float64Array | Float32Array,
  eTarget: Float64Array | Float32Array,
  gammaT: number,
  gammaS: number,
  options?: SigmaSamplerStepOptions,
): SigmaSamplerStepResult {
  if (zT.length !== eTarget.length) {
    throw new RangeError(
      `stepU2DdimFp64 length mismatch: zT=${zT.length}, eTarget=${eTarget.length}.`,
    );
  }
  const latentDim = options?.latentDim ?? SIGMA_SCHEDULE_DEFAULT_LATENT_DIM;
  const seqLen = resolveLatentShape(zT.length, latentDim);
  const tau = options?.tau ?? 1.0;
  const signFlip = checkSignFlip('U2_ddim', gammaS, gammaT, tau);

  const effectiveStatus = options?.tauAlreadyApplied
    ? checkSignFlip('U2_ddim', gammaS, gammaT, 1.0)
    : signFlip;

  const zNext = new Float64Array(zT.length);
  const cZ = effectiveStatus.coeffZ;
  const cE = effectiveStatus.coeffE;

  for (let i = 0; i < zT.length; i++) {
    zNext[i] = cZ * zT[i] + cE * eTarget[i];
  }

  return Object.freeze({
    sampler: 'U2_ddim',
    gammaT,
    gammaS,
    zNext,
    signFlip,
    seqLen,
    latentDim,
  });
}

/**
 * Exact `FP64` `U3` (Phased DMD / `fresh_x0`) stochastic re-noising update (`arxiv.tex:3521-3527`):
 *
 *   z_s = alpha(gamma_s) * e_pred + sigma(gamma_s) * eps.
 *
 * Coefficient on previous `z_t` is identically `0` (never sign-flips).
 */
export function stepU3PhasedDmdFp64(
  ePred: Float64Array | Float32Array,
  gammaT: number,
  gammaS: number,
  options?: SigmaSamplerStepOptions,
): SigmaSamplerStepResult {
  const latentDim = options?.latentDim ?? SIGMA_SCHEDULE_DEFAULT_LATENT_DIM;
  const seqLen = resolveLatentShape(ePred.length, latentDim);
  const tau = options?.tau ?? 1.0;
  const signFlip = checkSignFlip('U3_phased_dmd', gammaS, gammaT, tau);

  const eps = resolveNoiseBuffer(ePred.length, signFlip.noiseStd, options, 'U3_phased_dmd');
  const zNext = new Float64Array(ePred.length);
  const alphaS = signFlip.coeffE;
  const sigmaS = signFlip.noiseStd;

  if (eps !== null) {
    for (let i = 0; i < ePred.length; i++) {
      zNext[i] = alphaS * ePred[i] + sigmaS * eps[i];
    }
  } else {
    for (let i = 0; i < ePred.length; i++) {
      zNext[i] = alphaS * ePred[i];
    }
  }

  return Object.freeze({
    sampler: 'U3_phased_dmd',
    gammaT,
    gammaS,
    zNext,
    signFlip,
    seqLen,
    latentDim,
  });
}

/**
 * Unified reverse-step dispatcher across `U1_ddpm`, `U2_ddim`, and `U3_phased_dmd`.
 */
export function stepSamplerFp64(
  sampler: SigmaSamplerKind,
  zT: Float64Array | Float32Array,
  eTarget: Float64Array | Float32Array,
  gammaT: number,
  gammaS: number,
  options?: SigmaSamplerStepOptions,
): SigmaSamplerStepResult {
  switch (sampler) {
    case 'U1_ddpm':
      return stepU1DdpmFp64(zT, eTarget, gammaT, gammaS, options);
    case 'U2_ddim':
      return stepU2DdimFp64(zT, eTarget, gammaT, gammaS, options);
    case 'U3_phased_dmd':
      return stepU3PhasedDmdFp64(eTarget, gammaT, gammaS, options);
  }
}

// ============================================================================
// LAYER-0 SINUSOIDAL 64D LOG-NSR TIME FEATURES (`Audit §4.2`)
// ============================================================================

/**
 * Computes Layer-0 `FP32` sinusoidal log-NSR time features (`modeling_nemotron_labs_sigma.py:358–361`):
 *
 *   omega_k = float32(exp(float32(linspace(-5, 5, mFreq))))
 *   phase_k = float32(float32(gamma) * omega_k)
 *   phi(gamma) = [sin(phase_0), ..., sin(phase_{m-1}), cos(phase_0), ..., cos(phase_{m-1})]
 *
 * Evaluates `omega_k * float32(gamma)` strictly in `FP32` for `SIGMA2` PyTorch `2.15.0`
 * `abs <= 1e-5` parity alignment (default `mFreq = 32` -> `Float32Array(64)`).
 */
export function computeSinusoidalGammaFeaturesFp32(
  gamma: number,
  mFreq: number = SIGMA_DEFAULT_SINUSOIDAL_FREQ_COUNT,
): Float32Array {
  if (!Number.isFinite(gamma)) {
    throw new RangeError(
      `computeSinusoidalGammaFeaturesFp32 requires finite gamma, got ${String(gamma)}.`,
    );
  }
  const freqs =
    mFreq === SIGMA_DEFAULT_SINUSOIDAL_FREQ_COUNT
      ? CACHED_SINUSOIDAL_FREQS_32_FP32
      : buildSinusoidalFrequenciesFp32(mFreq);

  const gammaF32 = Math.fround(gamma);
  const out = new Float32Array(2 * mFreq);
  for (let k = 0; k < mFreq; k++) {
    const phase = Math.fround(gammaF32 * freqs[k]);
    out[k] = Math.sin(phase);
    out[mFreq + k] = Math.cos(phase);
  }
  return out;
}

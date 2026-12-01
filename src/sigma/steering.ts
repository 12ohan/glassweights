/**
 * 16D Hypersphere Linear-Orthonormal Projection (`Q_3`), Commutative Affine Steering Cone,
 * Exact 2D Coplanar Section Disk, `< 1 us` Closed-Form `(w, tau)` Inversion, Director Addendum
 * Guard #5 Degenerate-Rank Gate (`2 | 1 | 0`), and `A-17` Zero Contraction-Row Halving Contracts
 * (`src/sigma/steering.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§4.1, §4.4, §12).
 *
 * Binding scientific invariants:
 *   - Strictly linear orthonormal `Q_3` projection in `FP64` (ZERO radial `S^2` re-normalization).
 *   - Live per-vector retained energy `rho_3(x) = ||Q_3^T x||^2 / ||x||^2` beside isotropic reference
 *     `ISOTROPIC_RHO3_REF = 3 / 16 = 0.1875` and `RMS_PROJECTED_RADIUS_16D = sqrt(3 / 16) = 0.4330127...`
 *     (NEVER hardcode `81.25%` loss on selected vectors; NEVER label RMS radius as arithmetic mean).
 *   - Reachable Affine Steering Cone rooted at `e_c in B^16` may intersect or escape `B^16`.
 *   - Guard #5 rank `2 | 1 | 0` gate: `rank = 2` & `canInvert2D = true` ONLY when `||u|| > 1e-6`,
 *     `||v|| > 1e-6`, `|sin(theta_uv)| > 1e-3`, and `kappa_2(B) < 1e3`; else cleanly degrades to
 *     `rank = 1` (1D active ray fallback) or `rank = 0` with `canInvert2D = false` and explicit reason.
 *   - `A-17` zero contraction-row halving: pre-norm `LCFG` under active SC still requires `2 * L'`
 *     `softmax + pE` rows (ZERO halving); pre-norm `LT` requires `2 * L'` (or `3 * L'` with Emb-CFG).
 *
 * 100% clean-room original TypeScript — zero DOM, WebGL, Node built-ins, or ambient RNG.
 */

import { buildSigmaA17RowContracts, SIGMA_STEERING_CLIP_RADIUS } from './spec';
import type {
  SigmaA17RowContract,
  SigmaBasisMode,
  SigmaCoplanarDisk2D,
  SigmaProjectionBasis3D,
  SigmaSteeringConeGeometry,
  SigmaSteeringInversionResult,
  SigmaSteeringRank,
} from './types';

// ============================================================================
// LOCKED 16D HYPERSPHERE & GUARD #5 THRESHOLD CONSTANTS
// ============================================================================

/** Canonical latent sphere dimension `d_e = 16`. */
export const SIGMA_LATENT_DIM = 16 as const;

/** Isotropic 16D -> 3D retained energy reference `3 / 16 = 0.1875` (`18.75%`). */
export const ISOTROPIC_RHO3_REF = 3 / 16;

/** Isotropic RMS projected radius `sqrt(3 / 16) = 0.4330127018922193` (NOT arithmetic expected radius!). */
export const RMS_PROJECTED_RADIUS_16D = Math.sqrt(3 / 16);

/** Director Addendum Guard #5 minimum ray norm threshold `||u||, ||v|| > 1e-6`. */
export const SIGMA_STEERING_MIN_RAY_NORM = 1e-6;

/** Director Addendum Guard #5 minimum non-collinearity sine threshold `|sin(theta_uv)| > 1e-3`. */
export const SIGMA_STEERING_MIN_SIN_THETA = 1e-3;

/** Director Addendum Guard #5 maximum condition number threshold `kappa_2(B) < 1e3`. */
export const SIGMA_STEERING_MAX_CONDITION_NUMBER = 1e3;

/** Canonical `A-17` zero-halving contracts for miniature default block size `L' = 8`. */
export const SIGMA_A17_ROW_CONTRACTS: readonly SigmaA17RowContract[] =
  buildSigmaA17RowContracts(8);

/** Canonical `A-17` zero-halving contracts for production block size `L' = 32`. */
export const SIGMA_A17_ROW_CONTRACTS_PROD: readonly SigmaA17RowContract[] =
  buildSigmaA17RowContracts(32);

export { buildSigmaA17RowContracts };

// ============================================================================
// EXPORTED RESULT & CONFIG INTERFACES
// ============================================================================

export type SigmaVectorLike = Float64Array | Float32Array | readonly number[];

export interface SigmaProjectionBasisOptions {
  readonly dim?: number;
  readonly locked?: boolean;
}

export interface SigmaAffineSteeringResult {
  /** Steered target `e_hat(w, tau) = (w/tau)*eC + ((1-w)/tau)*eU + (1 - 1/tau)*(zT/alphaT)` (`FP64`). */
  readonly eHat: Float64Array;
  readonly eCond: Float64Array;
  readonly eUncond: Float64Array;
  readonly zOverAlpha: Float64Array;
  /** CFG ray `u = e_c - e_u` (`FP64`). */
  readonly u: Float64Array;
  /** Score-temperature ray `v = e_c - z_t / alpha_t` (`FP64`). */
  readonly v: Float64Array;
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  /** Cone coordinate `lambda_u = (w - 1) / tau`. */
  readonly lambdaU: number;
  /** Cone coordinate `lambda_v = (1 / tau) - 1`. */
  readonly lambdaV: number;
  readonly normECond: number;
  readonly normEHat: number;
  readonly normU: number;
  readonly normV: number;
  /** True iff `||e_hat||_2 > 1.0` (steered target escapes unit ball `B^16`). */
  readonly escapesUnitBall: boolean;
}

export interface SigmaCoplanarDisk2DExtended extends SigmaCoplanarDisk2D {
  /** Exact alias of `isInvertible2D` enforcing Director Addendum Guard #5. */
  readonly canInvert2D: boolean;
  /** Exact 2D section disk radius alias `r_sec = sqrt(max(0, 1 - d_perp^2))`. */
  readonly rSec: number;
  /** Perpendicular component `c_perp = e_c - Q_2 (Q_2^T e_c)` in `R^dim` (`FP64`). */
  readonly cPerp: Float64Array;
  /** Ambient base point `e_c` (`FP64`). */
  readonly eCond: Float64Array;
  /** Ambient CFG ray `u = e_c - e_u` (`FP64`). */
  readonly rayU: Float64Array;
  /** Ambient score-temp ray `v = e_c - z_t / alpha_t` (`FP64`). */
  readonly rayV: Float64Array;
  /** Diagnostic reason when `rank < 2` or ill-conditioned (`null` when full well-conditioned rank 2). */
  readonly diagnosticReason: string | null;
}

export interface SigmaSteeringConeAndDiskAnalysis extends SigmaCoplanarDisk2DExtended {
  /** Full cone geometry record matching `SigmaSteeringConeGeometry`. */
  readonly cone: SigmaSteeringConeGeometry;
  /** Exact 2D section disk record matching `SigmaCoplanarDisk2D` (and carrying 16D plane context). */
  readonly disk: SigmaCoplanarDisk2DExtended;
  /** Exact `2x2` Gram matrix `G = B^T B = [[g11, g12], [g12, g22]]`. */
  readonly gramMatrix: readonly [readonly [number, number], readonly [number, number]];
  /** Closed-form singular values `sigma_1 >= sigma_2 >= 0` of `B = [u, v]`. */
  readonly singularValues: readonly [number, number];
  /** Exact `|sin(theta_uv)|` computed cancellation-safely via orthogonal residual `v_perp`. */
  readonly sinThetaUV: number;
  readonly wMax: number;
  readonly tauMin: number;
}

export type SigmaA17SteeringConfig =
  | {
      readonly contractId: SigmaA17RowContract['id'];
      readonly selfCondActive: boolean;
    }
  | {
      readonly mode: SigmaA17RowContract['id'];
      readonly selfCondActive: boolean;
    }
  | {
      readonly cfgKind: 'none' | 'emb_cfg' | 'prenorm_lcfg';
      readonly tempKind: 'none' | 'score_temp' | 'prenorm_lt';
      readonly selfCondActive: boolean;
    };

// ============================================================================
// INTERNAL FP64 VECTOR PRIMITIVES & TWO-PASS MODIFIED GRAM-SCHMIDT (MGS2)
// ============================================================================

function toFloat64Copy(v: SigmaVectorLike): Float64Array {
  const out = new Float64Array(v.length);
  for (let i = 0; i < v.length; i++) {
    const val = v[i];
    if (!Number.isFinite(val)) {
      throw new RangeError(`Non-finite vector component at index ${i}: ${String(val)}.`);
    }
    out[i] = val;
  }
  return out;
}

function dotF64(a: SigmaVectorLike, b: SigmaVectorLike): number {
  let sum = 0.0;
  for (let i = 0; i < a.length; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

function normSqF64(a: SigmaVectorLike): number {
  let sum = 0.0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    sum += x * x;
  }
  return sum;
}

function normF64(a: SigmaVectorLike): number {
  return Math.sqrt(normSqF64(a));
}

/**
 * Projects `w` orthogonally against orthonormal `basis` using two-pass Modified Gram-Schmidt
 * (DGKS re-orthogonalization), achieving `<= 1e-15` orthogonality even on near-collinear inputs.
 */
function orthogonalizeMgs2InPlace(w: Float64Array, basis: readonly Float64Array[]): void {
  const dim = w.length;
  for (let pass = 0; pass < 2; pass++) {
    for (let k = 0; k < basis.length; k++) {
      const q = basis[k];
      let proj = 0.0;
      for (let d = 0; d < dim; d++) {
        proj += w[d] * q[d];
      }
      for (let d = 0; d < dim; d++) {
        w[d] -= proj * q[d];
      }
    }
  }
}

/** Canonicalizes vector orientation so its largest-magnitude coordinate is strictly positive. */
function canonicalizeSignInPlace(v: Float64Array): void {
  let maxAbs = 0.0;
  let maxIdx = 0;
  for (let d = 0; d < v.length; d++) {
    const absVal = Math.abs(v[d]);
    if (absVal > maxAbs) {
      maxAbs = absVal;
      maxIdx = d;
    }
  }
  if (maxAbs > 0.0 && v[maxIdx] < 0.0) {
    for (let d = 0; d < v.length; d++) {
      v[d] = -v[d];
    }
  }
}

/**
 * Extracts up to 3 top right singular vectors of row-matrix `X in R^{N x dim}` via deterministic
 * deflated power iteration on the `dim x dim` Gram matrix `C = X^T X` in `FP64`.
 */
function extractTop3SvdVectorsFp64(
  gram: Float64Array,
  dim: number,
  traceGram: number,
): Float64Array[] {
  const basis: Float64Array[] = [];
  if (traceGram <= 0.0) {
    return basis;
  }

  // Work on a deflated copy of C = X^T X.
  const cDef = new Float64Array(gram);
  const w = new Float64Array(dim);
  const v = new Float64Array(dim);
  const eigenvalueTol = 1e-12 * Math.max(1.0, traceGram);
  const maxIter = 160;

  for (let k = 0; k < 3; k++) {
    // Deterministic non-axis-aligned dense seed vector so all eigenspaces have non-zero overlap.
    for (let d = 0; d < dim; d++) {
      v[d] = Math.cos((d + 1) * 1.618033988749895 + (k + 1) * 2.718281828459045);
    }
    orthogonalizeMgs2InPlace(v, basis);
    let vNorm = normF64(v);
    if (vNorm <= 1e-12) {
      // Deterministic canonical seed fallback if dense vector landed in span(basis).
      for (let axis = 0; axis < dim; axis++) {
        v.fill(0.0);
        v[axis] = 1.0;
        orthogonalizeMgs2InPlace(v, basis);
        vNorm = normF64(v);
        if (vNorm > 1e-6) {
          break;
        }
      }
    }
    if (vNorm <= 1e-12) {
      break;
    }
    for (let d = 0; d < dim; d++) {
      v[d] /= vNorm;
    }

    // Verify dense seed did not accidentally hit null space of cDef; if so, pick highest-energy axis.
    let initNormSq = 0.0;
    for (let r = 0; r < dim; r++) {
      let acc = 0.0;
      const rowOff = r * dim;
      for (let c = 0; c < dim; c++) {
        acc += cDef[rowOff + c] * v[c];
      }
      w[r] = acc;
      initNormSq += acc * acc;
    }
    if (initNormSq <= eigenvalueTol * eigenvalueTol) {
      let bestAxisNormSq = 0.0;
      let bestAxis = -1;
      for (let axis = 0; axis < dim; axis++) {
        const probe = new Float64Array(dim);
        probe[axis] = 1.0;
        orthogonalizeMgs2InPlace(probe, basis);
        const pNorm = normF64(probe);
        if (pNorm <= 1e-6) {
          continue;
        }
        let colEnergy = 0.0;
        for (let r = 0; r < dim; r++) {
          let acc = 0.0;
          const rowOff = r * dim;
          for (let c = 0; c < dim; c++) {
            acc += cDef[rowOff + c] * (probe[c] / pNorm);
          }
          colEnergy += acc * acc;
        }
        if (colEnergy > bestAxisNormSq) {
          bestAxisNormSq = colEnergy;
          bestAxis = axis;
        }
      }
      if (bestAxis < 0 || bestAxisNormSq <= eigenvalueTol * eigenvalueTol) {
        break;
      }
      v.fill(0.0);
      v[bestAxis] = 1.0;
      orthogonalizeMgs2InPlace(v, basis);
      const bn = normF64(v);
      for (let d = 0; d < dim; d++) {
        v[d] /= bn;
      }
    }

    // Power iteration with MGS2 orthogonalization against prior singular vectors.
    let converged = false;
    for (let iter = 0; iter < maxIter; iter++) {
      for (let r = 0; r < dim; r++) {
        let acc = 0.0;
        const rowOff = r * dim;
        for (let c = 0; c < dim; c++) {
          acc += cDef[rowOff + c] * v[c];
        }
        w[r] = acc;
      }
      orthogonalizeMgs2InPlace(w, basis);
      const wNorm = normF64(w);
      if (wNorm <= eigenvalueTol) {
        converged = false;
        break;
      }
      const invW = 1.0 / wNorm;
      let diffPosSq = 0.0;
      let diffNegSq = 0.0;
      for (let d = 0; d < dim; d++) {
        const nextVal = w[d] * invW;
        const dp = nextVal - v[d];
        const dn = nextVal + v[d];
        diffPosSq += dp * dp;
        diffNegSq += dn * dn;
        v[d] = nextVal;
      }
      converged = true;
      if (diffPosSq < 1e-28 || diffNegSq < 1e-28) {
        break;
      }
    }

    if (!converged) {
      break;
    }

    // Compute exact Rayleigh quotient lambda = v^T C v on original Gram matrix.
    let lambda = 0.0;
    for (let r = 0; r < dim; r++) {
      let acc = 0.0;
      const rowOff = r * dim;
      for (let c = 0; c < dim; c++) {
        acc += gram[rowOff + c] * v[c];
      }
      lambda += v[r] * acc;
    }
    if (!Number.isFinite(lambda) || lambda <= eigenvalueTol) {
      break;
    }

    const q = new Float64Array(v);
    orthogonalizeMgs2InPlace(q, basis);
    const qNorm = normF64(q);
    if (qNorm <= 1e-12) {
      break;
    }
    for (let d = 0; d < dim; d++) {
      q[d] /= qNorm;
    }
    canonicalizeSignInPlace(q);
    basis.push(q);

    // Hotelling deflation: C_def <- C_def - lambda * q * q^T.
    for (let r = 0; r < dim; r++) {
      const lqr = lambda * q[r];
      const rowOff = r * dim;
      for (let c = 0; c < dim; c++) {
        cDef[rowOff + c] -= lqr * q[c];
      }
    }
  }

  return basis;
}

// ============================================================================
// 16D -> 3D LINEAR-ORTHONORMAL PROJECTION BASIS (`Audit §4.1`)
// ============================================================================

/**
 * Computes a strictly orthonormal `FP64` projection basis `Q_3 = [q1, q2, q3] in R^{dim x 3}`:
 *   - `'trajectory'` / `'steering'`: two-pass Modified Gram-Schmidt over `vectors`.
 *   - `'vocab_svd'`: deterministic thin power-iteration SVD over `eTilde` (`[V * dim]` flat)
 *     or `vectors` when `eTilde` is omitted.
 *   - Whenever `inputRank < 3`, deterministically completes remaining columns using canonical
 *     axes `e_0, e_1, ...` orthogonalized via MGS2.
 */
export function computeProjectionBasis3DFp64(
  mode: SigmaBasisMode,
  vectors: readonly SigmaVectorLike[],
  eTilde?: Float32Array | Float64Array,
  options?: SigmaProjectionBasisOptions,
): SigmaProjectionBasis3D {
  const inferredDim =
    options?.dim ??
    (vectors.length > 0 ? vectors[0].length : SIGMA_LATENT_DIM);
  if (!Number.isInteger(inferredDim) || inferredDim < 3) {
    throw new RangeError(
      `computeProjectionBasis3DFp64 requires dim >= 3, got ${String(inferredDim)}.`,
    );
  }
  const dim = inferredDim;
  let basis: Float64Array[] = [];

  if (mode === 'vocab_svd') {
    const gram = new Float64Array(dim * dim);
    if (eTilde && eTilde.length > 0) {
      if (eTilde.length % dim !== 0) {
        throw new RangeError(
          `eTilde length ${eTilde.length} must be a multiple of dim=${dim}.`,
        );
      }
      const numRows = eTilde.length / dim;
      for (let row = 0; row < numRows; row++) {
        const off = row * dim;
        for (let r = 0; r < dim; r++) {
          const xr = eTilde[off + r];
          const gRow = r * dim;
          for (let c = r; c < dim; c++) {
            gram[gRow + c] += xr * eTilde[off + c];
          }
        }
      }
    } else {
      for (let row = 0; row < vectors.length; row++) {
        const vec = vectors[row];
        if (vec.length !== dim) {
          throw new RangeError(
            `Vector ${row} length ${vec.length} does not match dim=${dim}.`,
          );
        }
        for (let r = 0; r < dim; r++) {
          const xr = vec[r];
          const gRow = r * dim;
          for (let c = r; c < dim; c++) {
            gram[gRow + c] += xr * vec[c];
          }
        }
      }
    }

    // Symmetrize lower triangle and compute trace(C).
    let traceGram = 0.0;
    for (let r = 0; r < dim; r++) {
      traceGram += gram[r * dim + r];
      for (let c = r + 1; c < dim; c++) {
        gram[c * dim + r] = gram[r * dim + c];
      }
    }
    basis = extractTop3SvdVectorsFp64(gram, dim, traceGram);
  } else {
    // `'trajectory'` or `'steering'`: MGS2 over provided vectors in order.
    for (let i = 0; i < vectors.length && basis.length < 3; i++) {
      const vec = vectors[i];
      if (vec.length !== dim) {
        throw new RangeError(
          `Vector ${i} length ${vec.length} does not match dim=${dim}.`,
        );
      }
      const w = toFloat64Copy(vec);
      const origNorm = normF64(w);
      if (origNorm <= 1e-12) {
        continue;
      }
      orthogonalizeMgs2InPlace(w, basis);
      const remNorm = normF64(w);
      if (remNorm > Math.max(1e-12, 1e-10 * origNorm)) {
        for (let d = 0; d < dim; d++) {
          w[d] /= remNorm;
        }
        basis.push(w);
      }
    }
  }

  const inputRank = basis.length as 0 | 1 | 2 | 3;

  // Deterministic canonical orthonormal completion whenever inputRank < 3.
  for (let axis = 0; axis < dim && basis.length < 3; axis++) {
    const e = new Float64Array(dim);
    e[axis] = 1.0;
    orthogonalizeMgs2InPlace(e, basis);
    const eNorm = normF64(e);
    if (eNorm > 1e-6) {
      for (let d = 0; d < dim; d++) {
        e[d] /= eNorm;
      }
      basis.push(e);
    }
  }

  const isotropicEnergyRef = 3.0 / dim;
  const rmsProjectedRadius = Math.sqrt(isotropicEnergyRef);

  return Object.freeze({
    mode,
    dim,
    q1: basis[0],
    q2: basis[1],
    q3: basis[2],
    inputRank,
    locked: options?.locked ?? false,
    isotropicEnergyRef,
    rmsProjectedRadius,
  });
}

/**
 * Strictly linear orthonormal projection `Q_3^T x in R^3` (ZERO radial `S^2` re-normalization!).
 */
export function projectTo3D(
  x: SigmaVectorLike,
  basis: SigmaProjectionBasis3D,
): readonly [number, number, number] {
  if (x.length !== basis.dim) {
    throw new RangeError(
      `projectTo3D vector length ${x.length} does not match basis.dim=${basis.dim}.`,
    );
  }
  return Object.freeze([
    dotF64(basis.q1, x),
    dotF64(basis.q2, x),
    dotF64(basis.q3, x),
  ] as const);
}

/**
 * Live per-vector retained energy fraction `rho_3(x) = ||Q_3^T x||_2^2 / ||x||_2^2 in [0, 1]`.
 *
 * Displayed live beside `ISOTROPIC_RHO3_REF = 3 / 16` (`18.75%`); NEVER hardcodes `81.25%` loss
 * onto selected or displayed vectors. Returns `0` cleanly for the zero vector (never `NaN`).
 */
export function computeRetainedEnergyRho3(
  x: SigmaVectorLike,
  basis: SigmaProjectionBasis3D,
): number {
  if (x.length !== basis.dim) {
    throw new RangeError(
      `computeRetainedEnergyRho3 vector length ${x.length} does not match basis.dim=${basis.dim}.`,
    );
  }
  const totalEnergy = normSqF64(x);
  if (totalEnergy <= 0.0) {
    return 0.0;
  }
  const p1 = dotF64(basis.q1, x);
  const p2 = dotF64(basis.q2, x);
  const p3 = dotF64(basis.q3, x);
  const projEnergy = p1 * p1 + p2 * p2 + p3 * p3;
  return Math.min(1.0, Math.max(0.0, projEnergy / totalEnergy));
}

// ============================================================================
// COMMUTATIVE AFFINE STEERING & RAY-SPHERE EXIT (`Audit §4.4`)
// ============================================================================

/**
 * Exact commutative `FP64` affine steering combining Embedding CFG (`w >= 1`) and
 * Score Temperature (`tau in (0, 1]`):
 *
 *   e_hat(w, tau) = (w / tau) * e_c + ((1 - w) / tau) * e_u + (1 - 1 / tau) * (z_t / alpha_t)
 *                 = e_c + lambda_u * u + lambda_v * v
 *
 * where `u = e_c - e_u`, `v = e_c - z_t / alpha_t`, `lambda_u = (w - 1) / tau`, `lambda_v = 1 / tau - 1`.
 */
export function computeAffineSteering(
  eC: SigmaVectorLike,
  eU: SigmaVectorLike,
  zT: SigmaVectorLike,
  alphaT: number,
  w: number,
  tau: number,
): SigmaAffineSteeringResult {
  const dim = eC.length;
  if (dim < 1 || eU.length !== dim || zT.length !== dim) {
    throw new RangeError(
      `computeAffineSteering dimension mismatch: eC=${eC.length}, eU=${eU.length}, zT=${zT.length}.`,
    );
  }
  if (!Number.isFinite(alphaT) || alphaT <= 0.0) {
    throw new RangeError(`computeAffineSteering requires finite alphaT > 0, got ${String(alphaT)}.`);
  }
  if (!Number.isFinite(w)) {
    throw new RangeError(`computeAffineSteering requires finite guidanceScale w, got ${String(w)}.`);
  }
  if (!Number.isFinite(tau) || tau <= 0.0) {
    throw new RangeError(`computeAffineSteering requires finite scoreTemp tau > 0, got ${String(tau)}.`);
  }

  const eCond = toFloat64Copy(eC);
  const eUncond = toFloat64Copy(eU);
  const zOverAlpha = new Float64Array(dim);
  const u = new Float64Array(dim);
  const v = new Float64Array(dim);
  const eHat = new Float64Array(dim);

  const invAlpha = 1.0 / alphaT;
  const invTau = 1.0 / tau;
  const coeffC = w * invTau;
  const coeffU = (1.0 - w) * invTau;
  const coeffZ = 1.0 - invTau;
  const lambdaU = (w - 1.0) * invTau;
  const lambdaV = invTau - 1.0;

  for (let i = 0; i < dim; i++) {
    const zVal = zT[i];
    if (!Number.isFinite(zVal)) {
      throw new RangeError(`Non-finite zT component at index ${i}: ${String(zVal)}.`);
    }
    const zScaled = zVal * invAlpha;
    zOverAlpha[i] = zScaled;
    u[i] = eCond[i] - eUncond[i];
    v[i] = eCond[i] - zScaled;
    eHat[i] = coeffC * eCond[i] + coeffU * eUncond[i] + coeffZ * zScaled;
  }

  const normECond = normF64(eCond);
  const normEHat = normF64(eHat);
  const normU = normF64(u);
  const normV = normF64(v);

  return Object.freeze({
    eHat,
    eCond,
    eUncond,
    zOverAlpha,
    u,
    v,
    guidanceScale: w,
    scoreTemp: tau,
    lambdaU,
    lambdaV,
    normECond,
    normEHat,
    normU,
    normV,
    escapesUnitBall: normEHat > 1.0,
  });
}

/**
 * Exact unit-sphere exit parameter along ray `e_c + s * d` (`s >= 0`):
 *
 *   s_max(d) = (-<e_c, d> + sqrt(<e_c, d>^2 + ||d||^2 * max(0, 1 - ||e_c||^2))) / ||d||^2.
 *
 * Uses the cancellation-free rationalized numerator when `<e_c, d> > 0`.
 * Returns `null` when `||d||_2 === 0` (no ray direction).
 */
export function computeRaySphereExit(
  eC: SigmaVectorLike,
  dir: SigmaVectorLike,
): number | null {
  if (eC.length !== dir.length || eC.length < 1) {
    throw new RangeError(
      `computeRaySphereExit dimension mismatch: eC=${eC.length}, dir=${dir.length}.`,
    );
  }
  const normDSq = normSqF64(dir);
  if (normDSq <= 1e-30) {
    return null;
  }
  const b = dotF64(eC, dir);
  const cGap = Math.max(0.0, 1.0 - normSqF64(eC));
  const disc = Math.sqrt(b * b + normDSq * cGap);

  if (b <= 0.0) {
    return (-b + disc) / normDSq;
  }
  const denom = b + disc;
  return denom > 0.0 ? cGap / denom : 0.0;
}

// ============================================================================
// REACHABLE CONE, 2D COPLANAR SECTION DISK & GUARD #5 RANK GATE (`Audit §4.4`)
// ============================================================================

/**
 * Analyzes the Reachable Affine Steering Cone rooted at `e_c`, computes the exact `2x2` Gram matrix
 * `G = B^T B`, closed-form singular values `sigma_1 >= sigma_2 >= 0`, cancellation-safe `|sin(theta_uv)|`
 * and `kappa_2(B) = sigma_1 / sigma_2`, enforces Director Addendum Guard #5 (`rank = 2 | 1 | 0`),
 * and constructs the exact 2D coplanar section disk `(Q_2, c_perp, d_perp, r_sec)`.
 */
export function analyzeSteeringConeAndDisk2D(
  eC: SigmaVectorLike,
  eU: SigmaVectorLike,
  zT: SigmaVectorLike,
  alphaT: number,
  wMax: number,
  tauMin: number,
  rClip: number = SIGMA_STEERING_CLIP_RADIUS,
  w = 1.0,
  tau = 1.0,
): SigmaSteeringConeAndDiskAnalysis {
  if (!Number.isFinite(wMax) || wMax < 1.0) {
    throw new RangeError(`Invalid wMax ${String(wMax)}: expected finite >= 1.`);
  }
  if (!Number.isFinite(tauMin) || tauMin <= 0.0 || tauMin > 1.0) {
    throw new RangeError(`Invalid tauMin ${String(tauMin)}: expected finite in (0, 1].`);
  }
  if (!Number.isFinite(rClip) || rClip <= 0.0) {
    throw new RangeError(`Invalid rClip ${String(rClip)}: expected finite > 0.`);
  }

  const steering = computeAffineSteering(eC, eU, zT, alphaT, w, tau);
  const { eCond, eUncond, zOverAlpha, u, v, eHat, normECond, normEHat, normU, normV } = steering;
  const dim = eCond.length;

  // Exact 2x2 Gram matrix G = B^T B for B = [u, v].
  const g11 = normU * normU;
  const g22 = normV * normV;
  const g12 = dotF64(u, v);

  // Cancellation-safe orthogonal residual v_perp = v - proj_u(v) via MGS2.
  const q1Candidate = new Float64Array(dim);
  const vPerp = new Float64Array(dim);
  let normVPerp = 0.0;
  let sinThetaUV = 0.0;

  if (normU > 0.0) {
    const invNormU = 1.0 / normU;
    for (let i = 0; i < dim; i++) {
      q1Candidate[i] = u[i] * invNormU;
      vPerp[i] = v[i];
    }
    orthogonalizeMgs2InPlace(vPerp, [q1Candidate]);
    normVPerp = normF64(vPerp);
    if (normV > 0.0) {
      sinThetaUV = Math.min(1.0, Math.max(0.0, normVPerp / normV));
    }
  }

  // Exact closed-form eigenvalues of G = B^T B without (tr - disc) cancellation.
  const traceG = g11 + g22;
  const diffG = g11 - g22;
  const discG = Math.hypot(diffG, 2.0 * g12);
  const lambda1 = 0.5 * (traceG + discG);
  const detG = normU > 0.0 ? g11 * (normVPerp * normVPerp) : 0.0;
  const lambda2 = lambda1 > 0.0 ? Math.max(0.0, detG / lambda1) : 0.0;

  const sigma1 = Math.sqrt(Math.max(0.0, lambda1));
  const sigma2 = Math.sqrt(lambda2);
  const rawKappa =
    sigma2 > 1e-15 * sigma1 && Number.isFinite(sigma1 / sigma2)
      ? sigma1 / sigma2
      : null;

  // Director Addendum Guard #5 rank `2 | 1 | 0` gate.
  const uActive = normU > SIGMA_STEERING_MIN_RAY_NORM;
  const vActive = normV > SIGMA_STEERING_MIN_RAY_NORM;
  const angleWellSeparated = sinThetaUV > SIGMA_STEERING_MIN_SIN_THETA;
  const wellConditioned =
    rawKappa !== null && rawKappa < SIGMA_STEERING_MAX_CONDITION_NUMBER;

  let rank: SigmaSteeringRank;
  let canInvert2D: boolean;
  let diagnosticReason: string | null = null;
  let rankStatusBadge: string;
  let conditionNumber: number | null;

  const basisQ1 = new Float64Array(dim);
  const basisQ2 = new Float64Array(dim);

  if (!uActive && !vActive) {
    rank = 0;
    canInvert2D = false;
    conditionNumber = null;
    diagnosticReason =
      'Rank 0 (||u|| <= 1e-6 and ||v|| <= 1e-6): fixed-point readout at e_c; 2D inverse (w, tau) drag disabled.';
    rankStatusBadge = 'Rank 0 · Fixed Point (Drag Disabled)';
  } else if (uActive && vActive && angleWellSeparated && wellConditioned) {
    rank = 2;
    canInvert2D = true;
    conditionNumber = rawKappa;
    diagnosticReason = null;
    rankStatusBadge = `Rank 2 · Invertible (kappa_2 = ${rawKappa.toFixed(2)})`;

    basisQ1.set(q1Candidate);
    const invVPerp = 1.0 / normVPerp;
    for (let i = 0; i < dim; i++) {
      basisQ2[i] = vPerp[i] * invVPerp;
    }
  } else {
    rank = 1;
    canInvert2D = false;
    // Never expose singular / infinite condition numbers; keep finite kappa_2 when ill-conditioned.
    conditionNumber = uActive && vActive ? rawKappa : null;

    if (!uActive) {
      const invV = 1.0 / normV;
      for (let i = 0; i < dim; i++) {
        basisQ1[i] = v[i] * invV;
      }
      diagnosticReason =
        'Rank 1 (||u|| <= 1e-6, e_c == e_u): CFG ray collapsed; 1D score-temp ray fallback active (2D inverse drag disabled).';
      rankStatusBadge = 'Rank 1 · 1D Ray v Only (Drag Disabled)';
    } else if (!vActive) {
      basisQ1.set(q1Candidate);
      diagnosticReason =
        'Rank 1 (||v|| <= 1e-6, e_c == z_t/alpha_t): Score-temp ray collapsed; 1D CFG ray fallback active (2D inverse drag disabled).';
      rankStatusBadge = 'Rank 1 · 1D Ray u Only (Drag Disabled)';
    } else if (!angleWellSeparated) {
      if (normU >= normV) {
        basisQ1.set(q1Candidate);
      } else {
        const invV = 1.0 / normV;
        for (let i = 0; i < dim; i++) {
          basisQ1[i] = v[i] * invV;
        }
      }
      diagnosticReason = `Rank 1 (collinear rays u || v, |sin(theta_uv)| = ${sinThetaUV.toExponential(2)} <= 1e-3): 1D line fallback active (2D inverse drag disabled).`;
      rankStatusBadge = 'Rank 1 · Collinear Rays (Drag Disabled)';
    } else {
      if (normU >= normV) {
        basisQ1.set(q1Candidate);
      } else {
        const invV = 1.0 / normV;
        for (let i = 0; i < dim; i++) {
          basisQ1[i] = v[i] * invV;
        }
      }
      const kappaLabel = rawKappa !== null ? rawKappa.toExponential(2) : 'singular';
      diagnosticReason = `Rank 1 (ill-conditioned cone, kappa_2 = ${kappaLabel} >= 1e3): 1D line fallback active (2D inverse drag disabled).`;
      rankStatusBadge = `Rank 1 · Ill-Conditioned (kappa_2 = ${kappaLabel})`;
    }
  }

  // Compute exact perpendicular disk center c_perp = e_c - Q_2 (Q_2^T e_c) and section radius r_sec.
  const eCondQ1 = dotF64(basisQ1, eCond);
  const eCondQ2 = rank === 2 ? dotF64(basisQ2, eCond) : 0.0;
  const cPerp = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    cPerp[i] = eCond[i] - eCondQ1 * basisQ1[i] - eCondQ2 * basisQ2[i];
  }
  const dPerp = normF64(cPerp);
  const rSec = Math.sqrt(Math.max(0.0, 1.0 - dPerp * dPerp));

  const eCond2D = Object.freeze([eCondQ1, eCondQ2] as const);
  const eHat2D = Object.freeze([
    dotF64(basisQ1, eHat),
    rank === 2 ? dotF64(basisQ2, eHat) : 0.0,
  ] as const);
  const rayU2D = Object.freeze([
    dotF64(basisQ1, u),
    rank === 2 ? dotF64(basisQ2, u) : 0.0,
  ] as const);
  const rayV2D = Object.freeze([
    dotF64(basisQ1, v),
    rank === 2 ? dotF64(basisQ2, v) : 0.0,
  ] as const);

  // Current steering displacement ray for sphereExitParam.
  const steerDir = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    steerDir[i] = eHat[i] - eCond[i];
  }
  const sphereExitParam = computeRaySphereExit(eCond, steerDir);

  const singularValues = Object.freeze([sigma1, sigma2] as const);
  const gramMatrix = Object.freeze([
    Object.freeze([g11, g12] as const),
    Object.freeze([g12, g22] as const),
  ] as const);

  const cone: SigmaSteeringConeGeometry = Object.freeze({
    eCond,
    eUncond,
    zOverAlpha,
    rayU: u,
    rayV: v,
    eHat,
    guidanceScale: w,
    scoreTemp: tau,
    lambdaU: steering.lambdaU,
    lambdaV: steering.lambdaV,
    normECond,
    normEHat,
    normU,
    normV,
    escapesUnitBall: steering.escapesUnitBall,
    sphereExitParam,
    singularValues,
    conditionNumber,
    sinThetaUV,
    rank,
    isInvertible2D: canInvert2D,
    rankStatusBadge,
  });

  const disk: SigmaCoplanarDisk2DExtended = Object.freeze({
    rank,
    isInvertible2D: canInvert2D,
    canInvert2D,
    basisQ1,
    basisQ2,
    dPerp,
    diskRadius: rSec,
    rSec,
    cPerp,
    eCond,
    rayU: u,
    rayV: v,
    eCond2D,
    eHat2D,
    rayU2D,
    rayV2D,
    clipRadius: rClip,
    conditionNumber,
    fallbackNotice: diagnosticReason,
    diagnosticReason,
  });

  return Object.freeze({
    ...disk,
    cone,
    disk,
    gramMatrix,
    singularValues,
    sinThetaUV,
    wMax,
    tauMin,
  });
}

// ============================================================================
// `< 1 us` CLOSED-FORM 2D `(w, tau)` INVERSION WITH BOUNDARY GUARDS
// ============================================================================

function isExtendedDisk(
  disk: SigmaCoplanarDisk2D | SigmaCoplanarDisk2DExtended,
): disk is SigmaCoplanarDisk2DExtended {
  return 'eCond' in disk && 'rayU' in disk && 'rayV' in disk;
}

/**
 * Closed-form `< 1 us` inversion of a 2D coplanar disk point `x2D = [x, y]` back to
 * `(guidanceScale = w, scoreTemp = tau)` via `(B^T B)^-1 B^T Delta` (equivalently exact 2x2
 * solve in orthonormal plane basis `Q_2`), with:
 *   - Hard refusal (`valid: false`) whenever `!disk.isInvertible2D` / `disk.rank < 2` (Guard #5).
 *   - Positive-cone boundary projection (`lambda_u >= 0 => w >= 1`, `lambda_v >= 0 => tau <= 1`).
 *   - UI slider clamping onto `[1, wMax] x [tauMin, 1]`.
 */
export function invertSteeringPoint2D(
  disk: SigmaCoplanarDisk2D | SigmaCoplanarDisk2DExtended,
  x2D: readonly [number, number],
  wMax: number,
  tauMin: number,
): SigmaSteeringInversionResult {
  if (!Number.isFinite(x2D[0]) || !Number.isFinite(x2D[1])) {
    throw new RangeError(
      `invertSteeringPoint2D requires finite x2D coordinates, got [${String(x2D[0])}, ${String(x2D[1])}].`,
    );
  }
  if (!Number.isFinite(wMax) || wMax < 1.0) {
    throw new RangeError(`Invalid wMax ${String(wMax)}: expected finite >= 1.`);
  }
  if (!Number.isFinite(tauMin) || tauMin <= 0.0 || tauMin > 1.0) {
    throw new RangeError(`Invalid tauMin ${String(tauMin)}: expected finite in (0, 1].`);
  }

  const dim = disk.basisQ1.length;
  const hasFullContext = isExtendedDisk(disk);
  const cPerp = disk.cPerp;
  if (cPerp !== undefined && cPerp.length !== dim) {
    throw new RangeError(
      `Invalid disk.cPerp length ${cPerp.length}: expected ${dim} matching basisQ1.`,
    );
  }

  const buildBaseEHat = (): Float64Array => {
    if (hasFullContext) {
      return new Float64Array(disk.eCond);
    }
    const base = new Float64Array(dim);
    const e1 = disk.eCond2D[0];
    const e2 = disk.eCond2D[1];
    for (let i = 0; i < dim; i++) {
      base[i] =
        (cPerp !== undefined ? cPerp[i] : 0.0) + e1 * disk.basisQ1[i] + e2 * disk.basisQ2[i];
    }
    return base;
  };

  // Hard Guard #5 gate: refuse 2D inversion whenever cone is degenerate or ill-conditioned.
  const canInvert =
    disk.isInvertible2D &&
    (!('canInvert2D' in disk) || disk.canInvert2D) &&
    disk.rank === 2;
  if (!canInvert) {
    return Object.freeze({
      valid: false,
      rank: disk.rank,
      guidanceScale: 1.0,
      scoreTemp: 1.0,
      lambdaU: 0.0,
      lambdaV: 0.0,
      clampedWBoundary: false,
      clampedTauBoundary: false,
      clampedToUiBounds: false,
      eHat: buildBaseEHat(),
      residualNorm: 0.0,
      reason:
        disk.fallbackNotice ??
        '2D steering inversion refused: cone rank < 2 or ill-conditioned.',
    });
  }

  const dx = x2D[0] - disk.eCond2D[0];
  const dy = x2D[1] - disk.eCond2D[1];
  const u1 = disk.rayU2D[0];
  const u2 = disk.rayU2D[1];
  const v1 = disk.rayV2D[0];
  const v2 = disk.rayV2D[1];

  const det = u1 * v2 - u2 * v1;
  if (!Number.isFinite(det) || Math.abs(det) <= 1e-18) {
    return Object.freeze({
      valid: false,
      rank: 1,
      guidanceScale: 1.0,
      scoreTemp: 1.0,
      lambdaU: 0.0,
      lambdaV: 0.0,
      clampedWBoundary: false,
      clampedTauBoundary: false,
      clampedToUiBounds: false,
      eHat: buildBaseEHat(),
      residualNorm: Math.hypot(dx, dy),
      reason: '2D steering inversion refused: singular 2x2 plane basis determinant.',
    });
  }

  // Exact closed-form solution of B_2 [lambda_u, lambda_v]^T = Delta_2D
  // (algebraically identical to (B^T B)^-1 B^T Delta on the coplanar section).
  const rawLambdaU = (v2 * dx - v1 * dy) / det;
  const rawLambdaV = (-u2 * dx + u1 * dy) / det;

  let lambdaU = rawLambdaU;
  let lambdaV = rawLambdaV;
  let clampedWBoundary = false;
  let clampedTauBoundary = false;

  // Enforce non-negative cone quadrant (lambda_u >= 0 => w >= 1, lambda_v >= 0 => tau <= 1)
  // via minimum-Euclidean-residual projection onto boundary rays when outside the cone.
  if (rawLambdaU < 0.0 || rawLambdaV < 0.0) {
    const uNormSq = u1 * u1 + u2 * u2;
    const vNormSq = v1 * v1 + v2 * v2;

    // Candidate A: boundary ray v (lambda_u = 0, w = 1).
    const candV = vNormSq > 0.0 ? Math.max(0.0, (dx * v1 + dy * v2) / vNormSq) : 0.0;
    const errAX = dx - candV * v1;
    const errAY = dy - candV * v2;
    const distASq = errAX * errAX + errAY * errAY;

    // Candidate B: boundary ray u (lambda_v = 0, tau = 1).
    const candU = uNormSq > 0.0 ? Math.max(0.0, (dx * u1 + dy * u2) / uNormSq) : 0.0;
    const errBX = dx - candU * u1;
    const errBY = dy - candU * u2;
    const distBSq = errBX * errBX + errBY * errBY;

    if (distASq <= distBSq) {
      lambdaU = 0.0;
      lambdaV = candV;
      clampedWBoundary = true;
      clampedTauBoundary = candV === 0.0 && rawLambdaV < 0.0;
    } else {
      lambdaU = candU;
      lambdaV = 0.0;
      clampedTauBoundary = true;
      clampedWBoundary = candU === 0.0 && rawLambdaU < 0.0;
    }
  }

  // Exact inverse bijection: tau = 1 / (1 + lambda_v), w = 1 + lambda_u / (1 + lambda_v).
  let scoreTemp = 1.0 / (1.0 + lambdaV);
  let guidanceScale = 1.0 + lambdaU * scoreTemp;
  let clampedToUiBounds = false;

  if (guidanceScale > wMax) {
    guidanceScale = wMax;
    clampedToUiBounds = true;
  } else if (guidanceScale < 1.0) {
    guidanceScale = 1.0;
    clampedWBoundary = true;
  }

  if (scoreTemp < tauMin) {
    scoreTemp = tauMin;
    clampedToUiBounds = true;
  } else if (scoreTemp > 1.0) {
    scoreTemp = 1.0;
    clampedTauBoundary = true;
  }

  const finalLambdaU = (guidanceScale - 1.0) / scoreTemp;
  const finalLambdaV = 1.0 / scoreTemp - 1.0;

  // Reconstruct 16D steered target e_hat from final consistent (lambda_u, lambda_v).
  const eHat = new Float64Array(dim);
  if (hasFullContext) {
    for (let i = 0; i < dim; i++) {
      eHat[i] = disk.eCond[i] + finalLambdaU * disk.rayU[i] + finalLambdaV * disk.rayV[i];
    }
  } else {
    const recX = disk.eCond2D[0] + finalLambdaU * u1 + finalLambdaV * v1;
    const recY = disk.eCond2D[1] + finalLambdaU * u2 + finalLambdaV * v2;
    for (let i = 0; i < dim; i++) {
      eHat[i] =
        (cPerp !== undefined ? cPerp[i] : 0.0) + recX * disk.basisQ1[i] + recY * disk.basisQ2[i];
    }
  }

  const recX2D = disk.eCond2D[0] + finalLambdaU * u1 + finalLambdaV * v1;
  const recY2D = disk.eCond2D[1] + finalLambdaU * u2 + finalLambdaV * v2;
  const residualNorm = Math.hypot(recX2D - x2D[0], recY2D - x2D[1]);

  return Object.freeze({
    valid: true,
    rank: 2,
    guidanceScale,
    scoreTemp,
    lambdaU: finalLambdaU,
    lambdaV: finalLambdaV,
    clampedWBoundary,
    clampedTauBoundary,
    clampedToUiBounds,
    eHat,
    residualNorm,
    reason: null,
  });
}

// ============================================================================
// `A-17` ZERO CONTRACTION-ROW HALVING TRUTH TABLE (`Audit §4.4`)
// ============================================================================

function resolveA17ContractId(config: SigmaA17SteeringConfig): SigmaA17RowContract['id'] {
  if ('contractId' in config) {
    return config.contractId;
  }
  if ('mode' in config) {
    return config.mode;
  }
  const { cfgKind, tempKind } = config;
  if (cfgKind === 'prenorm_lcfg' && tempKind === 'prenorm_lt') {
    throw new Error(
      'Invalid A-17 steering composition: pre-norm LCFG and pre-norm LT are uncomposed (arxiv.tex:2952-3052).',
    );
  }
  if (cfgKind === 'prenorm_lcfg') {
    return 'prenorm_lcfg';
  }
  if (tempKind === 'prenorm_lt') {
    return cfgKind === 'emb_cfg' ? 'prenorm_lt_with_emb_cfg' : 'prenorm_lt';
  }
  return cfgKind === 'emb_cfg' ? 'emb_cfg_with_st' : 'unguided_or_st';
}

/**
 * Returns the exact `softmax + p @ E_tilde` contraction row count from the `§4.4` `A-17`
 * zero-halving truth table for block length `LPrime`:
 *   - Unguided / ST: `L'` (`selfCondActive: false | true`)
 *   - Embedding-space CFG +/- ST: `2 * L'` (`selfCondActive: false | true`)
 *   - Pre-norm LCFG: `L'` without SC, `2 * L'` with active SC (ZERO halving!)
 *   - Pre-norm LT: `L'` without SC, `2 * L'` with active SC (DOUBLED vs ST!)
 *   - Pre-norm LT + Embedding-space CFG: `2 * L'` without SC, `3 * L'` with active SC
 *   - Pre-norm LCFG + Pre-norm LT: throws Error (uncomposed).
 */
export function getA17SoftmaxRowCount(
  LPrime: number,
  config: SigmaA17SteeringConfig,
): number {
  if (!Number.isInteger(LPrime) || LPrime < 1) {
    throw new RangeError(`Invalid block length LPrime=${String(LPrime)}: expected positive integer.`);
  }
  const contractId = resolveA17ContractId(config);
  const contracts = buildSigmaA17RowContracts(LPrime);
  const match = contracts.find((entry) => entry.id === contractId);
  if (!match) {
    throw new RangeError(`Unknown A-17 contract id "${String(contractId)}".`);
  }
  return config.selfCondActive ? match.rowsWithSc : match.rowsWithoutSc;
}

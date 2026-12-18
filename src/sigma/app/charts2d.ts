/**
 * Native-2D Editorial Instruments (Views 5, 6, 7) & View 3 Paired 2D Panels (`A-16`, `A-37`)
 * for NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/app/charts2d.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md`
 *   (§4.4, §4.5, §5.1, §5.2, §5.4, §6.1, §6.2, §6.3, §11.1 Views 3, 5, 6, 7, §12, §13.3).
 *
 * Implements all 5 pure-2D SVG/HTML editorial instruments on Sigma's `#F7F8FA` drafting-table canvas:
 *   1. View 5 — `Masks & Stride` (`renderMasksStrideView2D`):
 *        Interactive L-shaped `(Active Query x Key)` Mask Atlas (`M1–M5`, `M3-alt`, `M_III_A`),
 *        Layer-`N_L` Ops 4–10 blackout (`94.59% / 96.15%` dead dense saved), `A-30` `M3 <-> M3-alt`
 *        `1x` prefix-conservation toggle, `A-29` predicate cell inspector + lazy single-head `A_bh`
 *        overlay (strictly `MASKED`, never non-finite), and `A-46` `L'`-slot commit-stride ribbon.
 *   2. View 6 — `Spec & KV` (`renderSpecKvView2D`):
 *        Windowed 24-entry persistent KV tail rail + 17-bit discrete Return Valve (`A-48`),
 *        ochre Pending Bonus Shuttle (`k_pend = 1` lazy `III-A`/`III-B` vs. `k_pend = 0` HF eager),
 *        Schedule `III-A <-> III-B` parity odometer (`2L' + 1` rows & exact pairs), diagonal `+1`
 *        causal prediction arcs, `$a = 0$` bonus-origin wire, `< 1 ms` draggable `A-54` mismatch
 *        scissor (`+a` retained / `L' - a` evicted, NEVER `+(a+1)`!), Paper LoRA vs. HF Zero-LoRA
 *        card (`[SPEC EXTRAP: 91.48% / 90.26%]`), and `O(T)` vs. `O(L')` parameterized ratio bar.
 *   3. View 7 — `Mode D & Rooflines` (`renderModeDRooflinesView2D`):
 *        Permanent `PAPER-ONLY (ABSENT IN HF modeling_nemotron_labs_sigma.py)` plaque, Hero `A-57`
 *        cooperative `<= 8 ms`/slice `FP64` NELBO Calorimeter (`K_diff = 128` + `K_rec = 8` at
 *        finite learned `gamma_0` with `sigma_0 > 0`, instant `L_prior`, exclusive `SNR'(t)` beacon,
 *        `264 vs. 128` contraction tally, Draw-Order Shuffle `< 1e-14`, Welford SE badged
 *        `i.i.d. diagnostic approximation`, `4x Replicate SE`), `A-58` non-inequality dual-density
 *        comparator + bipolar `Delta_cross,l` strip, `A-59` `L_cand != L'` ranker + `A-60` sphere
 *        drilldown, and `A-67` strictly linear 5-mode rooflines (`Mini` vs. `Prod 65k Spec-Scale
 *        Mirror` to `T = 65,536` with `T_cross` & `2 * T_cross` pins).
 *   4. View 3 Paired 2D Panel 1 — `A-16` Coplanar Section Disk (`renderView3SteeringDisk2D`):
 *        Exact 2D section disk (`r_sec = sqrt(1 - d_perp^2)`), rays `u`/`v`, bounded UI slider box
 *        vs. clipped unbounded cone wedge, `< 1 ms` pointer drag inversion (`invertSteeringPoint2D`),
 *        boundary-ray guards, and Guard #5 rank `2 | 1 | 0` + `kappa_2(B)` 1D line fallback.
 *   5. View 3 Paired 2D Panel 2 — `A-37` Unit-Power Quadrant (`renderView3UnitPowerQuadrant2D`):
 *        `P_B = 32` `FP64` De Casteljau `alpha(t)^2 + sigma(t)^2 = 1` quadrant + `G1/G2/G3`
 *        shape-independence ruler + quiet `Sign Flip c_z < 0` pill (`U1: tau < kappa`, `U2: tau < eta`).
 *   6. Pure Node-testable `collectCharts2DTextAudit(...)` certifying zero forbidden strings across
 *        all 5 surfaces and their edge states without requiring a browser DOM.
 *
 * 100% clean-room original TypeScript — zero runtime npm deps, zero ambient RNG,
 * zero sibling imports, zero edits to shared/render files.
 */

import {
  buildRooflineSweep,
  computeProdSpecMetrics,
  SPEC_FORMULA_BADGE,
  type SigmaFiveModeRooflineResult,
  type SigmaModeRooflineEntry,
  type SigmaRooflineRegime,
  type SigmaRooflineSweepResult,
} from '../archReadouts';
import {
  buildSigmaAttentionMask,
  computeExactAttentionPairs,
  computeLayerNLDeadDenseFraction,
  computeModeCPairParity,
  SIGMA_LAYER_NL_OPERATORS,
  type SigmaLayerNLDeadDenseResult,
  type SigmaModeCPairParityResult,
} from '../attention';
import {
  assembleLayer0Continuous,
  createKvCacheSlab,
  embedCleanTokens,
  encodeCleanTokensToKvCache,
  runBackboneForward,
} from '../forward';
import {
  computeModeCKvToLatentMetrics,
  evaluateModeCScissor,
  runModeCRound,
  type SigmaModeCDrafterMode,
  type SigmaModeCKvToLatentMetrics,
  type SigmaModeCRoundSnapshot,
  type SigmaModeCSchedule,
  type SigmaModeCScissorResultEx,
} from '../modeC';
import {
  runModeDSync,
  SIGMA_MODE_D_DEFAULT_K_DIFF,
  SIGMA_MODE_D_DEFAULT_K_REC,
  SIGMA_MODE_D_ENDPOINT_LABEL,
  SIGMA_MODE_D_WELFORD_BADGE,
  verifyDrawOrderShuffleInvariance,
  type SigmaModeDDrawOrderInvarianceResult,
  type SigmaModeDRankCandidateEx,
  type SigmaModeDReplicateSEResult,
  type SigmaModeDResultEx,
} from '../modeD';
import { createSigmaPrng, deriveSigmaSeed } from '../prng';
import {
  alphaFromGammaFp64,
  buildTimeGrid,
  checkSignFlip,
  computeDeltaVarFp64,
  computeModeDSnrPrimeFp64,
  computePriorLossFp64,
  evalBernsteinDeCasteljauFp64,
  sigmaFromGammaFp64,
  type SigmaTimeGrid,
} from '../schedule';
import {
  findForbiddenSigmaString,
  formatSigmaCellValue,
  SIGMA_COLOR_HEX,
} from '../scene/provenance';
import {
  SIGMA_MODE_D_PAPER_ONLY_PLAQUE,
  SIGMA_STEERING_CONE_LABEL,
  type SigmaSpatialScene,
  type SigmaSteeringSubtab,
} from '../scene/types';
import {
  createSigmaSession,
  KV_TAIL_RAIL_MAX_ENTRIES,
  type SigmaBranchState,
  type SigmaKvTailRailEntry,
  type SigmaSession,
} from '../session';
import {
  decodeSigmaToken,
  decodeSigmaTokens,
  SIGMA_BOS_TOKEN_ID,
  SIGMA_MINI_CONFIGS,
  SIGMA_PROD_CONFIGS,
  SIGMA_STEERING_CLIP_RADIUS,
} from '../spec';
import {
  analyzeSteeringConeAndDisk2D,
  invertSteeringPoint2D,
  type SigmaCoplanarDisk2DExtended,
} from '../steering';
import type {
  SigmaCoplanarDisk2D,
  SigmaKvHistBytes,
  SigmaMaskKind,
  SigmaMaskMatrix,
  SigmaMode,
  SigmaModeDProgress,
  SigmaModeDResult,
  SigmaModelScale,
  SigmaSamplerKind,
  SigmaSignFlipStatus,
  SigmaSteeringConeGeometry,
  SigmaSteeringInversionResult,
  SigmaSteeringRank,
  SigmaStreamBranch,
  SigmaTimeGridKind,
  SigmaWeights,
} from '../types';
import {
  createDefaultSigmaAppState,
  type SigmaAppState,
  type SigmaCharts2DSurfaceKind,
  type SigmaMasksLayerMode,
  type SigmaModeDCandidateLen,
  type SigmaModeDKappaFb,
  type SigmaModeDScaleMode,
} from './types';

// ============================================================================
// 1. EDITORIAL DESIGN SYSTEM, CLEAN-STRING GUARD & SAFE NUMERIC FORMATTERS
// ============================================================================

const SIGMA_CHARTS2D_STYLE_ID = 'sigma-charts2d-editorial-styles';

const C2D_PALETTE = Object.freeze({
  bg: SIGMA_COLOR_HEX.draftingPaper,
  surface: '#FFFFFF',
  surfaceMuted: '#F8FAFC',
  surfaceSubtle: '#F1F5F9',
  border: '#E2E8F0',
  borderStrong: '#CBD5E1',
  ink: '#1E293B',
  inkMuted: '#475569',
  inkSubtle: '#64748B',
  cobalt: SIGMA_COLOR_HEX.stream1Cobalt,
  cobaltSoft: '#EBF2F8',
  oxide: SIGMA_COLOR_HEX.stream2Oxide,
  oxideSoft: '#FCEEEC',
  emerald: SIGMA_COLOR_HEX.emeraldSelfCond,
  emeraldSoft: '#EAF6F1',
  violet: SIGMA_COLOR_HEX.violetQuarantine,
  violetSoft: '#F3EFFA',
  ochre: SIGMA_COLOR_HEX.ochreWeir,
  ochreSoft: '#FDF6EA',
  teal: SIGMA_COLOR_HEX.tealPrunedLive,
  tealSoft: '#EBF7F6',
  crimson: SIGMA_COLOR_HEX.crimsonFault,
  crimsonSoft: '#FEF2F2',
  slate: SIGMA_COLOR_HEX.otherMassSlate,
  grid: SIGMA_COLOR_HEX.softGridShell,
});

const FONT_SANS =
  "-apple-system, BlinkMacSystemFont, 'Inter', 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
const FONT_MONO =
  "ui-monospace, 'SFMono-Regular', 'JetBrains Mono', Menlo, Monaco, Consolas, monospace";

/** Guarantee zero forbidden tokens (`Infinity`, `∞`, `NaN`, `undefined`) ever reach HTML/SVG/DOM. */
function safeUiText(raw: string): string {
  if (findForbiddenSigmaString(raw) === null) {
    return raw;
  }
  return raw
    .replace(/Infinity/gi, 'unbounded')
    .replace(/∞/g, 'unbounded')
    .replace(/\bNaN\b/g, 'n/a')
    .replace(/\bundefined\b/g, 'n/a');
}

function escapeHtml(raw: string): string {
  const clean = safeUiText(raw);
  return clean
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtFixed(val: number, digits = 3, fallback = 'n/a'): string {
  if (!Number.isFinite(val)) return fallback;
  const d = Math.max(0, Math.min(8, Math.trunc(digits)));
  const clean = Math.abs(val) < 0.5 * Math.pow(10, -d) ? 0 : val;
  return clean.toFixed(d);
}

function fmtSigned(val: number, digits = 3, fallback = 'n/a'): string {
  if (!Number.isFinite(val)) return fallback;
  const d = Math.max(0, Math.min(8, Math.trunc(digits)));
  const clean = Math.abs(val) < 0.5 * Math.pow(10, -d) ? 0 : val;
  const prefix = clean < 0 ? '-' : '+';
  return `${prefix}${Math.abs(clean).toFixed(d)}`;
}

function fmtPct(pct: number, digits = 2, fallback = 'n/a'): string {
  if (!Number.isFinite(pct)) return fallback;
  return `${fmtFixed(pct, digits, fallback)}%`;
}

function fmtSci(val: number, digits = 2, fallback = 'n/a'): string {
  if (!Number.isFinite(val)) return fallback;
  if (val === 0) return `0.${'0'.repeat(Math.max(1, digits))}e+0`;
  return safeUiText(val.toExponential(Math.max(1, Math.min(6, Math.trunc(digits)))));
}

function fmtInt(val: number, fallback = '0'): string {
  if (!Number.isFinite(val)) return fallback;
  return Math.round(val).toLocaleString('en-US');
}

function fmtCompactMetric(val: number, unit = ''): string {
  if (!Number.isFinite(val)) return 'n/a';
  const abs = Math.abs(val);
  const suffix = unit ? ` ${unit}` : '';
  if (abs >= 1e12) return `${fmtFixed(val / 1e12, 2)}T${suffix}`;
  if (abs >= 1e9) return `${fmtFixed(val / 1e9, 2)}G${suffix}`;
  if (abs >= 1e6) return `${fmtFixed(val / 1e6, 2)}M${suffix}`;
  if (abs >= 1e3) return `${fmtFixed(val / 1e3, 2)}K${suffix}`;
  return `${fmtFixed(val, abs >= 10 ? 1 : 2)}${suffix}`;
}

function fmtBytesSafe(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return '0 B';
  if (bytes >= 1024 * 1024 * 1024) {
    const gib = bytes / (1024 * 1024 * 1024);
    return `${fmtFixed(gib, gib >= 10 ? 1 : 2)} GiB`;
  }
  if (bytes >= 1024 * 1024) {
    const mib = bytes / (1024 * 1024);
    return `${fmtFixed(mib, mib >= 100 ? 0 : 1)} MiB`;
  }
  if (bytes >= 1024) {
    const kib = bytes / 1024;
    return Number.isInteger(kib) ? `${kib} KiB` : `${fmtFixed(kib, 1)} KiB`;
  }
  return `${Math.round(bytes)} B`;
}

function fmtConditionNum(kappa: number | null | undefined): string {
  if (kappa === null || kappa === undefined || !Number.isFinite(kappa)) {
    return 'singular';
  }
  if (kappa >= 1e3) {
    return fmtSci(kappa, 2, 'singular');
  }
  return fmtFixed(kappa, 2, 'singular');
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return Math.max(lo, Math.min(hi, v));
}

function safeTokenLabel(tokenId: number): string {
  const raw = decodeSigmaToken(tokenId);
  return safeUiText(raw.length > 10 ? `${raw.slice(0, 9)}..` : raw);
}

/** Idempotently inject museum-grade `#F7F8FA` light-editorial CSS when running in a browser DOM. */
function ensureCharts2DStyles(): void {
  if (typeof document === 'undefined' || !document.head) return;
  if (document.getElementById(SIGMA_CHARTS2D_STYLE_ID)) return;

  const style = document.createElement('style');
  style.id = SIGMA_CHARTS2D_STYLE_ID;
  style.textContent = `
.sigma-c2d-view {
  box-sizing: border-box;
  width: 100%;
  min-height: 100%;
  background: var(--sigma-bg, ${C2D_PALETTE.bg});
  color: var(--sigma-ink, ${C2D_PALETTE.ink});
  font-family: var(--sigma-font-sans, ${FONT_SANS});
  padding: 8px 14px 12px;
}
.sigma-c2d-view *, .sigma-c2d-compact * {
  box-sizing: border-box;
}
.sigma-c2d-shell {
  max-width: 1412px;
  margin: 0 auto;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.sigma-c2d-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 4px 12px;
  padding: 6px 12px;
  background: var(--sigma-surface-strong, rgba(255, 255, 255, 0.94));
  border: 1px solid var(--sigma-border, ${C2D_PALETTE.border});
  border-radius: 9px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}
.sigma-c2d-title-group {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  width: 100%;
  gap: 3px 12px;
  min-width: 0;
}
.sigma-c2d-title {
  margin: 0;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: -0.01em;
  color: ${C2D_PALETTE.ink};
}
.sigma-c2d-subtitle {
  font-size: 11px;
  color: ${C2D_PALETTE.inkMuted};
  line-height: 1.3;
}
.sigma-c2d-plaque-paper-only {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 4px 10px;
  padding: 5px 12px;
  border-radius: 8px;
  background: ${C2D_PALETTE.crimsonSoft};
  border: 1px solid #FCA5A5;
  border-left: 4px solid ${C2D_PALETTE.crimson};
  color: ${C2D_PALETTE.crimson};
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.025em;
}
.sigma-c2d-plaque-note {
  font-weight: 500;
  letter-spacing: 0;
  color: #7F1D1D;
  font-size: 10.5px;
}
.sigma-c2d-grid-2 {
  display: grid;
  grid-template-columns: minmax(0, 1.14fr) minmax(410px, 0.86fr);
  gap: 10px;
  align-items: start;
}
.sigma-c2d-grid-eq {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 10px;
  align-items: start;
}
@media (max-width: 960px) {
  .sigma-c2d-grid-2, .sigma-c2d-grid-eq {
    grid-template-columns: minmax(0, 1fr);
  }
}
.sigma-c2d-col {
  display: flex;
  flex-direction: column;
  gap: 9px;
  min-width: 0;
}
.sigma-c2d-card {
  background: ${C2D_PALETTE.surface};
  border: 1px solid ${C2D_PALETTE.border};
  border-radius: 10px;
  padding: 9px 12px;
  box-shadow: 0 1px 3px rgba(15, 23, 42, 0.035);
  min-width: 0;
}
.sigma-c2d-card-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 4px 8px;
  margin-bottom: 6px;
}
.sigma-c2d-card-title {
  margin: 0;
  font-size: 12px;
  font-weight: 700;
  color: ${C2D_PALETTE.ink};
  letter-spacing: -0.005em;
}
.sigma-c2d-card-sub {
  font-size: 10.5px;
  color: ${C2D_PALETTE.inkMuted};
  line-height: 1.32;
  margin: 0 0 6px;
}
.sigma-c2d-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}
.sigma-c2d-seg {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 2px;
  padding: 2px;
  border-radius: 7px;
  background: ${C2D_PALETTE.surfaceSubtle};
  border: 1px solid ${C2D_PALETTE.border};
}
.sigma-c2d-btn {
  appearance: none;
  border: 1px solid transparent;
  background: transparent;
  color: ${C2D_PALETTE.inkMuted};
  font-family: ${FONT_SANS};
  font-size: 10.5px;
  font-weight: 600;
  line-height: 1.1;
  padding: 4px 7px;
  border-radius: 5px;
  cursor: pointer;
  white-space: nowrap;
  transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
}
.sigma-c2d-btn:hover {
  color: ${C2D_PALETTE.ink};
  background: rgba(255, 255, 255, 0.72);
}
.sigma-c2d-btn.is-active {
  background: #FFFFFF;
  color: ${C2D_PALETTE.cobalt};
  border-color: ${C2D_PALETTE.borderStrong};
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
}
.sigma-c2d-btn-action {
  appearance: none;
  border: 1px solid ${C2D_PALETTE.borderStrong};
  background: #FFFFFF;
  color: ${C2D_PALETTE.ink};
  font-family: ${FONT_SANS};
  font-size: 10.5px;
  font-weight: 600;
  line-height: 1.1;
  padding: 5px 9px;
  border-radius: 6px;
  cursor: pointer;
  white-space: nowrap;
}
.sigma-c2d-btn-action--sm {
  font-size: 10px;
  padding: 3.5px 6px;
  border-radius: 5px;
}
.sigma-c2d-btn-action:hover {
  border-color: ${C2D_PALETTE.cobalt};
  color: ${C2D_PALETTE.cobalt};
  background: ${C2D_PALETTE.cobaltSoft};
}
.sigma-c2d-btn-action.is-primary {
  background: ${C2D_PALETTE.cobalt};
  border-color: ${C2D_PALETTE.cobalt};
  color: #FFFFFF;
}
.sigma-c2d-btn-action.is-primary:hover {
  background: #224B6E;
  color: #FFFFFF;
}
.sigma-c2d-btn-action.is-danger {
  background: ${C2D_PALETTE.crimsonSoft};
  border-color: #FCA5A5;
  color: ${C2D_PALETTE.crimson};
}
.sigma-c2d-btn-action:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}
.sigma-c2d-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 6px;
  border-radius: 5px;
  font-family: ${FONT_MONO};
  font-size: 9.8px;
  font-weight: 650;
  line-height: 1.28;
  letter-spacing: 0.012em;
  border: 1px solid ${C2D_PALETTE.borderStrong};
  background: ${C2D_PALETTE.surfaceMuted};
  color: ${C2D_PALETTE.ink};
  white-space: normal;
  max-width: 100%;
  overflow-wrap: anywhere;
}
.sigma-c2d-badge[data-tone='cobalt'] {
  background: ${C2D_PALETTE.cobaltSoft};
  border-color: #B8CFE3;
  color: ${C2D_PALETTE.cobalt};
}
.sigma-c2d-badge[data-tone='emerald'] {
  background: ${C2D_PALETTE.emeraldSoft};
  border-color: #A7DAC7;
  color: ${C2D_PALETTE.emerald};
}
.sigma-c2d-badge[data-tone='oxide'] {
  background: ${C2D_PALETTE.oxideSoft};
  border-color: #EABBB6;
  color: ${C2D_PALETTE.oxide};
}
.sigma-c2d-badge[data-tone='ochre'] {
  background: ${C2D_PALETTE.ochreSoft};
  border-color: #EBD1A7;
  color: #9A5F12;
}
.sigma-c2d-badge[data-tone='violet'] {
  background: ${C2D_PALETTE.violetSoft};
  border-color: #CBBDE3;
  color: ${C2D_PALETTE.violet};
}
.sigma-c2d-badge[data-tone='teal'] {
  background: ${C2D_PALETTE.tealSoft};
  border-color: #A5D8D3;
  color: ${C2D_PALETTE.teal};
}
.sigma-c2d-badge[data-tone='crimson'] {
  background: ${C2D_PALETTE.crimsonSoft};
  border-color: #FCA5A5;
  color: ${C2D_PALETTE.crimson};
}
.sigma-c2d-kv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(96px, 1fr));
  gap: 5px;
}
.sigma-c2d-kpi {
  padding: 5px 7px;
  border-radius: 7px;
  background: ${C2D_PALETTE.surfaceMuted};
  border: 1px solid ${C2D_PALETTE.border};
  display: flex;
  flex-direction: column;
  gap: 2px;
  min-width: 0;
}
.sigma-c2d-kpi-label {
  font-size: 9.2px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.025em;
  color: ${C2D_PALETTE.inkSubtle};
  white-space: normal;
  line-height: 1.2;
  overflow-wrap: break-word;
}
.sigma-c2d-kpi-val {
  font-family: ${FONT_MONO};
  font-size: 11.5px;
  font-weight: 700;
  color: ${C2D_PALETTE.ink};
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.sigma-c2d-svg {
  width: 100%;
  height: auto;
  display: block;
  user-select: none;
  -webkit-user-select: none;
}
.sigma-c2d-speckv-svg {
  max-height: 306px;
  width: auto;
  max-width: 100%;
  margin: 0 auto;
}
.sigma-c2d-svg-wrap {
  border: 1px solid ${C2D_PALETTE.border};
  border-radius: 8px;
  background: #FAFBFD;
  padding: 4px;
  overflow: hidden;
}
.sigma-c2d-table-wrap {
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
}
.sigma-c2d-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 10.5px;
}
.sigma-c2d-table th {
  text-align: left;
  font-size: 9px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.025em;
  color: ${C2D_PALETTE.inkSubtle};
  padding: 4px 5px;
  border-bottom: 1px solid ${C2D_PALETTE.borderStrong};
  white-space: nowrap;
}
.sigma-c2d-table td {
  padding: 4px 5px;
  border-bottom: 1px solid ${C2D_PALETTE.border};
  color: ${C2D_PALETTE.ink};
  vertical-align: middle;
}
.sigma-c2d-table--compact th,
.sigma-c2d-table--compact td {
  padding: 3.5px 4.5px;
  font-size: 10px;
}
.sigma-c2d-mono {
  font-family: ${FONT_MONO};
}
.sigma-c2d-progress-track {
  width: 100%;
  height: 7px;
  border-radius: 999px;
  background: ${C2D_PALETTE.surfaceSubtle};
  border: 1px solid ${C2D_PALETTE.border};
  overflow: hidden;
}
.sigma-c2d-progress-fill {
  height: 100%;
  border-radius: 999px;
  background: linear-gradient(90deg, ${C2D_PALETTE.cobalt}, ${C2D_PALETTE.teal});
  transition: width 80ms linear;
}
.sigma-c2d-callout {
  padding: 5px 8px;
  border-radius: 7px;
  font-size: 10.5px;
  line-height: 1.32;
  border: 1px solid ${C2D_PALETTE.border};
  background: ${C2D_PALETTE.surfaceMuted};
  color: ${C2D_PALETTE.inkMuted};
}
.sigma-c2d-callout[data-tone='ochre'] {
  background: ${C2D_PALETTE.ochreSoft};
  border-color: #EBD1A7;
  color: #7C4A0C;
}
.sigma-c2d-callout[data-tone='emerald'] {
  background: ${C2D_PALETTE.emeraldSoft};
  border-color: #A7DAC7;
  color: #155E44;
}
.sigma-c2d-callout[data-tone='crimson'] {
  background: ${C2D_PALETTE.crimsonSoft};
  border-color: #FCA5A5;
  color: #8F1D1D;
}
.sigma-c2d-compact {
  background: rgba(255, 255, 255, 0.94);
  border: 1px solid ${C2D_PALETTE.borderStrong};
  border-radius: 10px;
  padding: 10px 12px;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
  color: ${C2D_PALETTE.ink};
  font-family: var(--sigma-font-sans, ${FONT_SANS});
  display: flex;
  flex-direction: column;
  gap: 7px;
  min-width: 0;
}
.sigma-c2d-compact-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 5px;
}
.sigma-c2d-compact-title {
  margin: 0;
  font-size: 11.5px;
  font-weight: 700;
  color: ${C2D_PALETTE.ink};
}
.sigma-c2d-compact-foot {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 10px;
  font-family: ${FONT_MONO};
  font-size: 10px;
  color: ${C2D_PALETTE.inkMuted};
}
.sigma-c2d-mask-cell {
  cursor: pointer;
}
.sigma-c2d-scissor-handle {
  cursor: ew-resize;
}
.sigma-c2d-disk-svg[data-invertible='true'] {
  cursor: crosshair;
  touch-action: none;
}
.sigma-c2d-disk-svg[data-invertible='false'] {
  cursor: not-allowed;
}
`;
  document.head.appendChild(style);
}

// ============================================================================
// 2. EXPORTED INTERFACES & HANDLE CONTRACTS
// ============================================================================

export interface SigmaCharts2DRenderHandle {
  readonly surface: SigmaCharts2DSurfaceKind;
  readonly root: HTMLElement | null;
  getMarkup(): string;
  destroy(): void;
}

// ---- View 5: Masks & Stride ----

export interface SigmaMasksStrideContext {
  readonly session: SigmaSession;
  readonly state: SigmaAppState;
  readonly cachedPrefixLen?: number;
  readonly cleanRowsK?: number;
  readonly m4IncludeUncond?: boolean;
  readonly inspectedHeadIndex?: number;
  readonly showAttentionWeights?: boolean;
  readonly selectedCell?: { readonly row: number; readonly col: number } | null;
  readonly numDenoisingStepsN?: number;
}

export interface SigmaMasksStrideCallbacks {
  readonly onSelectMask?: (maskKind: SigmaMaskKind) => void;
  readonly onSelectLayerMode?: (layerMode: SigmaMasksLayerMode) => void;
  readonly onChangeStrideS?: (strideS: number) => void;
  readonly onSelectHead?: (headIndex: number) => void;
  readonly onSelectCell?: (cell: { readonly row: number; readonly col: number } | null) => void;
}

export interface SigmaMasksStrideCellInspection {
  readonly row: number;
  readonly col: number;
  readonly queryRole: SigmaStreamBranch;
  readonly keyRole: SigmaStreamBranch;
  readonly isCachedKey: boolean;
  readonly allowed: boolean;
  readonly prunedAtLayerNL: boolean;
  readonly predicateLabel: string;
  readonly predicateRule: string;
  readonly attentionWeightText: string;
  readonly headIndex: number;
  readonly kvHeadIndex: number;
}

export interface SigmaMasksStrideModel {
  readonly scale: SigmaModelScale;
  readonly configId: 'C1' | 'C2';
  readonly numLayers: 26 | 34;
  readonly maskKind: SigmaMaskKind;
  readonly layerMode: SigmaMasksLayerMode;
  readonly blockSize: number;
  readonly strideS: number;
  readonly cachedPrefixLen: number;
  readonly liveBranchPrefixLen: number;
  readonly cleanRowsK: number;
  readonly m4IncludeUncond: boolean;
  readonly candidateLenM5: number;
  readonly numDenoisingStepsN: number;
  readonly mask: SigmaMaskMatrix;
  readonly prunedRows: readonly number[];
  readonly m3Pairs: number;
  readonly m3AltPairs: number;
  readonly m3ConservedPairs: number;
  readonly prodM3ConservedAt4096: number;
  readonly layerNlDeadDense: SigmaLayerNLDeadDenseResult;
  readonly headIndex: number;
  readonly numQueryHeads: number;
  readonly numKvHeads: number;
  readonly showAttentionWeights: boolean;
  readonly attentionWeights: Float32Array | null;
  readonly selectedCell: SigmaMasksStrideCellInspection;
  readonly nominalNfePerToken: number;
  readonly trueNfePerToken: number;
  readonly discardRatioPct: number;
  readonly windowOffsets: readonly number[];
}

// ---- View 6: Spec & KV ----

export interface SigmaSpecKvContext {
  readonly session: SigmaSession;
  readonly state: SigmaAppState;
  readonly round?: SigmaModeCRoundSnapshot | null;
  readonly forcedScissorA?: number | null;
  readonly kvTailRail?: readonly SigmaKvTailRailEntry[];
  readonly bHistBytes?: SigmaKvHistBytes;
}

export interface SigmaSpecKvCallbacks {
  readonly onSelectSchedule?: (schedule: SigmaModeCSchedule) => void;
  readonly onSelectDrafter?: (drafter: SigmaModeCDrafterMode) => void;
  readonly onChangeScissorA?: (a: number | null) => void;
  readonly onChangeBHistBytes?: (bHist: SigmaKvHistBytes) => void;
  readonly onRunNewRound?: () => void;
}

export interface SigmaSpecKvModel {
  readonly scale: SigmaModelScale;
  readonly configId: 'C1' | 'C2';
  readonly schedule: SigmaModeCSchedule;
  readonly drafterMode: SigmaModeCDrafterMode;
  readonly bHistBytes: SigmaKvHistBytes;
  readonly atCapacity: boolean;
  readonly sourceLabel: string;
  readonly round: SigmaModeCRoundSnapshot;
  readonly scissor: SigmaModeCScissorResultEx;
  readonly forcedScissorA: number | null;
  readonly pairParity: SigmaModeCPairParityResult;
  readonly kvTailRail: readonly SigmaKvTailRailEntry[];
  readonly kvMetricsAt4096: SigmaModeCKvToLatentMetrics;
  readonly kvMetricsAtCurr: SigmaModeCKvToLatentMetrics;
  readonly prod3bDrafterHeadPct: number;
  readonly prod8bDrafterHeadPct: number;
  readonly activeDrafterHeadPct: number;
  readonly draftTokenTexts: readonly string[];
  readonly verifyTokenTexts: readonly string[];
}

// ---- View 7: Mode D & Rooflines ----

export interface SigmaModeDCandidatePreset {
  readonly id: string;
  readonly label: string;
  readonly tokenIds: readonly number[];
  readonly text: string;
  readonly charLength: number;
}

export interface SigmaModeDRooflinesContext {
  readonly session: SigmaSession;
  readonly state: SigmaAppState;
  readonly progress?: SigmaModeDProgress | null;
  readonly result?: SigmaModeDResultEx | SigmaModeDResult | null;
  readonly replicateResult?: SigmaModeDReplicateSEResult | null;
  readonly shuffleResult?: SigmaModeDDrawOrderInvarianceResult | null;
  readonly rankedCandidates?: readonly SigmaModeDRankCandidateEx[] | null;
  readonly selectedCandidateId?: string | null;
  readonly rooflineMetric?: 'bytes' | 'flops' | 'calls';
}

export interface SigmaModeDRooflinesCallbacks {
  readonly onSourceChanged?: () => void;
  readonly onRunModeD?: (req?: {
    readonly lCand?: SigmaModeDCandidateLen;
    readonly kappaFb?: SigmaModeDKappaFb;
    readonly candidateTokenIds?: readonly number[];
  }) => void;
  readonly onCancelModeD?: () => void;
  readonly onRunReplicateSE?: (replicates?: number) => void;
  readonly onRunDrawOrderShuffle?: (
    shuffleResult: SigmaModeDDrawOrderInvarianceResult | null,
  ) => void;
  readonly onSelectCandidateLen?: (lCand: SigmaModeDCandidateLen) => void;
  readonly onSelectKappaFb?: (kappaFb: SigmaModeDKappaFb) => void;
  readonly onSelectScaleMode?: (scaleMode: SigmaModeDScaleMode) => void;
  readonly onSelectRooflineMetric?: (metric: 'bytes' | 'flops' | 'calls') => void;
  readonly onSelectCandidate?: (candidateId: string, tokenIds: readonly number[]) => void;
  readonly onRunCandidateRanker?: () => void;
  readonly onDrilldownToSphere?: (candidateId: string, drawIndex: number, slotIndex: number) => void;
}

export interface SigmaModeDRooflinesModel {
  readonly scale: SigmaModelScale;
  readonly configId: 'C1' | 'C2';
  readonly blockSize: number;
  readonly lCand: SigmaModeDCandidateLen;
  readonly kappaFb: SigmaModeDKappaFb;
  readonly scaleMode: SigmaModeDScaleMode;
  readonly bHistBytes: SigmaKvHistBytes;
  readonly running: boolean;
  readonly requestGenId: number;
  readonly gamma0: number;
  readonly gamma1: number;
  readonly sigma0: number;
  readonly deltaVarGamma1: number;
  readonly instantLPrior: number;
  readonly snrPrimeMid: number;
  readonly snrPrimeCurve: readonly { readonly t: number; readonly snrPrime: number }[];
  readonly kDiff: number;
  readonly kRec: number;
  readonly contractionCountActive: number;
  readonly forwardPassCountActive: number;
  readonly contractionCountK2: number;
  readonly forwardPassCountK2: number;
  readonly contractionCountK1: number;
  readonly forwardPassCountK1: number;
  readonly progress: SigmaModeDProgress | null;
  readonly result: SigmaModeDResult | null;
  readonly replicateResult: SigmaModeDReplicateSEResult | null;
  readonly shuffleResult: SigmaModeDDrawOrderInvarianceResult | null;
  readonly candidates: readonly SigmaModeDCandidatePreset[];
  readonly rankedCandidates: readonly SigmaModeDRankCandidateEx[] | null;
  readonly selectedCandidateId: string;
  readonly rooflineMetric: 'bytes' | 'flops' | 'calls';
  readonly rooflineSweep: SigmaRooflineSweepResult;
  readonly rooflineSnapshot: SigmaFiveModeRooflineResult;
  readonly prod3bCrossovers: { readonly tCross: number; readonly twoTCross: number };
  readonly prod8bCrossovers: { readonly tCross: number; readonly twoTCross: number };
}

// ---- View 3 Paired 2D Panels ----

export interface SigmaSteeringDisk2DContext {
  readonly readOnly?: boolean;
  readonly disk: SigmaCoplanarDisk2D | SigmaCoplanarDisk2DExtended;
  readonly cone?: SigmaSteeringConeGeometry;
  readonly guidanceScale: number;
  readonly scoreTemp: number;
  readonly wMax: number;
  readonly tauMin: number;
  readonly rClip?: number;
  readonly subtab?: SigmaSteeringSubtab;
  readonly lastInversion?: SigmaSteeringInversionResult | null;
}

export interface SigmaSteeringDisk2DCallbacks {
  readonly onSteeringDrag?: (
    w: number,
    tau: number,
    inversion: SigmaSteeringInversionResult,
  ) => void;
  readonly onSteeringDragEnd?: () => void;
  readonly onBoundaryClampNotice?: (notice: string | null) => void;
}

export interface SigmaSteeringDisk2DModel {
  readonly disk: SigmaCoplanarDisk2D | SigmaCoplanarDisk2DExtended;
  readonly rank: SigmaSteeringRank;
  readonly canInvert2D: boolean;
  readonly conditionNumber: number | null;
  readonly rSec: number;
  readonly dPerp: number;
  readonly rClip: number;
  readonly w: number;
  readonly tau: number;
  readonly wMax: number;
  readonly tauMin: number;
  readonly lambdaU: number;
  readonly lambdaV: number;
  readonly normEHat: number;
  readonly escapesUnitBall: boolean;
  readonly rankBadge: string;
  readonly fallbackNotice: string | null;
  readonly clampNotice: string | null;
  readonly subtab: SigmaSteeringSubtab;
}

export interface SigmaUnitPowerQuadrant2DContext {
  readonly readOnly?: boolean;
  readonly bernsteinIncrements: Float64Array | readonly number[];
  readonly gammaBounds: readonly [number, number];
  readonly samplerKind: SigmaSamplerKind;
  readonly timeGridKind?: SigmaTimeGridKind;
  readonly steps?: number;
  readonly activeStepIndex?: number;
  readonly gammaT: number;
  readonly gammaS: number;
  readonly scoreTemp: number;
  readonly latentDim?: number;
  readonly modelScale?: SigmaModelScale;
}

export interface SigmaUnitPowerQuadrant2DCallbacks {
  readonly onSelectTimeGrid?: (grid: SigmaTimeGridKind) => void;
  readonly onSelectSampler?: (sampler: SigmaSamplerKind) => void;
}

export interface SigmaUnitPowerQuadrant2DModel {
  readonly samplerKind: SigmaSamplerKind;
  readonly timeGridKind: SigmaTimeGridKind;
  readonly steps: number;
  readonly gamma0: number;
  readonly gamma1: number;
  readonly gammaT: number;
  readonly gammaS: number;
  readonly scoreTemp: number;
  readonly activeSignFlip: SigmaSignFlipStatus;
  readonly u1SignFlip: SigmaSignFlipStatus;
  readonly u2SignFlip: SigmaSignFlipStatus;
  readonly curvePoints: readonly {
    readonly t: number;
    readonly gamma: number;
    readonly alpha: number;
    readonly sigma: number;
    readonly unitPowerSum: number;
  }[];
  readonly gridG1: SigmaTimeGrid;
  readonly gridG2: SigmaTimeGrid;
  readonly gridG3: SigmaTimeGrid;
  readonly currentPoint: { readonly alpha: number; readonly sigma: number };
  readonly nextPoint: { readonly alpha: number; readonly sigma: number };
  readonly maxUnitPowerError: number;
}

// ---- Text Audit Report ----

export interface SigmaCharts2DTextAuditHit {
  readonly token: string;
  readonly excerpt: string;
}

export interface SigmaCharts2DTextAuditEntry {
  readonly surface: SigmaCharts2DSurfaceKind;
  readonly variant: string;
  readonly markupLength: number;
  readonly extractedTextCount: number;
  readonly forbiddenHits: readonly SigmaCharts2DTextAuditHit[];
  readonly markup: string;
}

export interface SigmaCharts2DTextAuditReport {
  readonly ok: boolean;
  readonly totalSurfacesAudited: number;
  readonly totalForbiddenHits: number;
  readonly entries: readonly SigmaCharts2DTextAuditEntry[];
}

// ============================================================================
// 3. SHARED READ-ONLY PREVIEW HELPERS & BOUNDED MEMO CACHES
// ============================================================================

const DEFAULT_PREVIEW_PROMPT: readonly number[] = Object.freeze([
  SIGMA_BOS_TOKEN_ID,
  6,  // 'the'
  64, // 'model'
  67, // 'stream'
  70, // 'latent'
  75, // 'sphere'
]);

// One entry per live owner: detaching a branch also releases its previews.
const attentionCache = new WeakMap<SigmaBranchState, { key: string; head: Float32Array }>();
const roundCache = new WeakMap<SigmaBranchState, { key: string; round: SigmaModeCRoundSnapshot }>();

const CONTAINER_CLEANUP = new WeakMap<HTMLElement, () => void>();

function registerContainerCleanup(container: HTMLElement, cleanup: () => void): void {
  const prev = CONTAINER_CLEANUP.get(container);
  if (prev) prev();
  CONTAINER_CLEANUP.set(container, cleanup);
}

function getPreviewPromptForBranch(branch: SigmaBranchState, minLen = 6): readonly number[] {
  if (branch.committedTokens.length >= minLen) {
    return branch.committedTokens.slice(0, Math.min(12, branch.committedTokens.length));
  }
  if (branch.promptTokenIds.length >= 2) {
    return branch.promptTokenIds;
  }
  return DEFAULT_PREVIEW_PROMPT;
}

/**
 * Computes lazy single-head GQA attention weights `[numQueries, numKeys]` using the real
 * miniature Sigma backbone on an isolated read-only slice (zero mutation of `session`).
 */
function computeLazyHeadAttentionWeights(
  weights: SigmaWeights,
  branch: SigmaBranchState,
  mask: SigmaMaskMatrix,
  prunedRows: readonly number[],
  layerMode: SigmaMasksLayerMode,
  headIndex: number,
): Float32Array {
  const cfg = weights.config;
  const T = mask.cachedPrefixLen;
  const qRows = mask.numQueries;
  const safeHead = clamp(Math.trunc(headIndex), 0, cfg.numAttentionHeads - 1);
  const captureLayer = layerMode === 'focus' ? Math.max(1, Math.floor(cfg.numHiddenLayers / 2)) : cfg.numHiddenLayers;

  const materialized = branch.kvCache.scale === weights.scale && branch.kvCache.materializedLen >= T;
  const seedSrc = getPreviewPromptForBranch(branch, T);
  const promptTokens = materialized
    ? branch.kvCache.tokenIds.subarray(0, T)
    : Int32Array.from({length: T}, (_, i) => seedSrc[i % seedSrc.length] % cfg.vocabSize);
  const key = JSON.stringify([weights.weightHash, mask.kind, T, qRows, mask.queryRoles, layerMode,
    safeHead, prunedRows, promptTokens, materialized ? branch.kvCache.positionIds.subarray(0,T) : null,
    branch.policy.pruneLayerNL]);
  const cached = attentionCache.get(branch);
  if (cached?.key === key) return cached.head;

  let kvSlab = branch.kvCache;
  if (T > 0 && !materialized) {
    const tempSlab = createKvCacheSlab(weights, Math.max(T + 4, 16), {
      branchId: 'charts2d_preview_kv', weightHash: weights.weightHash,
    });
    encodeCleanTokensToKvCache(promptTokens, tempSlab, weights, {
      pruneLayerNL: true,
      keepLastRowLive: false,
    });
    kvSlab = tempSlab;
  }

  // Construct authentic Stream-1 clean and Stream-2 Layer-0 continuous inputs per query role.
  const d = cfg.hiddenSize;
  const dE = cfg.latentDim;
  const inputHidden = new Float32Array(qRows * d);
  const positionIds = new Int32Array(qRows);
  const prng = createSigmaPrng(deriveSigmaSeed(weights.seed, 'view5_attn', T, qRows));

  const gammaMid = 0.5 * (weights.gammaBounds[0] + weights.gammaBounds[1]);
  let cleanSlot = 0;
  let condSlot = 0;
  let uncondSlot = 0;

  for (let r = 0; r < qRows; r++) {
    const role = mask.queryRoles[r];
    if (role === 'R') {
      const tok = DEFAULT_PREVIEW_PROMPT[(T + cleanSlot) % DEFAULT_PREVIEW_PROMPT.length] % cfg.vocabSize;
      const emb = embedCleanTokens([tok], weights);
      inputHidden.set(emb, r * d);
      positionIds[r] = T + cleanSlot;
      cleanSlot += 1;
    } else {
      const zRow = prng.fillGaussianF64(new Float64Array(dE), 1.0);
      const l0 = assembleLayer0Continuous(zRow, null, gammaMid, false, weights, {
        seqLen: 1,
        measureWeirDelta: false,
      });
      inputHidden.set(l0.hCond, r * d);
      if (role === 'C') {
        positionIds[r] = T + cleanSlot + condSlot;
        condSlot += 1;
      } else {
        positionIds[r] = T + cleanSlot + uncondSlot;
        uncondSlot += 1;
      }
    }
  }

  const zeroOutMask =
    layerMode === 'layer_nl_pruned' && prunedRows.length > 0
      ? { layerIndex: cfg.numHiddenLayers, rowIndices: prunedRows }
      : null;

  const bb = runBackboneForward({
    weights,
    inputHidden,
    mask,
    positionIds,
    kvCache: T > 0 ? { ...kvSlab, materializedLen: T, committedLen: T } : null,
    useDrafterLora: false,
    zeroOutPrunedRowMask: zeroOutMask,
    captureHeadIndex: safeHead,
    captureLayerIndex: captureLayer,
  });

  const weightsArr =
    bb.inspectedHeadWeights ?? new Float32Array(mask.numQueries * mask.numKeys);

  attentionCache.set(branch, { key, head: weightsArr });
  return weightsArr;
}

/**
 * Resolves a Mode C round for View 6 without EVER mutating the user's active session branch.
 * An actual completed round remains inspectable. A preview privately encodes
 * the complete logical prefix, never inventing an incoming bonus. Scratch
 * headroom is not part of the branch and never authorizes another commit.
 */
function resolveReadOnlyModeCRound(
  session: SigmaSession,
  branch: SigmaBranchState,
  scale: SigmaModelScale,
  schedule: SigmaModeCSchedule,
  drafterMode: SigmaModeCDrafterMode,
  explicitRound?: SigmaModeCRoundSnapshot | null,
): SigmaModeCRoundSnapshot {
  if (explicitRound) return explicitRound;
  if (
    branch.mode === 'C' &&
    branch.lastModeCRound &&
    branch.lastModeCRound.committedLenEnd === branch.committedTokens.length &&
    branch.lastModeCRound.kvMaterializedEnd === branch.kvCache.materializedLen &&
    branch.lastModeCRound.scale === scale &&
    branch.lastModeCRound.schedule === schedule &&
    branch.lastModeCRound.drafterMode === drafterMode
  ) {
    return branch.lastModeCRound;
  }

  const weights = session.getWeightsForScale(scale);
  const tokens = branch.committedTokens.length ? branch.committedTokens : DEFAULT_PREVIEW_PROMPT;
  const pending = branch.pendingBonusTokenId;
  const materialized = pending === null ? tokens : tokens.slice(0, -1);
  const key = JSON.stringify([weights.weightHash, schedule, drafterMode, tokens, pending,
    branch.crnSeed, branch.policy, branch.windowIndex, branch.kvCache.materializedLen]);
  const cached = roundCache.get(branch);
  if (cached?.key === key) return cached.round;

  const previewKv = createKvCacheSlab(weights, tokens.length + weights.config.blockSize + 1, {
    branchId: 'charts2d_modec_preview',
  });
  if (materialized.length) {
    encodeCleanTokensToKvCache(materialized, previewKv, weights, {
      pruneLayerNL: branch.policy.pruneLayerNL,
      keepLastRowLive: true,
    });
  }
  if (pending !== null) {
    previewKv.tokenIds[previewKv.materializedLen] = pending;
    previewKv.committedLen = tokens.length;
  }
  const round = runModeCRound({
    weights, kvCache: previewKv, policy: branch.policy,
    schedule, drafterMode, pendingBonusTokenId: pending,
    roundIndex: branch.windowIndex + 1,
    seed: deriveSigmaSeed(branch.crnSeed, 'charts2d_modeC_preview', scale),
  });
  roundCache.set(branch, {key, round});
  return round;
}

// ============================================================================
// 4. VIEW 5 — MASKS & STRIDE (`renderMasksStrideView2D`)
// ============================================================================

function getPrunableCleanRows(mask: SigmaMaskMatrix): number[] {
  // At Layer N_L:
  //   - M4 clean rows R (0..k-1): strictly DEAD in Ops 4-10 (KV write only).
  //   - M1 history rows R (0..q-2, or all rows in history-only encode): DEAD in Ops 4-10.
  //   - M_III_A Row 0 (y_bonus): STRICTLY LIVE (ar_head consumes h_row0^(N_L)) — NEVER pruned!
  if (mask.kind === 'M4') {
    const out: number[] = [];
    for (let r = 0; r < mask.numQueries; r++) {
      if (mask.queryRoles[r] === 'R') out.push(r);
    }
    return out;
  }
  if (mask.kind === 'M1') {
    const out: number[] = [];
    // History-prefix clean rows 0..q-2 are dead at Layer N_L; final row q-1 stays live for next-token ar_head.
    const prunableLimit = Math.max(0, mask.numQueries - 1);
    for (let r = 0; r < prunableLimit; r++) {
      out.push(r);
    }
    return out;
  }
  return [];
}

function describeMaskCellPredicate(
  mask: SigmaMaskMatrix,
  row: number,
  col: number,
  prunedSet: ReadonlySet<number>,
  layerMode: SigmaMasksLayerMode,
): { readonly label: string; readonly rule: string; readonly pruned: boolean } {
  const T = mask.cachedPrefixLen;
  const qRole = mask.queryRoles[row] ?? 'C';
  const kRole = mask.keyRoles[col] ?? 'R';
  const allowed = mask.allow[row * mask.numKeys + col] !== 0;
  const isCached = col < T;
  const isPruned = layerMode === 'layer_nl_pruned' && prunedSet.has(row);

  if (isPruned) {
    return {
      label: allowed ? 'PRUNED AT LAYER N_L (KV WRITE ONLY)' : 'MASKED · ROW PRUNED AT N_L',
      rule: 'Clean append row R at final physical Layer N_L skips Ops 4-10 (W_Q, Attention, W_O, SwiGLU, Head); only Norm_1, W_K, W_V are live (0.000000 delta).',
      pruned: true,
    };
  }

  if (mask.kind === 'M_III_A' && row === 0) {
    return {
      label: allowed ? 'ALLOWED (ROW 0 STRICTLY LIVE AT N_L)' : 'MASKED',
      rule: allowed
        ? 'Mode C Schedule III-A Row 0 (y_bonus) attends cached T_hist + itself causally; Ops 1-10 remain strictly LIVE at Layer N_L because ar_head predicts v_star[0].'
        : 'Causal Row 0 (y_bonus) is masked from future noisy draft slots 1..L_prime (strict Stream-1 isolation).',
      pruned: false,
    };
  }

  if (!allowed) {
    if (mask.kind === 'M3' && qRole === 'U' && isCached) {
      return {
        label: 'MASKED',
        rule: '1x Prefix Conservation (M3): Unconditional CFG branch U is strictly quarantined from cached clean prefix 0..T-1, saving L_prime * T pairs.',
        pruned: false,
      };
    }
    if ((mask.kind === 'M3' || mask.kind === 'M3_alt' || mask.kind === 'M4') && qRole !== kRole) {
      return {
        label: 'MASKED',
        rule: `Cross-branch isolation: Query role ${qRole} cannot attend active key role ${kRole} (blocks C <-> U leakage or future noisy leakage into clean R).`,
        pruned: false,
      };
    }
    return {
      label: 'MASKED',
      rule: `Causal future mask: query row ${row} cannot attend future key column ${col} (strictly lower-triangular on clean R rows).`,
      pruned: false,
    };
  }

  if (isCached) {
    if (mask.kind === 'M3_alt' && qRole === 'U') {
      return {
        label: 'ALLOWED (DUAL-PREFIX COST +L\'*T)',
        rule: 'M3-alt breaks 1x prefix conservation: Unconditional branch U reads cached prefix 0..T-1, costing +L_prime * T extra attention pairs.',
        pruned: false,
      };
    }
    return {
      label: 'ALLOWED',
      rule: `Query role ${qRole} attends cached persistent Stream-1 KV prefix slot k=${col} (0..T-1).`,
      pruned: false,
    };
  }

  if (qRole === 'R') {
    return {
      label: 'ALLOWED',
      rule: `Causal Stream-1 lower triangle: clean query row ${row} attends clean key column ${col} (k <= T + r).`,
      pruned: false,
    };
  }
  if (qRole === 'U') {
    return {
      label: 'ALLOWED',
      rule: 'Bidirectional unconditional block U <-> U (isolated self-block under packed CFG).',
      pruned: false,
    };
  }
  return {
    label: 'ALLOWED',
    rule:
      mask.kind === 'M5'
        ? `Mode D M5 single-block bidirectional candidate attention across full L_cand=${mask.numQueries} (zero L_prime chunking).`
        : 'Stream-2 conditional diffusion C attends active block bidirectionally (plus clean prefix R).',
    pruned: false,
  };
}

export function inspectMaskCell(
  model: Pick<
    SigmaMasksStrideModel,
    'mask' | 'prunedRows' | 'layerMode' | 'attentionWeights' | 'headIndex' | 'numQueryHeads' | 'numKvHeads'
  >,
  row: number,
  col: number,
): SigmaMasksStrideCellInspection {
  const safeRow = clamp(Math.trunc(row), 0, Math.max(0, model.mask.numQueries - 1));
  const safeCol = clamp(Math.trunc(col), 0, Math.max(0, model.mask.numKeys - 1));
  const idx = safeRow * model.mask.numKeys + safeCol;
  const allowed = model.mask.allow[idx] !== 0;
  const prunedSet = new Set(model.prunedRows);
  const pred = describeMaskCellPredicate(model.mask, safeRow, safeCol, prunedSet, model.layerMode);
  const kvGroupSize = Math.max(1, Math.floor(model.numQueryHeads / Math.max(1, model.numKvHeads)));
  const kvHeadIndex = Math.floor(model.headIndex / kvGroupSize);

  let attentionWeightText = 'MASKED';
  if (pred.pruned) {
    attentionWeightText = 'PRUNED (0 ops)';
  } else if (!allowed) {
    attentionWeightText = 'MASKED';
  } else if (model.attentionWeights && idx < model.attentionWeights.length) {
    attentionWeightText = formatSigmaCellValue(model.attentionWeights[idx], 'prob', false);
  } else {
    attentionWeightText = '1.0000 (allow)';
  }

  return Object.freeze({
    row: safeRow,
    col: safeCol,
    queryRole: model.mask.queryRoles[safeRow] ?? 'C',
    keyRole: model.mask.keyRoles[safeCol] ?? 'R',
    isCachedKey: safeCol < model.mask.cachedPrefixLen,
    allowed,
    prunedAtLayerNL: pred.pruned,
    predicateLabel: safeUiText(pred.label),
    predicateRule: safeUiText(pred.rule),
    attentionWeightText: safeUiText(attentionWeightText),
    headIndex: model.headIndex,
    kvHeadIndex,
  });
}

export function buildMasksStrideModel(ctx: SigmaMasksStrideContext): SigmaMasksStrideModel {
  const { session, state } = ctx;
  const scale = state.modelScale;
  const weights = session.getWeightsForScale(scale);
  const cfg = weights.config;
  const branch = session.getActiveBranch();

  const liveBranchPrefixLen = branch.kvCache.materializedLen;
  const cachedPrefixLen = clamp(
    Math.trunc(ctx.cachedPrefixLen ?? (liveBranchPrefixLen > 0 ? Math.min(12, liveBranchPrefixLen) : 6)),
    2,
    14,
  );
  const blockSize = cfg.blockSize; // 8 mini
  const strideS = clamp(Math.trunc(state.commitStrideS), 1, blockSize);
  const cleanRowsK = clamp(Math.trunc(ctx.cleanRowsK ?? Math.min(4, strideS)), 1, blockSize);
  const m4IncludeUncond = ctx.m4IncludeUncond ?? state.policy.usePackedM3;
  const candidateLenM5 = state.modeDLCand;
  const displayM5Len = Math.min(candidateLenM5, 16);
  const maskKind = state.masksKind;
  const layerMode = state.masksLayerMode;
  const headIndex = clamp(Math.trunc(ctx.inspectedHeadIndex ?? 0), 0, cfg.numAttentionHeads - 1);
  const showAttentionWeights = ctx.showAttentionWeights ?? true;

  const mask = buildSigmaAttentionMask({
    kind: maskKind,
    cachedPrefixLen,
    qRows: maskKind === 'M1' ? blockSize : cleanRowsK,
    cleanRows: cleanRowsK,
    blockSize,
    includeUncond: m4IncludeUncond,
    candidateLen: displayM5Len,
  });

  const prunedRows = getPrunableCleanRows(mask);
  const attentionWeights = showAttentionWeights
    ? computeLazyHeadAttentionWeights(weights, branch, mask, prunedRows, layerMode, headIndex)
    : null;

  const m3Pairs = computeExactAttentionPairs('M3', { cachedPrefixLen, blockSize });
  const m3AltPairs = computeExactAttentionPairs('M3_alt', { cachedPrefixLen, blockSize });
  const m3ConservedPairs = m3AltPairs - m3Pairs; // Exact L' * T
  const prodCfg = SIGMA_PROD_CONFIGS[scale];
  const prodM3ConservedAt4096 = prodCfg.blockSize * 4096;

  const layerNlDeadDense = computeLayerNLDeadDenseFraction(cfg);

  const defaultRow =
    maskKind === 'M3' || maskKind === 'M3_alt'
      ? blockSize
      : maskKind === 'M4'
        ? 0
        : 0;
  const defaultCol = maskKind === 'M3' || maskKind === 'M3_alt' ? 0 : cachedPrefixLen;
  const selRow = ctx.selectedCell ? ctx.selectedCell.row : defaultRow;
  const selCol = ctx.selectedCell ? ctx.selectedCell.col : defaultCol;

  const selectedCell = inspectMaskCell(
    {
      mask,
      prunedRows,
      layerMode,
      attentionWeights,
      headIndex,
      numQueryHeads: cfg.numAttentionHeads,
      numKvHeads: cfg.numKeyValueHeads,
    },
    selRow,
    selCol,
  );

  const numDenoisingStepsN = Math.max(
    1,
    Math.trunc(ctx.numDenoisingStepsN ?? branch.lastModeATrace?.numSteps ?? 8),
  );
  const nominalNfePerToken = numDenoisingStepsN / strideS;
  const trueNfePerToken = (numDenoisingStepsN + 1) / strideS;
  const discardRatioPct = ((blockSize - strideS) / blockSize) * 100;
  const windowOffsets = Object.freeze([0, strideS, 2 * strideS]);

  return Object.freeze({
    scale,
    configId: cfg.configId,
    numLayers: cfg.numHiddenLayers,
    maskKind,
    layerMode,
    blockSize,
    strideS,
    cachedPrefixLen,
    liveBranchPrefixLen,
    cleanRowsK,
    m4IncludeUncond,
    candidateLenM5,
    numDenoisingStepsN,
    mask,
    prunedRows: Object.freeze(prunedRows),
    m3Pairs,
    m3AltPairs,
    m3ConservedPairs,
    prodM3ConservedAt4096,
    layerNlDeadDense,
    headIndex,
    numQueryHeads: cfg.numAttentionHeads,
    numKvHeads: cfg.numKeyValueHeads,
    showAttentionWeights,
    attentionWeights,
    selectedCell,
    nominalNfePerToken,
    trueNfePerToken,
    discardRatioPct,
    windowOffsets,
  });
}

function roleColorHex(role: SigmaStreamBranch): string {
  if (role === 'R') return C2D_PALETTE.cobalt;
  if (role === 'U') return C2D_PALETTE.violet;
  return C2D_PALETTE.oxide;
}

function buildMaskAtlasSvg(model: SigmaMasksStrideModel): string {
  const { mask, prunedRows, layerMode, attentionWeights, selectedCell } = model;
  const Q = mask.numQueries;
  const K = mask.numKeys;
  const T = mask.cachedPrefixLen;
  const prunedSet = new Set(prunedRows);

  const cellSize = clamp(Math.floor(470 / Math.max(K, 12)), 14, 24);
  const padLeft = 64;
  const padTop = 58;
  const padRight = 18;
  const padBottom = 26;
  const gridW = K * cellSize;
  const gridH = Q * cellSize;
  const svgW = Math.max(520, padLeft + gridW + padRight);
  const svgH = padTop + gridH + padBottom;

  const parts: string[] = [];
  parts.push(
    `<svg class="sigma-c2d-svg" data-testid="sigma-mask-atlas-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${escapeHtml(
      `L-shaped dual-stream attention mask ${mask.kind} with ${Q} active query rows and ${K} key columns`,
    )}">`,
  );

  // Diagonal hatch pattern for masked cells (never renders -Infinity) + teal prune stripe pattern.
  parts.push(`<defs>
    <pattern id="sigma-c2d-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="6" height="6" fill="#F1F5F9"/>
      <line x1="0" y1="0" x2="0" y2="6" stroke="#CBD5E1" stroke-width="1.2"/>
    </pattern>
    <pattern id="sigma-c2d-prune-stripe" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-35)">
      <rect width="8" height="8" fill="#EBF7F6"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#0F766E" stroke-opacity="0.28" stroke-width="2.4"/>
    </pattern>
    <pattern id="sigma-c2d-eager-stripe" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(-35)">
      <rect width="8" height="8" fill="#FDF6EA"/>
      <line x1="0" y1="0" x2="0" y2="8" stroke="#C67D1E" stroke-opacity="0.32" stroke-width="2.4"/>
    </pattern>
  </defs>`);

  // Top key-section headers (Cached Prefix R vs Active Keys)
  const prefixW = T * cellSize;
  const activeW = Q * cellSize;
  const prefixHeaderText = prefixW >= 88 ? `Cached R (T=${T})` : `R (T=${T})`;
  parts.push(
    `<rect x="${padLeft}" y="10" width="${prefixW}" height="20" rx="4" fill="${C2D_PALETTE.cobaltSoft}" stroke="#B8CFE3" stroke-width="1"/>`,
  );
  parts.push(
    `<text x="${padLeft + prefixW / 2}" y="20" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="9.5" font-weight="700" fill="${C2D_PALETTE.cobalt}">${escapeHtml(
      prefixHeaderText,
    )}</text>`,
  );
  parts.push(
    `<rect x="${padLeft + prefixW + 2}" y="10" width="${Math.max(40, activeW - 2)}" height="20" rx="4" fill="${C2D_PALETTE.oxideSoft}" stroke="#EABBB6" stroke-width="1"/>`,
  );
  parts.push(
    `<text x="${padLeft + prefixW + activeW / 2}" y="20" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="9.5" font-weight="700" fill="${C2D_PALETTE.oxide}">${escapeHtml(
      `Active Keys (Q=${Q})`,
    )}</text>`,
  );

  // Column index ticks (skip penultimate even index in each section to avoid crowding against last tick)
  for (let c = 0; c < K; c++) {
    const cx = padLeft + c * cellSize + cellSize / 2;
    const isCached = c < T;
    const kRole = mask.keyRoles[c];
    const secIdx = isCached ? c : c - T;
    const secLen = isCached ? T : Q;
    const isLastInSec = secIdx === secLen - 1;
    const isPenultimateInSec = secIdx === secLen - 2 && secLen > 2;
    const showTick =
      K <= 20 || secIdx === 0 || isLastInSec || (secIdx % 2 === 0 && !isPenultimateInSec);
    if (showTick) {
      const label = isCached ? `${c}` : `${kRole}${c - T}`;
      parts.push(
        `<text x="${cx}" y="${padTop - 10}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.5" fill="${
          isCached ? C2D_PALETTE.cobalt : roleColorHex(kRole)
        }">${escapeHtml(label)}</text>`,
      );
    }
  }

  // Matrix rows & cells
  for (let r = 0; r < Q; r++) {
    const ry = padTop + r * cellSize;
    const qRole = mask.queryRoles[r];
    const qColor = roleColorHex(qRole);
    const isPrunedRow = layerMode === 'layer_nl_pruned' && prunedSet.has(r);
    const isEagerWasteRow = layerMode === 'layer_nl_eager' && prunedSet.has(r);
    const rowLabel =
      mask.kind === 'M_III_A' && r === 0
        ? 'R0 y_b'
        : `${qRole}${r}`;

    // Left row badge bar + text
    parts.push(
      `<rect x="6" y="${ry + 2}" width="4" height="${Math.max(6, cellSize - 4)}" rx="2" fill="${qColor}"/>`,
    );
    parts.push(
      `<text x="58" y="${ry + cellSize / 2}" text-anchor="end" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="9" font-weight="600" fill="${
        isPrunedRow ? C2D_PALETTE.teal : qColor
      }">${escapeHtml(rowLabel)}</text>`,
    );

    for (let c = 0; c < K; c++) {
      const cx = padLeft + c * cellSize;
      const idx = r * K + c;
      const allowed = mask.allow[idx] !== 0;
      let fill = 'url(#sigma-c2d-hatch)';
      let fillOpacity = 1.0;

      if (isPrunedRow) {
        fill = 'url(#sigma-c2d-prune-stripe)';
      } else if (allowed) {
        fill = qColor;
        if (attentionWeights && idx < attentionWeights.length) {
          const w = clamp(attentionWeights[idx], 0, 1);
          fillOpacity = 0.22 + 0.78 * Math.pow(w, 0.52);
        } else {
          fillOpacity = 0.72;
        }
      }

      const ariaDesc = allowed
        ? `Query ${rowLabel} to key ${c}: ALLOWED`
        : `Query ${rowLabel} to key ${c}: MASKED`;

      parts.push(
        `<rect class="sigma-c2d-mask-cell" data-mask-row="${r}" data-mask-col="${c}" x="${cx + 0.5}" y="${ry + 0.5}" width="${cellSize - 1}" height="${cellSize - 1}" rx="2" fill="${fill}" fill-opacity="${fmtFixed(
          fillOpacity,
          3,
        )}" stroke="${
          isEagerWasteRow && allowed ? C2D_PALETTE.ochre : '#FFFFFF'
        }" stroke-width="${isEagerWasteRow && allowed ? 1.1 : 0.75}" aria-label="${escapeHtml(ariaDesc)}"/>`,
      );
    }

    // Inline blackout / eager-waste banner across clean prunable rows at Layer N_L
    if (isPrunedRow && r === prunedRows[0]) {
      const bandH = prunedRows.length * cellSize;
      const pruneBanner =
        gridW >= 430
          ? `LAYER-N_L PRUNED OPS 4-10 (${fmtPct(model.layerNlDeadDense.percent, 2)} DEAD DENSE · KV WRITE)`
          : `LAYER-N_L PRUNED OPS 4-10 (${fmtPct(model.layerNlDeadDense.percent, 2)} SAVED)`;
      parts.push(
        `<rect x="${padLeft}" y="${ry}" width="${gridW}" height="${bandH}" fill="url(#sigma-c2d-prune-stripe)" fill-opacity="0.78" stroke="${C2D_PALETTE.teal}" stroke-width="1.3" stroke-dasharray="4 3" pointer-events="none"/>`,
      );
      parts.push(
        `<text x="${padLeft + gridW / 2}" y="${ry + bandH / 2}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="${
          gridW >= 400 ? 9 : 8.2
        }" font-weight="700" fill="${C2D_PALETTE.teal}" pointer-events="none">${escapeHtml(
          pruneBanner,
        )}</text>`,
      );
    } else if (isEagerWasteRow && r === prunedRows[0]) {
      const bandH = prunedRows.length * cellSize;
      const eagerBanner =
        gridW >= 410
          ? `HF EAGER: RUNS 7 DEAD OPS ON CLEAN R (${fmtPct(model.layerNlDeadDense.percent, 2)} WASTED)`
          : `HF EAGER: 7 DEAD OPS (${fmtPct(model.layerNlDeadDense.percent, 2)} WASTE)`;
      parts.push(
        `<rect x="${padLeft}" y="${ry}" width="${gridW}" height="${bandH}" fill="url(#sigma-c2d-eager-stripe)" fill-opacity="0.52" stroke="${C2D_PALETTE.ochre}" stroke-width="1.3" stroke-dasharray="4 3" pointer-events="none"/>`,
      );
      parts.push(
        `<text x="${padLeft + gridW / 2}" y="${ry + bandH / 2}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="${
          gridW >= 400 ? 9 : 8.2
        }" font-weight="700" fill="#9A5F12" pointer-events="none">${escapeHtml(
          eagerBanner,
        )}</text>`,
      );
    }
  }

  // Highlight M3 1x prefix conservation quarantine box (U rows x Cached Prefix columns)
  if (mask.kind === 'M3' || mask.kind === 'M3_alt') {
    const uStartY = padTop + model.blockSize * cellSize;
    const uBoxH = model.blockSize * cellSize;
    const isConserved = mask.kind === 'M3';
    const quarantineLabel = isConserved
      ? prefixW >= 115
        ? 'U MASKED (0 pairs)'
        : 'U: 0 pairs'
      : prefixW >= 115
        ? `U LEAKS +${model.m3ConservedPairs}`
        : `+${model.m3ConservedPairs}`;
    parts.push(
      `<rect x="${padLeft}" y="${uStartY}" width="${prefixW}" height="${uBoxH}" fill="none" stroke="${
        isConserved ? C2D_PALETTE.emerald : C2D_PALETTE.crimson
      }" stroke-width="1.8" stroke-dasharray="4 2" pointer-events="none"/>`,
    );
    parts.push(
      `<text x="${padLeft + prefixW / 2}" y="${uStartY + uBoxH / 2}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="${
        isConserved ? C2D_PALETTE.emerald : '#FFFFFF'
      }" pointer-events="none">${escapeHtml(quarantineLabel)}</text>`,
    );
  }

  // Vertical divider separating Cached Prefix (0..T-1) from Active Keys (T..T+Q-1)
  parts.push(
    `<line x1="${padLeft + prefixW}" y1="${padTop - 4}" x2="${padLeft + prefixW}" y2="${padTop + gridH + 4}" stroke="${C2D_PALETTE.ink}" stroke-width="1.5" stroke-dasharray="3 2" pointer-events="none"/>`,
  );

  // Selected cell highlight ring
  const selX = padLeft + selectedCell.col * cellSize;
  const selY = padTop + selectedCell.row * cellSize;
  parts.push(
    `<rect data-role="mask-selection-ring" x="${selX}" y="${selY}" width="${cellSize}" height="${cellSize}" rx="2.5" fill="none" stroke="${C2D_PALETTE.ink}" stroke-width="2" pointer-events="none"/>`,
  );

  // Bottom axis caption
  parts.push(
    `<text x="${padLeft}" y="${svgH - 8}" font-family="${FONT_MONO}" font-size="9" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      `Pi_${mask.kind} = ${fmtInt(mask.allowedPairs)} pairs · ${Q} rows x ${K} keys · Head h=${model.headIndex} (KV g=${selectedCell.kvHeadIndex})`,
    )}</text>`,
  );

  parts.push(`</svg>`);
  return parts.join('');
}

function buildCommitStrideRibbonSvg(model: SigmaMasksStrideModel): string {
  const L = model.blockSize;
  const S = model.strideS;
  const numWindows = 3;
  const maxPos = (numWindows - 1) * S + L;

  const svgW = 540;
  const svgH = 184;
  const padL = 70;
  const padR = 16;
  const usableW = svgW - padL - padR;
  const slotW = usableW / Math.max(maxPos, L);
  const rowH = 30;
  const topY = 30;

  const parts: string[] = [];
  parts.push(
    `<svg class="sigma-c2d-svg" data-testid="sigma-commit-stride-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${escapeHtml(
      `A-46 commit-stride lifecycle ribbon with L_prime=${L} slots and commit stride S=${S}`,
    )}">`,
  );

  // Position ruler header
  parts.push(
    `<text x="${padL}" y="13" font-family="${FONT_MONO}" font-size="9" font-weight="700" fill="${C2D_PALETTE.inkMuted}">${escapeHtml(
      `Global Token Offset Axis (Non-Aligned Window Offsets = (K_win - 1) * S = ${model.windowOffsets.join(', ')})`,
    )}</text>`,
  );
  for (let p = 0; p < maxPos; p++) {
    const px = padL + p * slotW + slotW / 2;
    if (maxPos <= 20 || p % 2 === 0 || p === maxPos - 1) {
      parts.push(
        `<text x="${px}" y="25" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.2" fill="${C2D_PALETTE.inkSubtle}">${p}</text>`,
      );
    }
  }

  for (let w = 0; w < numWindows; w++) {
    const offset = w * S;
    const wy = topY + w * (rowH + 12);
    const xStart = padL + offset * slotW;

    // Row label
    parts.push(
      `<text x="${padL - 8}" y="${wy + rowH / 2 - 4}" text-anchor="end" font-family="${FONT_MONO}" font-size="9.2" font-weight="700" fill="${C2D_PALETTE.ink}">${escapeHtml(
        `Win ${w + 1}`,
      )}</text>`,
    );
    parts.push(
      `<text x="${padL - 8}" y="${wy + rowH / 2 + 7}" text-anchor="end" font-family="${FONT_MONO}" font-size="8.2" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
        `+${offset}`,
      )}</text>`,
    );

    // Subtle offset tick line
    if (w > 0) {
      parts.push(
        `<line x1="${xStart}" y1="${topY - 4}" x2="${xStart}" y2="${wy + rowH + 2}" stroke="${C2D_PALETTE.cobalt}" stroke-width="1" stroke-dasharray="3 2" opacity="0.55"/>`,
      );
    }

    // Draw L' slots inside window w
    for (let i = 0; i < L; i++) {
      const sx = xStart + i * slotW;
      const isCommitted = i < S;
      const fill = isCommitted ? C2D_PALETTE.emeraldSoft : C2D_PALETTE.oxideSoft;
      const stroke = isCommitted ? C2D_PALETTE.emerald : C2D_PALETTE.oxide;
      const dash = isCommitted ? '' : ' stroke-dasharray="3 2"';

      parts.push(
        `<rect x="${sx + 1}" y="${wy}" width="${Math.max(8, slotW - 2)}" height="${rowH - 6}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1.2"${dash}/>`,
      );
      parts.push(
        `<text x="${sx + slotW / 2}" y="${wy + (rowH - 6) / 2}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.3" font-weight="700" fill="${stroke}">${escapeHtml(
          isCommitted ? `C${i}` : `D${i}`,
        )}</text>`,
      );
    }

    // Commit guillotine boundary at S
    if (S < L) {
      const gx = xStart + S * slotW;
      parts.push(
        `<line x1="${gx}" y1="${wy - 3}" x2="${gx}" y2="${wy + rowH - 3}" stroke="${C2D_PALETTE.crimson}" stroke-width="1.8"/>`,
      );
      // Bidirectional lookahead influence arc from sacrificial slot back into committed prefix
      const lookX = xStart + (S + Math.min(1, L - S - 1) + 0.5) * slotW;
      const commitX = xStart + Math.max(0.5, S - 0.5) * slotW;
      const arcY = wy + rowH - 5;
      parts.push(
        `<path d="M ${lookX} ${arcY} Q ${(lookX + commitX) / 2} ${arcY + 9} ${commitX} ${arcY}" fill="none" stroke="${C2D_PALETTE.ochre}" stroke-width="1.2" stroke-dasharray="2 2"/>`,
      );
    }
  }

  // Footer legend
  const legY = svgH - 11;
  parts.push(
    `<rect x="${padL}" y="${legY - 5}" width="9" height="9" rx="2" fill="${C2D_PALETTE.emeraldSoft}" stroke="${C2D_PALETTE.emerald}" stroke-width="1.2"/>`,
  );
  parts.push(
    `<text x="${padL + 14}" y="${legY}" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.8" fill="${C2D_PALETTE.emerald}">${escapeHtml(
      `Committed 0..${S - 1} (${S} -> KV)`,
    )}</text>`,
  );
  parts.push(
    `<rect x="${padL + 172}" y="${legY - 5}" width="9" height="9" rx="2" fill="${C2D_PALETTE.oxideSoft}" stroke="${C2D_PALETTE.oxide}" stroke-width="1.2" stroke-dasharray="3 2"/>`,
  );
  parts.push(
    `<text x="${padL + 186}" y="${legY}" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.8" fill="${C2D_PALETTE.oxide}">${escapeHtml(
      `Sacrificial Lookahead ${S < L ? `${S}..${L - 1}` : 'none'} (${L - S} discard & re-noise)`,
    )}</text>`,
  );

  parts.push(`</svg>`);
  return parts.join('');
}

function buildMaskInspectorHtml(cell: SigmaMasksStrideCellInspection): string {
  const tone = cell.prunedAtLayerNL
    ? 'teal'
    : cell.allowed
      ? 'emerald'
      : 'crimson';
  return `<div class="sigma-c2d-kv-grid">
    <div class="sigma-c2d-kpi">
      <span class="sigma-c2d-kpi-label">Cell (q, k)</span>
      <span class="sigma-c2d-kpi-val">(${cell.row}, ${cell.col}) · ${escapeHtml(cell.queryRole)} -> ${escapeHtml(
        cell.isCachedKey ? `Cached ${cell.keyRole}` : cell.keyRole,
      )}</span>
    </div>
    <div class="sigma-c2d-kpi">
      <span class="sigma-c2d-kpi-label">Predicate</span>
      <span class="sigma-c2d-kpi-val"><span class="sigma-c2d-badge" data-tone="${tone}">${escapeHtml(
        cell.predicateLabel,
      )}</span></span>
    </div>
    <div class="sigma-c2d-kpi">
      <span class="sigma-c2d-kpi-label">Head A_bh Weight</span>
      <span class="sigma-c2d-kpi-val">${escapeHtml(cell.attentionWeightText)} (h=${cell.headIndex}, kv=${cell.kvHeadIndex})</span>
    </div>
  </div>
  <div class="sigma-c2d-callout" style="margin-top:8px;">${escapeHtml(cell.predicateRule)}</div>`;
}

export function buildMasksStrideMarkup(model: SigmaMasksStrideModel): string {
  const isM3Alt = model.maskKind === 'M3_alt';
  const m3BarWidthPct = clamp((model.m3Pairs / Math.max(1, model.m3AltPairs)) * 100, 10, 100);
  const deadPct = fmtPct(model.layerNlDeadDense.percent, 2);
  const deadFrac = `${model.layerNlDeadDense.numerator}/${model.layerNlDeadDense.denominator}`;

  const headButtons = Array.from({ length: model.numQueryHeads }, (_, h) => {
    const active = h === model.headIndex ? ' is-active' : '';
    return `<button type="button" class="sigma-c2d-btn${active}" data-action="select-head" data-head="${h}">h${h}</button>`;
  }).join('');

  const strideButtons = Array.from({ length: model.blockSize }, (_, i) => {
    const s = i + 1;
    const active = s === model.strideS ? ' is-active' : '';
    return `<button type="button" class="sigma-c2d-btn${active}" data-action="select-stride" data-stride="${s}">S=${s}</button>`;
  }).join('');

  const opChips = SIGMA_LAYER_NL_OPERATORS.map((op) => {
    const isLive = op.statusM4HistoryM1 === 'LIVE';
    const isModeCRow0 = model.maskKind === 'M_III_A';
    const tone = isModeCRow0 || isLive ? 'teal' : model.layerMode === 'layer_nl_pruned' ? 'emerald' : 'ochre';
    const tag = isModeCRow0
      ? 'LIVE (Row 0)'
      : isLive
        ? 'LIVE'
        : model.layerMode === 'layer_nl_pruned'
          ? 'PRUNED'
          : 'DEAD (HF runs)';
    return `<span class="sigma-c2d-badge" data-tone="${tone}" title="${escapeHtml(
      `${op.opName}: ${op.denseCostFormula}`,
    )}">${op.opIndex}. ${escapeHtml(op.opName.split(' ')[0])} · ${escapeHtml(tag)}</span>`;
  }).join('');

  return `<div class="sigma-c2d-view" data-view="masks" data-testid="sigma-view-masks">
  <div class="sigma-c2d-shell">
    <header class="sigma-c2d-header">
      <div class="sigma-c2d-title-group">
        <h2 class="sigma-c2d-title">View 5 · Masks &amp; Stride — Dual-Stream Mask Atlas &amp; Commit Lifecycle</h2>
        <div class="sigma-c2d-subtitle">Native-2D SVG · WebGL2 Idle · Config ${escapeHtml(
          model.configId,
        )} (${model.scale.toUpperCase()}, ${model.numLayers}L) · Live KV T=${model.liveBranchPrefixLen} (Grid T=${model.cachedPrefixLen})</div>
      </div>
    </header>

    <div class="sigma-c2d-grid-2">
      <div class="sigma-c2d-col">
        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">L-Shaped (Active Query x Key) Mask Atlas · ${escapeHtml(
              model.maskKind,
            )}</h3>
            <div class="sigma-c2d-row">
              <span class="sigma-c2d-badge" data-tone="${
                model.mask.preservesSinglePrefixRead ? 'emerald' : 'crimson'
              }">${escapeHtml(
                model.mask.preservesSinglePrefixRead
                  ? '1x Prefix Conserved'
                  : `Dual-Prefix (+${model.m3ConservedPairs} pairs)`,
              )}</span>
              <span class="sigma-c2d-badge" data-tone="teal">Layer-N_L Dead Dense Saved: ${escapeHtml(
                `${deadPct} (${deadFrac})`,
              )}</span>
            </div>
          </div>
          <p class="sigma-c2d-card-sub">Hover or click any matrix cell to inspect exact dual-stream predicates and lazy single-head GQA weights A_bh. Masked cells strictly display MASKED.</p>
          <div class="sigma-c2d-svg-wrap">${buildMaskAtlasSvg(model)}</div>
          <div class="sigma-c2d-row" style="margin-top:8px; justify-content:space-between;">
            <span class="sigma-c2d-kpi-label">Lazy Single-Head A_bh Overlay (H_q=${model.numQueryHeads}, H_kv=${model.numKvHeads}):</span>
            <div class="sigma-c2d-seg" role="group" aria-label="Attention head selector">${headButtons}</div>
          </div>
        </section>

        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-29 · Predicate Cell Inspector &amp; Layer-N_L 10-Operator Reachability</h3>
            <span class="sigma-c2d-badge" data-tone="cobalt">Ops 1-3 LIVE · Ops 4-10 PRUNABLE ON CLEAN R</span>
          </div>
          <div data-role="mask-cell-inspector">${buildMaskInspectorHtml(model.selectedCell)}</div>
          <div class="sigma-c2d-row" style="margin-top:8px;">${opChips}</div>
        </section>
      </div>

      <div class="sigma-c2d-col">
        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-30 · M3 &lt;-&gt; M3-alt 1x Prefix-Conservation Toggle</h3>
            <button type="button" class="sigma-c2d-btn-action is-primary" data-action="toggle-m3-a30" data-testid="sigma-a30-toggle">${escapeHtml(
              isM3Alt ? 'Switch to M3 (Conserve 1x Prefix)' : 'Compare M3-alt (+L\'*T Dual Prefix)',
            )}</button>
          </div>
          <p class="sigma-c2d-card-sub">Packed CFG M3 quarantines unconditional branch U to attend ONLY U (zero cached prefix reads), strictly saving +L' * T attention pairs vs. dual-prefix M3-alt.</p>
          <div class="sigma-c2d-kv-grid">
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">Pi_M3 (1x Prefix)</span>
              <span class="sigma-c2d-kpi-val">${fmtInt(model.m3Pairs)} pairs</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">Pi_M3_alt (2x Prefix)</span>
              <span class="sigma-c2d-kpi-val">${fmtInt(model.m3AltPairs)} pairs</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">Pairs Conserved (+L'*T)</span>
              <span class="sigma-c2d-kpi-val" style="color:${C2D_PALETTE.emerald};">+${fmtInt(
                model.m3ConservedPairs,
              )}</span>
            </div>
          </div>
          <div style="margin-top:10px; display:flex; flex-direction:column; gap:5px;">
            <div style="display:flex; align-items:center; gap:8px; font-size:10.5px;">
              <span class="sigma-c2d-mono" style="width:52px; font-weight:700; color:${C2D_PALETTE.emerald};">M3</span>
              <div style="flex:1; height:12px; background:${C2D_PALETTE.surfaceSubtle}; border-radius:4px; overflow:hidden;">
                <div style="width:${fmtFixed(m3BarWidthPct, 1)}%; height:100%; background:${C2D_PALETTE.emerald};"></div>
              </div>
              <span class="sigma-c2d-mono" style="width:46px; text-align:right;">${fmtInt(model.m3Pairs)}</span>
            </div>
            <div style="display:flex; align-items:center; gap:8px; font-size:10.5px;">
              <span class="sigma-c2d-mono" style="width:52px; font-weight:700; color:${C2D_PALETTE.crimson};">M3-alt</span>
              <div style="flex:1; height:12px; background:${C2D_PALETTE.surfaceSubtle}; border-radius:4px; overflow:hidden; display:flex;">
                <div style="width:${fmtFixed(m3BarWidthPct, 1)}%; height:100%; background:${C2D_PALETTE.cobalt};"></div>
                <div style="flex:1; height:100%; background:${C2D_PALETTE.crimson};"></div>
              </div>
              <span class="sigma-c2d-mono" style="width:46px; text-align:right;">${fmtInt(model.m3AltPairs)}</span>
            </div>
          </div>
          <div class="sigma-c2d-callout" style="margin-top:8px;">Prod Spec (L'=32, T=4,096): M3 conserves <strong>+${fmtInt(
            model.prodM3ConservedAt4096,
          )}</strong> prefix attention pairs/step. Single H100, BF16, batch 1, Sigma-unreg-3B L′=32: +1.8% transformer / +4.2% per NFE vs. compute-bound browser CPU 1.50x-1.62x.</div>
        </section>

        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-46 · L'-Slot Commit-Stride &amp; Multi-Window Lifecycle Ribbon</h3>
            <span class="sigma-c2d-badge" data-tone="ochre">S = ${model.strideS} / L' = ${model.blockSize}</span>
          </div>
          <div class="sigma-c2d-seg" style="margin-bottom:8px;" role="group" aria-label="Commit stride S selector">${strideButtons}</div>
          <div class="sigma-c2d-svg-wrap">${buildCommitStrideRibbonSvg(model)}</div>
          <div class="sigma-c2d-kv-grid" style="margin-top:8px;">
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">True NFE/tok (N+1)/S</span>
              <span class="sigma-c2d-kpi-val" style="color:${C2D_PALETTE.oxide};">${fmtFixed(
                model.trueNfePerToken,
                2,
              )} (N=${model.numDenoisingStepsN})</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">Nominal NFE/tok N/S</span>
              <span class="sigma-c2d-kpi-val">${fmtFixed(model.nominalNfePerToken, 2)}</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">Sacrificial Lookahead</span>
              <span class="sigma-c2d-kpi-val">${model.blockSize - model.strideS} slots (${fmtPct(
                model.discardRatioPct,
                1,
              )})</span>
            </div>
          </div>
        </section>
      </div>
    </div>
  </div>
</div>`;
}

function mountChart(container: HTMLElement, markup: string, readOnly: boolean): void {
  const prev = document.activeElement as HTMLElement | null;
  const action = prev?.dataset?.action;
  const index = action ? Array.from(container.querySelectorAll('[data-action]')).indexOf(prev!) : -1;
  container.innerHTML = markup;
  if (readOnly) {
    container.querySelectorAll<HTMLButtonElement | HTMLInputElement>('button,input').forEach(el => el.disabled = true);
  } else if (index >= 0) {
    const next = container.querySelectorAll<HTMLElement>('[data-action]')[index];
    if (next?.dataset.action === action && !next.hasAttribute('disabled')) next.focus({preventScroll:true});
  }
}

export function renderMasksStrideView2D(
  container: HTMLElement,
  ctx: SigmaMasksStrideContext,
  callbacks: SigmaMasksStrideCallbacks = {},
): SigmaCharts2DRenderHandle {
  ensureCharts2DStyles();
  const model = buildMasksStrideModel(ctx);
  const markup = buildMasksStrideMarkup(model);
  mountChart(container, markup, ctx.state.tourActive);

  const updateCellInspector = (row: number, col: number, notify: boolean): void => {
    const cell = inspectMaskCell(model, row, col);
    const insp = container.querySelector<HTMLElement>('[data-role="mask-cell-inspector"]');
    if (insp) {
      insp.innerHTML = buildMaskInspectorHtml(cell);
    }
    const ring = container.querySelector<SVGRectElement>('[data-role="mask-selection-ring"]');
    const cellEl = container.querySelector<SVGRectElement>(
      `[data-mask-row="${cell.row}"][data-mask-col="${cell.col}"]`,
    );
    if (ring && cellEl) {
      const x = Number(cellEl.getAttribute('x')) - 0.5;
      const y = Number(cellEl.getAttribute('y')) - 0.5;
      if (Number.isFinite(x) && Number.isFinite(y)) {
        ring.setAttribute('x', String(x));
        ring.setAttribute('y', String(y));
      }
    }
    if (notify) {
      callbacks.onSelectCell?.({ row: cell.row, col: cell.col });
    }
  };

  const onClick = (ev: MouseEvent): void => {
    if (ctx.state.tourActive) return;
    const target = ev.target as Element | null;
    if (!target) return;
    const cellEl = target.closest('[data-mask-row][data-mask-col]');
    if (cellEl) {
      const r = Number(cellEl.getAttribute('data-mask-row'));
      const c = Number(cellEl.getAttribute('data-mask-col'));
      if (Number.isInteger(r) && Number.isInteger(c)) {
        updateCellInspector(r, c, true);
      }
      return;
    }

    const actionEl = target.closest<HTMLElement>('[data-action]');
    if (!actionEl) return;
    const action = actionEl.getAttribute('data-action');
    if (action === 'select-mask') {
      const m = actionEl.getAttribute('data-mask') as SigmaMaskKind | null;
      if (m) callbacks.onSelectMask?.(m);
    } else if (action === 'toggle-m3-a30') {
      callbacks.onSelectMask?.(model.maskKind === 'M3_alt' ? 'M3' : 'M3_alt');
    } else if (action === 'select-layer-mode') {
      const lm = actionEl.getAttribute('data-layer-mode') as SigmaMasksLayerMode | null;
      if (lm) callbacks.onSelectLayerMode?.(lm);
    } else if (action === 'select-head') {
      const h = Number(actionEl.getAttribute('data-head'));
      if (Number.isInteger(h)) {
        if (callbacks.onSelectHead) {
          callbacks.onSelectHead(h);
        } else {
          renderMasksStrideView2D(container, { ...ctx, inspectedHeadIndex: h }, callbacks);
        }
      }
    } else if (action === 'select-stride') {
      const s = Number(actionEl.getAttribute('data-stride'));
      if (Number.isInteger(s)) callbacks.onChangeStrideS?.(s);
    }
  };

  const onPointerOver = (ev: PointerEvent): void => {
    if (ctx.state.tourActive) return;
    const target = ev.target as Element | null;
    const cellEl = target?.closest('[data-mask-row][data-mask-col]');
    if (!cellEl) return;
    const r = Number(cellEl.getAttribute('data-mask-row'));
    const c = Number(cellEl.getAttribute('data-mask-col'));
    if (Number.isInteger(r) && Number.isInteger(c)) {
      updateCellInspector(r, c, false);
    }
  };

  container.addEventListener('click', onClick);
  container.addEventListener('pointerover', onPointerOver);

  const destroy = (): void => {
    container.removeEventListener('click', onClick);
    container.removeEventListener('pointerover', onPointerOver);
  };
  registerContainerCleanup(container, destroy);

  return {
    surface: 'masks',
    root: container.firstElementChild as HTMLElement | null,
    getMarkup: () => markup,
    destroy,
  };
}

// ============================================================================
// 5. VIEW 6 — SPEC & KV (`renderSpecKvView2D`)
// ============================================================================

export function buildSpecKvModel(ctx: SigmaSpecKvContext): SigmaSpecKvModel {
  const { session, state } = ctx;
  const scale = state.modelScale;
  const cfg = SIGMA_MINI_CONFIGS[scale];
  const branch = session.getActiveBranch();
  const schedule = state.policy.modeCSchedule;
  const drafterMode = state.policy.modeCDrafter;
  const bHistBytes: SigmaKvHistBytes = ctx.bHistBytes ?? state.specKvBHistBytes;

  const round = resolveReadOnlyModeCRound(
    session,
    branch,
    scale,
    schedule,
    drafterMode,
    ctx.round,
  );

  const forcedScissorA =
    ctx.forcedScissorA !== undefined && ctx.forcedScissorA !== null
      ? clamp(Math.trunc(ctx.forcedScissorA), 0, round.blockSize)
      : null;

  // < 1 ms pure cached-logit scissor evaluation (`A-54`)
  const scissor = evaluateModeCScissor(
    {
      vStarLogits: round.vStarLogits,
      draftTokenIds: round.draftTokenIds,
      blockSize: round.blockSize,
      vocabSize: round.vocabSize,
    },
    forcedScissorA,
  );

  const tCurrForParity = Math.max(1, round.tCurr);
  const pairParity = computeModeCPairParity(tCurrForParity, round.blockSize);

  const rawTail = ctx.kvTailRail ?? branch.kvTailRail;
  const kvTailRail: SigmaKvTailRailEntry[] =
    rawTail.length > 0
      ? rawTail.slice(-KV_TAIL_RAIL_MAX_ENTRIES)
      : DEFAULT_PREVIEW_PROMPT.map((tokId, idx) =>
          Object.freeze({
            slotIndex: idx,
            tokenId: tokId,
            tokenText: safeTokenLabel(tokId),
            sourceMode: 'C' as SigmaMode,
            origin: 'prompt' as const,
            materialized: true,
            kPend: 0 as const,
            windowIndex: 0,
            layerNLKeyNorm: 1.0,
            layerNLValNorm: 1.0,
          }),
        );

  const kvMetricsAt4096 = computeModeCKvToLatentMetrics(scale, 4096, bHistBytes);
  const kvMetricsAtCurr = computeModeCKvToLatentMetrics(
    scale,
    Math.max(1, round.committedLenEnd),
    bHistBytes,
  );
  const prod3b = computeProdSpecMetrics('3b', bHistBytes);
  const prod8b = computeProdSpecMetrics('8b', bHistBytes);

  const draftTokenTexts: string[] = [];
  for (let i = 0; i < round.blockSize; i++) {
    draftTokenTexts.push(safeTokenLabel(round.draftTokenIds[i]));
  }
  const verifyTokenTexts: string[] = [];
  for (let i = 0; i < round.blockSize + 1; i++) {
    verifyTokenTexts.push(safeTokenLabel(scissor.verifyArgmaxIds[i]));
  }

  return Object.freeze({
    scale,
    configId: cfg.configId,
    schedule,
    drafterMode,
    bHistBytes,
    atCapacity: branch.committedTokens.length >= branch.kvCache.capacity,
    sourceLabel: round === branch.lastModeCRound || round === ctx.round ? 'Recorded round'
      : branch.committedTokens.length ? 'Logical-prefix preview' : 'Illustrative prompt preview',
    round,
    scissor,
    forcedScissorA,
    pairParity,
    kvTailRail: Object.freeze(kvTailRail),
    kvMetricsAt4096,
    kvMetricsAtCurr,
    prod3bDrafterHeadPct: prod3b.drafterHeadSharePct,
    prod8bDrafterHeadPct: prod8b.drafterHeadSharePct,
    activeDrafterHeadPct: scale === '3b' ? prod3b.drafterHeadSharePct : prod8b.drafterHeadSharePct,
    draftTokenTexts: Object.freeze(draftTokenTexts),
    verifyTokenTexts: Object.freeze(verifyTokenTexts),
  });
}

function buildSpecKvTransactionSvg(model: SigmaSpecKvModel): string {
  const { round, scissor, schedule, kvTailRail } = model;
  const L = round.blockSize;
  const a = scissor.acceptedLen;
  const evicted = scissor.evictedLen;
  const isLazy = schedule !== 'hf_eager';

  const svgW = 980;
  const svgH = 322;
  const parts: string[] = [];

  parts.push(
    `<svg class="sigma-c2d-svg sigma-c2d-speckv-svg" data-testid="sigma-speckv-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${escapeHtml(
      `Mode C draft-and-verify transaction inspector with accepted count a=${a}, evicted=${evicted}, bonus=${scissor.bonusTokenText}`,
    )}">`,
  );

  parts.push(`<defs>
    <marker id="sigma-arr-cobalt" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="${C2D_PALETTE.cobalt}"/>
    </marker>
    <marker id="sigma-arr-ochre" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="${C2D_PALETTE.ochre}"/>
    </marker>
    <marker id="sigma-arr-emerald" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="${C2D_PALETTE.emerald}"/>
    </marker>
  </defs>`);

  // ---- BAND A: Windowed 24-Entry Persistent KV Tail Rail + 17-bit Discrete Return Valve + Ochre Pending Bonus Shuttle ----
  parts.push(
    `<rect x="12" y="6" width="956" height="70" rx="7" fill="#FFFFFF" stroke="${C2D_PALETTE.borderStrong}" stroke-width="1"/>`,
  );
  parts.push(
    `<text x="20" y="19" font-family="${FONT_MONO}" font-size="9.2" font-weight="700" fill="${C2D_PALETTE.cobalt}">${escapeHtml(
      `A-48 · Windowed Persistent Clean KV Tail Rail (${kvTailRail.length}/${KV_TAIL_RAIL_MAX_ENTRIES} slots · T_hist=${round.tHist}, T_curr=${round.tCurr})`,
    )}</text>`,
  );

  // Draw up to 12 most recent KV tail rail entries cleanly inside left 540px
  const visibleRail = kvTailRail.slice(-12);
  const railX0 = 20;
  const railSlotW = 42;
  for (let i = 0; i < visibleRail.length; i++) {
    const entry = visibleRail[i];
    const x = railX0 + i * (railSlotW + 3);
    const fill = entry.materialized ? C2D_PALETTE.cobaltSoft : C2D_PALETTE.ochreSoft;
    const stroke = entry.materialized ? C2D_PALETTE.cobalt : C2D_PALETTE.ochre;
    parts.push(
      `<rect x="${x}" y="26" width="${railSlotW}" height="43" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="1"/>`,
    );
    parts.push(
      `<text x="${x + railSlotW / 2}" y="36" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.inkSubtle}">#${entry.slotIndex}</text>`,
    );
    parts.push(
      `<text x="${x + railSlotW / 2}" y="49" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.4" font-weight="700" fill="${stroke}">${escapeHtml(
        entry.tokenText.slice(0, 6),
      )}</text>`,
    );
    parts.push(
      `<text x="${x + railSlotW / 2}" y="61" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.4" fill="${C2D_PALETTE.inkMuted}">id:${entry.tokenId}</text>`,
    );
  }

  // 17-bit Discrete Return Valve Gate (Stream 2 -> Stream 1)
  const valveX = 574;
  parts.push(
    `<rect x="${valveX}" y="25" width="144" height="44" rx="6" fill="${C2D_PALETTE.tealSoft}" stroke="${C2D_PALETTE.teal}" stroke-width="1.4" stroke-dasharray="4 2"/>`,
  );
  parts.push(
    `<text x="${valveX + 72}" y="37" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="${C2D_PALETTE.teal}">17-BIT RETURN VALVE</text>`,
  );
  parts.push(
    `<text x="${valveX + 72}" y="49" text-anchor="middle" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.ink}">Stream 2 -&gt; Stream 1</text>`,
  );
  parts.push(
    `<text x="${valveX + 72}" y="61" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.5" fill="${C2D_PALETTE.inkMuted}">Discrete IDs Only (0 KV)</text>`,
  );

  // Ochre Pending Bonus Shuttle (Lazy k_pend=1 vs HF Eager k_pend=0)
  const shuttleX = 730;
  const shuttleToneFill = isLazy ? C2D_PALETTE.ochreSoft : C2D_PALETTE.crimsonSoft;
  const shuttleToneStroke = isLazy ? C2D_PALETTE.ochre : C2D_PALETTE.crimson;
  parts.push(
    `<rect x="${shuttleX}" y="25" width="228" height="44" rx="6" fill="${shuttleToneFill}" stroke="${shuttleToneStroke}" stroke-width="1.6"/>`,
  );
  parts.push(
    `<text x="${shuttleX + 114}" y="37" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="${shuttleToneStroke}">${escapeHtml(
      isLazy
        ? `PENDING BONUS SHUTTLE (k_pend=1)`
        : `HF EAGER COMMIT (k_pend=0)`,
    )}</text>`,
  );
  parts.push(
    `<text x="${shuttleX + 114}" y="49" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="${C2D_PALETTE.ink}">${escapeHtml(
      `y_bonus = "${scissor.bonusTokenText}" (id:${scissor.bonusTokenId})`,
    )}</text>`,
  );
  parts.push(
    `<text x="${shuttleX + 114}" y="61" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.5" fill="${C2D_PALETTE.inkMuted}">${escapeHtml(
      schedule === 'III-A'
        ? 'III-A: Fused Row 0 next round (2 calls)'
        : schedule === 'III-B'
          ? 'III-B: Call 0 M1 next round (3 calls)'
          : 'HF: Extra 3rd _encode_clean(bonus)',
    )}</text>`,
  );

  // ---- BAND B: Draft-and-Verify Tracks + Diagonal +1 Causal Prediction Arcs + a=0 Wire + A-54 Scissor ----
  const trackLeft = 116;
  const usableTrackW = svgW - trackLeft - 24;
  const slotStep = Math.min(92, usableTrackW / Math.max(2, L + 1));
  const boxW = Math.max(46, slotStep - 14);
  const boxH = 38;
  const draftY = 104;
  const verifyY = 184;

  // Track labels
  parts.push(
    `<text x="16" y="${draftY + 13}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700" fill="${C2D_PALETTE.oxide}">Pass 1 Draft</text>`,
  );
  parts.push(
    `<text x="16" y="${draftY + 26}" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      model.drafterMode === 'paper_lora' ? 'Q,V LoRA + draft' : 'HF Zero-LoRA',
    )}</text>`,
  );
  parts.push(
    `<text x="16" y="${verifyY + 13}" font-family="${FONT_MONO}" font-size="9.5" font-weight="700" fill="${C2D_PALETTE.cobalt}">Pass 2 M1</text>`,
  );
  parts.push(
    `<text x="16" y="${verifyY + 26}" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.inkSubtle}">ar_head (LoRA OFF)</text>`,
  );

  const formatVerifyTokenPreview = (raw: string): string =>
    raw.length > 6 ? `${raw.slice(0, 6)}..` : raw;

  // Row 0 (y_bonus / last prefix token) box on Pass 2 track at slot column -1 (x = trackLeft)
  const row0X = trackLeft;
  parts.push(
    `<rect x="${row0X}" y="${verifyY}" width="${boxW}" height="${boxH}" rx="6" fill="${C2D_PALETTE.ochreSoft}" stroke="${C2D_PALETTE.ochre}" stroke-width="1.6"/>`,
  );
  parts.push(
    `<text x="${row0X + boxW / 2}" y="${verifyY + 12}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="#9A5F12">Row 0</text>`,
  );
  parts.push(
    `<text x="${row0X + boxW / 2}" y="${verifyY + 24}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.ink}">${escapeHtml(
      `v*0:${formatVerifyTokenPreview(model.verifyTokenTexts[0])}`,
    )}</text>`,
  );
  parts.push(
    `<text x="${row0X + boxW / 2}" y="${verifyY + 34}" text-anchor="middle" font-family="${FONT_MONO}" font-size="7" fill="${C2D_PALETTE.teal}">N_L LIVE</text>`,
  );

  // Draw L' draft slots (top) and L' verify slots (bottom), offset by +1 column from Row 0
  for (let j = 0; j < L; j++) {
    const x = trackLeft + (j + 1) * slotStep;
    const status = scissor.slotStatuses[j];
    const isRetained = status === 'accepted';
    const isFirstMismatch = status === 'first_mismatch';

    const dFill = isRetained
      ? C2D_PALETTE.emeraldSoft
      : isFirstMismatch
        ? C2D_PALETTE.crimsonSoft
        : C2D_PALETTE.oxideSoft;
    const dStroke = isRetained
      ? C2D_PALETTE.emerald
      : isFirstMismatch
        ? C2D_PALETTE.crimson
        : C2D_PALETTE.oxide;
    const dDash = isRetained ? '' : ' stroke-dasharray="4 2"';

    // Top Pass-1 Draft Box
    parts.push(
      `<rect x="${x}" y="${draftY}" width="${boxW}" height="${boxH}" rx="6" fill="${dFill}" stroke="${dStroke}" stroke-width="1.5"${dDash}/>`,
    );
    parts.push(
      `<text x="${x + boxW / 2}" y="${draftY + 11}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.4" font-weight="700" fill="${dStroke}">d${j} · ${escapeHtml(
        isRetained ? 'KEEP' : isFirstMismatch ? 'CUT' : 'EVICT',
      )}</text>`,
    );
    parts.push(
      `<text x="${x + boxW / 2}" y="${draftY + 23}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.4" font-weight="700" fill="${C2D_PALETTE.ink}">${escapeHtml(
        model.draftTokenTexts[j].slice(0, 7),
      )}</text>`,
    );
    parts.push(
      `<text x="${x + boxW / 2}" y="${draftY + 34}" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.3" fill="${C2D_PALETTE.inkSubtle}">id:${round.draftTokenIds[j]}</text>`,
    );

    // Bottom Pass-2 Verify Box (predicts v*_{j+1})
    const vFill = isRetained ? C2D_PALETTE.cobaltSoft : '#F8FAFC';
    const vStroke = isRetained ? C2D_PALETTE.cobalt : C2D_PALETTE.borderStrong;
    parts.push(
      `<rect x="${x}" y="${verifyY}" width="${boxW}" height="${boxH}" rx="6" fill="${vFill}" stroke="${vStroke}" stroke-width="1.2"/>`,
    );
    parts.push(
      `<text x="${x + boxW / 2}" y="${verifyY + 12}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8" font-weight="700" fill="${vStroke}">Ver ${j}</text>`,
    );
    parts.push(
      `<text x="${x + boxW / 2}" y="${verifyY + 24}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.ink}">${escapeHtml(
        `v*${j + 1}:${formatVerifyTokenPreview(model.verifyTokenTexts[j + 1])}`,
      )}</text>`,
    );
    parts.push(
      `<text x="${x + boxW / 2}" y="${verifyY + 34}" text-anchor="middle" font-family="${FONT_MONO}" font-size="7" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
        isRetained ? 'KV +1' : 'KV evict',
      )}</text>`,
    );

    // Diagonal +1 Causal Prediction Arc: source col j (Row 0 when j=0, Verify j-1 when j>=1) -> draft slot j!
    const srcX = trackLeft + j * slotStep + boxW / 2;
    const dstX = x + boxW / 2;
    const arcMidX = (srcX + dstX) / 2;
    const arcColor = isRetained ? C2D_PALETTE.emerald : C2D_PALETTE.cobalt;
    const arcOpacity = isRetained ? '0.88' : '0.45';
    parts.push(
      `<path d="M ${srcX} ${verifyY} C ${srcX} ${verifyY - 22}, ${arcMidX} ${draftY + boxH + 22}, ${dstX} ${draftY + boxH + 2}" fill="none" stroke="${arcColor}" stroke-width="${
        isRetained ? 1.8 : 1.2
      }" stroke-opacity="${arcOpacity}" marker-end="url(#${
        isRetained ? 'sigma-arr-emerald' : 'sigma-arr-cobalt'
      })"/>`,
    );
  }

  // Explicit a = 0 Bonus-Origin Wire + unobstructed routing corridor strictly below verifyY + boxH (222)
  const bonusBoxX = 720;
  const bonusBoxY = 262;
  const bonusBoxW = 248;
  const bonusBoxH = 52;
  const wireLaneActiveY = a === 0 ? 242 : 234;
  const wireLaneFallbackY = 252;

  // Wire from Row 0 (when a = 0) or Verify (a - 1) (when a >= 1) along clean corridor -> Bonus Box top edge
  const wireSrcX = trackLeft + a * slotStep + boxW / 2;
  const wireSrcY = verifyY + boxH;
  const bonusEntryX = bonusBoxX + bonusBoxW / 2;
  const wireHighlight = a === 0 ? C2D_PALETTE.ochre : C2D_PALETTE.emerald;
  parts.push(
    `<path d="M ${fmtFixed(wireSrcX, 1)} ${wireSrcY} L ${fmtFixed(wireSrcX, 1)} ${wireLaneActiveY} L ${fmtFixed(
      bonusEntryX,
      1,
    )} ${wireLaneActiveY} L ${fmtFixed(bonusEntryX, 1)} ${bonusBoxY - 2}" fill="none" stroke="${wireHighlight}" stroke-width="2.2" stroke-linejoin="round" marker-end="url(#${
      a === 0 ? 'sigma-arr-ochre' : 'sigma-arr-emerald'
    })"/>`,
  );
  // Subtle labeled ghost of the a = 0 wire inside the open corridor when a > 0
  if (a > 0) {
    const r0WireX = row0X + boxW / 2;
    const fallbackEntryX = bonusBoxX + 40;
    parts.push(
      `<path d="M ${fmtFixed(r0WireX, 1)} ${wireSrcY} L ${fmtFixed(r0WireX, 1)} ${wireLaneFallbackY} L ${fmtFixed(
        fallbackEntryX,
        1,
      )} ${wireLaneFallbackY} L ${fmtFixed(fallbackEntryX, 1)} ${bonusBoxY - 2}" fill="none" stroke="${C2D_PALETTE.ochre}" stroke-width="1.3" stroke-dasharray="4 3" stroke-linejoin="round" opacity="0.7"/>`,
    );
    parts.push(
      `<text x="${fmtFixed(r0WireX + 10, 1)}" y="${wireLaneFallbackY - 4}" font-family="${FONT_MONO}" font-size="8" font-weight="600" fill="#9A5F12">a=0 bonus-origin wire (Row 0 -&gt; v*_0)</text>`,
    );
  } else {
    parts.push(
      `<text x="${fmtFixed(wireSrcX + 10, 1)}" y="${wireLaneActiveY - 5}" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="#9A5F12">a = 0 bonus-origin wire active (Row 0 -&gt; v*_0 advances +1 token!)</text>`,
    );
  }

  // Bonus Token Box (bottom-right)
  parts.push(
    `<rect x="${bonusBoxX}" y="${bonusBoxY}" width="${bonusBoxW}" height="${bonusBoxH}" rx="7" fill="${C2D_PALETTE.ochreSoft}" stroke="${C2D_PALETTE.ochre}" stroke-width="1.6"/>`,
  );
  parts.push(
    `<text x="${bonusBoxX + bonusBoxW / 2}" y="${bonusBoxY + 15}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.6" font-weight="700" fill="#9A5F12">${escapeHtml(
      a === 0 ? 'a = 0 BONUS-ORIGIN WIRE ACTIVE' : `BONUS FROM VERIFY ROW ${a - 1}`,
    )}</text>`,
  );
  parts.push(
    `<text x="${bonusBoxX + bonusBoxW / 2}" y="${bonusBoxY + 30}" text-anchor="middle" font-family="${FONT_MONO}" font-size="9" font-weight="700" fill="${C2D_PALETTE.ink}">${escapeHtml(
      `y_bonus = v*_${a} ("${scissor.bonusTokenText}")`,
    )}</text>`,
  );
  parts.push(
    `<text x="${bonusBoxX + bonusBoxW / 2}" y="${bonusBoxY + 44}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.inkMuted}">${escapeHtml(
      `p = ${fmtFixed(scissor.bonusTokenProb, 3)} · AL = ${a} · mu = ${a + 1}`,
    )}</text>`,
  );

  // ---- A-54 Interactive Draggable Mismatch Scissor Line (`a in 0..L'`) ----
  // Terminates strictly at `verifyY + boxH` (222) so it never crosses the bonus-origin wire corridor below.
  const scissorX = trackLeft + (a + 1) * slotStep - (slotStep - boxW) / 2;
  const pillX = clamp(scissorX, 54, svgW - 54);
  parts.push(
    `<g class="sigma-c2d-scissor-handle" data-role="scissor-handle" data-scissor-svg-w="${svgW}" data-scissor-track-left="${trackLeft}" data-scissor-slot-step="${fmtFixed(
      slotStep,
      2,
    )}" data-scissor-box-w="${fmtFixed(boxW, 2)}" data-scissor-lprime="${L}">`,
  );
  parts.push(
    `<line x1="${fmtFixed(scissorX, 1)}" y1="88" x2="${fmtFixed(scissorX, 1)}" y2="${verifyY + boxH}" stroke="${C2D_PALETTE.crimson}" stroke-width="2.2" stroke-dasharray="5 3"/>`,
  );
  parts.push(
    `<rect x="${fmtFixed(pillX - 44, 1)}" y="81" width="88" height="18" rx="9" fill="${C2D_PALETTE.crimson}" stroke="#FFFFFF" stroke-width="1.5"/>`,
  );
  parts.push(
    `<text x="${fmtFixed(pillX, 1)}" y="90" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="#FFFFFF">${escapeHtml(
      `SCISSOR a=${a}`,
    )}</text>`,
  );
  parts.push(`</g>`);

  // Retention / Eviction summary badge on bottom-left of SVG (completely separated from wire lane)
  parts.push(
    `<rect x="12" y="${bonusBoxY}" width="696" height="${bonusBoxH}" rx="7" fill="${C2D_PALETTE.surfaceMuted}" stroke="${C2D_PALETTE.borderStrong}" stroke-width="1"/>`,
  );
  parts.push(
    `<text x="24" y="${bonusBoxY + 15}" font-family="${FONT_MONO}" font-size="9.2" font-weight="700" fill="${C2D_PALETTE.emerald}">${escapeHtml(
      `KV Retained: +${a} accepted draft slots (NEVER +(a+1) = +${a + 1}!)`,
    )}</text>`,
  );
  parts.push(
    `<text x="24" y="${bonusBoxY + 31}" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="${C2D_PALETTE.crimson}">${escapeHtml(
      `KV Evicted: L' - a = ${L} - ${a} = ${evicted} trailing draft slots · Emitted = a + 1 = ${a + 1} tokens`,
    )}</text>`,
  );
  parts.push(
    `<text x="24" y="${bonusBoxY + 45}" font-family="${FONT_MONO}" font-size="7.9" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      `Drag red SCISSOR handle or click any cut a=0..${L} below (< 1 ms over cached Pass-2 logits · natural greedy a_nat=${scissor.naturalAcceptedLen})`,
    )}</text>`,
  );

  parts.push(`</svg>`);
  return parts.join('');
}

export function buildSpecKvMarkup(model: SigmaSpecKvModel): string {
  const { round, scissor, pairParity, kvMetricsAt4096, bHistBytes } = model;
  const L = round.blockSize;
  const a = scissor.acceptedLen;

  const scissorBtns = Array.from({ length: L + 1 }, (_, k) => {
    const active = k === a ? ' is-active' : '';
    return `<button type="button" class="sigma-c2d-btn${active}" data-action="select-scissor" data-scissor="${k}">a=${k}</button>`;
  }).join('');

  const bHistBtns = ([1, 2, 4] as const)
    .map(
      (b) =>
        `<button type="button" class="sigma-c2d-btn${bHistBytes === b ? ' is-active' : ''}" data-action="select-bhist" data-bhist="${b}">${b} B${
          b === 2 ? ' (BF16)' : b === 1 ? ' (FP8)' : ' (FP32)'
        }</button>`,
    )
    .join('');

  const kvFp32Ratio = kvMetricsAt4096.prodByteRatioVsFp32Latent;
  const kvFp64Ratio = kvMetricsAt4096.prodByteRatioVsFp64Latent;
  const kvBarLogPct = clamp(Math.log10(Math.max(10, kvFp32Ratio)) / 6 * 100, 12, 100);

  return `<div class="sigma-c2d-view" data-view="spec_kv" data-testid="sigma-view-speckv">
  <div class="sigma-c2d-shell">
    <header class="sigma-c2d-header">
      <div class="sigma-c2d-title-group">
        <h2 class="sigma-c2d-title">View 6 · Spec &amp; KV — Mode C Draft-and-Verify Transaction Inspector</h2>
        <div class="sigma-c2d-subtitle">Native-2D SVG · WebGL2 Idle · Config ${escapeHtml(
          model.configId,
        )} (${model.scale.toUpperCase()}) · ${model.sourceLabel} · ${round.activeRows} rows / ${round.callCount} calls · ${escapeHtml(round.divergence.badge)}</div>
      </div>
    </header>

    <section class="sigma-c2d-card">
      <div class="sigma-c2d-card-head">
        <h3 class="sigma-c2d-card-title">Draft-and-Verify Transaction · Pending Bonus Shuttle, Diagonal +1 Arcs &amp; A-54 Mismatch Scissor</h3>
        <div class="sigma-c2d-row">
          <span class="sigma-c2d-badge" data-tone="emerald">AL = a = ${a}</span>
          <span class="sigma-c2d-badge" data-tone="cobalt">mu = a + 1 = ${a + 1}</span>
          <span class="sigma-c2d-badge" data-tone="${a === 0 ? 'ochre' : 'teal'}">${escapeHtml(
            a === 0 ? 'a = 0 Bonus-Origin Wire (Row 0)' : `Retain +${a} / Evict ${L - a}`,
          )}</span>
          <button type="button" class="sigma-c2d-btn-action" data-action="reset-scissor">Reset Natural (a=${scissor.naturalAcceptedLen})</button>
          <button type="button" class="sigma-c2d-btn-action is-primary" data-action="run-modec-round"${model.atCapacity ? ' disabled' : ''}>Step Mode C Round</button>
        </div>
      </div>
      <div class="sigma-c2d-svg-wrap" data-role="speckv-svg-host">${buildSpecKvTransactionSvg(model)}</div>
      <div class="sigma-c2d-row" style="margin-top:8px; justify-content:space-between;">
        <span class="sigma-c2d-kpi-label">A-54 Draggable / Clickable Scissor Cut (0..L', &lt; 1 ms):</span>
        <div class="sigma-c2d-seg" role="group" aria-label="Mode C mismatch scissor cut">${scissorBtns}</div>
      </div>
    </section>

    <div class="sigma-c2d-grid-eq">
      <section class="sigma-c2d-card">
        <div class="sigma-c2d-card-head">
          <h3 class="sigma-c2d-card-title">Hypothetical steady state (incoming bonus): III-A &lt;-&gt; III-B Parity Odometer &amp; Drafter Card</h3>
          <span class="sigma-c2d-badge" data-tone="${pairParity.exactParity ? 'emerald' : 'crimson'}">${escapeHtml(
            pairParity.exactParity ? 'EXACT WORK PARITY VERIFIED' : 'PARITY CHECK',
          )}</span>
        </div>
        <div class="sigma-c2d-kv-grid">
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">Active Rows</span>
            <span class="sigma-c2d-kpi-val">${fmtInt(pairParity.activeRows)} (2L'+1)</span>
          </div>
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">Exact Pairs</span>
            <span class="sigma-c2d-kpi-val">${fmtInt(pairParity.closedFormPairs)} pairs</span>
          </div>
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">III-A (2 Calls)</span>
            <span class="sigma-c2d-kpi-val">${fmtInt(pairParity.iiiACall1Pairs)}+${fmtInt(
              pairParity.iiiACall2Pairs,
            )}=${fmtInt(pairParity.iiiATotalPairs)}</span>
          </div>
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">III-B (3 Calls)</span>
            <span class="sigma-c2d-kpi-val">${fmtInt(pairParity.iiiBCall0Pairs)}+${fmtInt(
              pairParity.iiiBCall1Pairs,
            )}+${fmtInt(pairParity.iiiBCall2Pairs)}=${fmtInt(pairParity.iiiBTotalPairs)}</span>
          </div>
        </div>
        <div class="sigma-c2d-callout" data-tone="ochre" style="margin-top:8px;">
          <strong>Closed Form:</strong> (2L' + 1) * T_curr + (3L'^2 + L') / 2 = ${fmtInt(
            pairParity.closedFormPairs,
          )} at T_curr=${pairParity.tCurr}, L'=${pairParity.blockSize}. ${escapeHtml(round.divergence.notes)}
        </div>
        <div style="margin-top:10px; padding-top:8px; border-top:1px solid ${C2D_PALETTE.border};">
          <div class="sigma-c2d-row" style="justify-content:space-between; margin-bottom:5px;">
            <strong style="font-size:11.5px;">Drafter Parameterization (S15)</strong>
            <span class="sigma-c2d-badge" data-tone="${
              model.drafterMode === 'paper_lora' ? 'violet' : 'ochre'
            }">${escapeHtml(
              model.drafterMode === 'paper_lora'
                ? `Paper Q,V LoRA + W_out,2^draft [SPEC EXTRAP: ${fmtPct(
                    model.prod3bDrafterHeadPct,
                    2,
                  )} / ${fmtPct(model.prod8bDrafterHeadPct, 2)}]`
                : 'HF Zero-LoRA (distill-spec · B=1 hard guard)',
            )}</span>
          </div>
          <div class="sigma-c2d-subtitle">Paper trains Pass-1-only Q,V LoRA (r=128 prod / r=2 mini) + dedicated W_out,2^draft (strictly OFF on Row 0 &amp; Pass-2 verify; draft head is ${fmtPct(
            model.activeDrafterHeadPct,
            2,
          )} of trained drafter params on ${model.scale.toUpperCase()}). Shipped HF checkpoints are zero-LoRA acceptance-tuned reusing diffusion_head.</div>
        </div>
      </section>

      <section class="sigma-c2d-card">
        <div class="sigma-c2d-card-head">
          <h3 class="sigma-c2d-card-title">O(T) Persistent KV vs. O(L') Transient Latent Ratio (C-5 / S24)</h3>
          <div class="sigma-c2d-seg" role="group" aria-label="Persistent KV byte width b_hist">${bHistBtns}</div>
        </div>
        <div class="sigma-c2d-kv-grid">
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">Prod KV/Latent</span>
            <span class="sigma-c2d-kpi-val">${fmtInt(
              kvMetricsAt4096.prodPerTokenElementRatio,
            )}x (${model.scale.toUpperCase()})</span>
          </div>
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">Mini Ratio</span>
            <span class="sigma-c2d-kpi-val">${fmtInt(kvMetricsAt4096.miniPerTokenElementRatio)}x (${escapeHtml(
              model.configId,
            )})</span>
          </div>
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">KV (T=4k, ${bHistBytes}B)</span>
            <span class="sigma-c2d-kpi-val">${fmtBytesSafe(kvMetricsAt4096.prodPersistentKvBytes)}</span>
          </div>
          <div class="sigma-c2d-kpi">
            <span class="sigma-c2d-kpi-label">Latent (L'=32)</span>
            <span class="sigma-c2d-kpi-val">${fmtBytesSafe(
              kvMetricsAt4096.transientLatentFp32Bytes,
            )} / ${fmtBytesSafe(kvMetricsAt4096.transientLatentFp64Bytes)}</span>
          </div>
        </div>
        <div style="margin-top:10px; display:flex; flex-direction:column; gap:6px;">
          <div style="display:flex; align-items:center; gap:8px; font-size:10.5px;">
            <span class="sigma-c2d-mono" style="width:92px; color:${C2D_PALETTE.cobalt}; font-weight:700;">O(T) Clean KV</span>
            <div style="flex:1; height:13px; background:${C2D_PALETTE.surfaceSubtle}; border-radius:4px; overflow:hidden;">
              <div style="width:${fmtFixed(kvBarLogPct, 1)}%; height:100%; background:${C2D_PALETTE.cobalt};"></div>
            </div>
            <span class="sigma-c2d-mono" style="width:86px; text-align:right;">${fmtCompactMetric(
              kvFp32Ratio,
            )}x FP32</span>
          </div>
          <div style="display:flex; align-items:center; gap:8px; font-size:10.5px;">
            <span class="sigma-c2d-mono" style="width:92px; color:${C2D_PALETTE.oxide}; font-weight:700;">O(L') Latent</span>
            <div style="flex:1; height:13px; background:${C2D_PALETTE.surfaceSubtle}; border-radius:4px; overflow:hidden;">
              <div style="width:1.6%; min-width:3px; height:100%; background:${C2D_PALETTE.oxide};"></div>
            </div>
            <span class="sigma-c2d-mono" style="width:86px; text-align:right;">1.00x base</span>
          </div>
        </div>
        <div class="sigma-c2d-callout" style="margin-top:8px;">
          Per-token element ratio 2 * N_L * d_kv / d_e = <strong>3,328x (3B) / 4,352x (8B)</strong>. Byte ratio at T=4,096 with b_hist=${bHistBytes} B: <strong>${fmtInt(
            kvFp32Ratio,
          )}x</strong> vs. FP32 latent block (<strong>${fmtInt(
            kvFp64Ratio,
          )}x</strong> vs. FP64 carry). Zero sliding-window eviction; only discrete 17-bit token IDs cross the Return Valve.
        </div>
      </section>
    </div>
  </div>
</div>`;
}

export function renderSpecKvView2D(
  container: HTMLElement,
  ctx: SigmaSpecKvContext,
  callbacks: SigmaSpecKvCallbacks = {},
): SigmaCharts2DRenderHandle {
  ensureCharts2DStyles();
  let currentForcedA: number | null =
    ctx.forcedScissorA !== undefined ? ctx.forcedScissorA : null;
  let currentBHist: SigmaKvHistBytes = ctx.bHistBytes ?? ctx.state.specKvBHistBytes;
  let model = buildSpecKvModel({ ...ctx, forcedScissorA: currentForcedA, bHistBytes: currentBHist });
  let markup = buildSpecKvMarkup(model);
  mountChart(container, markup, ctx.state.tourActive);

  let draggingScissor = false;

  const rerenderLocal = (nextForcedA: number | null, nextBHist = currentBHist): void => {
    currentForcedA = nextForcedA;
    currentBHist = nextBHist;
    model = buildSpecKvModel({ ...ctx, forcedScissorA: currentForcedA, bHistBytes: currentBHist });
    markup = buildSpecKvMarkup(model);
    mountChart(container, markup, ctx.state.tourActive);
  };

  const computeScissorFromClientX = (clientX: number): number | null => {
    const svg = container.querySelector<SVGSVGElement>('[data-testid="sigma-speckv-svg"]');
    const handle = container.querySelector<SVGGElement>('[data-role="scissor-handle"]');
    if (!svg || !handle) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0) return null;
    const svgW = Number(handle.getAttribute('data-scissor-svg-w') ?? '980');
    const svgX = ((clientX - rect.left) / rect.width) * svgW;
    const trackLeft = Number(handle.getAttribute('data-scissor-track-left') ?? '116');
    const slotStep = Number(handle.getAttribute('data-scissor-slot-step') ?? '92');
    const boxW = Number(handle.getAttribute('data-scissor-box-w') ?? '78');
    const L = Number(handle.getAttribute('data-scissor-lprime') ?? '8');
    const offset = (slotStep - boxW) / 2;
    const rawA = Math.round((svgX + offset - trackLeft) / slotStep - 1);
    return clamp(rawA, 0, L);
  };

  const onWindowPointerMove = (ev: PointerEvent): void => {
    if (ctx.state.tourActive) return;
    if (!draggingScissor) return;
    const nextA = computeScissorFromClientX(ev.clientX);
    if (nextA !== null && nextA !== model.scissor.acceptedLen) {
      rerenderLocal(nextA);
      callbacks.onChangeScissorA?.(nextA);
    }
  };

  const onWindowPointerUp = (): void => {
    draggingScissor = false;
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', onWindowPointerUp);
      window.removeEventListener('pointercancel', onWindowPointerUp);
    }
  };

  const onPointerDown = (ev: PointerEvent): void => {
    if (ctx.state.tourActive) return;
    const target = ev.target as Element | null;
    if (!target?.closest('[data-role="scissor-handle"]')) return;
    ev.preventDefault();
    draggingScissor = true;
    if (typeof window !== 'undefined') {
      window.addEventListener('pointermove', onWindowPointerMove);
      window.addEventListener('pointerup', onWindowPointerUp);
      window.addEventListener('pointercancel', onWindowPointerUp);
    }
  };

  const onClick = (ev: MouseEvent): void => {
    if (ctx.state.tourActive) return;
    const target = ev.target as Element | null;
    const btn = target?.closest<HTMLElement>('[data-action]');
    if (!btn) return;
    if (btn.getAttribute('disabled') !== null) return;
    const action = btn.getAttribute('data-action');
    if (action === 'select-schedule') {
      const sch = btn.getAttribute('data-schedule') as SigmaModeCSchedule | null;
      if (sch) callbacks.onSelectSchedule?.(sch);
    } else if (action === 'select-drafter') {
      const dr = btn.getAttribute('data-drafter') as SigmaModeCDrafterMode | null;
      if (dr) callbacks.onSelectDrafter?.(dr);
    } else if (action === 'select-scissor') {
      const cut = Number(btn.getAttribute('data-scissor'));
      if (Number.isInteger(cut)) {
        rerenderLocal(cut);
        callbacks.onChangeScissorA?.(cut);
      }
    } else if (action === 'reset-scissor') {
      rerenderLocal(null);
      callbacks.onChangeScissorA?.(null);
    } else if (action === 'select-bhist') {
      const bh = Number(btn.getAttribute('data-bhist')) as SigmaKvHistBytes;
      if (bh === 1 || bh === 2 || bh === 4) {
        rerenderLocal(currentForcedA, bh);
        callbacks.onChangeBHistBytes?.(bh);
      }
    } else if (action === 'run-modec-round') {
      callbacks.onRunNewRound?.();
    }
  };

  container.addEventListener('pointerdown', onPointerDown);
  container.addEventListener('click', onClick);

  const destroy = (): void => {
    onWindowPointerUp();
    container.removeEventListener('pointerdown', onPointerDown);
    container.removeEventListener('click', onClick);
  };
  registerContainerCleanup(container, destroy);

  return {
    surface: 'spec_kv',
    root: container.firstElementChild as HTMLElement | null,
    getMarkup: () => markup,
    destroy,
  };
}

// ============================================================================
// 6. VIEW 7 — MODE D & ROOFLINES (`renderModeDRooflinesView2D`)
// ============================================================================

function buildDefaultModeDCandidates(lCand: SigmaModeDCandidateLen): readonly SigmaModeDCandidatePreset[] {
  // Deliberately include L_cand != L' (L' = 8) candidates to prove single-block M5 zero-chunking (`A-59`).
  const baseA = [64, 67, 70, 75, 78, 82]; // 6 tokens (!= 8)
  const baseB = [64, 65, 67, 68, 70, 71, 75, 76]; // 8 tokens
  const baseC = [6, 64, 67, 70, 75, 78, 82, 84, 88, 91, 95, 98]; // 12 tokens (!= 8)

  const makeLen = (src: readonly number[], targetLen: number): number[] => {
    const out: number[] = [];
    for (let i = 0; i < targetLen; i++) {
      out.push(src[i % src.length]);
    }
    return out;
  };

  const rawDefs: { readonly id: string; readonly label: string; readonly ids: readonly number[] }[] = [
    { id: 'cand_short_6', label: 'Candidate A (6 tok != L\')', ids: baseA },
    { id: 'cand_active', label: `Candidate B (L_cand=${lCand})`, ids: makeLen(baseB, lCand) },
    { id: 'cand_long_12', label: 'Candidate C (12 tok != L\')', ids: baseC },
  ];

  return Object.freeze(
    rawDefs.map((item) => {
      const text = safeUiText(decodeSigmaTokens(item.ids).join(' '));
      return Object.freeze({
        id: item.id,
        label: item.label,
        tokenIds: Object.freeze([...item.ids]),
        text,
        charLength: Math.max(1, text.length),
      });
    }),
  );
}

function tokenIdsEqual(
  a: Int32Array | readonly number[],
  b: Int32Array | readonly number[],
): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function formatCandidatePreviewText(text: string, maxChars = 26): string {
  if (text.length <= maxChars) return text;
  const raw = text.slice(0, maxChars);
  const lastSpace = raw.lastIndexOf(' ');
  const cut = lastSpace >= maxChars - 10 ? raw.slice(0, lastSpace) : raw.trimEnd();
  return `${cut}...`;
}

export function formatModeDProgressStatusText(prog: SigmaModeDProgress): string {
  const repPrefix =
    prog.numReplicates > 1 ? `Rep ${prog.replicateIndex + 1}/${prog.numReplicates} · ` : '';
  return safeUiText(
    `Running (${repPrefix}${prog.phase}) · Diff ${prog.completedDiffDraws}/${prog.totalDiffDraws} · Rec ${prog.completedRecDraws}/${prog.totalRecDraws} · maxSlice=${fmtFixed(
      prog.maxSliceMs,
      2,
    )} ms`,
  );
}

export function buildModeDRooflinesModel(
  ctx: SigmaModeDRooflinesContext,
): SigmaModeDRooflinesModel {
  const { session, state } = ctx;
  const scale = state.modelScale;
  const weights = session.getWeightsForScale(scale);
  const cfg = weights.config;
  const branch = session.getActiveBranch();

  const lCand: SigmaModeDCandidateLen = state.modeDLCand;
  const kappaFb: SigmaModeDKappaFb = state.modeDKappaFb;
  const scaleMode: SigmaModeDScaleMode = state.modeDScale;
  const bHistBytes: SigmaKvHistBytes = state.specKvBHistBytes;
  const rooflineMetric = ctx.rooflineMetric ?? 'bytes';

  const candidates = buildDefaultModeDCandidates(lCand);
  const selectedCandidateId = ctx.selectedCandidateId ?? candidates[1].id;
  const selectedCandidate =
    candidates.find((c) => c.id === selectedCandidateId) ?? candidates[1];

  const [gamma0, gamma1] = weights.gammaBounds;
  const sigma0 = sigmaFromGammaFp64(gamma0);
  const deltaVarGamma1 = computeDeltaVarFp64(gamma1);
  const instantLPrior = computePriorLossFp64(
    selectedCandidate.tokenIds.length,
    cfg.latentDim,
    gamma1,
  );

  // Mode-D exclusive SNR'(t) beacon evaluated strictly with callerMode = 'D'!
  const snrPrimeCurve: { readonly t: number; readonly snrPrime: number }[] = [];
  const curveSamples = 17;
  for (let i = 0; i < curveSamples; i++) {
    const t = 0.03 + (0.94 * i) / (curveSamples - 1);
    const ev = evalBernsteinDeCasteljauFp64(t, weights.bernsteinIncrements, weights.gammaBounds, cfg.latentDim);
    const snrPrime = computeModeDSnrPrimeFp64(ev, 'D');
    snrPrimeCurve.push(Object.freeze({ t, snrPrime }));
  }
  const midEval = evalBernsteinDeCasteljauFp64(0.5, weights.bernsteinIncrements, weights.gammaBounds, cfg.latentDim);
  const snrPrimeMid = computeModeDSnrPrimeFp64(midEval, 'D');

  const expectedOutputPrior = !branch.policy.disableOutputPrior;
  const rawResult = ctx.result !== undefined ? ctx.result : branch.lastModeDResult ?? null;
  let result: SigmaModeDResult | null = null;
  if (
    rawResult !== null &&
    !rawResult.cancelled &&
    rawResult.scale === scale &&
    rawResult.kappaFb === kappaFb &&
    (!('outputPriorEnabled' in rawResult) || rawResult.outputPriorEnabled === expectedOutputPrior)
  ) {
    const matchesSelected = tokenIdsEqual(rawResult.candidateTokenIds, selectedCandidate.tokenIds);
    const matchesOtherPreset =
      !matchesSelected &&
      candidates.some((c) => tokenIdsEqual(rawResult.candidateTokenIds, c.tokenIds));
    if (matchesSelected || (ctx.result !== undefined && !matchesOtherPreset)) {
      result = rawResult;
    }
  }

  const kDiff = result?.kDiff ?? SIGMA_MODE_D_DEFAULT_K_DIFF;
  const kRec = result?.kRec ?? SIGMA_MODE_D_DEFAULT_K_REC;
  const contractionCountK2 = 2 * kDiff + kRec;
  const forwardPassCountK2 = 2 * (kDiff + kRec);
  const contractionCountK1 = kDiff;
  const forwardPassCountK1 = kDiff + kRec;

  const rawReplicate = ctx.replicateResult ?? null;
  const replicateResult =
    rawReplicate !== null &&
    !rawReplicate.cancelled &&
    rawReplicate.scale === scale &&
    rawReplicate.kappaFb === kappaFb &&
    rawReplicate.replicateResults.length > 0 &&
    tokenIdsEqual(rawReplicate.replicateResults[0].candidateTokenIds, selectedCandidate.tokenIds)
      ? rawReplicate
      : null;

  const regime: SigmaRooflineRegime = scaleMode === 'prod_65k' ? 'prod_65k' : 'mini';
  const rooflineSweep = buildRooflineSweep(scale, regime, {
    bHistBytes,
    lCand,
    kappaFb,
    strideS: regime === 'prod_65k' ? SIGMA_PROD_CONFIGS[scale].blockSize : state.commitStrideS,
  });

  // Select representative T snapshot on the sweep (T_cross in prod_65k; T=64 in mini).
  const targetT = regime === 'prod_65k' ? rooflineSweep.tCrossFullDenseHeadCeil : 64;
  let rooflineSnapshot = rooflineSweep.points[0];
  let bestDist = Math.abs(rooflineSnapshot.T - targetT);
  for (let i = 1; i < rooflineSweep.points.length; i++) {
    const dist = Math.abs(rooflineSweep.points[i].T - targetT);
    if (dist < bestDist) {
      bestDist = dist;
      rooflineSnapshot = rooflineSweep.points[i];
    }
  }

  const prod3b = computeProdSpecMetrics('3b', bHistBytes);
  const prod8b = computeProdSpecMetrics('8b', bHistBytes);

  return Object.freeze({
    scale,
    configId: cfg.configId,
    blockSize: cfg.blockSize,
    lCand,
    kappaFb,
    scaleMode,
    bHistBytes,
    running: state.modeDRunning,
    requestGenId: state.modeDRequestGenId,
    gamma0,
    gamma1,
    sigma0,
    deltaVarGamma1,
    instantLPrior,
    snrPrimeMid,
    snrPrimeCurve: Object.freeze(snrPrimeCurve),
    kDiff, kRec,
    contractionCountActive: kappaFb === 2 ? contractionCountK2 : contractionCountK1,
    forwardPassCountActive: kappaFb === 2 ? forwardPassCountK2 : forwardPassCountK1,
    contractionCountK2,
    forwardPassCountK2,
    contractionCountK1,
    forwardPassCountK1,
    progress: ctx.progress ?? null,
    result,
    replicateResult,
    shuffleResult: result && result.diffDraws.length && !ctx.state.modeDRunning ? ctx.shuffleResult ?? null : null,
    candidates,
    rankedCandidates: ctx.rankedCandidates ?? null,
    selectedCandidateId,
    rooflineMetric,
    rooflineSweep,
    rooflineSnapshot,
    prod3bCrossovers: Object.freeze({
      tCross: prod3b.tCrossFullDenseHeadCeil,
      twoTCross: prod3b.twoTCrossCeil,
    }),
    prod8bCrossovers: Object.freeze({
      tCross: prod8b.tCrossFullDenseHeadCeil,
      twoTCross: prod8b.twoTCrossCeil,
    }),
  });
}

function buildModeDSnrPrimeSparklineSvg(model: SigmaModeDRooflinesModel): string {
  const svgW = 240;
  const svgH = 44;
  const padL = 8;
  const padR = 8;
  const padT = 6;
  const padB = 13;
  const w = svgW - padL - padR;
  const h = svgH - padT - padB;

  // SNR'(t) < 0 everywhere; plot log10(|SNR'(t)|) cleanly so shape across t in (0, 1) is visible.
  const vals = model.snrPrimeCurve.map((p) => Math.log10(Math.max(1e-12, Math.abs(p.snrPrime))));
  let minV = vals[0];
  let maxV = vals[0];
  for (let i = 1; i < vals.length; i++) {
    if (vals[i] < minV) minV = vals[i];
    if (vals[i] > maxV) maxV = vals[i];
  }
  const span = Math.max(1e-6, maxV - minV);
  const pts = model.snrPrimeCurve
    .map((p, idx) => {
      const x = padL + p.t * w;
      const y = padT + (1 - (vals[idx] - minV) / span) * h;
      return `${fmtFixed(x, 1)},${fmtFixed(y, 1)}`;
    })
    .join(' ');

  return `<svg class="sigma-c2d-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="Mode-D exclusive d/dt SNR prime profile">
    <rect x="0" y="0" width="${svgW}" height="${svgH}" rx="5" fill="${C2D_PALETTE.surfaceMuted}"/>
    <polyline points="${pts}" fill="none" stroke="${C2D_PALETTE.violet}" stroke-width="2" stroke-linejoin="round"/>
    <text x="${padL}" y="${svgH - 3}" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.violet}">${escapeHtml(
      `d/dt SNR'(0.5) = ${fmtSci(model.snrPrimeMid, 2)} < 0`,
    )}</text>
  </svg>`;
}

function buildModeDDualDensitySvg(model: SigmaModeDRooflinesModel): string {
  const res = model.result;
  const svgW = 640;
  const svgH = 202;
  const padL = 48;
  const padR = 14;
  const topY = 20;
  const barAreaH = 74;
  const deltaTopY = 128;
  const deltaH = 54;
  const usableW = svgW - padL - padR;

  const parts: string[] = [];
  parts.push(
    `<svg class="sigma-c2d-svg" data-testid="sigma-moded-a58-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="A-58 explicit non-inequality dual-density comparator and bipolar Delta_cross strip">`,
  );

  if (!res) {
    // Clean pre-run state displaying exact closed-form L_prior / L_cand baseline
    const activeCand = model.candidates.find((c) => c.id === model.selectedCandidateId);
    const L = activeCand ? activeCand.tokenIds.length : model.lCand;
    const priorPerPos = model.instantLPrior / Math.max(1, L);
    parts.push(
      `<rect x="${padL}" y="${topY}" width="${usableW}" height="${barAreaH}" rx="6" fill="${C2D_PALETTE.surfaceMuted}" stroke="${C2D_PALETTE.border}"/>`,
    );
    parts.push(
      `<text x="${padL + usableW / 2}" y="${topY + barAreaH / 2 - 8}" text-anchor="middle" font-family="${FONT_SANS}" font-size="11.5" font-weight="600" fill="${C2D_PALETTE.ink}">Click "Run Cooperative NELBO" to populate Stream-2 L_var vs. untied Stream-1 -log p_causal</text>`,
    );
    parts.push(
      `<text x="${padL + usableW / 2}" y="${topY + barAreaH / 2 + 12}" text-anchor="middle" font-family="${FONT_MONO}" font-size="10" fill="${C2D_PALETTE.cobalt}">${escapeHtml(
        `Instant Closed-Form L_prior = ${fmtFixed(model.instantLPrior, 5)} nats (${fmtFixed(
          priorPerPos,
          5,
        )} / tok across L_cand=${L})`,
      )}</text>`,
    );
    parts.push(
      `<rect x="${padL}" y="${deltaTopY}" width="${usableW}" height="${deltaH}" rx="6" fill="${C2D_PALETTE.surfaceMuted}" stroke="${C2D_PALETTE.border}"/>`,
    );
    parts.push(
      `<line x1="${padL + 8}" y1="${deltaTopY + deltaH / 2}" x2="${padL + usableW - 8}" y2="${deltaTopY + deltaH / 2}" stroke="${C2D_PALETTE.inkSubtle}" stroke-dasharray="4 3"/>`,
    );
    parts.push(
      `<text x="${padL + usableW / 2}" y="${deltaTopY + deltaH / 2 - 8}" text-anchor="middle" font-family="${FONT_MONO}" font-size="9.5" fill="${C2D_PALETTE.inkMuted}">Bipolar Delta_cross,l = L_var,l - (-log p_causal,l) · No universal &gt;= inequality</text>`,
    );
    parts.push(`</svg>`);
    return parts.join('');
  }

  const L = res.candidateLen;
  let maxBar = 1e-3;
  let maxAbsDelta = 1e-3;
  for (let l = 0; l < L; l++) {
    maxBar = Math.max(maxBar, res.perTokenNelbo[l], res.perTokenCausalNll[l]);
    maxAbsDelta = Math.max(maxAbsDelta, Math.abs(res.perTokenBipolarDelta[l]));
  }

  // Top grouped bars: L_var,l (Oxide) vs -log p_causal,l (Cobalt)
  parts.push(
    `<text x="${padL}" y="14" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="${C2D_PALETTE.ink}">Stream-2 L_var (Oxide) vs. Stream-1 -log p_causal (Cobalt · Shift-by-1 h_{l-1} -&gt; r_l)</text>`,
  );
  // Horizontal grid lines
  for (let g = 0; g <= 2; g++) {
    const gy = topY + (barAreaH * g) / 2;
    const gv = maxBar * (1 - g / 2);
    parts.push(
      `<line x1="${padL}" y1="${gy}" x2="${padL + usableW}" y2="${gy}" stroke="${C2D_PALETTE.border}" stroke-width="1"/>`,
    );
    parts.push(
      `<text x="${padL - 6}" y="${gy}" text-anchor="end" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.5" fill="${C2D_PALETTE.inkSubtle}">${fmtFixed(
        gv,
        1,
      )}</text>`,
    );
  }

  const groupW = usableW / Math.max(1, L);
  const bw = clamp((groupW - 6) / 2, 4, 22);

  for (let l = 0; l < L; l++) {
    const gx = padL + l * groupW + groupW / 2;
    const hVar = (clamp(res.perTokenNelbo[l], 0, maxBar) / maxBar) * barAreaH;
    const hAr = (clamp(res.perTokenCausalNll[l], 0, maxBar) / maxBar) * barAreaH;

    parts.push(
      `<rect x="${fmtFixed(gx - bw - 1, 1)}" y="${fmtFixed(topY + barAreaH - hVar, 1)}" width="${fmtFixed(
        bw,
        1,
      )}" height="${fmtFixed(hVar, 1)}" rx="2" fill="${C2D_PALETTE.oxide}"/>`,
    );
    parts.push(
      `<rect x="${fmtFixed(gx + 1, 1)}" y="${fmtFixed(topY + barAreaH - hAr, 1)}" width="${fmtFixed(
        bw,
        1,
      )}" height="${fmtFixed(hAr, 1)}" rx="2" fill="${C2D_PALETTE.cobalt}"/>`,
    );

    if (L <= 16 || l % 2 === 0 || l === L - 1) {
      const tokTxt = safeTokenLabel(res.candidateTokenIds[l]).slice(0, 5);
      parts.push(
        `<text x="${fmtFixed(gx, 1)}" y="${topY + barAreaH + 12}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
          L <= 12 ? `${l}:${tokTxt}` : `${l}`,
        )}</text>`,
      );
    }
  }

  // Bottom bipolar Delta_cross,l diverging strip
  const midY = deltaTopY + deltaH / 2;
  parts.push(
    `<text x="${padL}" y="${deltaTopY - 6}" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="${C2D_PALETTE.ink}">${escapeHtml(
      res.hasNegativeGapToken
        ? 'Bipolar Delta_cross,l: Negative-gap token(s) refute universal L_var >= -log p_causal'
        : 'Bipolar Delta_cross,l = L_var,l - (-log p_causal,l) · No universal >= inequality',
    )}</text>`,
  );
  parts.push(
    `<rect x="${padL}" y="${deltaTopY}" width="${usableW}" height="${deltaH}" rx="4" fill="#FAFBFD" stroke="${C2D_PALETTE.border}"/>`,
  );
  parts.push(
    `<line x1="${padL}" y1="${midY}" x2="${padL + usableW}" y2="${midY}" stroke="${C2D_PALETTE.ink}" stroke-width="1"/>`,
  );
  parts.push(
    `<text x="${padL - 6}" y="${deltaTopY + 6}" text-anchor="end" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.oxide}">+${fmtFixed(
      maxAbsDelta,
      1,
    )}</text>`,
  );
  parts.push(
    `<text x="${padL - 6}" y="${midY}" text-anchor="end" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.ink}">0</text>`,
  );
  parts.push(
    `<text x="${padL - 6}" y="${deltaTopY + deltaH - 2}" text-anchor="end" font-family="${FONT_MONO}" font-size="8" fill="${C2D_PALETTE.teal}">-${fmtFixed(
      maxAbsDelta,
      1,
    )}</text>`,
  );

  for (let l = 0; l < L; l++) {
    const gx = padL + l * groupW + groupW / 2;
    const dVal = res.perTokenBipolarDelta[l];
    const barLen = (Math.abs(dVal) / maxAbsDelta) * (deltaH / 2 - 5);
    const barY = dVal >= 0 ? midY - barLen : midY;
    const color = dVal >= 0 ? C2D_PALETTE.oxide : C2D_PALETTE.teal;
    const dw = clamp(groupW * 0.52, 5, 24);
    parts.push(
      `<rect x="${fmtFixed(gx - dw / 2, 1)}" y="${fmtFixed(barY, 1)}" width="${fmtFixed(
        dw,
        1,
      )}" height="${fmtFixed(Math.max(1.5, barLen), 1)}" rx="2" fill="${color}"/>`,
    );
  }

  parts.push(
    `<text x="${padL}" y="${svgH - 6}" font-family="${FONT_MONO}" font-size="8.5" fill="${C2D_PALETTE.inkMuted}">${escapeHtml(
      `Total L_var = ${fmtFixed(res.nelbo, 3)} nats · Untied Causal NLL = ${fmtFixed(
        res.causalNll,
        3,
      )} nats · Signed Delta_cross = ${fmtSigned(res.nelbo - res.causalNll, 3)} nats`,
    )}</text>`,
  );

  parts.push(`</svg>`);
  return parts.join('');
}

function buildRooflineSweepSvg(model: SigmaModeDRooflinesModel): string {
  const { rooflineSweep, rooflineMetric, scaleMode } = model;
  const svgW = 580;
  const svgH = 204;
  const padL = 58;
  const padR = 16;
  const padT = 40;
  const padB = 38;
  const plotW = svgW - padL - padR;
  const plotH = svgH - padT - padB;

  const modesToSweep: readonly {
    readonly id: SigmaMode;
    readonly label: string;
    readonly color: string;
    readonly dash?: string;
  }[] = [
    { id: 'B', label: 'Mode B (AR Floor)', color: C2D_PALETTE.cobalt },
    { id: 'A_prime', label: "Mode A' (DMD)", color: C2D_PALETTE.emerald },
    { id: 'C', label: 'Mode C (Spec III-A)', color: C2D_PALETTE.ochre },
    { id: 'A', label: 'Mode A (Diff)', color: C2D_PALETTE.oxide, dash: '5 3' },
  ];

  const readVal = (pt: SigmaFiveModeRooflineResult, m: SigmaMode): number => {
    const entry = pt.modes[m];
    if (rooflineMetric === 'flops') return entry.flopsPerSymbol;
    if (rooflineMetric === 'calls') return entry.callsPerSymbol;
    return entry.bytesMovedPerSymbol;
  };

  let yMax = 1e-6;
  for (let i = 0; i < rooflineSweep.points.length; i++) {
    const pt = rooflineSweep.points[i];
    for (let j = 0; j < modesToSweep.length; j++) {
      const v = readVal(pt, modesToSweep[j].id);
      if (v > yMax) yMax = v;
    }
  }
  yMax *= 1.12;
  const maxT = Math.max(1, rooflineSweep.maxT);

  const mapX = (t: number): number => padL + (clamp(t, 0, maxT) / maxT) * plotW;
  const mapY = (v: number): number => padT + (1 - clamp(v, 0, yMax) / yMax) * plotH;

  const yTitle =
    rooflineMetric === 'flops'
      ? 'Strictly Linear FLOPs / Symbol (Decode Modes · Mode B is Strict Floor)'
      : rooflineMetric === 'calls'
        ? 'Strictly Linear Forward Calls / Symbol (Batch-1)'
        : 'Strictly Linear HBM Weight + KV Bytes Moved / Symbol (Batch-1)';

  const parts: string[] = [];
  parts.push(
    `<svg class="sigma-c2d-svg" data-testid="sigma-roofline-svg" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${escapeHtml(
      `A-67 strictly linear 5-mode roofline sweep up to T=${maxT} with T_cross and 2*T_cross pins`,
    )}">`,
  );

  parts.push(
    `<text x="${padL}" y="13" font-family="${FONT_MONO}" font-size="9.5" font-weight="700" fill="${C2D_PALETTE.ink}">${escapeHtml(
      yTitle,
    )}</text>`,
  );

  // Linear horizontal gridlines
  for (let g = 0; g <= 4; g++) {
    const y = padT + (plotH * g) / 4;
    const val = yMax * (1 - g / 4);
    parts.push(
      `<line x1="${padL}" y1="${fmtFixed(y, 1)}" x2="${padL + plotW}" y2="${fmtFixed(y, 1)}" stroke="${C2D_PALETTE.border}" stroke-width="1"/>`,
    );
    const label =
      rooflineMetric === 'bytes'
        ? fmtBytesSafe(val)
        : rooflineMetric === 'calls'
          ? fmtFixed(val, 2)
          : fmtCompactMetric(val);
    parts.push(
      `<text x="${padL - 6}" y="${fmtFixed(y, 1)}" text-anchor="end" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.5" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
        label,
      )}</text>`,
    );
  }

  // Linear X ticks (0 .. 65,536 in Prod 65k Mirror, 0 .. 512 in Mini)
  const xTicks =
    scaleMode === 'prod_65k'
      ? [0, 16384, 32768, 49152, 65536]
      : [0, 128, 256, 384, 512];
  for (let i = 0; i < xTicks.length; i++) {
    const tx = mapX(xTicks[i]);
    parts.push(
      `<line x1="${fmtFixed(tx, 1)}" y1="${padT}" x2="${fmtFixed(tx, 1)}" y2="${padT + plotH}" stroke="${C2D_PALETTE.surfaceSubtle}" stroke-width="1"/>`,
    );
    parts.push(
      `<text x="${fmtFixed(tx, 1)}" y="${padT + plotH + 11}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.3" fill="${C2D_PALETTE.inkSubtle}">${fmtInt(
        xTicks[i],
      )}</text>`,
    );
  }

  // Vertical Crossover Pin Lines (emitted strictly BEFORE decode-mode polylines)
  const tCrossX = mapX(rooflineSweep.tCrossFullDenseHead);
  const twoTCrossX = mapX(rooflineSweep.twoTCross);
  const showTCross = rooflineSweep.tCrossFullDenseHead <= maxT;
  const showTwoTCross = rooflineSweep.twoTCross <= maxT;
  const tLabel = `T_cross=${fmtInt(rooflineSweep.tCrossFullDenseHeadCeil)}`;
  const twoLabel = `2*T_cross=${fmtInt(rooflineSweep.twoTCrossCeil)}`;
  const tPillW = Math.max(82, Math.ceil(tLabel.length * 5.3 + 12));
  const twoPillW = Math.max(94, Math.ceil(twoLabel.length * 5.3 + 12));
  const pillY = 20;
  const pillH = 15;

  let tPillX = clamp(tCrossX - tPillW / 2, padL, padL + plotW - tPillW);
  let twoPillX = clamp(twoTCrossX - twoPillW / 2, padL, padL + plotW - twoPillW);
  if (showTCross && showTwoTCross && tPillX + tPillW + 6 > twoPillX) {
    const overlap = tPillX + tPillW + 6 - twoPillX;
    const shiftRight = Math.min(overlap, padL + plotW - twoPillW - twoPillX);
    twoPillX += shiftRight;
    const remaining = overlap - shiftRight;
    if (remaining > 0) {
      tPillX = Math.max(padL, tPillX - remaining);
    }
  }

  if (showTCross) {
    const anchorX = clamp(tCrossX, tPillX + 6, tPillX + tPillW - 6);
    if (Math.abs(anchorX - tCrossX) > 0.5) {
      parts.push(
        `<line x1="${fmtFixed(anchorX, 1)}" y1="${pillY + pillH}" x2="${fmtFixed(tCrossX, 1)}" y2="${padT}" stroke="${C2D_PALETTE.violet}" stroke-width="1.2"/>`,
      );
      parts.push(
        `<line x1="${fmtFixed(tCrossX, 1)}" y1="${padT}" x2="${fmtFixed(tCrossX, 1)}" y2="${padT + plotH}" stroke="${C2D_PALETTE.violet}" stroke-width="1.5" stroke-dasharray="4 3"/>`,
      );
    } else {
      parts.push(
        `<line x1="${fmtFixed(tCrossX, 1)}" y1="${pillY + pillH}" x2="${fmtFixed(tCrossX, 1)}" y2="${padT + plotH}" stroke="${C2D_PALETTE.violet}" stroke-width="1.5" stroke-dasharray="4 3"/>`,
      );
    }
  }
  if (showTwoTCross) {
    const anchorX = clamp(twoTCrossX, twoPillX + 6, twoPillX + twoPillW - 6);
    if (Math.abs(anchorX - twoTCrossX) > 0.5) {
      parts.push(
        `<line x1="${fmtFixed(anchorX, 1)}" y1="${pillY + pillH}" x2="${fmtFixed(twoTCrossX, 1)}" y2="${padT}" stroke="${C2D_PALETTE.teal}" stroke-width="1.2"/>`,
      );
      parts.push(
        `<line x1="${fmtFixed(twoTCrossX, 1)}" y1="${padT}" x2="${fmtFixed(twoTCrossX, 1)}" y2="${padT + plotH}" stroke="${C2D_PALETTE.teal}" stroke-width="1.5" stroke-dasharray="4 3"/>`,
      );
    } else {
      parts.push(
        `<line x1="${fmtFixed(twoTCrossX, 1)}" y1="${pillY + pillH}" x2="${fmtFixed(twoTCrossX, 1)}" y2="${padT + plotH}" stroke="${C2D_PALETTE.teal}" stroke-width="1.5" stroke-dasharray="4 3"/>`,
      );
    }
  }

  // Strictly linear polylines for decode modes
  for (let j = 0; j < modesToSweep.length; j++) {
    const m = modesToSweep[j];
    const pts = rooflineSweep.points
      .map((pt) => `${fmtFixed(mapX(pt.T), 1)},${fmtFixed(mapY(readVal(pt, m.id)), 1)}`)
      .join(' ');
    const dashAttr = m.dash ? ` stroke-dasharray="${m.dash}"` : '';
    parts.push(
      `<polyline points="${pts}" fill="none" stroke="${m.color}" stroke-width="${
        m.id === 'B' ? 2.4 : 1.9
      }"${dashAttr}/>`,
    );
  }

  // Axes borders
  parts.push(
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="${C2D_PALETTE.ink}" stroke-width="1.2"/>`,
  );
  parts.push(
    `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="${C2D_PALETTE.ink}" stroke-width="1.2"/>`,
  );

  // Opaque Crossover Badge Pills in clean header band strictly ABOVE plot curves (emitted AFTER polylines)
  if (showTCross) {
    parts.push(
      `<rect data-role="roofline-pin-tcross" x="${fmtFixed(tPillX, 1)}" y="${pillY}" width="${tPillW}" height="${pillH}" rx="3" fill="${C2D_PALETTE.violetSoft}" fill-opacity="1" stroke="#CBBDE3"/>`,
    );
    parts.push(
      `<text x="${fmtFixed(tPillX + tPillW / 2, 1)}" y="${fmtFixed(pillY + pillH / 2, 1)}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8" font-weight="700" fill="${C2D_PALETTE.violet}">${escapeHtml(
        tLabel,
      )}</text>`,
    );
  }
  if (showTwoTCross) {
    parts.push(
      `<rect data-role="roofline-pin-2tcross" x="${fmtFixed(twoPillX, 1)}" y="${pillY}" width="${twoPillW}" height="${pillH}" rx="3" fill="${C2D_PALETTE.tealSoft}" fill-opacity="1" stroke="#A5D8D3"/>`,
    );
    parts.push(
      `<text x="${fmtFixed(twoPillX + twoPillW / 2, 1)}" y="${fmtFixed(pillY + pillH / 2, 1)}" text-anchor="middle" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8" font-weight="700" fill="${C2D_PALETTE.teal}">${escapeHtml(
        twoLabel,
      )}</text>`,
    );
  }

  const legY = svgH - 11;
  let legX = padL;
  for (let j = 0; j < modesToSweep.length; j++) {
    const m = modesToSweep[j];
    parts.push(
      `<line x1="${legX}" y1="${legY}" x2="${legX + 14}" y2="${legY}" stroke="${m.color}" stroke-width="2.2"${
        m.dash ? ` stroke-dasharray="${m.dash}"` : ''
      }/>`,
    );
    parts.push(
      `<text x="${legX + 18}" y="${legY}" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.5" fill="${C2D_PALETTE.ink}">${escapeHtml(
        m.label,
      )}</text>`,
    );
    legX += 126;
  }

  parts.push(`</svg>`);
  return parts.join('');
}

export function buildModeDRooflinesMarkup(model: SigmaModeDRooflinesModel): string {
  const res = model.result;
  const prog = model.progress;
  const progPct = model.running
    ? clamp((prog?.fraction ?? 0.05) * 100, 2, 100)
    : res && !res.cancelled
      ? 100
      : 0;

  const metricBtns = (
    [
      { id: 'bytes', label: 'HBM Bytes/sym' },
      { id: 'flops', label: 'FLOPs/sym (Mode B Floor)' },
      { id: 'calls', label: 'Calls/sym' },
    ] as const
  )
    .map(
      (m) =>
        `<button type="button" class="sigma-c2d-btn${model.rooflineMetric === m.id ? ' is-active' : ''}" data-action="select-roofline-metric" data-metric="${m.id}">${escapeHtml(
          m.label,
        )}</button>`,
    )
    .join('');

  // Stacked 3-term calorimeter proportions (L_prior + L_rec + L_diff)
  const lPriorVal = res ? res.lPrior : model.instantLPrior;
  const lRecVal = res ? res.lRec : 0;
  const lDiffVal = res ? res.lDiff : 0;
  const nelboTotal = res ? res.nelbo : model.instantLPrior;
  const denomSum = Math.max(1e-9, lPriorVal + lRecVal + lDiffVal);
  const pctPrior = clamp((lPriorVal / denomSum) * 100, 1, 100);
  const pctRec = res ? clamp((lRecVal / denomSum) * 100, 1, 100 - pctPrior) : 0;
  const pctDiff = res ? Math.max(0, 100 - pctPrior - pctRec) : 0;

  // Display one-based identities, then convert exactly once at the boundary.
  const drawControls = (count: number, positions: number) =>
    `Rep 1 · <label>Draw <input type="number" data-sigma-draw min="1" max="${count}" value="1" style="width:4em"></label>
     <label>Token <input type="number" data-sigma-slot min="1" max="${positions}" value="1" style="width:4em"></label>`;
  // Candidate ranker rows (`A-59` + `A-60` click-to-sphere button; 5 compact columns: # merged into Candidate)
  const rankRowsHtml = model.rankedCandidates
    ? model.rankedCandidates
        .map(
          (cand) => `<tr>
            <td>
              <div style="font-weight:600;"><span class="sigma-c2d-mono">#${cand.rank}</span> ${escapeHtml(cand.label)}</div>
              <div class="sigma-c2d-mono" style="font-size:9px; color:${C2D_PALETTE.inkSubtle};">${escapeHtml(
                formatCandidatePreviewText(cand.text, 26),
              )}</div>
            </td>
            <td class="sigma-c2d-mono">${cand.tokenLength}t / ${cand.charLength}c${
              cand.candidateLenDiffersFromBlockSize
                ? ` <span class="sigma-c2d-badge" data-tone="violet">!=L'</span>`
                : ''
            }</td>
            <td class="sigma-c2d-mono">${fmtFixed(cand.nelboPerChar, 4)}</td>
            <td class="sigma-c2d-mono">${fmtFixed(cand.causalNllPerChar, 4)}</td>
            <td>${drawControls(cand.result.kDiff, cand.tokenLength)}
            <button type="button" class="sigma-c2d-btn-action sigma-c2d-btn-action--sm" data-action="drilldown-sphere" data-candidate-id="${escapeHtml(
              cand.id,
            )}">16D Sphere -&gt;</button></td>
          </tr>`,
        )
        .join('')
    : model.candidates
        .map((cand, idx) => {
          const differs = cand.tokenIds.length !== model.blockSize;
          const isSel = cand.id === model.selectedCandidateId;
          const matchesRes =
            res !== null &&
            !res.cancelled &&
            res.scale === model.scale &&
            res.kappaFb === model.kappaFb &&
            tokenIdsEqual(res.candidateTokenIds, cand.tokenIds);
          return `<tr${isSel ? ` style="background:${C2D_PALETTE.cobaltSoft};"` : ''}>
            <td>
              <div style="font-weight:600;"><span class="sigma-c2d-mono">#${idx + 1}</span> ${escapeHtml(cand.label)}</div>
              <div class="sigma-c2d-mono" style="font-size:9px; color:${C2D_PALETTE.inkSubtle};">${escapeHtml(
                formatCandidatePreviewText(cand.text, 26),
              )}</div>
            </td>
            <td class="sigma-c2d-mono">${cand.tokenIds.length}t / ${cand.charLength}c${
              differs ? ` <span class="sigma-c2d-badge" data-tone="violet">!=L'</span>` : ''
            }</td>
            <td class="sigma-c2d-mono">${
              isSel && matchesRes ? fmtFixed(res.nelbo / cand.charLength, 4) : 'pending'
            }</td>
            <td class="sigma-c2d-mono">${
              isSel && matchesRes ? fmtFixed(res.causalNll / cand.charLength, 4) : 'pending'
            }</td>
            <td>
              <div class="sigma-c2d-row" style="gap:4px;">
                <button type="button" class="sigma-c2d-btn-action sigma-c2d-btn-action--sm" data-action="select-candidate" data-candidate-id="${escapeHtml(
                  cand.id,
                )}">Use</button>
                ${matchesRes ? drawControls(model.kDiff, cand.tokenIds.length) : ''}
                <button type="button" class="sigma-c2d-btn-action sigma-c2d-btn-action--sm"${matchesRes && !model.running ? '' : ' disabled title="Score this candidate to inspect its draw."'} data-action="drilldown-sphere" data-candidate-id="${escapeHtml(
                  cand.id,
                )}">16D Sphere -&gt;</button>
              </div>
            </td>
          </tr>`;
        })
        .join('');

  // All 5 Modes Linear Table at snapshot T (proving Mode B is ALWAYS strict FLOPs/symbol lower floor!)
  const fiveModeRows = model.rooflineSnapshot.orderedModes
    .map((entry: SigmaModeRooflineEntry) => {
      const isFloor = entry.mode === 'B';
      const beatsHbm = entry.bytesRatioVsModeB < 1.0 && entry.role === 'decode';
      return `<tr${isFloor ? ` style="background:${C2D_PALETTE.cobaltSoft};"` : ''}>
        <td><strong>${escapeHtml(entry.label)}</strong>${
          isFloor ? ` <span class="sigma-c2d-badge" data-tone="cobalt">STRICT FLOP FLOOR</span>` : ''
        }${beatsHbm ? ` <span class="sigma-c2d-badge" data-tone="emerald">HBM WIN</span>` : ''}</td>
        <td class="sigma-c2d-mono">${fmtFixed(entry.callsPerSymbol, 3)}</td>
        <td class="sigma-c2d-mono">${fmtCompactMetric(entry.flopsPerSymbol)} (${fmtFixed(
          entry.flopsRatioVsModeB,
          2,
        )}x)</td>
        <td class="sigma-c2d-mono">${fmtBytesSafe(entry.bytesMovedPerSymbol)} (${fmtFixed(
          entry.bytesRatioVsModeB,
          2,
        )}x)</td>
      </tr>`;
    })
    .join('');

  const shuffleHtml = model.shuffleResult
    ? `<span class="sigma-c2d-badge" data-tone="${model.shuffleResult.passed ? 'emerald' : 'crimson'}">${escapeHtml(
        `Draw-Order Shuffle: maxDiff=${fmtSci(model.shuffleResult.maxNormalizedDiff, 2)} ${model.shuffleResult.passed ? '<' : '>='} ${model.shuffleResult.tolerance} (${
          model.shuffleResult.passed ? 'PASS' : 'CHECK'
        })`,
      )}</span>`
    : '';

  const repHtml = model.replicateResult
    ? `<span class="sigma-c2d-badge" data-tone="teal">${escapeHtml(
        `${model.replicateResult.replicates}x Replicate Unbiased SE = ${fmtFixed(
          model.replicateResult.replicateSe,
          4,
        )} nats (mean ${fmtFixed(model.replicateResult.meanNelbo, 3)})`,
      )}</span>`
    : '';

  return `<div class="sigma-c2d-view" data-view="mode_d" data-testid="sigma-view-moded">
  <div class="sigma-c2d-shell">
    <div class="sigma-c2d-plaque-paper-only" data-testid="sigma-moded-paper-only-plaque" role="status">
      <span>${escapeHtml(SIGMA_MODE_D_PAPER_ONLY_PLAQUE)}</span>
      <span class="sigma-c2d-plaque-note">Single-block M5 variational NELBO (S16) · Zero L'-chunking · Cooperative &lt;= 8 ms/slice 4L runner</span>
    </div>

    <header class="sigma-c2d-header">
      <div class="sigma-c2d-title-group">
        <h2 class="sigma-c2d-title">View 7 · Mode D &amp; Rooflines — FP64 NELBO Calorimeter &amp; 5-Mode Comparator</h2>
        <div class="sigma-c2d-subtitle">Native-2D SVG · WebGL2 Idle · Config ${escapeHtml(
          model.configId,
        )} (${model.scale.toUpperCase()}) · genId=#${model.requestGenId}</div>
      </div>
    </header>

    <div class="sigma-c2d-grid-2">
      <div class="sigma-c2d-col">
        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-57 · Cooperative &lt;= 8 ms/Slice FP64 NELBO Calorimeter</h3>
            <div class="sigma-c2d-row">
              <span class="sigma-c2d-badge" data-tone="violet">MODE-D EXCLUSIVE d/dt SNR'(t)</span>
              <span class="sigma-c2d-badge" data-tone="teal">K_diff=${model.kDiff} + K_rec=${model.kRec}</span>
            </div>
          </div>

          <div class="sigma-c2d-row" style="margin-bottom:6px;">
            <button type="button" class="sigma-c2d-btn-action is-primary" data-action="run-moded" data-testid="sigma-moded-run-btn"${
              model.running ? ' disabled' : ''
            }>${escapeHtml(res ? 'Re-run Cooperative NELBO' : 'Run Cooperative NELBO')}</button>
            ${
              model.running
                ? `<button type="button" class="sigma-c2d-btn-action is-danger" data-action="cancel-moded" data-testid="sigma-moded-cancel-btn">Cancel (gen #${model.requestGenId})</button>`
                : ''
            }
            <button type="button" class="sigma-c2d-btn-action" data-action="run-shuffle" data-testid="sigma-moded-shuffle-btn"${!res?.diffDraws.length || model.running ? ' disabled' : ''}>Shuffle stored integrands</button>
            <button type="button" class="sigma-c2d-btn-action" data-action="run-replicate-se" data-testid="sigma-moded-replicate-btn"${
              model.running ? ' disabled' : ''
            }>4x Replicate SE</button>
          </div>

          <div style="margin-bottom:6px;">
            <div style="display:flex; justify-content:space-between; font-size:10px; margin-bottom:3px;">
              <span class="sigma-c2d-mono" data-role="moded-progress-status" data-testid="sigma-moded-progress-status">${escapeHtml(
                model.running && prog
                  ? formatModeDProgressStatusText(prog)
                  : model.running
                    ? `Starting cooperative <= 8 ms/slice Mode D run (gen #${model.requestGenId})...`
                    : res
                      ? `Complete · L_var = ${fmtFixed(res.nelbo, 4)} nats (${fmtFixed(
                          res.nelboPerToken,
                          4,
                        )} / tok) · maxSlice=${fmtFixed(res.maxSliceMs, 2)} ms`
                      : `Ready · Instant closed-form L_prior = ${fmtFixed(model.instantLPrior, 5)} nats (FP64 non-negative)`,
              )}</span>
              <span class="sigma-c2d-mono" data-role="moded-progress-pct" data-testid="sigma-moded-progress-pct">${fmtFixed(progPct, 0)}%</span>
            </div>
            <div class="sigma-c2d-progress-track">
              <div class="sigma-c2d-progress-fill" data-role="moded-progress-fill" style="width:${fmtFixed(progPct, 1)}%;"></div>
            </div>
          </div>

          <div class="sigma-c2d-kv-grid">
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">L_prior (FP64)</span>
              <span class="sigma-c2d-kpi-val">${fmtFixed(lPriorVal, 5)} nats</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">L_rec (K=${model.kRec}, g_0)</span>
              <span class="sigma-c2d-kpi-val">${res ? `${fmtFixed(lRecVal, 4)} nats` : 'pending'}</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">L_diff (K=${model.kDiff})</span>
              <span class="sigma-c2d-kpi-val">${res ? `${fmtFixed(lDiffVal, 4)} nats` : 'pending'}</span>
            </div>
            <div class="sigma-c2d-kpi">
              <span class="sigma-c2d-kpi-label">Total L_var</span>
              <span class="sigma-c2d-kpi-val">${res ? `${fmtFixed(nelboTotal, 4)} nats` : 'pending'}</span>
            </div>
          </div>

          <div style="margin-top:6px;">
            <div style="display:flex; height:9px; border-radius:5px; overflow:hidden; border:1px solid ${C2D_PALETTE.border}; background:${C2D_PALETTE.surfaceSubtle};">
              <div style="width:${fmtFixed(pctPrior, 1)}%; background:${C2D_PALETTE.cobalt};" title="L_prior"></div>
              <div style="width:${fmtFixed(pctRec, 1)}%; background:${C2D_PALETTE.ochre};" title="L_rec"></div>
              <div style="width:${fmtFixed(pctDiff, 1)}%; background:${C2D_PALETTE.oxide};" title="L_diff"></div>
            </div>
          </div>

          <div class="sigma-c2d-grid-eq" style="margin-top:6px;">
            <div>
              <div class="sigma-c2d-callout" data-tone="ochre">
                <strong>Endpoint (Guard #2):</strong> ${escapeHtml(SIGMA_MODE_D_ENDPOINT_LABEL)} — gamma_0 = ${fmtFixed(
                  model.gamma0,
                  3,
                )}, sigma_0 = ${fmtFixed(model.sigma0, 4)} &gt; 0 (Delta_var(gamma_1=${fmtFixed(
                  model.gamma1,
                  3,
                )}) = ${fmtSci(model.deltaVarGamma1, 2)}).
              </div>
            </div>
            <div>
              ${buildModeDSnrPrimeSparklineSvg(model)}
              <div class="sigma-c2d-row" style="margin-top:4px;">
                <span class="sigma-c2d-badge" data-tone="${model.kappaFb === 2 ? 'cobalt' : 'neutral'}">kappa_fb=2: ${model.contractionCountK2} pE / ${model.forwardPassCountK2} passes</span>
                <span class="sigma-c2d-badge" data-tone="${model.kappaFb === 1 ? 'cobalt' : 'neutral'}">kappa_fb=1: ${model.contractionCountK1} pE / ${model.forwardPassCountK1} passes</span>
              </div>
            </div>
          </div>
          <div class="sigma-c2d-row" style="margin-top:6px;">
            <span class="sigma-c2d-badge" data-tone="ochre">${escapeHtml(
              `Welford SE: ${
                res ? fmtFixed(res.welfordSeIidApprox, 4) : 'pending'
              } (${SIGMA_MODE_D_WELFORD_BADGE})`,
            )}</span>
            ${shuffleHtml}
            ${repHtml}
          </div>
        </section>

        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-58 · Explicit Non-Inequality Dual-Density Comparator (L_var vs. Untied -log p_causal)</h3>
            <span class="sigma-c2d-badge" data-tone="crimson">NO UNIVERSAL L_var &gt;= -log p_causal</span>
          </div>
          <div class="sigma-c2d-svg-wrap">${buildModeDDualDensitySvg(model)}</div>
        </section>
      </div>

      <div class="sigma-c2d-col">
        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-59 · Multi-Candidate L_cand != L' Ranker &amp; A-60 Sphere Drilldown</h3>
            <button type="button" class="sigma-c2d-btn-action" data-action="run-ranker" data-testid="sigma-moded-rank-btn"${
              model.running ? ' disabled' : ''
            }>Rank Candidates</button>
          </div>
          <p class="sigma-c2d-card-sub">Scores arbitrary single-block M5 lengths (L_cand != L'=${model.blockSize}, zero L'-chunking) normalized by char length; click 16D Sphere for View 2 Stage 3/3.</p>
          <div class="sigma-c2d-table-wrap">
            <table class="sigma-c2d-table sigma-c2d-table--compact">
              <thead>
                <tr>
                  <th>Candidate</th>
                  <th>Len</th>
                  <th>NELBO/ch</th>
                  <th>AR/ch</th>
                  <th>A-60</th>
                </tr>
              </thead>
              <tbody>${rankRowsHtml}</tbody>
            </table>
          </div>
        </section>

        <section class="sigma-c2d-card">
          <div class="sigma-c2d-card-head">
            <h3 class="sigma-c2d-card-title">A-67 · Strictly Linear 5-Mode Calls/Bytes-vs.-FLOPs Rooflines</h3>
            <div class="sigma-c2d-row">
              <span class="sigma-c2d-badge" data-tone="${model.scaleMode === 'prod_65k' ? 'ochre' : 'teal'}">${escapeHtml(
                model.scaleMode === 'prod_65k'
                  ? SPEC_FORMULA_BADGE
                  : `Mini ${model.configId} (Executed Scale)`,
              )}</span>
            </div>
          </div>
          <div class="sigma-c2d-row" style="justify-content:space-between; margin-bottom:5px;">
            <div class="sigma-c2d-seg" role="group" aria-label="Roofline linear metric">${metricBtns}</div>
            <span class="sigma-c2d-badge" data-tone="cobalt">Mode B = Strict FLOP Floor Across All T</span>
          </div>
          <div class="sigma-c2d-svg-wrap">${buildRooflineSweepSvg(model)}</div>
          <div class="sigma-c2d-callout" style="margin-top:6px;">
            <strong>Prod Crossovers (T &lt;= 65,536):</strong>
            3B T_cross = <strong>${fmtInt(model.prod3bCrossovers.tCross)}</strong>, 2*T_cross = <strong>${fmtInt(
              model.prod3bCrossovers.twoTCross,
            )}</strong> ·
            8B T_cross = <strong>${fmtInt(model.prod8bCrossovers.tCross)}</strong>, 2*T_cross = <strong>${fmtInt(
              model.prod8bCrossovers.twoTCross,
            )}</strong>. Mode B is ALWAYS strict FLOPs/symbol lower floor; Mode A' &amp; Mode C win batch-1 HBM Calls/Bytes.
          </div>
          <div class="sigma-c2d-table-wrap" style="margin-top:6px;">
            <table class="sigma-c2d-table sigma-c2d-table--compact">
              <thead>
                <tr>
                  <th>Mode (at T=${fmtInt(model.rooflineSnapshot.T)})</th>
                  <th>Calls/sym</th>
                  <th>FLOPs/sym</th>
                  <th>Bytes/sym</th>
                </tr>
              </thead>
              <tbody>${fiveModeRows}</tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  </div>
</div>`;
}

export function renderModeDRooflinesView2D(
  container: HTMLElement,
  ctx: SigmaModeDRooflinesContext,
  callbacks: SigmaModeDRooflinesCallbacks = {},
): SigmaCharts2DRenderHandle {
  ensureCharts2DStyles();
  let isDisposed = false;
  let currentMetric: 'bytes' | 'flops' | 'calls' = ctx.rooflineMetric ?? 'bytes';
  let localShuffle: SigmaModeDDrawOrderInvarianceResult | null = ctx.shuffleResult ?? null;
  let localSelectedCandId: string | undefined = ctx.selectedCandidateId ?? undefined;
  let localResultOverride: SigmaModeDResult | null | undefined = undefined;
  const owner = ctx.session.getActiveBranch();
  const revision = owner.revision;

  let model = buildModeDRooflinesModel({
    ...ctx,
    rooflineMetric: currentMetric,
    shuffleResult: localShuffle,
    selectedCandidateId: localSelectedCandId,
  });
  let markup = buildModeDRooflinesMarkup(model);
  mountChart(container, markup, ctx.state.tourActive);

  const rerenderLocal = (): void => {
    if (isDisposed || ctx.state.tourActive) return;
    model = buildModeDRooflinesModel({
      ...ctx,
      ...(localResultOverride !== undefined ? { result: localResultOverride } : {}),
      rooflineMetric: currentMetric,
      shuffleResult: localShuffle,
      selectedCandidateId: localSelectedCandId,
    });
    markup = buildModeDRooflinesMarkup(model);
    mountChart(container, markup, ctx.state.tourActive);
  };

  const onClick = (ev: MouseEvent): void => {
    if (isDisposed || ctx.state.tourActive) return;
    // A host may change its active prefix without first unmounting the chart.
    // Never publish a cached shuffle or reconstruct a draw from the old owner.
    if (ctx.session.getActiveBranch() !== owner || owner.revision !== revision) {
      if (callbacks.onSourceChanged) {
        callbacks.onSourceChanged();
      } else {
        const cleared = buildModeDRooflinesModel({
          ...ctx, progress: null, result: null, replicateResult: null,
          shuffleResult: null, rankedCandidates: null,
        });
        mountChart(container, buildModeDRooflinesMarkup(cleared), false);
      }
      return;
    }
    const target = ev.target as Element | null;
    const btn = target?.closest<HTMLElement>('[data-action]');
    if (!btn) return;
    if (btn.getAttribute('disabled') !== null) return;
    const action = btn.getAttribute('data-action');
    if (action === 'run-moded') {
      const selCand = model.candidates.find((c) => c.id === model.selectedCandidateId);
      callbacks.onRunModeD?.({
        lCand: model.lCand,
        kappaFb: model.kappaFb,
        candidateTokenIds: selCand?.tokenIds,
      });
    } else if (action === 'cancel-moded') {
      callbacks.onCancelModeD?.();
    } else if (action === 'run-replicate-se') {
      callbacks.onRunReplicateSE?.(4);
    } else if (action === 'run-shuffle') {
      if (!model.running && model.result && !model.result.cancelled && model.result.diffDraws.length > 0) {
        const vals = model.result.diffDraws.map((d) => d.integrand);
        localShuffle = verifyDrawOrderShuffleInvariance(vals, 0x5164d00d);
        callbacks.onRunDrawOrderShuffle?.(localShuffle);
        rerenderLocal();
      }
    } else if (action === 'select-lcand') {
      const len = Number(btn.getAttribute('data-lcand')) as SigmaModeDCandidateLen;
      if (len === 8 || len === 16 || len === 32) {
        callbacks.onSelectCandidateLen?.(len);
      }
    } else if (action === 'select-kappafb') {
      const kf = Number(btn.getAttribute('data-kappafb')) as SigmaModeDKappaFb;
      if (kf === 1 || kf === 2) {
        callbacks.onSelectKappaFb?.(kf);
      }
    } else if (action === 'select-moded-scale') {
      const sm = btn.getAttribute('data-scale-mode') as SigmaModeDScaleMode | null;
      if (sm === 'mini' || sm === 'prod_65k') {
        callbacks.onSelectScaleMode?.(sm);
      }
    } else if (action === 'select-roofline-metric') {
      const m = btn.getAttribute('data-metric') as 'bytes' | 'flops' | 'calls' | null;
      if (m === 'bytes' || m === 'flops' || m === 'calls') {
        currentMetric = m;
        callbacks.onSelectRooflineMetric?.(m);
        rerenderLocal();
      }
    } else if (action === 'select-candidate') {
      const cid = btn.getAttribute('data-candidate-id');
      const cand = model.candidates.find((c) => c.id === cid);
      if (cand) {
        localSelectedCandId = cand.id;
        localShuffle = null;
        localResultOverride = null;
        // Let host cancel active Mode D and re-render with fresh ctx first; only fallback-rerender if host did not replace this view.
        callbacks.onSelectCandidate?.(cand.id, cand.tokenIds);
        rerenderLocal();
      }
    } else if (action === 'run-ranker') {
      callbacks.onRunCandidateRanker?.();
    } else if (action === 'drilldown-sphere') {
      const cid = btn.getAttribute('data-candidate-id') ?? model.selectedCandidateId;
      const td = btn.closest('td');
      const draw = Number(td?.querySelector<HTMLInputElement>('[data-sigma-draw]')?.value ?? 1) - 1;
      const slot = Number(td?.querySelector<HTMLInputElement>('[data-sigma-slot]')?.value ?? 1) - 1;
      callbacks.onDrilldownToSphere?.(cid, draw, slot);
    }
  };

  container.addEventListener('click', onClick);
  const destroy = (): void => {
    isDisposed = true;
    container.removeEventListener('click', onClick);
  };
  registerContainerCleanup(container, destroy);

  return {
    surface: 'mode_d',
    root: container.firstElementChild as HTMLElement | null,
    getMarkup: () => markup,
    destroy,
  };
}

// ============================================================================
// 7. VIEW 3 PAIRED 2D PANEL 1 — `A-16` EXACT 2D COPLANAR SECTION DISK
// ============================================================================

export function extractSteeringDisk2DContext(
  scene: SigmaSpatialScene,
): SigmaSteeringDisk2DContext | null {
  if (scene.viewData.kind !== 'steering') return null;
  const vd = scene.viewData;
  return Object.freeze({
    disk: vd.coplanarDisk,
    cone: vd.cone,
    guidanceScale: vd.guidanceScale,
    scoreTemp: vd.scoreTemp,
    wMax: vd.wMax,
    tauMin: vd.tauMin,
    rClip: vd.rClip,
    subtab: vd.subtab,
  });
}

export function buildSteeringDisk2DModel(
  ctx: SigmaSteeringDisk2DContext,
): SigmaSteeringDisk2DModel {
  const { disk, cone } = ctx;
  const rank = disk.rank;
  const canInvert2D =
    disk.isInvertible2D &&
    (!('canInvert2D' in disk) || disk.canInvert2D) &&
    rank === 2;
  const conditionNumber = disk.conditionNumber;
  const dPerp = clamp(disk.dPerp, 0, 1);
  const rSec = Math.sqrt(Math.max(0, 1 - dPerp * dPerp));
  const rClip = ctx.rClip ?? disk.clipRadius ?? SIGMA_STEERING_CLIP_RADIUS;
  const w = clamp(ctx.guidanceScale, 1, Math.max(1, ctx.wMax));
  const tau = clamp(ctx.scoreTemp, Math.max(0.05, ctx.tauMin), 1);
  const lambdaU = (w - 1) / tau;
  const lambdaV = 1 / tau - 1;

  const hatX = disk.eCond2D[0] + lambdaU * disk.rayU2D[0] + lambdaV * disk.rayV2D[0];
  const hatY = disk.eCond2D[1] + lambdaU * disk.rayU2D[1] + lambdaV * disk.rayV2D[1];
  const normEHat = cone ? cone.normEHat : Math.hypot(dPerp, hatX, hatY);
  const escapesUnitBall = normEHat > 1.0;

  let rankBadge: string;
  if (canInvert2D) {
    rankBadge = `Rank 2 · kappa_2(B) = ${fmtConditionNum(conditionNumber)} · 2D Invertible`;
  } else if (rank === 1) {
    rankBadge = `Rank 1 · kappa_2 = ${fmtConditionNum(conditionNumber)} · 1D Fallback (Drag Disabled)`;
  } else {
    rankBadge = 'Rank 0 · Fixed Point at e_c (Drag Disabled)';
  }

  let clampNotice: string | null = null;
  if (ctx.lastInversion) {
    const inv = ctx.lastInversion;
    if (!inv.valid) {
      clampNotice = inv.reason ?? '2D inverse drag disabled (rank < 2).';
    } else if (inv.clampedWBoundary && inv.clampedTauBoundary) {
      clampNotice = 'Boundary guard: clamped to apex (w=1, tau=1).';
    } else if (inv.clampedWBoundary) {
      clampNotice = 'Boundary guard: clamped on ray v (w = 1.00).';
    } else if (inv.clampedTauBoundary) {
      clampNotice = 'Boundary guard: clamped on ray u (tau = 1.00).';
    } else if (inv.clampedToUiBounds) {
      clampNotice = `UI slider guard: clamped inside [1, ${fmtFixed(ctx.wMax, 1)}] x [${fmtFixed(
        ctx.tauMin,
        2,
      )}, 1].`;
    }
  }

  return Object.freeze({
    disk,
    rank,
    canInvert2D,
    conditionNumber,
    rSec,
    dPerp,
    rClip,
    w,
    tau,
    wMax: ctx.wMax,
    tauMin: ctx.tauMin,
    lambdaU,
    lambdaV,
    normEHat,
    escapesUnitBall,
    rankBadge: safeUiText(rankBadge),
    fallbackNotice: disk.fallbackNotice ? safeUiText(disk.fallbackNotice) : null,
    clampNotice: clampNotice ? safeUiText(clampNotice) : null,
    subtab: ctx.subtab ?? 'cfg',
  });
}

function buildSteeringDiskGeometryMetrics(
  model: SigmaSteeringDisk2DModel,
  lockedMaxRadius?: number | null,
): {
  readonly svgW: number;
  readonly svgH: number;
  readonly cx: number;
  readonly cy: number;
  readonly pxPerUnit: number;
  readonly maxRadius: number;
} {
  const { disk, lambdaU, lambdaV, rSec } = model;
  const eX = disk.eCond2D[0];
  const eY = disk.eCond2D[1];
  const hX = eX + lambdaU * disk.rayU2D[0] + lambdaV * disk.rayV2D[0];
  const hY = eY + lambdaU * disk.rayU2D[1] + lambdaV * disk.rayV2D[1];
  const uTip = Math.hypot(eX + disk.rayU2D[0], eY + disk.rayU2D[1]);
  const vTip = Math.hypot(eX + disk.rayV2D[0], eY + disk.rayV2D[1]);
  const maxExtent = Math.max(1.25, rSec * 1.15, Math.hypot(hX, hY) * 1.12, uTip * 1.15, vTip * 1.15);
  const maxRadius =
    lockedMaxRadius !== undefined &&
    lockedMaxRadius !== null &&
    Number.isFinite(lockedMaxRadius) &&
    lockedMaxRadius > 0
      ? lockedMaxRadius
      : clamp(maxExtent, 1.35, model.rClip * 1.15);
  const svgW = 310;
  const svgH = 184;
  const cx = svgW / 2;
  const cy = svgH / 2 + 2;
  const pxPerUnit = Math.min(svgW * 0.41, svgH * 0.41) / maxRadius;
  return { svgW, svgH, cx, cy, pxPerUnit, maxRadius };
}

interface DiskLabelBox {
  x: number;
  y: number;
  readonly hw: number;
  readonly hh: number;
  readonly text: string;
  readonly fill: string;
}

interface DiskObstacleBox {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

function diskBoxOverlapArea(
  cx: number,
  cy: number,
  hw: number,
  hh: number,
  obs: DiskObstacleBox,
  pad: number,
): number {
  const ox = Math.min(cx + hw + pad, obs.x1) - Math.max(cx - hw - pad, obs.x0);
  if (ox <= 0) return 0;
  const oy = Math.min(cy + hh + pad, obs.y1) - Math.max(cy - hh - pad, obs.y0);
  return oy > 0 ? ox * oy : 0;
}

function resolveSteeringDiskLabels(
  specs: readonly {
    readonly text: string;
    readonly fill: string;
    readonly candidates: readonly (readonly [number, number])[];
  }[],
  obstacles: readonly DiskObstacleBox[],
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
): readonly DiskLabelBox[] {
  const placed: DiskLabelBox[] = [];
  const pad = 3;

  for (let i = 0; i < specs.length; i += 1) {
    const spec = specs[i]!;
    const hw = Math.max(11, spec.text.length * 2.85 + 3);
    const hh = 6.5;

    let bestX = clamp(spec.candidates[0]?.[0] ?? (minX + maxX) * 0.5, minX + hw, maxX - hw);
    let bestY = clamp(spec.candidates[0]?.[1] ?? (minY + maxY) * 0.5, minY + hh, maxY - hh);
    let bestPenalty = Number.POSITIVE_INFINITY;

    for (let c = 0; c < spec.candidates.length; c += 1) {
      const rawX = spec.candidates[c]![0];
      const rawY = spec.candidates[c]![1];
      const cx = clamp(rawX, minX + hw, maxX - hw);
      const cy = clamp(rawY, minY + hh, maxY - hh);
      const clampShift = Math.hypot(cx - rawX, cy - rawY);

      let overlap = 0;
      for (let o = 0; o < obstacles.length; o += 1) {
        overlap += diskBoxOverlapArea(cx, cy, hw, hh, obstacles[o]!, pad);
      }
      for (let p = 0; p < placed.length; p += 1) {
        const pl = placed[p]!;
        const box: DiskObstacleBox = {
          x0: pl.x - pl.hw,
          y0: pl.y - pl.hh,
          x1: pl.x + pl.hw,
          y1: pl.y + pl.hh,
        };
        overlap += diskBoxOverlapArea(cx, cy, hw, hh, box, pad);
      }

      const penalty = overlap * 100 + clampShift * 2.5 + c * 0.6;
      if (penalty < bestPenalty) {
        bestPenalty = penalty;
        bestX = cx;
        bestY = cy;
      }
      if (overlap === 0 && clampShift < 1) {
        break;
      }
    }

    placed.push({ x: bestX, y: bestY, hw, hh, text: spec.text, fill: spec.fill });
  }

  // Final pairwise AABB separation pass guarantees zero residual label overlap.
  for (let iter = 0; iter < 10; iter += 1) {
    let moved = false;
    for (let a = 0; a < placed.length; a += 1) {
      for (let b = a + 1; b < placed.length; b += 1) {
        const la = placed[a]!;
        const lb = placed[b]!;
        const ox = la.hw + lb.hw + pad - Math.abs(la.x - lb.x);
        const oy = la.hh + lb.hh + pad - Math.abs(la.y - lb.y);
        if (ox > 0 && oy > 0) {
          moved = true;
          if (oy <= ox) {
            const dir = la.y <= lb.y ? -1 : 1;
            const push = oy * 0.52 + 0.5;
            la.y = clamp(la.y + dir * push, minY + la.hh, maxY - la.hh);
            lb.y = clamp(lb.y - dir * push, minY + lb.hh, maxY - lb.hh);
          } else {
            const dir = la.x <= lb.x ? -1 : 1;
            const push = ox * 0.52 + 0.5;
            la.x = clamp(la.x + dir * push, minX + la.hw, maxX - la.hw);
            lb.x = clamp(lb.x - dir * push, minX + lb.hw, maxX - lb.hw);
          }
        }
      }
    }
    if (!moved) break;
  }

  return placed;
}

export function buildSteeringDisk2DMarkup(
  model: SigmaSteeringDisk2DModel,
  lockedMaxRadius?: number | null,
): string {
  const { disk, canInvert2D, rank, rSec, dPerp, rClip, w, tau, wMax, tauMin } = model;
  const geom = buildSteeringDiskGeometryMetrics(model, lockedMaxRadius);
  const { svgW, svgH, cx, cy, pxPerUnit, maxRadius } = geom;

  const toSx = (x: number): number => cx + x * pxPerUnit;
  const toSy = (y: number): number => cy - y * pxPerUnit;

  const eX = disk.eCond2D[0];
  const eY = disk.eCond2D[1];
  const u1 = disk.rayU2D[0];
  const u2 = disk.rayU2D[1];
  const v1 = disk.rayV2D[0];
  const v2 = disk.rayV2D[1];

  const curHatX = eX + model.lambdaU * u1 + model.lambdaV * v1;
  const curHatY = eY + model.lambdaU * u2 + model.lambdaV * v2;

  const svgParts: string[] = [];
  svgParts.push(
    `<svg class="sigma-c2d-svg sigma-c2d-disk-svg" data-testid="sigma-a16-disk-svg" data-invertible="${
      canInvert2D ? 'true' : 'false'
    }" data-cx="${fmtFixed(cx, 2)}" data-cy="${fmtFixed(cy, 2)}" data-scale="${fmtFixed(
      pxPerUnit,
      4,
    )}" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${escapeHtml(
      `A-16 exact 2D coplanar steering disk, rank ${rank}, r_sec ${fmtFixed(rSec, 3)}, w ${fmtFixed(
        w,
        2,
      )}, tau ${fmtFixed(tau, 2)}`,
    )}" aria-disabled="${canInvert2D ? 'false' : 'true'}">`,
  );

  svgParts.push(`<defs>
    <clipPath id="sigma-a16-clip">
      <circle cx="${fmtFixed(cx, 1)}" cy="${fmtFixed(cy, 1)}" r="${fmtFixed(
        Math.min(rClip, maxRadius * 0.98) * pxPerUnit,
        1,
      )}"/>
    </clipPath>
    <marker id="sigma-a16-arr-u" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="${C2D_PALETTE.violet}"/>
    </marker>
    <marker id="sigma-a16-arr-v" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 7 4 L 0 7 z" fill="${C2D_PALETTE.ochre}"/>
    </marker>
  </defs>`);

  // Crosshair axes centered at c_perp (2D origin)
  svgParts.push(
    `<line x1="12" y1="${fmtFixed(cy, 1)}" x2="${svgW - 12}" y2="${fmtFixed(cy, 1)}" stroke="${C2D_PALETTE.border}" stroke-width="1"/>`,
  );
  svgParts.push(
    `<line x1="${fmtFixed(cx, 1)}" y1="12" x2="${fmtFixed(cx, 1)}" y2="${svgH - 12}" stroke="${C2D_PALETTE.border}" stroke-width="1"/>`,
  );

  // Outer finite clip shell R_clip
  const clipRpx = Math.min(rClip, maxRadius * 0.98) * pxPerUnit;
  svgParts.push(
    `<circle cx="${fmtFixed(cx, 1)}" cy="${fmtFixed(cy, 1)}" r="${fmtFixed(
      clipRpx,
      1,
    )}" fill="none" stroke="${C2D_PALETTE.grid}" stroke-width="1" stroke-dasharray="3 3"/>`,
  );

  // Exact 2D coplanar section disk B^16 cap P_i of radius r_sec = sqrt(1 - d_perp^2)
  const rSecPx = Math.max(2, rSec * pxPerUnit);
  svgParts.push(
    `<circle cx="${fmtFixed(cx, 1)}" cy="${fmtFixed(cy, 1)}" r="${fmtFixed(
      rSecPx,
      1,
    )}" fill="${C2D_PALETTE.emerald}" fill-opacity="0.09" stroke="${C2D_PALETTE.emerald}" stroke-width="1.5" stroke-dasharray="5 3"/>`,
  );

  const exPx = toSx(eX);
  const eyPx = toSy(eY);
  const labelSpecs: {
    readonly text: string;
    readonly fill: string;
    readonly candidates: readonly (readonly [number, number])[];
  }[] = [];
  const obstacles: DiskObstacleBox[] = [
    { x0: exPx - 7.5, y0: eyPx - 7.5, x1: exPx + 7.5, y1: eyPx + 7.5 },
  ];

  if (canInvert2D) {
    // Unbounded mathematical cone wedge (clipped to R_clip shell)
    const uNorm = Math.max(1e-9, Math.hypot(u1, u2));
    const vNorm = Math.max(1e-9, Math.hypot(v1, v2));
    const farScale = maxRadius * 3.0;
    const farUX = eX + (u1 / uNorm) * farScale;
    const farUY = eY + (u2 / uNorm) * farScale;
    const farVX = eX + (v1 / vNorm) * farScale;
    const farVY = eY + (v2 / vNorm) * farScale;
    const midDirX = u1 / uNorm + v1 / vNorm;
    const midDirY = u2 / uNorm + v2 / vNorm;
    const midDirN = Math.max(1e-9, Math.hypot(midDirX, midDirY));
    const farMidX = eX + (midDirX / midDirN) * farScale * 1.4;
    const farMidY = eY + (midDirY / midDirN) * farScale * 1.4;

    const conePoly = [
      `${fmtFixed(exPx, 1)},${fmtFixed(eyPx, 1)}`,
      `${fmtFixed(toSx(farUX), 1)},${fmtFixed(toSy(farUY), 1)}`,
      `${fmtFixed(toSx(farMidX), 1)},${fmtFixed(toSy(farMidY), 1)}`,
      `${fmtFixed(toSx(farVX), 1)},${fmtFixed(toSy(farVY), 1)}`,
    ].join(' ');

    svgParts.push(
      `<polygon points="${conePoly}" fill="${C2D_PALETTE.oxide}" fill-opacity="0.14" stroke="${C2D_PALETTE.oxide}" stroke-opacity="0.35" stroke-width="1" clip-path="url(#sigma-a16-clip)"/>`,
    );

    // Bounded UI Slider Box: (w in [1, wMax], tau in [tauMin, 1])
    const boxPt = (ww: number, tt: number): string => {
      const lu = (ww - 1) / tt;
      const lv = 1 / tt - 1;
      return `${fmtFixed(toSx(eX + lu * u1 + lv * v1), 1)},${fmtFixed(
        toSy(eY + lu * u2 + lv * v2),
        1,
      )}`;
    };
    const sliderQuad = [
      boxPt(1, 1),
      boxPt(wMax, 1),
      boxPt(wMax, tauMin),
      boxPt(1, tauMin),
    ].join(' ');
    svgParts.push(
      `<polygon points="${sliderQuad}" fill="${C2D_PALETTE.ochre}" fill-opacity="0.22" stroke="${C2D_PALETTE.ochre}" stroke-width="1.4" clip-path="url(#sigma-a16-clip)"/>`,
    );

    // Rays u (CFG) and v (Score Temp)
    const uDispLen = clamp(uNorm, 0.25, maxRadius * 0.72);
    const vDispLen = clamp(vNorm, 0.25, maxRadius * 0.72);
    const uEndX = toSx(eX + (u1 / uNorm) * uDispLen);
    const uEndY = toSy(eY + (u2 / uNorm) * uDispLen);
    const vEndX = toSx(eX + (v1 / vNorm) * vDispLen);
    const vEndY = toSy(eY + (v2 / vNorm) * vDispLen);

    svgParts.push(
      `<line x1="${fmtFixed(exPx, 1)}" y1="${fmtFixed(eyPx, 1)}" x2="${fmtFixed(
        uEndX,
        1,
      )}" y2="${fmtFixed(uEndY, 1)}" stroke="${C2D_PALETTE.violet}" stroke-width="1.8" marker-end="url(#sigma-a16-arr-u)"/>`,
    );
    svgParts.push(
      `<line x1="${fmtFixed(exPx, 1)}" y1="${fmtFixed(eyPx, 1)}" x2="${fmtFixed(
        vEndX,
        1,
      )}" y2="${fmtFixed(vEndY, 1)}" stroke="${C2D_PALETTE.ochre}" stroke-width="1.8" marker-end="url(#sigma-a16-arr-v)"/>`,
    );

    // Steering line e_c -> e_hat and draggable handle
    const hxPx = clamp(toSx(curHatX), 10, svgW - 10);
    const hyPx = clamp(toSy(curHatY), 10, svgH - 10);
    svgParts.push(
      `<line x1="${fmtFixed(exPx, 1)}" y1="${fmtFixed(eyPx, 1)}" x2="${fmtFixed(
        hxPx,
        1,
      )}" y2="${fmtFixed(hyPx, 1)}" stroke="${C2D_PALETTE.oxide}" stroke-width="1.7" stroke-dasharray="3 2"/>`,
    );
    svgParts.push(
      `<circle cx="${fmtFixed(hxPx, 1)}" cy="${fmtFixed(
        hyPx,
        1,
      )}" r="6.5" fill="${C2D_PALETTE.oxide}" stroke="#FFFFFF" stroke-width="2" data-role="steering-handle"/>`,
    );
    obstacles.push({ x0: hxPx - 9.5, y0: hyPx - 9.5, x1: hxPx + 9.5, y1: hyPx + 9.5 });

    // Screen-space unit ray directions & exterior perpendicular normals (strictly outside cone wedge)
    const duX = uEndX - exPx;
    const duY = uEndY - eyPx;
    const duLen = Math.max(1e-6, Math.hypot(duX, duY));
    const uDirX = duX / duLen;
    const uDirY = duY / duLen;

    const dvX = vEndX - exPx;
    const dvY = vEndY - eyPx;
    const dvLen = Math.max(1e-6, Math.hypot(dvX, dvY));
    const vDirX = dvX / dvLen;
    const vDirY = dvY / dvLen;

    // Exterior normal for ray u (points away from ray v)
    let uPerpX = -uDirY;
    let uPerpY = uDirX;
    if (uPerpX * vDirX + uPerpY * vDirY > 0) {
      uPerpX = -uPerpX;
      uPerpY = -uPerpY;
    }

    // Exterior normal for ray v (points away from ray u)
    let vPerpX = -vDirY;
    let vPerpY = vDirX;
    if (vPerpX * uDirX + vPerpY * uDirY > 0) {
      vPerpX = -vPerpX;
      vPerpY = -vPerpY;
    }

    // Opposite cone bisector for e_c
    const biX = uDirX + vDirX;
    const biY = uDirY + vDirY;
    const biLen = Math.hypot(biX, biY);
    const awayX = biLen > 1e-4 ? -biX / biLen : -0.707;
    const awayY = biLen > 1e-4 ? -biY / biLen : 0.707;

    // Radial outward direction for e_hat (with >= 16px clearance from red handle)
    const hdx = hxPx - exPx;
    const hdy = hyPx - eyPx;
    const hLen = Math.hypot(hdx, hdy);
    const radX = hLen > 3 ? hdx / hLen : -awayX;
    const radY = hLen > 3 ? hdy / hLen : -awayY;

    const rot = (vx: number, vy: number, deg: number): readonly [number, number] => {
      const a = (deg * Math.PI) / 180;
      const c = Math.cos(a);
      const s = Math.sin(a);
      return [vx * c - vy * s, vx * s + vy * c];
    };

    const eHatHw = Math.max(11, 'e_hat'.length * 2.85 + 3);
    const eHatHh = 6.5;
    const eHatCandidates: (readonly [number, number])[] = [];
    for (const gap of [15, 22, 30]) {
      for (const deg of [0, -35, 35, -70, 70, -110, 110, 180]) {
        const [rx, ry] = rot(radX, radY, deg);
        const dist = gap + Math.abs(rx) * eHatHw + Math.abs(ry) * eHatHh;
        eHatCandidates.push([hxPx + rx * dist, hyPx + ry * dist]);
      }
    }

    const uMidX = exPx + duX * 0.78;
    const uMidY = eyPx + duY * 0.78;
    const vMidX = exPx + dvX * 0.78;
    const vMidY = eyPx + dvY * 0.78;

    labelSpecs.push(
      {
        text: 'e_c',
        fill: C2D_PALETTE.emerald,
        candidates: [
          [exPx + awayX * 16, eyPx + awayY * 16],
          [exPx - 18, eyPx + 14],
          [exPx - 18, eyPx - 14],
          [exPx + awayX * 22, eyPx + awayY * 22],
          [exPx + 18, eyPx + 15],
        ],
      },
      {
        text: 'e_hat',
        fill: C2D_PALETTE.oxide,
        candidates: eHatCandidates,
      },
      {
        text: 'u (CFG)',
        fill: C2D_PALETTE.violet,
        candidates: [
          [uEndX + uPerpX * 15 + uDirX * 4, uEndY + uPerpY * 15 + uDirY * 4],
          [uMidX + uPerpX * 16, uMidY + uPerpY * 16],
          [uEndX + uPerpX * 22, uEndY + uPerpY * 22],
          [uEndX + uDirX * 24 + uPerpX * 10, uEndY + uDirY * 24 + uPerpY * 10],
          [uEndX - uPerpX * 16, uEndY - uPerpY * 16],
        ],
      },
      {
        text: 'v (ST)',
        fill: '#9A5F12',
        candidates: [
          [vEndX + vPerpX * 15 + vDirX * 4, vEndY + vPerpY * 15 + vDirY * 4],
          [vMidX + vPerpX * 16, vMidY + vPerpY * 16],
          [vEndX + vPerpX * 22, vEndY + vPerpY * 22],
          [vEndX + vDirX * 24 + vPerpX * 10, vEndY + vDirY * 24 + vPerpY * 10],
          [vEndX - vPerpX * 16, vEndY - vPerpY * 16],
        ],
      },
    );
  } else if (rank === 1) {
    // Guard #5 clean 1D Line Fallback along active basis q1 (2D inverse drag disabled!)
    svgParts.push(
      `<line x1="${fmtFixed(toSx(-rSec), 1)}" y1="${fmtFixed(cy, 1)}" x2="${fmtFixed(
        toSx(rSec),
        1,
      )}" y2="${fmtFixed(cy, 1)}" stroke="${C2D_PALETTE.ochre}" stroke-width="3" stroke-linecap="round"/>`,
    );
    const hxPx = clamp(toSx(curHatX), 16, svgW - 16);
    svgParts.push(
      `<circle cx="${fmtFixed(hxPx, 1)}" cy="${fmtFixed(cy, 1)}" r="5.5" fill="${C2D_PALETTE.oxide}" stroke="#FFFFFF" stroke-width="1.8"/>`,
    );
    svgParts.push(
      `<text x="${cx}" y="20" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="${C2D_PALETTE.crimson}">1D Line Fallback · 2D Inverse (w, tau) Drag Disabled</text>`,
    );
    labelSpecs.push({
      text: 'e_c',
      fill: C2D_PALETTE.emerald,
      candidates: [
        [exPx - 16, eyPx + 15],
        [exPx + 16, eyPx + 15],
      ],
    });
  } else {
    // Rank 0 fixed-point readout at e_c
    svgParts.push(
      `<circle cx="${fmtFixed(exPx, 1)}" cy="${fmtFixed(eyPx, 1)}" r="10" fill="none" stroke="${C2D_PALETTE.crimson}" stroke-width="1.6" stroke-dasharray="3 2"/>`,
    );
    svgParts.push(
      `<text x="${cx}" y="20" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.8" font-weight="700" fill="${C2D_PALETTE.crimson}">Rank 0 Fixed Point at e_c · Drag Disabled</text>`,
    );
    labelSpecs.push({
      text: 'e_c',
      fill: C2D_PALETTE.emerald,
      candidates: [
        [exPx - 18, eyPx + 16],
        [exPx + 18, eyPx + 16],
      ],
    });
  }

  // Root anchor e_c (always rendered cleanly)
  svgParts.push(
    `<circle cx="${fmtFixed(exPx, 1)}" cy="${fmtFixed(eyPx, 1)}" r="5" fill="${C2D_PALETTE.emerald}" stroke="#FFFFFF" stroke-width="1.6"/>`,
  );

  // Render all resolved non-overlapping labels (`e_c`, `e_hat`, `u (CFG)`, `v (ST)`) on top with clean white halo
  const resolvedLabels = resolveSteeringDiskLabels(
    labelSpecs,
    obstacles,
    8,
    11,
    svgW - 8,
    svgH - 20,
  );
  for (let i = 0; i < resolvedLabels.length; i += 1) {
    const lb = resolvedLabels[i]!;
    svgParts.push(
      `<text x="${fmtFixed(lb.x, 1)}" y="${fmtFixed(
        lb.y,
        1,
      )}" text-anchor="middle" dominant-baseline="central" font-family="${FONT_MONO}" font-size="9" font-weight="700" fill="${lb.fill}" paint-order="stroke" stroke="#FFFFFF" stroke-width="2.6" stroke-linejoin="round">${escapeHtml(
        lb.text,
      )}</text>`,
    );
  }

  // Corner radius caption
  svgParts.push(
    `<text x="10" y="${svgH - 6}" font-family="${FONT_MONO}" font-size="8.3" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      `r_sec = ${fmtFixed(rSec, 3)} (d_perp=${fmtFixed(dPerp, 3)}) · R_clip=${fmtFixed(rClip, 1)}`,
    )}</text>`,
  );

  svgParts.push(`</svg>`);

  const rankTone = canInvert2D ? 'emerald' : rank === 1 ? 'ochre' : 'crimson';
  const ballBadge = model.escapesUnitBall
    ? `<span class="sigma-c2d-badge" data-tone="oxide">||e_hat||=${fmtFixed(
        model.normEHat,
        3,
      )} (&gt;B^16)</span>`
    : `<span class="sigma-c2d-badge" data-tone="emerald">||e_hat||=${fmtFixed(
        model.normEHat,
        3,
      )} (in B^16)</span>`;

  return `<section class="sigma-c2d-compact" data-surface="steering_coplanar_disk" data-testid="sigma-a16-disk-panel">
  <div class="sigma-c2d-compact-head">
    <h3 class="sigma-c2d-compact-title">A-16 · Exact 2D Coplanar Section Disk</h3>
    <span class="sigma-c2d-badge" data-tone="${rankTone}" data-testid="sigma-a16-rank-badge">${escapeHtml(
      model.rankBadge,
    )}</span>
  </div>
  <div class="sigma-c2d-svg-wrap" style="padding:3px;">${svgParts.join('')}</div>
  <div class="sigma-c2d-row" style="justify-content:space-between; gap:4px;">
    ${ballBadge}
    <span class="sigma-c2d-badge" data-tone="neutral">w=${fmtFixed(w, 2)} · tau=${fmtFixed(tau, 2)}</span>
  </div>
  <div class="sigma-c2d-compact-foot">
    <span>lambda_u=${fmtFixed(model.lambdaU, 2)} · lambda_v=${fmtFixed(model.lambdaV, 2)}</span>
    <span>Cone (clipped) vs. UI box</span>
  </div>
  ${
    model.fallbackNotice
      ? `<div class="sigma-c2d-callout" data-tone="crimson">${escapeHtml(model.fallbackNotice)}</div>`
      : model.clampNotice
        ? `<div class="sigma-c2d-callout" data-tone="ochre">${escapeHtml(model.clampNotice)}</div>`
        : `<div class="sigma-c2d-callout">${escapeHtml(
            `${SIGMA_STEERING_CONE_LABEL}. Drag inside disk for < 1 ms (w, tau) inversion.`,
          )}</div>`
  }
</section>`;
}

export function renderView3SteeringDisk2D(
  container: HTMLElement,
  ctx: SigmaSteeringDisk2DContext,
  callbacks: SigmaSteeringDisk2DCallbacks = {},
): SigmaCharts2DRenderHandle {
  ensureCharts2DStyles();
  let currentModel = buildSteeringDisk2DModel(ctx);
  let markup = buildSteeringDisk2DMarkup(currentModel);
  container.innerHTML = markup;

  let dragging = false;
  let isDisposed = false;
  let dragRafId: number | null = null;
  let dragAnchorMaxRadius: number | null = null;
  let pendingClientPoint: { x: number; y: number } | null = null;
  let lastCommittedValid = ctx.lastInversion ? ctx.lastInversion.valid : true;
  let lastCommittedReason: string | null = ctx.lastInversion?.reason ?? null;
  let lastCommittedClampMsg: string | null = ctx.lastInversion?.valid
    ? ctx.lastInversion.clampedWBoundary
      ? 'Clamped on ray v (w = 1.00)'
      : ctx.lastInversion.clampedTauBoundary
        ? 'Clamped on ray u (tau = 1.00)'
        : ctx.lastInversion.clampedToUiBounds
          ? 'Clamped to bounded UI slider box'
          : null
    : null;

  const cancelPendingDragFrame = (): void => {
    if (dragRafId !== null) {
      if (typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(dragRafId);
      }
      dragRafId = null;
    }
  };

  const invertAtClientPoint = (clientX: number, clientY: number): void => {
    if (isDisposed || ctx.readOnly || !currentModel.canInvert2D) return;
    const svg = container.querySelector<SVGSVGElement>('[data-testid="sigma-a16-disk-svg"]');
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const geom = buildSteeringDiskGeometryMetrics(currentModel, dragAnchorMaxRadius);
    const sx = ((clientX - rect.left) / rect.width) * geom.svgW;
    const sy = ((clientY - rect.top) / rect.height) * geom.svgH;
    const x2D = (sx - geom.cx) / geom.pxPerUnit;
    const y2D = (geom.cy - sy) / geom.pxPerUnit;

    const inv = invertSteeringPoint2D(currentModel.disk, [x2D, y2D], currentModel.wMax, currentModel.tauMin);
    if (!inv.valid) {
      if (!lastCommittedValid && lastCommittedReason === inv.reason) {
        return;
      }
      lastCommittedValid = false;
      lastCommittedReason = inv.reason;
      lastCommittedClampMsg = null;
      callbacks.onBoundaryClampNotice?.(inv.reason);
      currentModel = buildSteeringDisk2DModel({
        ...ctx,
        guidanceScale: currentModel.w,
        scoreTemp: currentModel.tau,
        cone: undefined,
        lastInversion: inv,
      });
      markup = buildSteeringDisk2DMarkup(currentModel, dragAnchorMaxRadius);
      container.innerHTML = markup;
      return;
    }

    const clampMsg =
      inv.clampedWBoundary && inv.clampedTauBoundary
        ? 'Clamped to apex (w = 1.00, tau = 1.00)'
        : inv.clampedWBoundary
          ? 'Clamped on ray v (w = 1.00)'
          : inv.clampedTauBoundary
            ? 'Clamped on ray u (tau = 1.00)'
            : inv.clampedToUiBounds
              ? 'Clamped to bounded UI slider box'
              : null;

    if (
      lastCommittedValid &&
      Math.abs(inv.guidanceScale - currentModel.w) <= 1e-6 &&
      Math.abs(inv.scoreTemp - currentModel.tau) <= 1e-6 &&
      clampMsg === lastCommittedClampMsg
    ) {
      return;
    }

    lastCommittedValid = true;
    lastCommittedReason = null;
    lastCommittedClampMsg = clampMsg;
    currentModel = buildSteeringDisk2DModel({
      ...ctx,
      guidanceScale: inv.guidanceScale,
      scoreTemp: inv.scoreTemp,
      cone: undefined,
      lastInversion: inv,
    });
    markup = buildSteeringDisk2DMarkup(currentModel, dragAnchorMaxRadius);
    container.innerHTML = markup;
    callbacks.onBoundaryClampNotice?.(clampMsg);
    callbacks.onSteeringDrag?.(inv.guidanceScale, inv.scoreTemp, inv);
  };

  const flushPendingDragSample = (): void => {
    cancelPendingDragFrame();
    if (pendingClientPoint === null) return;
    const pt = pendingClientPoint;
    pendingClientPoint = null;
    invertAtClientPoint(pt.x, pt.y);
  };

  const onWindowPointerMove = (ev: PointerEvent): void => {
    if (!dragging || isDisposed) return;
    pendingClientPoint = { x: ev.clientX, y: ev.clientY };
    if (typeof requestAnimationFrame !== 'function') {
      flushPendingDragSample();
      return;
    }
    if (dragRafId === null) {
      dragRafId = requestAnimationFrame(() => {
        dragRafId = null;
        if (!dragging || isDisposed || pendingClientPoint === null) {
          pendingClientPoint = null;
          return;
        }
        const pt = pendingClientPoint;
        pendingClientPoint = null;
        invertAtClientPoint(pt.x, pt.y);
      });
    }
  };

  const detachDragListeners = (): void => {
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointermove', onWindowPointerMove);
      window.removeEventListener('pointerup', onWindowPointerUp);
      window.removeEventListener('pointercancel', onWindowPointerUp);
    }
  };

  const onWindowPointerUp = (): void => {
    if (!dragging) return;
    flushPendingDragSample();
    dragging = false;
    const prevAnchorMaxRadius = dragAnchorMaxRadius;
    dragAnchorMaxRadius = null;
    detachDragListeners();
    if (!isDisposed) {
      if (prevAnchorMaxRadius !== null) {
        const dynamicMaxRadius = buildSteeringDiskGeometryMetrics(currentModel).maxRadius;
        if (Math.abs(dynamicMaxRadius - prevAnchorMaxRadius) > 1e-4) {
          markup = buildSteeringDisk2DMarkup(currentModel);
          container.innerHTML = markup;
        }
      }
      callbacks.onSteeringDragEnd?.();
    }
  };

  const onPointerDown = (ev: PointerEvent): void => {
    if (isDisposed || ctx.readOnly || !currentModel.canInvert2D) return;
    const target = ev.target as Element | null;
    if (!target?.closest('[data-testid="sigma-a16-disk-svg"]')) return;
    ev.preventDefault();
    dragging = true;
    dragAnchorMaxRadius = buildSteeringDiskGeometryMetrics(currentModel).maxRadius;
    pendingClientPoint = null;
    cancelPendingDragFrame();
    invertAtClientPoint(ev.clientX, ev.clientY);
    if (typeof window !== 'undefined') {
      window.addEventListener('pointermove', onWindowPointerMove);
      window.addEventListener('pointerup', onWindowPointerUp);
      window.addEventListener('pointercancel', onWindowPointerUp);
    }
  };

  container.addEventListener('pointerdown', onPointerDown);
  const destroy = (): void => {
    isDisposed = true;
    dragging = false;
    dragAnchorMaxRadius = null;
    pendingClientPoint = null;
    cancelPendingDragFrame();
    detachDragListeners();
    container.removeEventListener('pointerdown', onPointerDown);
  };
  registerContainerCleanup(container, destroy);

  return {
    surface: 'steering_coplanar_disk',
    root: container.firstElementChild as HTMLElement | null,
    getMarkup: () => markup,
    destroy,
  };
}

// ============================================================================
// 8. VIEW 3 PAIRED 2D PANEL 2 — `A-37` UNIT-POWER QUADRANT & `G1/G2/G3` RULER
// ============================================================================

export function extractUnitPowerQuadrant2DContext(
  session: SigmaSession,
  state: SigmaAppState,
  scene?: SigmaSpatialScene | null,
): SigmaUnitPowerQuadrant2DContext {
  const weights = session.getWeightsForScale(state.modelScale);
  const [g0, g1] = weights.gammaBounds;
  const steps = 8;
  const defaultGrid = buildTimeGrid('G2_uniform_gamma', steps, null, weights.gammaBounds);
  const midIdx = Math.floor(steps / 2);

  if (scene && scene.viewData.kind === 'steering') {
    const vd = scene.viewData;
    return Object.freeze({
      bernsteinIncrements: weights.bernsteinIncrements,
      gammaBounds: weights.gammaBounds,
      samplerKind: vd.samplerKind,
      timeGridKind: vd.timeGrid,
      steps: vd.crnSamplerSteps ?? steps,
      gammaT: vd.gammaT,
      gammaS: vd.gammaS,
      scoreTemp: vd.scoreTemp,
      latentDim: weights.config.latentDim,
      modelScale: state.modelScale,
    });
  }

  return Object.freeze({
    bernsteinIncrements: weights.bernsteinIncrements,
    gammaBounds: [g0, g1] as const,
    samplerKind: state.steeringSampler,
    timeGridKind: 'G2_uniform_gamma',
    steps,
    gammaT: defaultGrid.gammas[midIdx],
    gammaS: defaultGrid.gammas[Math.min(steps, midIdx + 1)],
    scoreTemp: state.steeringTau,
    latentDim: weights.config.latentDim,
    modelScale: state.modelScale,
  });
}

export function buildUnitPowerQuadrant2DModel(
  ctx: SigmaUnitPowerQuadrant2DContext,
): SigmaUnitPowerQuadrant2DModel {
  const [gamma0, gamma1] = ctx.gammaBounds;
  const latentDim = ctx.latentDim ?? 16;
  const steps = clamp(Math.trunc(ctx.steps ?? 8), 4, 24);
  const timeGridKind: SigmaTimeGridKind = ctx.timeGridKind ?? 'G2_uniform_gamma';
  const scoreTemp = clamp(ctx.scoreTemp, 0.05, 1.0);

  // Enforce gammaS <= gammaT for valid reverse transition
  const gammaT = Math.max(ctx.gammaT, ctx.gammaS);
  const gammaS = Math.min(ctx.gammaT, ctx.gammaS);

  const activeSignFlip = checkSignFlip(ctx.samplerKind, gammaS, gammaT, scoreTemp);
  const u1SignFlip = checkSignFlip('U1_ddpm', gammaS, gammaT, scoreTemp);
  const u2SignFlip = checkSignFlip('U2_ddim', gammaS, gammaT, scoreTemp);

  // Evaluate P_B = 32 De Casteljau in FP64 across t in [0, 1]
  const sampleCount = 41;
  const curvePoints: {
    readonly t: number;
    readonly gamma: number;
    readonly alpha: number;
    readonly sigma: number;
    readonly unitPowerSum: number;
  }[] = [];
  let maxUnitPowerError = 0;

  for (let i = 0; i < sampleCount; i++) {
    const t = i / (sampleCount - 1);
    const ev = evalBernsteinDeCasteljauFp64(t, ctx.bernsteinIncrements, ctx.gammaBounds, latentDim);
    const sum = ev.alphaSq + ev.sigmaSq;
    maxUnitPowerError = Math.max(maxUnitPowerError, Math.abs(sum - 1.0));
    curvePoints.push(
      Object.freeze({
        t,
        gamma: ev.gamma,
        alpha: ev.alpha,
        sigma: ev.sigma,
        unitPowerSum: sum,
      }),
    );
  }

  const gridG1 = buildTimeGrid('G1_uniform_t', steps, ctx.bernsteinIncrements, ctx.gammaBounds);
  const gridG2 = buildTimeGrid('G2_uniform_gamma', steps, null, ctx.gammaBounds);
  const gridG3 = buildTimeGrid('G3_edm_sigma', steps, null, ctx.gammaBounds);

  const curSigma = sigmaFromGammaFp64(gammaT);
  const curAlpha = alphaFromGammaFp64(gammaT);
  const nextSigma = sigmaFromGammaFp64(gammaS);
  const nextAlpha = alphaFromGammaFp64(gammaS);

  return Object.freeze({
    samplerKind: ctx.samplerKind,
    timeGridKind,
    steps,
    gamma0,
    gamma1,
    gammaT,
    gammaS,
    scoreTemp,
    activeSignFlip,
    u1SignFlip,
    u2SignFlip,
    curvePoints: Object.freeze(curvePoints),
    gridG1,
    gridG2,
    gridG3,
    currentPoint: Object.freeze({ alpha: curAlpha, sigma: curSigma }),
    nextPoint: Object.freeze({ alpha: nextAlpha, sigma: nextSigma }),
    maxUnitPowerError,
  });
}

export function buildUnitPowerQuadrant2DMarkup(
  model: SigmaUnitPowerQuadrant2DModel,
): string {
  const { activeSignFlip, u1SignFlip, u2SignFlip, gamma0, gamma1, gammaT, gammaS } = model;

  // ---- Part 1: Unit-Power Quadrant SVG (`alpha(t)^2 + sigma(t)^2 = 1`) ----
  const qW = 310;
  const qH = 144;
  const ox = 36;
  const oy = 122;
  const R = 94;

  const toX = (a: number): number => ox + clamp(a, 0, 1) * R;
  const toY = (s: number): number => oy - clamp(s, 0, 1) * R;

  const arcPts = model.curvePoints
    .map((p) => `${fmtFixed(toX(p.alpha), 1)},${fmtFixed(toY(p.sigma), 1)}`)
    .join(' ');

  const activeGrid =
    model.timeGridKind === 'G1_uniform_t'
      ? model.gridG1
      : model.timeGridKind === 'G3_edm_sigma'
        ? model.gridG3
        : model.gridG2;

  const gridDots = Array.from(activeGrid.gammas, (g) => {
    const sig = sigmaFromGammaFp64(g);
    const alp = alphaFromGammaFp64(g);
    return `<circle cx="${fmtFixed(toX(alp), 1)}" cy="${fmtFixed(toY(sig), 1)}" r="2.6" fill="${C2D_PALETTE.cobalt}" stroke="#FFFFFF" stroke-width="0.9"/>`;
  }).join('');

  const curX = toX(model.currentPoint.alpha);
  const curY = toY(model.currentPoint.sigma);
  const nxtX = toX(model.nextPoint.alpha);
  const nxtY = toY(model.nextPoint.sigma);

  const quadSvg = `<svg class="sigma-c2d-svg" data-testid="sigma-a37-quadrant-svg" viewBox="0 0 ${qW} ${qH}" role="img" aria-label="A-37 unit-power quadrant alpha squared plus sigma squared equals 1 for P_B=32 De Casteljau schedule">
    <!-- Subtle reference unit circle arc -->
    <path d="M ${ox} ${oy - R} A ${R} ${R} 0 0 1 ${ox + R} ${oy}" fill="none" stroke="${C2D_PALETTE.grid}" stroke-width="1.2" stroke-dasharray="3 3"/>
    <!-- Axes -->
    <line x1="${ox}" y1="${oy}" x2="${ox + R + 10}" y2="${oy}" stroke="${C2D_PALETTE.ink}" stroke-width="1.2"/>
    <line x1="${ox}" y1="${oy}" x2="${ox}" y2="${oy - R - 10}" stroke="${C2D_PALETTE.ink}" stroke-width="1.2"/>
    <text x="${ox + R + 13}" y="${oy}" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="${C2D_PALETTE.ink}">alpha(t)</text>
    <text x="${ox}" y="${oy - R - 16}" text-anchor="middle" font-family="${FONT_MONO}" font-size="8.5" font-weight="700" fill="${C2D_PALETTE.ink}">sigma(t)</text>
    <text x="${ox - 5}" y="${oy + 11}" text-anchor="end" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.inkSubtle}">0</text>
    <text x="${ox + R}" y="${oy + 12}" text-anchor="middle" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.inkSubtle}">1.0</text>
    <text x="${ox - 6}" y="${oy - R}" text-anchor="end" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.inkSubtle}">1.0</text>

    <!-- Exact P_B=32 De Casteljau active schedule sub-arc -->
    <polyline points="${arcPts}" fill="none" stroke="${C2D_PALETTE.cobalt}" stroke-width="2.5" stroke-linecap="round"/>
    ${gridDots}

    <!-- Active reverse step chord gamma_t -> gamma_s -->
    <line x1="${fmtFixed(curX, 1)}" y1="${fmtFixed(curY, 1)}" x2="${fmtFixed(nxtX, 1)}" y2="${fmtFixed(nxtY, 1)}" stroke="${C2D_PALETTE.oxide}" stroke-width="1.7" stroke-dasharray="3 2"/>
    <circle cx="${fmtFixed(curX, 1)}" cy="${fmtFixed(curY, 1)}" r="4.4" fill="${C2D_PALETTE.oxide}" stroke="#FFFFFF" stroke-width="1.3"/>
    <circle cx="${fmtFixed(nxtX, 1)}" cy="${fmtFixed(nxtY, 1)}" r="4.4" fill="${C2D_PALETTE.emerald}" stroke="#FFFFFF" stroke-width="1.3"/>

    <!-- Right-side compact annotations (strictly outside circle, zero overlap) -->
    <rect x="166" y="7" width="138" height="106" rx="6" fill="${C2D_PALETTE.surfaceMuted}" stroke="${C2D_PALETTE.border}"/>
    <text x="173" y="20" font-family="${FONT_MONO}" font-size="8.3" font-weight="700" fill="${C2D_PALETTE.cobalt}">alpha^2 + sigma^2 = 1</text>
    <text x="173" y="32" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.inkMuted}">P_B = 32 De Casteljau</text>
    <text x="173" y="45" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.oxide}">${escapeHtml(
      `t: gamma=${fmtFixed(gammaT, 2)}`,
    )}</text>
    <text x="173" y="57" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.emerald}">${escapeHtml(
      `s: gamma=${fmtFixed(gammaS, 2)}`,
    )}</text>
    <text x="173" y="70" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.ink}">${escapeHtml(
      `U1 flip: tau < ${fmtFixed(u1SignFlip.thresholdTau, 3)}`,
    )}</text>
    <text x="173" y="82" font-family="${FONT_MONO}" font-size="7.8" fill="${C2D_PALETTE.ink}">${escapeHtml(
      `U2 flip: tau < ${fmtFixed(u2SignFlip.thresholdTau, 3)}`,
    )}</text>
    <text x="173" y="95" font-family="${FONT_MONO}" font-size="7.8" font-weight="700" fill="${
      activeSignFlip.isSignFlipped ? C2D_PALETTE.crimson : C2D_PALETTE.teal
    }">${escapeHtml(
      `c_z = ${fmtSigned(activeSignFlip.coeffZ, 3)} (tau=${fmtFixed(model.scoreTemp, 2)})`,
    )}</text>
    <text x="173" y="107" font-family="${FONT_MONO}" font-size="7.3" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      `max |a^2+s^2-1| = ${fmtSci(model.maxUnitPowerError, 1)}`,
    )}</text>
  </svg>`;

  // ---- Part 2: G1 / G2 / G3 Shape-Independence Ruler SVG ----
  const rW = 310;
  const rH = 78;
  const rx0 = 56;
  const rx1 = 246;
  const rSpan = Math.max(1e-6, gamma1 - gamma0);
  const mapG = (g: number): number => rx0 + ((clamp(g, gamma0, gamma1) - gamma0) / rSpan) * (rx1 - rx0);

  const strips: readonly {
    readonly id: SigmaTimeGridKind;
    readonly label: string;
    readonly tag: string;
    readonly color: string;
    readonly grid: SigmaTimeGrid;
    readonly y: number;
  }[] = [
    { id: 'G1_uniform_t', label: 'G1 Unif t', tag: 'SHAPE-DEP', color: C2D_PALETTE.oxide, grid: model.gridG1, y: 15 },
    { id: 'G2_uniform_gamma', label: 'G2 Unif g', tag: 'INDEP', color: C2D_PALETTE.cobalt, grid: model.gridG2, y: 37 },
    { id: 'G3_edm_sigma', label: 'G3 EDM-7', tag: 'INDEP', color: C2D_PALETTE.teal, grid: model.gridG3, y: 59 },
  ];

  const stepX0 = mapG(gammaS);
  const stepX1 = mapG(gammaT);

  const rulerRows = strips
    .map((st) => {
      const isActive = st.id === model.timeGridKind;
      const ticks = Array.from(st.grid.gammas, (g) => {
        const tx = mapG(g);
        return `<line x1="${fmtFixed(tx, 1)}" y1="${st.y - 5}" x2="${fmtFixed(tx, 1)}" y2="${st.y + 5}" stroke="${st.color}" stroke-width="${
          isActive ? 2.1 : 1.4
        }"/>`;
      }).join('');
      return `<g data-action="select-time-grid" data-grid="${st.id}" style="cursor:pointer;">
        <rect x="2" y="${st.y - 9}" width="${rW - 4}" height="18" rx="4" fill="${
          isActive ? C2D_PALETTE.cobaltSoft : 'transparent'
        }" stroke="${isActive ? '#B8CFE3' : 'transparent'}"/>
        <text x="6" y="${st.y}" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="8.3" font-weight="700" fill="${st.color}">${escapeHtml(
          st.label,
        )}</text>
        <line x1="${rx0}" y1="${st.y}" x2="${rx1}" y2="${st.y}" stroke="${C2D_PALETTE.borderStrong}" stroke-width="1.3"/>
        ${ticks}
        <text data-role="ruler-dep-tag" x="${rW - 6}" y="${st.y}" text-anchor="end" dominant-baseline="middle" font-family="${FONT_MONO}" font-size="7" font-weight="700" fill="${st.color}">${escapeHtml(
          st.tag,
        )}</text>
      </g>`;
    })
    .join('');

  const rulerSvg = `<svg class="sigma-c2d-svg" data-testid="sigma-a37-ruler-svg" viewBox="0 0 ${rW} ${rH}" role="img" aria-label="G1, G2, and G3 schedule shape-independence ruler">
    <rect x="${fmtFixed(Math.min(stepX0, stepX1), 1)}" y="5" width="${fmtFixed(
      Math.max(2, Math.abs(stepX1 - stepX0)),
      1,
    )}" height="62" fill="${C2D_PALETTE.ochre}" fill-opacity="0.16"/>
    ${rulerRows}
    <text x="${rx0}" y="75" font-family="${FONT_MONO}" font-size="7.3" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      `gamma_0=${fmtFixed(gamma0, 2)}`,
    )}</text>
    <text x="${rx1}" y="75" text-anchor="end" font-family="${FONT_MONO}" font-size="7.3" fill="${C2D_PALETTE.inkSubtle}">${escapeHtml(
      `gamma_1=${fmtFixed(gamma1, 2)}`,
    )}</text>
  </svg>`;

  // Quiet Sign Flip c_z < 0 pill (`U1: tau < kappa`, `U2: tau < eta`)
  const pillTone = activeSignFlip.isSignFlipped
    ? 'crimson'
    : model.samplerKind === 'U3_phased_dmd'
      ? 'teal'
      : 'neutral';
  const pillText = activeSignFlip.isSignFlipped
    ? `Sign Flip c_z < 0 (${model.samplerKind === 'U1_ddpm' ? 'U1: tau < kappa' : 'U2: tau < eta'})`
    : model.samplerKind === 'U3_phased_dmd'
      ? 'U3 DMD · c_z = 0 (No Flip)'
      : `c_z >= 0 (No Sign Flip · U1<${fmtFixed(u1SignFlip.thresholdTau, 2)} / U2<${fmtFixed(
          u2SignFlip.thresholdTau,
          2,
        )})`;

  return `<section class="sigma-c2d-compact" data-surface="steering_unit_power" data-testid="sigma-a37-panel">
  <div class="sigma-c2d-compact-head">
    <h3 class="sigma-c2d-compact-title">A-37 · Unit-Power Quadrant &amp; G1/G2/G3 Ruler</h3>
    <span class="sigma-c2d-badge" data-tone="${pillTone}" data-testid="sigma-a37-signflip-pill">${escapeHtml(
      pillText,
    )}</span>
  </div>
  <div class="sigma-c2d-svg-wrap" style="padding:3px;">${quadSvg}</div>
  <div class="sigma-c2d-svg-wrap" style="padding:3px;">${rulerSvg}</div>
  <div class="sigma-c2d-compact-foot">
    <span>G2 &amp; G3 strictly shape-independent of P_B=32</span>
    <span>U1: tau &lt; kappa · U2: tau &lt; eta</span>
  </div>
</section>`;
}

export function renderView3UnitPowerQuadrant2D(
  container: HTMLElement,
  ctx: SigmaUnitPowerQuadrant2DContext,
  callbacks: SigmaUnitPowerQuadrant2DCallbacks = {},
): SigmaCharts2DRenderHandle {
  ensureCharts2DStyles();
  let currentGrid: SigmaTimeGridKind = ctx.timeGridKind ?? 'G2_uniform_gamma';
  let model = buildUnitPowerQuadrant2DModel({ ...ctx, timeGridKind: currentGrid });
  let markup = buildUnitPowerQuadrant2DMarkup(model);
  container.innerHTML = markup;

  const onClick = (ev: MouseEvent): void => {
    if (ctx.readOnly) return;
    const target = ev.target as Element | null;
    const gridEl = target?.closest<Element>('[data-action="select-time-grid"]');
    if (!gridEl) return;
    const g = gridEl.getAttribute('data-grid') as SigmaTimeGridKind | null;
    if (g === 'G1_uniform_t' || g === 'G2_uniform_gamma' || g === 'G3_edm_sigma') {
      currentGrid = g;
      model = buildUnitPowerQuadrant2DModel({ ...ctx, timeGridKind: currentGrid });
      markup = buildUnitPowerQuadrant2DMarkup(model);
      container.innerHTML = markup;
      callbacks.onSelectTimeGrid?.(g);
    }
  };

  container.addEventListener('click', onClick);
  const destroy = (): void => {
    container.removeEventListener('click', onClick);
  };
  registerContainerCleanup(container, destroy);

  return {
    surface: 'steering_unit_power',
    root: container.firstElementChild as HTMLElement | null,
    getMarkup: () => markup,
    destroy,
  };
}

// ============================================================================
// 9. PURE NODE-TESTABLE STRING-INSPECTION HELPER (`collectCharts2DTextAudit`)
// ============================================================================

function auditHtmlSvgMarkup(
  surface: SigmaCharts2DSurfaceKind,
  variant: string,
  markup: string,
): SigmaCharts2DTextAuditEntry {
  const hits: SigmaCharts2DTextAuditHit[] = [];

  // 1. Inspect raw markup globally so no aria-label, title, data-attribute, or text leaks forbidden tokens.
  const rawToken = findForbiddenSigmaString(markup);
  if (rawToken !== null) {
    const matchIdx =
      rawToken === '∞'
        ? markup.indexOf('∞')
        : markup.search(new RegExp(rawToken, rawToken === 'Infinity' ? 'i' : ''));
    const start = Math.max(0, matchIdx - 32);
    const end = Math.min(markup.length, matchIdx + 48);
    hits.push(
      Object.freeze({
        token: rawToken,
        excerpt: markup.slice(start, end),
      }),
    );
  }

  // 2. Also count and scan every extracted text node & aria-label attribute individually.
  const textChunks = markup
    .replace(/<style[\s\S]*?<\/style>/gi, ' ')
    .replace(/<[^>]+>/g, '\n')
    .split('\n')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);

  for (let i = 0; i < textChunks.length; i++) {
    const tok = findForbiddenSigmaString(textChunks[i]);
    if (tok !== null && !hits.some((h) => h.excerpt === textChunks[i])) {
      hits.push(Object.freeze({ token: tok, excerpt: textChunks[i].slice(0, 80) }));
    }
  }

  return Object.freeze({
    surface,
    variant,
    markupLength: markup.length,
    extractedTextCount: textChunks.length,
    forbiddenHits: Object.freeze(hits),
    markup,
  });
}

/**
 * Pure Node-testable audit helper exercising ALL 5 2D instruments (Views 5, 6, 7 + View 3
 * paired `A-16` disk & `A-37` unit-power quadrant) across nominal AND edge states (masked
 * cells, Layer-`N_L` pruned/eager, `a = 0` bonus wire, `Prod 65k Mirror`, Rank `2/1/0`
 * fallbacks, and `U1/U2` sign-flip states) without requiring a browser DOM.
 */
export function collectCharts2DTextAudit(
  session?: SigmaSession,
  stateOverrides?: Partial<SigmaAppState>,
): SigmaCharts2DTextAuditReport {
  const activeSession =
    session ??
    createSigmaSession({
      modelScale: stateOverrides?.modelScale ?? '3b',
      promptTokenIds: DEFAULT_PREVIEW_PROMPT,
    });
  const baseState: SigmaAppState = Object.freeze({
    ...createDefaultSigmaAppState(activeSession.activeBranchId),
    ...stateOverrides,
  });

  const entries: SigmaCharts2DTextAuditEntry[] = [];

  // 1. View 5 (`masks`) across M3 pruned, M3_alt eager, M4 pruned, M_III_A focus, M1, M5
  const maskVariants: readonly {
    readonly name: string;
    readonly mask: SigmaMaskKind;
    readonly layerMode: SigmaMasksLayerMode;
    readonly cell?: { readonly row: number; readonly col: number };
  }[] = [
    { name: 'M3_pruned_masked_cell', mask: 'M3', layerMode: 'layer_nl_pruned', cell: { row: 8, col: 0 } },
    { name: 'M3_alt_eager', mask: 'M3_alt', layerMode: 'layer_nl_eager', cell: { row: 8, col: 0 } },
    { name: 'M4_layer_nl_pruned', mask: 'M4', layerMode: 'layer_nl_pruned', cell: { row: 0, col: 0 } },
    { name: 'M_III_A_row0_live', mask: 'M_III_A', layerMode: 'focus', cell: { row: 0, col: 6 } },
    { name: 'M5_single_block', mask: 'M5', layerMode: 'focus', cell: { row: 0, col: 0 } },
  ];
  for (let i = 0; i < maskVariants.length; i++) {
    const v = maskVariants[i];
    const m = buildMasksStrideModel({
      session: activeSession,
      state: { ...baseState, masksKind: v.mask, masksLayerMode: v.layerMode },
      selectedCell: v.cell,
    });
    entries.push(auditHtmlSvgMarkup('masks', v.name, buildMasksStrideMarkup(m)));
  }

  // 2. View 6 (`spec_kv`) across III-A (a=0 bonus wire), III-B (natural), HF Eager + Zero-LoRA (a=L')
  const specVariants: readonly {
    readonly name: string;
    readonly schedule: SigmaModeCSchedule;
    readonly drafter: SigmaModeCDrafterMode;
    readonly scissorA: number | null;
    readonly bHist: SigmaKvHistBytes;
  }[] = [
    { name: 'III_A_paper_lora_a0_wire', schedule: 'III-A', drafter: 'paper_lora', scissorA: 0, bHist: 2 },
    { name: 'III_B_paper_lora_natural', schedule: 'III-B', drafter: 'paper_lora', scissorA: null, bHist: 1 },
    { name: 'HF_eager_zero_lora_full', schedule: 'hf_eager', drafter: 'hf_zero_lora', scissorA: 8, bHist: 4 },
  ];
  for (let i = 0; i < specVariants.length; i++) {
    const v = specVariants[i];
    const m = buildSpecKvModel({
      session: activeSession,
      state: {
        ...baseState,
        specKvBHistBytes: v.bHist,
        policy: {
          ...baseState.policy,
          modeCSchedule: v.schedule,
          modeCDrafter: v.drafter,
        },
      },
      forcedScissorA: v.scissorA,
    });
    entries.push(auditHtmlSvgMarkup('spec_kv', v.name, buildSpecKvMarkup(m)));
  }

  // 3. View 7 (`mode_d`) pre-run mini, Prod 65k Mirror, and post-run populated (fast kDiff=4, kRec=2)
  const weights = activeSession.getWeightsForScale(baseState.modelScale);
  const fastModeDResult = runModeDSync({
    weights,
    kvCache: activeSession.getActiveBranch().kvCache.materializedLen > 0
      ? activeSession.getActiveBranch().kvCache
      : null,
    candidateTokenIds: [64, 65, 67, 68, 70, 71, 75, 76],
    kappaFb: 2,
    kDiff: 4,
    kRec: 2,
    seed: 0x5164a570,
  });
  const fastShuffle = verifyDrawOrderShuffleInvariance(
    fastModeDResult.diffDraws.map((d) => d.integrand),
    0x5164d00d,
  );

  const modeDPreMini = buildModeDRooflinesModel({
    session: activeSession,
    state: { ...baseState, modeDScale: 'mini' },
    result: null,
  });
  entries.push(auditHtmlSvgMarkup('mode_d', 'mini_prerun', buildModeDRooflinesMarkup(modeDPreMini)));

  const modeDProdPost = buildModeDRooflinesModel({
    session: activeSession,
    state: { ...baseState, modeDScale: 'prod_65k' },
    result: fastModeDResult,
    shuffleResult: fastShuffle,
    rooflineMetric: 'flops',
  });
  entries.push(auditHtmlSvgMarkup('mode_d', 'prod65k_postrun_flops', buildModeDRooflinesMarkup(modeDProdPost)));

  // 4. View 3 Paired Panel 1 (`steering_coplanar_disk`): Rank 2, Rank 1 collinear, Rank 0 fixed point
  const eC = new Float64Array(16);
  const eU = new Float64Array(16);
  const zT = new Float64Array(16);
  eC[0] = 0.45; eC[1] = 0.25; eC[2] = 0.15;
  eU[0] = 0.10; eU[1] = 0.55; eU[2] = 0.10;
  zT[0] = 0.20; zT[1] = -0.35; zT[2] = 0.30;
  const rank2 = analyzeSteeringConeAndDisk2D(eC, eU, zT, 0.85, 4.0, 0.25, 2.5, 2.0, 0.75);
  entries.push(
    auditHtmlSvgMarkup(
      'steering_coplanar_disk',
      'rank2_invertible',
      buildSteeringDisk2DMarkup(
        buildSteeringDisk2DModel({
          disk: rank2.disk,
          cone: rank2.cone,
          guidanceScale: 2.0,
          scoreTemp: 0.75,
          wMax: 4.0,
          tauMin: 0.25,
          rClip: 2.5,
        }),
      ),
    ),
  );

  const rank1 = analyzeSteeringConeAndDisk2D(eC, eC, zT, 0.85, 4.0, 0.25, 2.5, 1.5, 0.75);
  entries.push(
    auditHtmlSvgMarkup(
      'steering_coplanar_disk',
      'rank1_degenerate_1d_fallback',
      buildSteeringDisk2DMarkup(
        buildSteeringDisk2DModel({
          disk: rank1.disk,
          cone: rank1.cone,
          guidanceScale: 1.5,
          scoreTemp: 0.75,
          wMax: 4.0,
          tauMin: 0.25,
          rClip: 2.5,
        }),
      ),
    ),
  );

  const zFixed = new Float64Array(16);
  for (let i = 0; i < 16; i++) zFixed[i] = eC[i] * 0.85;
  const rank0 = analyzeSteeringConeAndDisk2D(eC, eC, zFixed, 0.85, 4.0, 0.25, 2.5, 1.0, 1.0);
  entries.push(
    auditHtmlSvgMarkup(
      'steering_coplanar_disk',
      'rank0_fixed_point',
      buildSteeringDisk2DMarkup(
        buildSteeringDisk2DModel({
          disk: rank0.disk,
          cone: rank0.cone,
          guidanceScale: 1.0,
          scoreTemp: 1.0,
          wMax: 4.0,
          tauMin: 0.25,
          rClip: 2.5,
        }),
      ),
    ),
  );

  // 5. View 3 Paired Panel 2 (`steering_unit_power`): U1 flipped, U2 normal, U3 Phased DMD
  const [g0, g1] = weights.gammaBounds;
  const u1Ctx: SigmaUnitPowerQuadrant2DContext = {
    bernsteinIncrements: weights.bernsteinIncrements,
    gammaBounds: [g0, g1],
    samplerKind: 'U1_ddpm',
    timeGridKind: 'G1_uniform_t',
    steps: 8,
    gammaT: 1.5,
    gammaS: -0.5,
    scoreTemp: 0.2,
  };
  entries.push(
    auditHtmlSvgMarkup(
      'steering_unit_power',
      'u1_sign_flipped',
      buildUnitPowerQuadrant2DMarkup(buildUnitPowerQuadrant2DModel(u1Ctx)),
    ),
  );

  const u2Ctx: SigmaUnitPowerQuadrant2DContext = {
    ...u1Ctx,
    samplerKind: 'U2_ddim',
    timeGridKind: 'G2_uniform_gamma',
    scoreTemp: 0.75,
  };
  entries.push(
    auditHtmlSvgMarkup(
      'steering_unit_power',
      'u2_normal',
      buildUnitPowerQuadrant2DMarkup(buildUnitPowerQuadrant2DModel(u2Ctx)),
    ),
  );

  const u3Ctx: SigmaUnitPowerQuadrant2DContext = {
    ...u1Ctx,
    samplerKind: 'U3_phased_dmd',
    timeGridKind: 'G3_edm_sigma',
    scoreTemp: 0.5,
  };
  entries.push(
    auditHtmlSvgMarkup(
      'steering_unit_power',
      'u3_phased_dmd',
      buildUnitPowerQuadrant2DMarkup(buildUnitPowerQuadrant2DModel(u3Ctx)),
    ),
  );

  let totalForbiddenHits = 0;
  for (let i = 0; i < entries.length; i++) {
    totalForbiddenHits += entries[i].forbiddenHits.length;
  }

  return Object.freeze({
    ok: totalForbiddenHits === 0,
    totalSurfacesAudited: entries.length,
    totalForbiddenHits,
    entries: Object.freeze(entries),
  });
}

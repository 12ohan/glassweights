/**
 * SIGMA3 Wave 3 — Comprehensive Headless Spatial Scene, Provenance, Atlas, Scientific Invariant
 * & Real Raycast Picking Suite for Views 1 (`Macro`) & 2 (`Representation`)
 * (`tests/sigma-scene-v12.test.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§9.2, §10.4, §12, §15 SIGMA3 exit gate).
 *
 * Enforces every `SIGMA3` exit-gate contract:
 *   1. Provenance & Guard Tests:
 *      - `SigmaCausalMaskError` hard throw in `SigmaSheetBufferBuilder.push()` & `validateSigmaSceneGeometry()`
 *        whenever `SHEET_KIND_CAUSAL_SCORES` (1) or `SHEET_KIND_CAUSAL_SOFTMAX` (2) lacks a live registered
 *        `RG32F` `TexRect` with strictly binary `G in {0.0, 1.0}`.
 *      - `SigmaFlatFlowBufferBuilder` exact `FLOW_RIBBON_VERTEX_FLOATS = 10` layout, finite vertices,
 *        valid triangle indices, and strict back-to-front depth sorting reversal when camera flips `+Z <-> -Z`.
 *      - `SigmaAtlasPacker`, `auditSigmaAtlasLayout` (`0` overlaps, `0` OOB, binary `G in {0.0, 1.0}`),
 *        and dual 64-bit FNV-1a + Murmur3 `computeSigmaAtlasContentKey` determinism & 1-texel flip sensitivity.
 *   2. View 1 `Macro` Scene Tests (`macroScene.ts`):
 *      - Clean builds across `'3b'` (`26L`) & `'8b'` (`34L`), all 5 modes (`A`, `A_prime`, `B`, `C`, `D`),
 *        Paper-Optimal vs. HF-Eager, and `openingBeatMorph in {0.0, 0.5, 1.0}`, with bit-exact zero KV mutation.
 *      - `validateSigmaSceneGeometry(scene).ok === true`, `0` NaN/Inf across all 5 passes, `0` atlas collisions,
 *        `atlas.data.byteLength <= 131_072` (`128 KiB`), binary `G in {0.0, 1.0}`.
 *      - Live Layer-`N_L` zero-out ablation (`A-25`) proving exact `0.000000` output & KV delta at `N_L`
 *        vs. strictly `> 0` corruption delta at `N_L - 1`.
 *      - Detachable violet `U` quarantine lane present for CFG `w > 1` (packed `M3`) and absent for `w = 1` / Mode B.
 *      - `3B <-> 8B` spine morph (`26L -> 34L`, residual width morph, locked `d_q / d_kv` caliper).
 *   3. View 2 `Representation` Scene Tests (`representationScene.ts`):
 *      - Clean builds across all 3 stages (`readout`, `unfold`, `geometry`), `Op-LogitPost` ON/OFF,
 *        Terminal MAP Bypass ON/OFF, `A-11` ON/OFF, `basisMode` (`trajectory | steering | vocab_svd`),
 *        `A-06` non-zero `dragDeltaZ`, and `A-68` (`zero_reg | susreg | ms_susreg`).
 *      - `validateSigmaSceneGeometry(scene).ok === true`, `<= 131_072 B`, and combined View 1 + View 2 atlas
 *        `<= 262_144 B` (`256 KiB`).
 *      - §12 Graveyard Bans: honest interior `B^3` anchors (`||Q_3^T E_tilde_v|| <= 1 + 1e-6`, at least one `< 0.99`,
 *        zero radial `S^2` re-norm, `topKFocus <= 12`), live dynamic per-vector `rho_3(x) in [0, 1]` NOT hardcoded
 *        to `1 - 0.8125`, `RMS projected radius` label (never `arithmetic expected radius`), `A-11` curved locus
 *        `<= 1` vs. linear ray `> 1`, `A-06` updating BOTH `Op-LogitPost` delta AND Layer-0 delta, and `A-68`
 *        retraction error `<= 1e-6`.
 *   4. Real 3D Raycast Picking Round-Trip (`src/render/pick.ts` `pickMacroBay` -> `pickHitToSigmaCell`) across
 *      View 1 `Macro` (Layer-0 weir, Layer-`N_L` cap, spine layer) and View 2 `Representation` (stages 1, 2, 3),
 *      including perspective camera `clientPointToRay` unprojection and zero modifications to `src/render/pick.ts`.
 *   5. Clean-Room Isolation & Clean UI Strings Check across `src/sigma/scene/*.ts` and all emitted scene strings.
 */

import { readdirSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

import {
  buildCameraSnapshot,
  fitPerspectiveToBounds,
  makeViewportMetrics,
  normalize3,
  projectWorldToClientCss,
  sub3,
} from '../src/render/camera';
import { LINE_INSTANCE_FLOATS } from '../src/render/linePacking';
import {
  clientPointToRay,
  pickMacroBay,
  type PickBox,
  type Ray,
} from '../src/render/pick';
import {
  RIBBON_INSTANCE_FLOATS,
  SOLID_INSTANCE_FLOATS,
  type Vec3,
} from '../src/render/primitives';
import { FLOW_RIBBON_VERTEX_FLOATS } from '../src/render/ribbons';
import {
  FRAME_XZ_AXES,
  localToWorldOnFrame,
  makeSheetFrame3D,
} from '../src/render/sheetFrame';
import {
  SHEET_BASIS_FLOATS,
  SHEET_INSTANCE_FLOATS,
  SHEET_KIND_CAUSAL_SCORES,
  SHEET_KIND_CAUSAL_SOFTMAX,
  SHEET_KIND_STANDARD,
  SHEET_REVEAL_FLOATS,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
} from '../src/render/sheets';
import {
  ISOTROPIC_RHO3_REF,
  RMS_PROJECTED_RADIUS_16D,
  SIGMA_BOS_TOKEN_ID,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_POLICY_HF_SHIPPED,
  computeRetainedEnergyRho3,
  createSigmaSession,
  getDefaultCoResidentSigmaWeights,
  projectTo3D,
  type SigmaA68RegKind,
  type SigmaBasisMode,
  type SigmaKvCacheSlab,
  type SigmaMode,
  type SigmaModelScale,
  type SigmaSession,
} from '../src/sigma/index';
import {
  SIGMA_EXPECTED_4VIEW_ATLAS_BYTES,
  SIGMA_LIGHT_EDITORIAL_BG,
  SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW,
  SIGMA_MAX_TOTAL_ATLAS_BYTES,
  SIGMA_NATIVE_2D_VIEW_IDS,
  SIGMA_RMS_PROJECTED_RADIUS_LABEL,
  SIGMA_SPATIAL_3D_VIEW_IDS,
  SIGMA_VIEW_DESCRIPTORS,
  getSigmaViewDescriptor,
  isSigmaNative2DView,
  isSigmaSpatial3DView,
  type MacroViewTelemetry,
  type RepresentationViewTelemetry,
  type SigmaRepresentationStage,
  type SigmaSpatialScene,
} from '../src/sigma/scene/types';
import {
  SIGMA_COLORS,
  SigmaAtlasPacker,
  SigmaCausalMaskError,
  SigmaFlatFlowBufferBuilder,
  SigmaLineBufferBuilder,
  SigmaRibbonBufferBuilder,
  SigmaSheetBufferBuilder,
  SigmaSolidBufferBuilder,
  auditSigmaAtlasLayout,
  computeSigmaAtlasContentKey,
  encodeSigmaPickMetadata,
  findForbiddenSigmaString,
  formatSigmaCellValue,
  packSigmaPickBoxFromAabb,
  packSigmaPickBoxFromFrame,
  pickHitToSigmaCell,
  validateSigmaSceneGeometry,
  withSigmaAlpha,
} from '../src/sigma/scene/provenance';
import {
  SIGMA_MACRO_PART_IDS,
  buildSigmaMacroScene,
} from '../src/sigma/scene/macroScene';
import {
  SIGMA_REPR_DEFAULT_UNFOLD_T,
  buildSigmaRepresentationScene,
} from '../src/sigma/scene/representationScene';

// ============================================================================
// SHARED DETERMINISTIC FIXTURES & VERIFICATION HELPERS
// ============================================================================

const CO_RESIDENT = getDefaultCoResidentSigmaWeights();
const CANONICAL_PROMPT: readonly number[] = [SIGMA_BOS_TOKEN_ID, 6, 64, 65];
const VIEW_128K_BUDGET = 131_072;
const COMBINED_V12_BUDGET = 262_144;

function makeSession(params: {
  readonly scale?: SigmaModelScale;
  readonly mode?: SigmaMode;
  readonly hfEager?: boolean;
  readonly disableOutputPrior?: boolean;
  readonly prefill?: boolean;
} = {}): SigmaSession {
  const basePolicy =
    params.hfEager === true
      ? SIGMA_POLICY_HF_SHIPPED
      : SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  const session = createSigmaSession({
    weights: CO_RESIDENT,
    modelScale: params.scale ?? '3b',
    mode: params.mode ?? 'A',
    policy: {
      ...basePolicy,
      ...(params.disableOutputPrior !== undefined
        ? { disableOutputPrior: params.disableOutputPrior }
        : {}),
    },
    ...(params.prefill === true ? { promptTokenIds: CANONICAL_PROMPT } : {}),
  });
  return session;
}

interface KvBitSnapshot {
  readonly materializedLen: number;
  readonly committedLen: number;
  readonly keyBits: readonly Uint32Array[];
  readonly valBits: readonly Uint32Array[];
}

function snapshotKvBits(slab: SigmaKvCacheSlab): KvBitSnapshot {
  const keyBits: Uint32Array[] = [];
  const valBits: Uint32Array[] = [];
  for (let l = 0; l < slab.numLayers; l += 1) {
    const k = slab.keys[l]!;
    const v = slab.values[l]!;
    keyBits.push(new Uint32Array(new Uint32Array(k.buffer, k.byteOffset, k.length)));
    valBits.push(new Uint32Array(new Uint32Array(v.buffer, v.byteOffset, v.length)));
  }
  return {
    materializedLen: slab.materializedLen,
    committedLen: slab.committedLen,
    keyBits,
    valBits,
  };
}

function assertKvBitIdentical(slab: SigmaKvCacheSlab, snap: KvBitSnapshot, ctx: string): void {
  expect(slab.materializedLen, `${ctx}: materializedLen`).toBe(snap.materializedLen);
  expect(slab.committedLen, `${ctx}: committedLen`).toBe(snap.committedLen);
  for (let l = 0; l < snap.keyBits.length; l += 1) {
    const kNow = new Uint32Array(
      slab.keys[l]!.buffer,
      slab.keys[l]!.byteOffset,
      slab.keys[l]!.length,
    );
    const vNow = new Uint32Array(
      slab.values[l]!.buffer,
      slab.values[l]!.byteOffset,
      slab.values[l]!.length,
    );
    expect(kNow, `${ctx}: layer ${l} K bits`).toEqual(snap.keyBits[l]);
    expect(vNow, `${ctx}: layer ${l} V bits`).toEqual(snap.valBits[l]);
  }
}

function l2Norm(arr: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const v = arr[i]!;
    sum += v * v;
  }
  return Math.sqrt(sum);
}

function collectAllStrings(value: unknown, path: string, out: Array<{ path: string; text: string }>): void {
  if (typeof value === 'string') {
    out.push({ path, text: value });
    return;
  }
  if (value === null || value === undefined || typeof value !== 'object') {
    return;
  }
  if (ArrayBuffer.isView(value)) {
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      collectAllStrings(value[i], `${path}[${i}]`, out);
    }
    return;
  }
  const rec = value as Record<string, unknown>;
  const keys = Object.keys(rec);
  for (let i = 0; i < keys.length; i += 1) {
    const k = keys[i]!;
    collectAllStrings(rec[k], `${path}.${k}`, out);
  }
}

function assertZeroForbiddenStringsDeep(scene: SigmaSpatialScene, label: string): void {
  const strings: Array<{ path: string; text: string }> = [];
  collectAllStrings(scene.landmarks, `${label}.landmarks`, strings);
  collectAllStrings(scene.calipers, `${label}.calipers`, strings);
  collectAllStrings(scene.provenanceBadges, `${label}.provenanceBadges`, strings);
  collectAllStrings(scene.summaryMetrics, `${label}.summaryMetrics`, strings);
  collectAllStrings(scene.pickBoxes, `${label}.pickBoxes`, strings);
  collectAllStrings(scene.pickMetaByPartId, `${label}.pickMetaByPartId`, strings);
  collectAllStrings(scene.activeCellGrids, `${label}.activeCellGrids`, strings);
  collectAllStrings(scene.activeCellPopover, `${label}.activeCellPopover`, strings);
  collectAllStrings(scene.viewData, `${label}.viewData`, strings);

  expect(strings.length, `${label} must emit inspected strings`).toBeGreaterThan(0);
  for (let i = 0; i < strings.length; i += 1) {
    const { path, text } = strings[i]!;
    const hit = findForbiddenSigmaString(text);
    expect(hit, `Forbidden token '${String(hit)}' in ${path}: "${text}"`).toBeNull();
  }
}

/**
 * Exhaustive geometry, 5-pass buffer stride, finiteness, binary RG32F mask, atlas budget,
 * and clean-string assertion invoked across every View 1 & View 2 scene build.
 */
function assertSigmaSceneHealthy(
  scene: SigmaSpatialScene,
  label: string,
  maxAtlasBytes = VIEW_128K_BUDGET,
): void {
  const validation = validateSigmaSceneGeometry(scene, { maxAtlasBytes });
  expect(validation.ok, `${label} validation failed: ${validation.errors.join('; ')}`).toBe(true);
  expect(validation.errors, `${label} errors`).toEqual([]);
  expect(validation.stats.nonFiniteFloatCount, `${label} non-finite floats`).toBe(0);
  expect(validation.stats.forbiddenStringCount, `${label} forbidden strings`).toBe(0);
  expect(validation.stats.causalMaskViolationCount, `${label} causal mask violations`).toBe(0);

  // Exact 5-pass WebGL2 buffer strides
  expect(scene.solids.length, `${label} solids stride`).toBe(scene.solidCount * SOLID_INSTANCE_FLOATS);
  expect(scene.lines.length, `${label} lines stride`).toBe(scene.lineCount * LINE_INSTANCE_FLOATS);
  expect(scene.ribbons.length, `${label} ribbons stride`).toBe(scene.ribbonCount * RIBBON_INSTANCE_FLOATS);
  expect(scene.sheets.length, `${label} sheets stride`).toBe(scene.sheetCount * SHEET_INSTANCE_FLOATS);
  expect(scene.sheetBasis.length, `${label} sheetBasis stride`).toBe(scene.sheetCount * SHEET_BASIS_FLOATS);
  expect(scene.sheetReveal.length, `${label} sheetReveal stride`).toBe(scene.sheetCount * SHEET_REVEAL_FLOATS);
  expect(scene.flatFlowVertices.length % FLOW_RIBBON_VERTEX_FLOATS, `${label} flatFlow stride`).toBe(0);
  expect(scene.flatFlowIndices.length % 3, `${label} flatFlow tri indices`).toBe(0);

  // Independent finiteness check across all 5 buffers
  const buffers: ReadonlyArray<readonly [string, Float32Array]> = [
    ['solids', scene.solids],
    ['lines', scene.lines],
    ['ribbons', scene.ribbons],
    ['flatFlowVertices', scene.flatFlowVertices],
    ['sheets', scene.sheets],
    ['sheetBasis', scene.sheetBasis],
    ['sheetReveal', scene.sheetReveal],
    ['atlas.data', scene.atlas.data],
  ];
  for (const [name, buf] of buffers) {
    for (let i = 0; i < buf.length; i += 1) {
      expect(Number.isFinite(buf[i]!), `${label}.${name}[${i}] finite`).toBe(true);
    }
  }

  // Valid flatFlow vertex indices
  const vertCount = scene.flatFlowVertices.length / FLOW_RIBBON_VERTEX_FLOATS;
  for (let i = 0; i < scene.flatFlowIndices.length; i += 1) {
    expect(scene.flatFlowIndices[i]!, `${label}.flatFlowIndices[${i}]`).toBeLessThan(vertCount);
  }

  // Independent atlas audit: 0 overlaps, 0 OOB, <= maxAtlasBytes, strictly binary G in {0.0, 1.0}
  expect(scene.atlas.data.byteLength, `${label} atlas bytes <= ${maxAtlasBytes}`).toBeLessThanOrEqual(
    maxAtlasBytes,
  );
  const independentAudit = auditSigmaAtlasLayout(scene.atlas, scene.atlasAudit.regions);
  expect(independentAudit.overlapCount, `${label} atlas overlaps`).toBe(0);
  expect(independentAudit.outOfBoundsCount, `${label} atlas OOB`).toBe(0);
  expect(independentAudit.invalidMaskChannelCount, `${label} binary G violations`).toBe(0);
  expect(scene.atlasContentKey, `${label} content key matches recomputed`).toBe(
    computeSigmaAtlasContentKey(scene.atlas),
  );

  for (let i = 0; i < scene.atlas.data.length; i += 2) {
    const g = scene.atlas.data[i + 1]!;
    expect(g === 0.0 || g === 1.0, `${label} atlas texel ${i >> 1} binary G`).toBe(true);
  }
}

/**
 * Construct a real 3D ray aimed directly at a `PickBox` center (or specific `(row, col)` sheet cell)
 * from an unobstructed clearance distance along its outward face normal.
 */
function makeRayAtPickBox(
  box: PickBox,
  options: { readonly row?: number; readonly col?: number; readonly clearance?: number } = {},
): Ray {
  const clearance = options.clearance ?? 0.22;
  if (box.frame !== undefined) {
    const cols = Math.max(1, box.gridCols ?? 1);
    const rows = Math.max(1, box.gridRows ?? 1);
    const col = options.col ?? Math.floor(cols / 2);
    const row = options.row ?? Math.floor(rows / 2);
    const lx = -0.5 + (col + 0.5) / cols;
    const lz = -0.5 + (row + 0.5) / rows;
    const target = localToWorldOnFrame(box.frame, lx, 0.5, lz);
    const origin: Vec3 = [
      target[0] + box.frame.axisN[0] * clearance,
      target[1] + box.frame.axisN[1] * clearance,
      target[2] + box.frame.axisN[2] * clearance,
    ];
    return {
      origin,
      direction: normalize3(sub3(target, origin)),
    };
  }

  const cx = 0.5 * (box.min[0] + box.max[0]);
  const cy = 0.5 * (box.min[1] + box.max[1]);
  const cz = 0.5 * (box.min[2] + box.max[2]);
  const halfZ = 0.5 * (box.max[2] - box.min[2]);
  const origin: Vec3 = [cx, cy, cz + halfZ + clearance];
  return {
    origin,
    direction: [0, 0, -1],
  };
}

/** Strip JS/TS block and line comments so clean-room scans inspect executable code only. */
function stripTypeScriptComments(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/(^|[^:\\])\/\/[^\n]*/g, '$1 ');
}

/** Compute centroid Z of triangle `triIndex` in a `SigmaTranslucentFlowMesh`. */
function triangleCentroidZ(
  vertices: Float32Array,
  indices: Uint32Array,
  triIndex: number,
): number {
  const i0 = indices[triIndex * 3]!;
  const i1 = indices[triIndex * 3 + 1]!;
  const i2 = indices[triIndex * 3 + 2]!;
  const z0 = vertices[i0 * FLOW_RIBBON_VERTEX_FLOATS + 2]!;
  const z1 = vertices[i1 * FLOW_RIBBON_VERTEX_FLOATS + 2]!;
  const z2 = vertices[i2 * FLOW_RIBBON_VERTEX_FLOATS + 2]!;
  return (z0 + z1 + z2) / 3.0;
}

// ============================================================================
// 1. PROVENANCE & GUARD TESTS
// ============================================================================

describe('1. SIGMA3 Provenance, Causal-Mask Hard Guard, Flow Sorter & RG32F Atlas', () => {
  it('enforces frozen 7-view Hybrid C+ roster, <= 3 primary controls/view, and 384 KiB <= 512 KiB budget', () => {
    expect(SIGMA_VIEW_DESCRIPTORS).toHaveLength(7);
    expect(SIGMA_SPATIAL_3D_VIEW_IDS).toEqual(['macro', 'representation', 'steering', 'formation']);
    expect(SIGMA_NATIVE_2D_VIEW_IDS).toEqual(['masks', 'spec_kv', 'mode_d']);
    expect(SIGMA_LIGHT_EDITORIAL_BG).toBe('#F7F8FA');
    expect(SIGMA_RMS_PROJECTED_RADIUS_LABEL).toContain('RMS projected radius');
    expect(SIGMA_RMS_PROJECTED_RADIUS_LABEL).not.toMatch(/arithmetic\s+expected\s+radius/i);

    let totalAtlasBytes = 0;
    for (let i = 0; i < SIGMA_VIEW_DESCRIPTORS.length; i += 1) {
      const d = SIGMA_VIEW_DESCRIPTORS[i]!;
      expect(d.viewNumber).toBe(i + 1);
      expect(d.primaryControls.length).toBeLessThanOrEqual(SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW);
      expect(getSigmaViewDescriptor(d.id)).toBe(d);
      if (d.kind === '3d') {
        expect(isSigmaSpatial3DView(d.id)).toBe(true);
        expect(isSigmaNative2DView(d.id)).toBe(false);
        expect(d.atlasBudgetBytes).toBe(d.atlasWidth * d.atlasHeight * 8);
        totalAtlasBytes += d.atlasBudgetBytes;
      } else {
        expect(isSigmaNative2DView(d.id)).toBe(true);
        expect(isSigmaSpatial3DView(d.id)).toBe(false);
        expect(d.atlasBudgetBytes).toBe(0);
      }
    }
    expect(totalAtlasBytes).toBe(SIGMA_EXPECTED_4VIEW_ATLAS_BYTES);
    expect(totalAtlasBytes).toBe(458_752);
    expect(totalAtlasBytes).toBeLessThanOrEqual(SIGMA_MAX_TOTAL_ATLAS_BYTES);
    expect(getSigmaViewDescriptor('macro').atlasBudgetBytes).toBe(VIEW_128K_BUDGET);
    expect(getSigmaViewDescriptor('representation').atlasBudgetBytes).toBe(VIEW_128K_BUDGET);
    expect(getSigmaViewDescriptor('formation').atlasBudgetBytes).toBe(VIEW_128K_BUDGET);
  });

  it('throws SigmaCausalMaskError when pushing SHEET_KIND_CAUSAL_SCORES (1) or SHEET_KIND_CAUSAL_SOFTMAX (2) without live RG32F TexRect', () => {
    const packer = new SigmaAtlasPacker(32, 32);
    const builder = new SigmaSheetBufferBuilder(packer);

    // Standard sheet without live texture is explicitly permitted.
    expect(() =>
      builder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_STANDARD,
      }),
    ).not.toThrow();

    // Missing slice/TexRect for SHEET_KIND_CAUSAL_SCORES (1) MUST throw SigmaCausalMaskError
    expect(() =>
      builder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SCORES,
        role: SHEET_ROLE_SCORES,
      }),
    ).toThrow(SigmaCausalMaskError);

    // Zero TexRect for SHEET_KIND_CAUSAL_SOFTMAX (2) MUST throw SigmaCausalMaskError
    expect(() =>
      builder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SOFTMAX,
        role: SHEET_ROLE_SOFTMAX,
        texRect: [0, 0, 0, 0],
        regionId: 'missing_region',
      }),
    ).toThrow(SigmaCausalMaskError);

    // Partially zero-area TexRect (uWidth=0) MUST throw SigmaCausalMaskError
    expect(() =>
      builder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SCORES,
        role: SHEET_ROLE_SCORES,
        texRect: [0.1, 0.1, 0, 0.25],
        regionId: 'partial_zero',
      }),
    ).toThrow(SigmaCausalMaskError);

    // Positive TexRect without registered regionId MUST throw SigmaCausalMaskError
    expect(() =>
      builder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SOFTMAX,
        role: SHEET_ROLE_SOFTMAX,
        texRect: [0, 0, 0.25, 0.25],
      }),
    ).toThrow(SigmaCausalMaskError);

    // Unbound builder without SigmaAtlasPacker MUST throw SigmaCausalMaskError
    const unboundBuilder = new SigmaSheetBufferBuilder();
    const validSlice = packer.packScalarGrid(
      'causal_scores_live',
      4,
      4,
      new Float32Array([
        0.9, -Infinity, -Infinity, -Infinity,
        0.3, 0.8, -Infinity, -Infinity,
        0.1, 0.2, 0.7, -Infinity,
        0.2, 0.1, 0.3, 0.6,
      ]),
      new Uint8Array([
        1, 0, 0, 0,
        1, 1, 0, 0,
        1, 1, 1, 0,
        1, 1, 1, 1,
      ]),
      0,
      { isMaskedSheet: true },
    );
    expect(() =>
      unboundBuilder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SCORES,
        role: SHEET_ROLE_SCORES,
        slice: validSlice,
      }),
    ).toThrow(SigmaCausalMaskError);

    // Valid registered live RG32F slice with binary G in {0.0, 1.0} SUCCEEDS for both kind 1 and kind 2!
    const validSoftmaxSlice = packer.packScalarGrid(
      'causal_softmax_live',
      4,
      4,
      new Float32Array([
        1.0, 0.0, 0.0, 0.0,
        0.4, 0.6, 0.0, 0.0,
        0.2, 0.3, 0.5, 0.0,
        0.1, 0.2, 0.3, 0.4,
      ]),
      new Uint8Array([
        1, 0, 0, 0,
        1, 1, 0, 0,
        1, 1, 1, 0,
        1, 1, 1, 1,
      ]),
      1,
      { isMaskedSheet: true },
    );
    expect(() =>
      builder.push({
        cx: 0,
        cy: 0.2,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SCORES,
        role: SHEET_ROLE_SCORES,
        slice: validSlice,
      }),
    ).not.toThrow();
    expect(() =>
      builder.push({
        cx: 1.5,
        cy: 0.2,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SOFTMAX,
        role: SHEET_ROLE_SOFTMAX,
        slice: validSoftmaxSlice,
      }),
    ).not.toThrow();

    // Verify error metadata and corruption detection in validateSigmaSceneGeometry()!
    let caughtErr: unknown = null;
    try {
      builder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 4,
        gridRows: 4,
        sheetKind: SHEET_KIND_CAUSAL_SCORES,
        texRect: [0, 0, 0, 0],
        regionId: 'bad_zero_rect',
      });
    } catch (e) {
      caughtErr = e;
    }
    expect(caughtErr).toBeInstanceOf(SigmaCausalMaskError);
    if (caughtErr instanceof SigmaCausalMaskError) {
      expect(caughtErr.code).toBe('SIGMA_MISSING_LIVE_RG32F_MASK');
      expect(caughtErr.sheetKind).toBe(SHEET_KIND_CAUSAL_SCORES);
      expect(caughtErr.regionId).toBe('bad_zero_rect');
    }

    // Non-binary G channel (0.5) inside a registered region MUST throw SigmaCausalMaskError
    const badGPacker = new SigmaAtlasPacker(16, 16);
    const badGSlice = badGPacker.packScalarGrid(
      'corrupt_g_region',
      2,
      2,
      new Float32Array([0.1, 0.2, 0.3, 0.4]),
      new Uint8Array([1, 0, 1, 1]),
      0,
      { isMaskedSheet: true },
    );
    badGPacker.getAtlas().data[1] = 0.5;
    const badGBuilder = new SigmaSheetBufferBuilder(badGPacker);
    expect(() =>
      badGBuilder.push({
        cx: 0,
        cy: 0,
        cz: 0,
        ex: 1,
        ey: 0.05,
        ez: 1,
        gridCols: 2,
        gridRows: 2,
        sheetKind: SHEET_KIND_CAUSAL_SOFTMAX,
        role: SHEET_ROLE_SOFTMAX,
        slice: badGSlice,
      }),
    ).toThrow(SigmaCausalMaskError);

    // Tampering with a scene's causal sheet TexRect triggers SigmaCausalMaskError in validateSigmaSceneGeometry()
    const baseMacro = buildSigmaMacroScene(makeSession({ scale: '3b', mode: 'A' }));
    const tamperedSheets = Float32Array.from(baseMacro.sheets);
    tamperedSheets[8] = SHEET_KIND_CAUSAL_SCORES;
    tamperedSheets[13] = 0;
    tamperedSheets[14] = 0;
    tamperedSheets[15] = 0;
    tamperedSheets[16] = 0;
    const tamperedMeta = baseMacro.sheetMaskAuditMeta.map((m, idx) =>
      idx === 0 ? { ...m, sheetKind: SHEET_KIND_CAUSAL_SCORES, hasLiveTexRect: false } : m,
    );
    const tamperedScene: SigmaSpatialScene = {
      ...baseMacro,
      sheets: tamperedSheets,
      sheetMaskAuditMeta: tamperedMeta,
    };
    expect(() => validateSigmaSceneGeometry(tamperedScene)).toThrow(SigmaCausalMaskError);
    const nonThrowingReport = validateSigmaSceneGeometry(tamperedScene, {
      throwOnCausalMaskViolation: false,
    });
    expect(nonThrowingReport.ok).toBe(false);
    expect(nonThrowingReport.stats.causalMaskViolationCount).toBeGreaterThan(0);
  });

  it('verifies SigmaFlatFlowBufferBuilder 10-float stride, valid indices, and strict back-to-front order reversal on +Z <-> -Z flip', () => {
    expect(FLOW_RIBBON_VERTEX_FLOATS).toBe(10);

    const builder = new SigmaFlatFlowBufferBuilder();
    const colorBack = withSigmaAlpha(SIGMA_COLORS.stream1Cobalt, 0.45);
    const colorMid = withSigmaAlpha(SIGMA_COLORS.emeraldSelfCond, 0.55);
    const colorFront = withSigmaAlpha(SIGMA_COLORS.stream2Oxide, 0.65);

    // Push 3 distinct triangles at z = -5.0, z = 0.0, z = +5.0
    builder.pushTriangle3D([-1, 0, -5], [1, 0, -5], [0, 1.5, -5], colorBack, 0);
    builder.pushTriangle3D([-1, 0, 0], [1, 0, 0], [0, 1.5, 0], colorMid, 0);
    builder.pushTriangle3D([-1, 0, 5], [1, 0, 5], [0, 1.5, 5], colorFront, 0);

    expect(builder.vertexCount).toBe(9);
    expect(builder.primitiveCount).toBe(3);

    const meshPosZ = builder.buildForCamera([0, 0.5, 25]);
    const meshNegZ = builder.buildForCamera([0, 0.5, -25]);
    const sorter = builder.createCameraSorter();
    const sortedPosZ = sorter([0, 0.5, 25]);
    const sortedNegZ = sorter([0, 0.5, -25]);

    // Exact 10-float vertex stride & un-darkened arbitrary RGBA fields (edge=0, along=-1, borderAlpha=0)
    expect(meshPosZ.vertices.length).toBe(9 * FLOW_RIBBON_VERTEX_FLOATS);
    expect(meshPosZ.indices.length).toBe(9);
    expect(meshNegZ.indices.length).toBe(9);
    for (let v = 0; v < builder.vertexCount; v += 1) {
      const off = v * FLOW_RIBBON_VERTEX_FLOATS;
      for (let k = 0; k < FLOW_RIBBON_VERTEX_FLOATS; k += 1) {
        expect(Number.isFinite(meshPosZ.vertices[off + k]!)).toBe(true);
      }
      expect(meshPosZ.vertices[off + 3]).toBe(0); // edge = 0
      expect(meshPosZ.vertices[off + 4]).toBe(-1); // along = -1
      expect(meshPosZ.vertices[off + 9]).toBe(0); // borderAlpha = 0
    }
    for (let i = 0; i < meshPosZ.indices.length; i += 1) {
      expect(meshPosZ.indices[i]!).toBeLessThan(builder.vertexCount);
      expect(meshNegZ.indices[i]!).toBeLessThan(builder.vertexCount);
    }

    // From +Z camera (+25): farthest is z=-5, then z=0, then closest z=+5
    const posZOrder = [
      triangleCentroidZ(meshPosZ.vertices, meshPosZ.indices, 0),
      triangleCentroidZ(meshPosZ.vertices, meshPosZ.indices, 1),
      triangleCentroidZ(meshPosZ.vertices, meshPosZ.indices, 2),
    ];
    expect(posZOrder).toEqual([-5, 0, 5]);

    // From -Z camera (-25): farthest is z=+5, then z=0, then closest z=-5 (EXACT reversal!)
    const negZOrder = [
      triangleCentroidZ(meshNegZ.vertices, meshNegZ.indices, 0),
      triangleCentroidZ(meshNegZ.vertices, meshNegZ.indices, 1),
      triangleCentroidZ(meshNegZ.vertices, meshNegZ.indices, 2),
    ];
    expect(negZOrder).toEqual([5, 0, -5]);
    expect(Array.from(sortedPosZ.indices)).toEqual(Array.from(meshPosZ.indices));
    expect(Array.from(sortedNegZ.indices)).toEqual(Array.from(meshNegZ.indices));

    // Also exercise rich geometry helpers (quad, ribbon strip + arrow, sphere shell, cone fan, disk, box)
    const rich = new SigmaFlatFlowBufferBuilder();
    rich.pushQuad3D([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], colorBack, 0);
    rich.pushRibbonStrip3D([[0, 0, 0], [1, 1, 0], [2, 1, 1]], 0.12, [0, 1, 0], colorMid, true, 1);
    rich.pushSphereShell3D([0, 2, 0], 1.0, colorFront, 6, 12, 2);
    rich.pushConeFan3D([0, 0, 0], [[1, 0, 0], [1, 1, 0], [0, 1, 1]], colorFront, 3, false);
    rich.pushDisk3D([0, 0, 2], [1, 0, 0], [0, 1, 0], 0.8, 12, colorMid, 4);
    rich.pushBoxSurface3D([2, 2, 2], [0.5, 0.5, 0.5], colorBack, 5);
    const richMesh = rich.buildForCamera([5, 5, 10]);
    expect(richMesh.vertices.length % FLOW_RIBBON_VERTEX_FLOATS).toBe(0);
    expect(richMesh.indices.length % 3).toBe(0);
    expect(richMesh.indices.length).toBeGreaterThan(0);
    const richVerts = richMesh.vertices.length / FLOW_RIBBON_VERTEX_FLOATS;
    for (let i = 0; i < richMesh.vertices.length; i += 1) {
      expect(Number.isFinite(richMesh.vertices[i]!)).toBe(true);
    }
    for (let i = 0; i < richMesh.indices.length; i += 1) {
      expect(richMesh.indices[i]!).toBeLessThan(richVerts);
    }
  });

  it('verifies SigmaAtlasPacker (0 overlaps, 0 OOB, binary G) and dual-hash computeSigmaAtlasContentKey determinism & 1-texel flip sensitivity', () => {
    const p1 = SigmaAtlasPacker.forView('macro');
    const p2 = SigmaAtlasPacker.forView('macro');
    expect(p1.width).toBe(128);
    expect(p1.height).toBe(128);
    expect(p1.expectedBudgetBytes).toBe(VIEW_128K_BUDGET);

    const gridA = new Float32Array([0.5, -1.25, Number.NEGATIVE_INFINITY, 2.0, -0.25, 0.75]);
    const maskA = new Uint8Array([1, 1, 0, 1, 1, 0]);
    const gridB = new Float32Array([0.1, 0.2, 0.3, 0.4]);

    p1.packScalarGrid('region_a', 3, 2, gridA, maskA, 0, { isMaskedSheet: true });
    p1.packScalarGrid('region_b', 2, 2, gridB, null, 1);

    p2.packScalarGrid('region_a', 3, 2, gridA, maskA, 0, { isMaskedSheet: true });
    p2.packScalarGrid('region_b', 2, 2, gridB, null, 1);

    const built1 = p1.build();
    const built2 = p2.build();

    // 0 overlaps, 0 OOB, 0 non-binary G texels, exact byte budget
    expect(built1.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);
    expect(built1.atlasAudit.overlapCount).toBe(0);
    expect(built1.atlasAudit.outOfBoundsCount).toBe(0);
    expect(built1.atlasAudit.invalidMaskChannelCount).toBe(0);
    expect(built1.atlasAudit.occupiedTexels).toBe(10);

    // Every single texel has strictly binary G in {0.0, 1.0} and finite R (even from -Infinity input)
    for (let i = 0; i < built1.atlas.data.length; i += 2) {
      expect(Number.isFinite(built1.atlas.data[i]!)).toBe(true);
      const g = built1.atlas.data[i + 1]!;
      expect(g === 0.0 || g === 1.0).toBe(true);
    }
    // Masked texel at (2, 0) (index 2 in region_a) has R = 0.0 and G = 1.0
    expect(built1.atlas.data[2 * 2]).toBe(0.0);
    expect(built1.atlas.data[2 * 2 + 1]).toBe(1.0);

    // Dual-hash determinism: identical contents -> identical key
    expect(built1.atlasContentKey).toMatch(/^sigma-rg32f:128x128:[0-9a-f]{16}-[0-9a-f]{16}$/);
    expect(built1.atlasContentKey).toBe(built2.atlasContentKey);
    expect(computeSigmaAtlasContentKey(built1.atlas)).toBe(built1.atlasContentKey);

    // 1-texel R-channel flip -> strictly different key!
    const flippedRData = Float32Array.from(built1.atlas.data);
    flippedRData[0] = Math.fround(flippedRData[0]! + 1e-4);
    const keyFlippedR = computeSigmaAtlasContentKey({
      width: built1.atlas.width,
      height: built1.atlas.height,
      data: flippedRData,
    });
    expect(keyFlippedR).not.toBe(built1.atlasContentKey);

    // 1-texel G-channel flip -> strictly different key!
    const flippedGData = Float32Array.from(built1.atlas.data);
    flippedGData[1] = flippedGData[1] === 0.0 ? 1.0 : 0.0;
    const keyFlippedG = computeSigmaAtlasContentKey({
      width: built1.atlas.width,
      height: built1.atlas.height,
      data: flippedGData,
    });
    expect(keyFlippedG).not.toBe(built1.atlasContentKey);
    expect(keyFlippedG).not.toBe(keyFlippedR);

    // Overlap, out-of-bounds, and over-budget guards reject invalid writes
    expect(() => p1.writeScalarGrid('overlap_err', 0, 0, 2, 2, gridB)).toThrow(RangeError);
    expect(() => p1.writeScalarGrid('oob_err', 127, 0, 4, 2, gridB)).toThrow(RangeError);
    expect(() => new SigmaAtlasPacker(512, 256)).toThrow(RangeError);

    // auditSigmaAtlasLayout independently catches overlaps, OOB, and non-binary G
    const corruptAtlas = {
      width: 16,
      height: 16,
      data: new Float32Array(16 * 16 * 2),
    };
    corruptAtlas.data[3] = 0.5; // Non-binary G
    const badAudit = auditSigmaAtlasLayout(corruptAtlas, [
      { id: 'r1', x0: 0, y0: 0, cols: 6, rows: 6, mode: 0, isMaskedSheet: false },
      { id: 'r2', x0: 4, y0: 4, cols: 6, rows: 6, mode: 0, isMaskedSheet: false },
      { id: 'r3', x0: 14, y0: 0, cols: 4, rows: 2, mode: 0, isMaskedSheet: false },
    ]);
    expect(badAudit.overlapCount).toBe(4);
    expect(badAudit.outOfBoundsCount).toBe(4);
    expect(badAudit.invalidMaskChannelCount).toBe(1);
    expect(badAudit.overlapPairs).toEqual([['r1', 'r2']]);
    expect(badAudit.outOfBoundsRegionIds).toEqual(['r3']);
  });

  it('verifies remaining frozen pass builders, pick metadata kvHeadIndex guard, and clean string formatter', () => {
    const solids = new SigmaSolidBufferBuilder();
    solids.push({ cx: 1, cy: 2, cz: 3, ex: 0.5, ey: 0.5, ez: 0.5, bayId: 7 });
    const sp = solids.pack();
    expect(sp.solidCount).toBe(1);
    expect(sp.solids.length).toBe(SOLID_INSTANCE_FLOATS);

    const lines = new SigmaLineBufferBuilder();
    lines.pushBoxFrame([0, 0, 0], [1, 1, 1]);
    lines.pushRing3D([0, 0, 0], [1, 0, 0], [0, 0, 1], 1.0, 16);
    const lp = lines.pack();
    expect(lp.lineCount).toBe(12 + 16);
    expect(lp.lines.length).toBe(lp.lineCount * LINE_INSTANCE_FLOATS);

    const ribbons = new SigmaRibbonBufferBuilder();
    ribbons.push({ cx: 0, cy: 1, cz: 0, ex: 0.5, ey: 0.1, ez: 0.2 });
    const rp = ribbons.pack();
    expect(rp.ribbonCount).toBe(1);
    expect(rp.ribbons.length).toBe(RIBBON_INSTANCE_FLOATS);

    // Pick metadata encoding preserves narrow kvHeadIndex (0 | 1 only)
    const encWithKv = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'kv_slab',
      partId: 'kv_test',
      layerIndex: 26,
      slotIndex: 3,
      streamBranch: 'R',
      kvHeadIndex: 1,
    });
    expect(encWithKv.kvHeadIndex).toBe(1);
    expect(encWithKv.semanticTag).toContain('view=macro');
    expect(encWithKv.semanticTag).toContain('role=kv_slab');
    expect(encWithKv.semanticTag).toContain('layer=26');

    const encNoKv = encodeSigmaPickMetadata({
      viewId: 'macro',
      role: 'spine_layer',
      partId: 'layer_test',
      layerIndex: 13,
      kvHeadIndex: null,
    });
    expect(encNoKv.kvHeadIndex).toBeUndefined();

    // Clean cell value formatting never emits Infinity / ∞ / NaN / undefined
    expect(formatSigmaCellValue(-Infinity, 'signed', true)).toBe('MASKED');
    expect(formatSigmaCellValue(Number.NaN, 'signed', false)).toBe('0-norm / indeterminate');
    expect(findForbiddenSigmaString('Infinity')).toBe('Infinity');
    expect(findForbiddenSigmaString('value = ∞')).toBe('∞');
    expect(findForbiddenSigmaString('delta NaN')).toBe('NaN');
    expect(findForbiddenSigmaString('is undefined here')).toBe('undefined');
    expect(findForbiddenSigmaString('MASKED · -inf-masked · 0-norm / indeterminate')).toBeNull();

    // Frame & AABB PickBox helpers construct exact bounds
    const frame = makeSheetFrame3D([0, 1, 0], [2, 0.06, 1], FRAME_XZ_AXES.axisU, FRAME_XZ_AXES.axisN);
    const frameBox = packSigmaPickBoxFromFrame(frame, encWithKv);
    expect(frameBox.frame).toBe(frame);
    const aabbBox = packSigmaPickBoxFromAabb(0, 1, 0, 2, 0.5, 1, encNoKv);
    expect(aabbBox.min).toEqual([-1, 0.75, -0.5]);
    expect(aabbBox.max).toEqual([1, 1.25, 0.5]);
  });
});

// ============================================================================
// 2. VIEW 1 `MACRO` SCENE TESTS (`macroScene.ts`)
// ============================================================================

describe('2. View 1 `Macro` Scene Tests (macroScene.ts)', () => {
  it('builds cleanly across 3B (26L) & 8B (34L), all 5 modes (A/A_prime/B/C/D), Paper-Optimal vs HF-Eager, and openingBeatMorph (0.0/0.5/1.0)', () => {
    const scales: readonly SigmaModelScale[] = ['3b', '8b'];
    const modes: readonly SigmaMode[] = ['A', 'A_prime', 'B', 'C', 'D'];

    // Full scale x mode matrix under Paper-Optimal
    for (const scale of scales) {
      const expectedLayers = scale === '3b' ? 26 : 34;
      for (const mode of modes) {
        const session = makeSession({ scale, mode, prefill: true });
        const kvBefore = snapshotKvBits(session.getActiveBranch().kvCache);

        const scene = buildSigmaMacroScene(session, {
          openingBeatMorph: 1.0,
          showXRayPrecisionTint: mode === 'D',
        });

        assertSigmaSceneHealthy(scene, `macro:${scale}:${mode}:paper`);
        assertZeroForbiddenStringsDeep(scene, `macro:${scale}:${mode}:paper`);
        assertKvBitIdentical(
          session.getActiveBranch().kvCache,
          kvBefore,
          `macro:${scale}:${mode} read-only KV`,
        );

        expect(scene.viewId).toBe('macro');
        expect(scene.viewData.kind).toBe('macro');
        const vd = scene.viewData as MacroViewTelemetry;
        expect(vd.scale).toBe(scale);
        expect(vd.mode).toBe(mode);
        expect(vd.numLayers).toBe(expectedLayers);
        expect(vd.adaLnLayers).toBe(0);
        expect(vd.perLayerResidualNorms).toHaveLength(expectedLayers);
        expect(vd.pruneLayerNL).toBe(true);
      }
    }

    // Paper-Optimal vs HF-Eager across both 3B & 8B
    for (const scale of scales) {
      const paperSession = makeSession({ scale, mode: 'A', hfEager: false, prefill: true });
      const eagerSession = makeSession({ scale, mode: 'A', hfEager: true, prefill: true });
      const paperScene = buildSigmaMacroScene(paperSession);
      const eagerScene = buildSigmaMacroScene(eagerSession);

      assertSigmaSceneHealthy(paperScene, `macro:${scale}:paper-opt`);
      assertSigmaSceneHealthy(eagerScene, `macro:${scale}:hf-eager`);
      assertZeroForbiddenStringsDeep(eagerScene, `macro:${scale}:hf-eager`);

      const pvd = paperScene.viewData as MacroViewTelemetry;
      const evd = eagerScene.viewData as MacroViewTelemetry;
      expect(pvd.pruneLayerNL).toBe(true);
      expect(evd.pruneLayerNL).toBe(false);
      // HF Eager renders Ops 4..10 as solid amber ribs instead of translucent ghosted slate
      expect(eagerScene.solidCount).toBeGreaterThan(paperScene.solidCount);
    }

    // A-76 openingBeatMorph sweep (0.0, 0.5, 1.0)
    const morphSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    for (const morph of [0.0, 0.5, 1.0]) {
      const scene = buildSigmaMacroScene(morphSession, { openingBeatMorph: morph });
      assertSigmaSceneHealthy(scene, `macro:morph=${morph}`);
      assertZeroForbiddenStringsDeep(scene, `macro:morph=${morph}`);
      const vd = scene.viewData as MacroViewTelemetry;
      expect(vd.openingBeatMorph).toBeCloseTo(morph, 6);
      if (morph === 0.0) {
        expect(vd.showFeedbackLoops).toBe(false);
        expect(vd.showUQuarantineLane).toBe(false);
      } else {
        expect(vd.showFeedbackLoops).toBe(true);
      }
    }

    // Camera back-to-front translucent resort callback works cleanly across opposite viewpoints
    const sampleMacro = buildSigmaMacroScene(morphSession, { openingBeatMorph: 1.0 });
    expect(sampleMacro.sortTranslucentForCamera).toBeDefined();
    const sortedFront = sampleMacro.sortTranslucentForCamera!([0, 8, 25]);
    const sortedBack = sampleMacro.sortTranslucentForCamera!([0, 8, -25]);
    expect(sortedFront.indices.length).toBe(sampleMacro.flatFlowIndices.length);
    expect(sortedBack.indices.length).toBe(sampleMacro.flatFlowIndices.length);
    expect(Array.from(sortedFront.indices)).not.toEqual(Array.from(sortedBack.indices));
  });

  it('proves live Layer-N_L zero-out ablation reports exact 0.000000 delta at N_L vs strictly > 0 corruption delta at N_L - 1', () => {
    for (const scale of ['3b', '8b'] as const) {
      const nL = scale === '3b' ? 26 : 34;
      const expectedDeadFrac = scale === '3b' ? 35 / 37 : 25 / 26;
      const session = makeSession({ scale, mode: 'A', prefill: true });

      const sceneNL = buildSigmaMacroScene(session, { ablateLayerIndex: nL });
      const sceneNLMinus1 = buildSigmaMacroScene(session, { ablateLayerIndex: nL - 1 });

      assertSigmaSceneHealthy(sceneNL, `macro:${scale}:ablate-NL`);
      assertSigmaSceneHealthy(sceneNLMinus1, `macro:${scale}:ablate-NL-1`);

      const vdNL = sceneNL.viewData as MacroViewTelemetry;
      const vdPrev = sceneNLMinus1.viewData as MacroViewTelemetry;

      // Exact 0.000000 lossless pruning at final physical Layer N_L
      expect(vdNL.ablation.ablatedLayerIndex).toBe(nL);
      expect(vdNL.ablation.isLosslessLayerNL).toBe(true);
      expect(vdNL.ablation.maxOutputDelta).toBe(0.0);
      expect(vdNL.ablation.maxKvDelta).toBe(0.0);
      expect(vdNL.ablation.deadDenseFraction).toBeCloseTo(expectedDeadFrac, 12);
      expect(vdNL.ablation.statusLabel).toContain('0.000000');

      // Strictly > 0 corruption delta at premature penultimate Layer N_L - 1
      expect(vdPrev.ablation.ablatedLayerIndex).toBe(nL - 1);
      expect(vdPrev.ablation.isLosslessLayerNL).toBe(false);
      expect(vdPrev.ablation.maxOutputDelta).toBeGreaterThan(0);
      expect(vdPrev.ablation.maxKvDelta).toBeGreaterThan(0);
      expect(vdPrev.ablation.statusLabel).toContain('CORRUPTED');
    }
  });

  it('shows detachable violet U quarantine lane for CFG w > 1 and hides it for unguided w = 1 and Mode B', () => {
    // 1. CFG w = 2.0 (> 1) under Mode A Paper-Optimal -> violet U lane PRESENT
    const cfgSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    cfgSession.stepModeA({ numSteps: 2, guidanceScale: 2.0, sampler: 'U2_ddim' });
    const cfgScene = buildSigmaMacroScene(cfgSession, { openingBeatMorph: 1.0 });
    assertSigmaSceneHealthy(cfgScene, 'macro:cfg-w2');
    const cfgVd = cfgScene.viewData as MacroViewTelemetry;
    expect(cfgVd.showUQuarantineLane).toBe(true);
    expect(cfgScene.pickMetaByPartId[SIGMA_MACRO_PART_IDS.uQuarantineLane]).toBeDefined();
    expect(cfgScene.pickMetaByPartId[SIGMA_MACRO_PART_IDS.uQuarantineLane]!.role).toBe(
      'u_quarantine_lane',
    );
    expect(cfgScene.pickMetaByPartId[SIGMA_MACRO_PART_IDS.uQuarantineLane]!.streamBranch).toBe('U');
    expect(cfgScene.landmarks.some((l) => l.id === 'lm_macro_u_quarantine')).toBe(true);

    // 2. Unguided w = 1.0 under Mode A -> violet U lane DISAPPEARS
    const unguidedSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    unguidedSession.stepModeA({ numSteps: 2, guidanceScale: 1.0, sampler: 'U2_ddim' });
    const unguidedScene = buildSigmaMacroScene(unguidedSession, { openingBeatMorph: 1.0 });
    assertSigmaSceneHealthy(unguidedScene, 'macro:unguided-w1');
    const unguidedVd = unguidedScene.viewData as MacroViewTelemetry;
    expect(unguidedVd.showUQuarantineLane).toBe(false);
    expect(unguidedScene.pickMetaByPartId[SIGMA_MACRO_PART_IDS.uQuarantineLane]).toBeUndefined();
    expect(unguidedScene.landmarks.some((l) => l.id === 'lm_macro_u_quarantine')).toBe(false);

    // 3. Mode B (causal AR) -> violet U lane AND continuous feedback loops DISAPPEAR
    const modeBSession = makeSession({ scale: '3b', mode: 'B', prefill: true });
    modeBSession.stepModeB();
    const modeBScene = buildSigmaMacroScene(modeBSession, { openingBeatMorph: 1.0 });
    assertSigmaSceneHealthy(modeBScene, 'macro:modeB');
    const modeBVd = modeBScene.viewData as MacroViewTelemetry;
    expect(modeBVd.showUQuarantineLane).toBe(false);
    expect(modeBVd.showFeedbackLoops).toBe(false);
    expect(modeBScene.pickMetaByPartId[SIGMA_MACRO_PART_IDS.uQuarantineLane]).toBeUndefined();
  });

  it('morphs 3B <-> 8B layer count (26 -> 34) & residual width while keeping d_q/d_kv caliper strictly locked', () => {
    const s3b = makeSession({ scale: '3b', mode: 'A', prefill: true });
    const s8b = makeSession({ scale: '8b', mode: 'A', prefill: true });
    const scene3b = buildSigmaMacroScene(s3b);
    const scene8b = buildSigmaMacroScene(s8b);

    const vd3b = scene3b.viewData as MacroViewTelemetry;
    const vd8b = scene8b.viewData as MacroViewTelemetry;

    // Layer count & residual width morph
    expect(vd3b.numLayers).toBe(26);
    expect(vd8b.numLayers).toBe(34);
    expect(vd3b.hiddenSizeMini).toBe(24);
    expect(vd8b.hiddenSizeMini).toBe(32);
    expect(vd3b.hiddenSizeProd).toBe(3072);
    expect(vd8b.hiddenSizeProd).toBe(4096);
    expect(vd3b.adaLnLayers).toBe(0);
    expect(vd8b.adaLnLayers).toBe(0);

    // GQA Q/KV dimensions remain strictly locked across 3B <-> 8B
    expect(vd3b.qProjDimProd).toBe(4096);
    expect(vd8b.qProjDimProd).toBe(4096);
    expect(vd3b.kvProjDimProd).toBe(1024);
    expect(vd8b.kvProjDimProd).toBe(1024);
    expect(vd3b.qProjDimMini).toBe(32);
    expect(vd8b.qProjDimMini).toBe(32);
    expect(vd3b.kvProjDimMini).toBe(8);
    expect(vd8b.kvProjDimMini).toBe(8);

    // Physical 3D caliper spans verify residual width & depth grow while d_q/d_kv caliper stays identical!
    const calD3 = scene3b.calipers.find((c) => c.id === 'cal_macro_hidden_d')!;
    const calD8 = scene8b.calipers.find((c) => c.id === 'cal_macro_hidden_d')!;
    const calDq3 = scene3b.calipers.find((c) => c.id === 'cal_macro_fixed_dq')!;
    const calDq8 = scene8b.calipers.find((c) => c.id === 'cal_macro_fixed_dq')!;
    const calDepth3 = scene3b.calipers.find((c) => c.id === 'cal_macro_spine_depth')!;
    const calDepth8 = scene8b.calipers.find((c) => c.id === 'cal_macro_spine_depth')!;

    expect(calD3).toBeDefined();
    expect(calD8).toBeDefined();
    expect(calDq3).toBeDefined();
    expect(calDq8).toBeDefined();
    expect(calDepth3).toBeDefined();
    expect(calDepth8).toBeDefined();

    const spanX = (c: { aWorld: Vec3; bWorld: Vec3 }): number => Math.abs(c.bWorld[0] - c.aWorld[0]);
    const spanY = (c: { aWorld: Vec3; bWorld: Vec3 }): number => Math.abs(c.bWorld[1] - c.aWorld[1]);

    // Residual d widens (3.15 -> 4.20) & spine height grows (26L -> 34L)
    expect(spanX(calD8)).toBeGreaterThan(spanX(calD3));
    expect(spanY(calDepth8)).toBeGreaterThan(spanY(calDepth3));
    // Fixed d_q / d_kv caliper span & label are 100% locked across 3B <-> 8B!
    expect(spanX(calDq8)).toBeCloseTo(spanX(calDq3), 6);
    expect(calDq3.label).toBe(calDq8.label);
    expect(calDq3.label).toContain('4,096 FIXED');
    expect(calDq3.label).toContain('1,024');

    // Dual-denominator <1% Aux strip disclosure present on both scales
    expect(vd3b.auxStrip.prodAuxWholePct).toBeLessThan(0.1);
    expect(vd8b.auxStrip.prodAuxWholePct).toBeLessThan(0.1);
    expect(vd3b.auxStrip.prodDiffusionHeadWholePct).toBeGreaterThan(5.0);
    expect(vd8b.auxStrip.prodDiffusionHeadWholePct).toBeGreaterThan(5.0);
  });
});

// ============================================================================
// 3. VIEW 2 `REPRESENTATION` SCENE TESTS (`representationScene.ts`)
// ============================================================================

describe('3. View 2 `Representation` Scene Tests & §12 Scientific Invariants (representationScene.ts)', () => {
  it('builds cleanly across all 3 stages, Op-LogitPost ON/OFF, MAP Bypass ON/OFF, A-11 ON/OFF, basisMode, A-06 drag, A-68 regs, and <= 256 KiB combined V1+V2 atlas', () => {
    const stages: readonly SigmaRepresentationStage[] = ['readout', 'unfold', 'geometry'];
    const basisModes: readonly SigmaBasisMode[] = ['trajectory', 'steering', 'vocab_svd'];
    const regKinds: readonly SigmaA68RegKind[] = ['zero_reg', 'susreg', 'ms_susreg'];

    // Live Mode A populated session (so `lastModeATrace` is exercised)
    const liveSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    liveSession.stepModeA({ numSteps: 3, guidanceScale: 2.0, sampler: 'U2_ddim' });
    const kvSnap = snapshotKvBits(liveSession.getActiveBranch().kvCache);

    // Combined View 1 + View 2 atlas ceiling <= 256 KiB (`262,144 B`)
    const macro3b = buildSigmaMacroScene(liveSession);
    for (const stage of stages) {
      const scene = buildSigmaRepresentationScene(liveSession, { stage });
      assertSigmaSceneHealthy(scene, `repr:3b:live:${stage}`);
      assertZeroForbiddenStringsDeep(scene, `repr:3b:live:${stage}`);
      expect(
        macro3b.atlas.data.byteLength + scene.atlas.data.byteLength,
        `Combined V1+V2 atlas (${stage}) <= 256 KiB`,
      ).toBeLessThanOrEqual(COMBINED_V12_BUDGET);

      const vd = scene.viewData as RepresentationViewTelemetry;
      expect(vd.kind).toBe('representation');
      expect(vd.stage).toBe(stage);
      if (stage === 'readout') {
        expect(vd.unfoldT).toBe(0.0);
        expect(scene.pickMetaByPartId['repr_plinth_a_hidden']).toBeDefined();
        expect(scene.pickMetaByPartId['repr_terminal_map_shutter']).toBeDefined();
        expect(scene.pickMetaByPartId['repr_sphere_ec']).toBeUndefined();
      } else if (stage === 'unfold') {
        expect(vd.unfoldT).toBe(SIGMA_REPR_DEFAULT_UNFOLD_T);
        expect(scene.pickMetaByPartId['repr_unfold_ec_strip']).toBeDefined();
        expect(scene.pickMetaByPartId['repr_unfold_q3_matrix']).toBeDefined();
        expect(scene.pickMetaByPartId['repr_plinth_a_hidden']).toBeUndefined();
      } else {
        expect(vd.unfoldT).toBe(1.0);
        expect(scene.pickMetaByPartId['repr_sphere_ec']).toBeDefined();
        expect(scene.pickMetaByPartId['repr_sphere_zt']).toBeDefined();
        expect(scene.pickMetaByPartId['repr_plinth_a_hidden']).toBeUndefined();
      }
    }

    // 8B fresh session (fallback snapshot path without `lastModeATrace`) + combined V1+V2 atlas check
    const fresh8b = makeSession({ scale: '8b', mode: 'A', prefill: true });
    const macro8b = buildSigmaMacroScene(fresh8b);
    for (const stage of stages) {
      const scene = buildSigmaRepresentationScene(fresh8b, { stage });
      assertSigmaSceneHealthy(scene, `repr:8b:fresh:${stage}`);
      assertZeroForbiddenStringsDeep(scene, `repr:8b:fresh:${stage}`);
      expect(macro8b.atlas.data.byteLength + scene.atlas.data.byteLength).toBeLessThanOrEqual(
        COMBINED_V12_BUDGET,
      );
    }

    // Op-LogitPost ON vs OFF & HF-Eager MAP Shutter
    const priorOnSession = makeSession({
      scale: '3b',
      mode: 'A',
      disableOutputPrior: false,
      prefill: true,
    });
    const priorOffSession = makeSession({
      scale: '3b',
      mode: 'A',
      disableOutputPrior: true,
      prefill: true,
    });
    const eagerSession = makeSession({ scale: '3b', mode: 'A', hfEager: true, prefill: true });

    const scenePriorOn = buildSigmaRepresentationScene(priorOnSession, { stage: 'readout' });
    const scenePriorOff = buildSigmaRepresentationScene(priorOffSession, { stage: 'readout' });
    const sceneEager = buildSigmaRepresentationScene(eagerSession, { stage: 'readout' });

    assertSigmaSceneHealthy(scenePriorOn, 'repr:prior-on');
    assertSigmaSceneHealthy(scenePriorOff, 'repr:prior-off');
    assertSigmaSceneHealthy(sceneEager, 'repr:hf-eager');

    const vdOn = scenePriorOn.viewData as RepresentationViewTelemetry;
    const vdOff = scenePriorOff.viewData as RepresentationViewTelemetry;
    const vdEager = sceneEager.viewData as RepresentationViewTelemetry;
    expect(vdOn.outputPriorEnabled).toBe(true);
    expect(vdOn.priorLogitNorm).toBeGreaterThan(0);
    expect(vdOn.terminalMapBypassed).toBe(true);
    expect(vdOff.outputPriorEnabled).toBe(false);
    expect(vdOff.priorLogitNorm).toBe(0);
    expect(vdEager.terminalMapBypassed).toBe(false);
    expect(scenePriorOn.pickMetaByPartId['repr_terminal_map_shutter']!.title).toContain(
      'Paper-Optimal MAP Bypass',
    );
    expect(sceneEager.pickMetaByPartId['repr_terminal_map_shutter']!.title).toContain('HF Eager');

    // A-11 Proof ON vs OFF
    const sceneA11Off = buildSigmaRepresentationScene(liveSession, {
      stage: 'readout',
      showA11Proof: false,
    });
    const sceneA11On = buildSigmaRepresentationScene(liveSession, {
      stage: 'readout',
      showA11Proof: true,
      a11ScaleC: 3.5,
    });
    assertSigmaSceneHealthy(sceneA11Off, 'repr:a11-off');
    assertSigmaSceneHealthy(sceneA11On, 'repr:a11-on');
    expect(sceneA11Off.pickMetaByPartId['repr_a11_scaling_proof']).toBeUndefined();
    expect(sceneA11On.pickMetaByPartId['repr_a11_scaling_proof']).toBeDefined();
    expect(sceneA11On.landmarks.some((l) => l.id === 'repr_lm_a11')).toBe(true);

    // All 3 basisMode options produce strictly orthonormal FP64 Q_3 bases
    for (const basisMode of basisModes) {
      const scene = buildSigmaRepresentationScene(liveSession, { stage: 'unfold', basisMode });
      assertSigmaSceneHealthy(scene, `repr:basis:${basisMode}`);
      const vd = scene.viewData as RepresentationViewTelemetry;
      expect(vd.basis.mode).toBe(basisMode);
      const axes = [vd.basis.q1, vd.basis.q2, vd.basis.q3];
      for (let i = 0; i < 3; i += 1) {
        for (let j = 0; j < 3; j += 1) {
          let dot = 0;
          for (let k = 0; k < 16; k += 1) {
            dot += axes[i]![k]! * axes[j]![k]!;
          }
          expect(dot, `Q_3 <q${i + 1}, q${j + 1}> (${basisMode})`).toBeCloseTo(i === j ? 1 : 0, 10);
        }
      }
    }

    // All 3 A-68 regularizers + non-zero A-06 dragDeltaZ
    const deltaZ = new Float64Array(16);
    for (let j = 0; j < 16; j += 1) {
      deltaZ[j] = (j % 2 === 0 ? 1 : -1) * (0.28 + 0.03 * j);
    }
    for (const a68RegKind of regKinds) {
      const scene = buildSigmaRepresentationScene(liveSession, {
        stage: 'geometry',
        a68RegKind,
        a68Steps: 10,
        dragDeltaZ: deltaZ,
      });
      assertSigmaSceneHealthy(scene, `repr:geom:${a68RegKind}:drag`);
      assertZeroForbiddenStringsDeep(scene, `repr:geom:${a68RegKind}:drag`);
    }

    // Read-only invariant: session KV slab is bit-for-bit untouched across all builds
    assertKvBitIdentical(liveSession.getActiveBranch().kvCache, kvSnap, 'repr read-only KV');
  });

  it('enforces honest interior B^3 anchors (zero radial S^2 re-norm, <= 1, at least one < 0.99, topKFocus <= 12)', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 3, guidanceScale: 2.0, sampler: 'U2_ddim' });
    const weights = session.getWeightsForScale('3b');

    // Even when requesting topKFocus = 48, View 2 clamps strictly to <= 12!
    const scene = buildSigmaRepresentationScene(session, {
      stage: 'geometry',
      basisMode: 'trajectory',
      topKFocus: 48,
    });
    assertSigmaSceneHealthy(scene, 'repr:honest-b3');
    const vd = scene.viewData as RepresentationViewTelemetry;

    expect(vd.zeroRadialS2Renorm).toBe(true);
    expect(vd.topKFocus).toBeLessThanOrEqual(12);
    expect(vd.projectedAnchors.length).toBeGreaterThan(0);
    expect(vd.projectedAnchors.length).toBeLessThanOrEqual(12);

    let strictlyInteriorCount = 0;
    for (const anchor of vd.projectedAnchors) {
      // Underlying 16D anchor lies on unit sphere S^15
      expect(Math.abs(anchor.exact16dNorm - 1.0)).toBeLessThan(1e-5);
      // Linearly projected 3D anchor lies inside closed unit ball B^3
      const computedNorm3D = Math.hypot(
        anchor.projected3D[0],
        anchor.projected3D[1],
        anchor.projected3D[2],
      );
      expect(anchor.projected3dNorm).toBeCloseTo(computedNorm3D, 12);
      expect(anchor.projected3dNorm).toBeLessThanOrEqual(1.0 + 1e-6);

      // Independently confirm exact linear projection Q_3^T E_tilde_v (ZERO radial rescaling!)
      const tokId = anchor.tokenId!;
      const row16 = Float64Array.from(weights.eTilde.subarray(tokId * 16, (tokId + 1) * 16));
      const linearRef = projectTo3D(row16, vd.basis);
      expect(anchor.projected3D[0]).toBeCloseTo(linearRef[0], 11);
      expect(anchor.projected3D[1]).toBeCloseTo(linearRef[1], 11);
      expect(anchor.projected3D[2]).toBeCloseTo(linearRef[2], 11);

      if (anchor.projected3dNorm < 0.99) {
        strictlyInteriorCount += 1;
      }
    }

    // Proves ZERO radial S^2 re-normalization occurred!
    expect(strictlyInteriorCount).toBeGreaterThanOrEqual(1);

    // Unnormalized convex-hull expectation e_c also stays inside B^16 and B^3
    expect(vd.expectedEmbed16dNorm).toBeLessThanOrEqual(1.0 + 1e-6);
    expect(vd.projectedEc.projected3dNorm).toBeLessThanOrEqual(vd.expectedEmbed16dNorm + 1e-6);
  });

  it('computes live dynamic per-vector rho_3(x) in [0, 1] (NOT hardcoded 1 - 0.8125) and uses RMS projected radius labels', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 3, guidanceScale: 2.0, sampler: 'U2_ddim' });

    const sceneTraj = buildSigmaRepresentationScene(session, {
      stage: 'geometry',
      basisMode: 'trajectory',
    });
    const sceneSvd = buildSigmaRepresentationScene(session, {
      stage: 'geometry',
      basisMode: 'vocab_svd',
    });
    const sceneUnfold = buildSigmaRepresentationScene(session, {
      stage: 'unfold',
      basisMode: 'trajectory',
    });
    const sceneReadout = buildSigmaRepresentationScene(session, {
      stage: 'readout',
      basisMode: 'trajectory',
    });

    const vdTraj = sceneTraj.viewData as RepresentationViewTelemetry;
    const vdSvd = sceneSvd.viewData as RepresentationViewTelemetry;

    // Isotropic reference is exact 3 / 16 = 0.1875 (= 1 - 0.8125)
    expect(vdTraj.isotropicRho3Ref).toBeCloseTo(ISOTROPIC_RHO3_REF, 12);
    expect(vdTraj.isotropicRho3Ref).toBeCloseTo(3 / 16, 12);

    // Live rho_3(x) in [0, 1] matches exact ||Q_3^T x||^2 / ||x||^2 for e_c, z_t, and every anchor
    for (const vd of [vdTraj, vdSvd]) {
      expect(vd.ecRetainedEnergyRho3).toBeGreaterThanOrEqual(0);
      expect(vd.ecRetainedEnergyRho3).toBeLessThanOrEqual(1 + 1e-12);
      expect(vd.ztRetainedEnergyRho3).toBeGreaterThanOrEqual(0);
      expect(vd.ztRetainedEnergyRho3).toBeLessThanOrEqual(1 + 1e-12);

      const expectedEcRho =
        (vd.projectedEc.projected3dNorm * vd.projectedEc.projected3dNorm) /
        (vd.projectedEc.exact16dNorm * vd.projectedEc.exact16dNorm);
      const expectedZtRho =
        (vd.projectedZt.projected3dNorm * vd.projectedZt.projected3dNorm) /
        (vd.projectedZt.exact16dNorm * vd.projectedZt.exact16dNorm);
      expect(vd.ecRetainedEnergyRho3).toBeCloseTo(expectedEcRho, 10);
      expect(vd.ztRetainedEnergyRho3).toBeCloseTo(expectedZtRho, 10);

      for (const a of vd.projectedAnchors) {
        expect(a.retainedEnergyRho3).toBeGreaterThanOrEqual(0);
        expect(a.retainedEnergyRho3).toBeLessThanOrEqual(1 + 1e-12);
        const expectedAnchorRho =
          (a.projected3dNorm * a.projected3dNorm) / (a.exact16dNorm * a.exact16dNorm);
        expect(a.retainedEnergyRho3).toBeCloseTo(expectedAnchorRho, 10);
      }
    }

    const shells = sceneTraj.glass!.filter(item => item.kind === 'sphere').filter(item => item.radial);
    expect(shells).toHaveLength(2);
    expect(shells[0].center).toEqual(shells[1].center);
    expect(shells[1].radius / shells[0].radius).toBeCloseTo(vdTraj.projectedEc.exact16dNorm, 6);

    // Dynamic proof: trajectory basis aligns with e_c & z_t so rho_3(e_c) >> 0.1875 (NOT hardcoded 1 - 0.8125!)
    expect(Math.abs(vdTraj.ecRetainedEnergyRho3 - (1 - 0.8125))).toBeGreaterThan(0.15);
    expect(vdTraj.ecRetainedEnergyRho3).toBeGreaterThan(0.5);
    // Changing basisMode (trajectory -> vocab_svd) dynamically changes rho_3(e_c) & rho_3(z_t)
    expect(Math.abs(vdTraj.ecRetainedEnergyRho3 - vdSvd.ecRetainedEnergyRho3)).toBeGreaterThan(1e-3);
    // Independent check with computeRetainedEnergyRho3
    const trace = session.getActiveBranch().lastModeATrace!;
    const lastStep = trace.steps[trace.steps.length - 1]!;
    const z0 = Float64Array.from(lastStep.zT.subarray(0, 16));
    expect(vdTraj.ztRetainedEnergyRho3).toBeCloseTo(computeRetainedEnergyRho3(z0, vdTraj.basis), 10);

    // Labels use `RMS projected radius` (never `arithmetic expected radius`) across all stages
    expect(vdTraj.rmsProjectedRadiusLabel).toContain('RMS projected radius');
    expect(vdTraj.rmsProjectedRadiusLabel).toContain(RMS_PROJECTED_RADIUS_16D.toFixed(4));
    expect(sceneTraj.landmarks.some((l) => l.label.includes('RMS projected radius'))).toBe(true);
    expect(sceneTraj.calipers.some((c) => c.label.includes('RMS projected radius'))).toBe(true);

    for (const sc of [sceneReadout, sceneUnfold, sceneTraj, sceneSvd]) {
      const emitted: Array<{ path: string; text: string }> = [];
      collectAllStrings(sc.landmarks, 'landmarks', emitted);
      collectAllStrings(sc.calipers, 'calipers', emitted);
      collectAllStrings(sc.provenanceBadges, 'provenanceBadges', emitted);
      collectAllStrings(sc.summaryMetrics, 'summaryMetrics', emitted);
      collectAllStrings(sc.pickMetaByPartId, 'pickMetaByPartId', emitted);
      collectAllStrings(sc.viewData, 'viewData', emitted);
      for (const { path, text } of emitted) {
        expect(text, `Banned phrase in ${path}`).not.toMatch(/arithmetic\s+expected\s+radius/i);
      }
    }
  });

  it('verifies A-11 nonlinearity proof (curved locus <= 1 vs linear ray > 1), A-06 dual-path drag, and A-68 retraction <= 1e-6', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 3, guidanceScale: 2.0, sampler: 'U2_ddim' });

    // 1. A-11 Scaling-Homogeneity Nonlinearity Proof + A-12 Tail Closure
    const a11Scene = buildSigmaRepresentationScene(session, {
      stage: 'readout',
      showA11Proof: true,
      a11ScaleC: 4.5,
      progressiveK: 6,
    });
    assertSigmaSceneHealthy(a11Scene, 'repr:a11-proof');
    const a11Vd = a11Scene.viewData as RepresentationViewTelemetry;

    expect(a11Vd.a11Enabled).toBe(true);
    expect(a11Vd.a11Curve.length).toBeGreaterThanOrEqual(11);
    let maxLinearRayNorm = 0;
    let maxNonlinearNorm = 0;
    for (const pt of a11Vd.a11Curve) {
      expect(pt.nonlinearNorm, `A-11 nonlinear norm at c=${pt.scaleC} <= 1`).toBeLessThanOrEqual(
        1.0 + 1e-6,
      );
      if (pt.nonlinearNorm > maxNonlinearNorm) maxNonlinearNorm = pt.nonlinearNorm;
      if (pt.linearRayNorm > maxLinearRayNorm) maxLinearRayNorm = pt.linearRayNorm;
    }
    expect(maxNonlinearNorm).toBeLessThanOrEqual(1.0 + 1e-6);
    expect(maxLinearRayNorm).toBeGreaterThan(1.0);

    // A-12 exact residual tail closure
    expect(a11Vd.progressiveAccum.closureError).toBeLessThanOrEqual(1e-5);
    expect(a11Vd.progressiveAccum.tailProb).toBeGreaterThanOrEqual(0);
    expect(a11Vd.progressiveAccum.tailProb).toBeLessThanOrEqual(1);

    // 2. A-06 Dual-Path Drag Telemetry: updates BOTH Op-LogitPost delta AND Layer-0 delta
    const baseGeom = buildSigmaRepresentationScene(session, {
      stage: 'geometry',
      basisMode: 'trajectory',
    });
    const baseVd = baseGeom.viewData as RepresentationViewTelemetry;
    expect(baseVd.dragPreview).toBeNull();

    const dragDeltaZ = new Float64Array(16);
    for (let j = 0; j < 16; j += 1) {
      dragDeltaZ[j] = (j % 3 === 0 ? 0.55 : -0.32) * (1 + j * 0.04);
    }
    const dragGeom = buildSigmaRepresentationScene(session, {
      stage: 'geometry',
      basisMode: 'trajectory',
      lockedBasis: baseVd.basis,
      dragDeltaZ,
    });
    assertSigmaSceneHealthy(dragGeom, 'repr:a06-drag');
    const dragVd = dragGeom.viewData as RepresentationViewTelemetry;

    expect(dragVd.dragPreview).not.toBeNull();
    const dp = dragVd.dragPreview!;
    expect(dragVd.basis.locked).toBe(true);
    expect(dp.outputPriorEnabled).toBe(true);
    expect(dp.layer0DeltaNorm).toBeGreaterThan(0);
    expect(l2Norm(dp.layer0ResidualDelta)).toBeGreaterThan(0);
    const priorDeltaNorm = l2Norm(dp.logitPriorDelta);
    expect(priorDeltaNorm).toBeGreaterThan(0);
    expect(l2Norm(dp.previewExpectedEmbed)).toBeLessThanOrEqual(1.0 + 1e-6);
    expect(dragGeom.pickMetaByPartId['repr_drag_zt_ghost']).toBeDefined();
    expect(dragGeom.pickMetaByPartId['repr_drag_ec_ghost']).toBeDefined();

    // 3. A-68 Tangent-Projected Repulsion + Mandatory Unit-Sphere Retraction error <= 1e-6
    for (const regKind of ['zero_reg', 'susreg', 'ms_susreg'] as const) {
      const regScene = buildSigmaRepresentationScene(session, {
        stage: 'geometry',
        a68RegKind: regKind,
        a68Steps: 12,
      });
      assertSigmaSceneHealthy(regScene, `repr:a68:${regKind}`);
      const regVd = regScene.viewData as RepresentationViewTelemetry;
      expect(regVd.a68Summary).not.toBeNull();
      expect(regVd.a68Summary!.regKind).toBe(regKind);
      expect(regVd.a68Summary!.maxUnitNormError).toBeLessThanOrEqual(1e-6);
      expect(regVd.a68Summary!.effectiveRank).toBeGreaterThan(0);
      expect(regVd.a68Summary!.effectiveRank).toBeLessThanOrEqual(16 + 1e-6);
      expect(Number.isFinite(regVd.a68Summary!.minPairwiseDist)).toBe(true);
      expect(Number.isFinite(regVd.a68Summary!.meanPairwiseCosine)).toBe(true);
    }

    // 4. Visual Gate 1 landmark layout guards:
    //    - Stage 3 `geometry`: `Zone 3: e_c` aligns right while `RMS projected radius` anchors on left arc
    //    - Stage 2 `unfold`: `A-05 Morph` attaches directly to the mid-flight morphing coordinate cubes
    const lmEc = baseGeom.landmarks.find((l) => l.id === 'repr_lm_zone3_ec');
    const lmRms = baseGeom.landmarks.find((l) => l.id === 'repr_lm_rms_ring');
    expect(lmEc).toBeDefined();
    expect(lmRms).toBeDefined();
    expect(lmEc!.align).toBe('right');
    expect(lmRms!.align).toBe('left');
    expect(lmRms!.world[0]).toBeLessThan(0);

    const unfoldScene = buildSigmaRepresentationScene(session, {
      stage: 'unfold',
      unfoldT: 0.55,
      basisMode: 'trajectory',
    });
    assertSigmaSceneHealthy(unfoldScene, 'repr:unfold-morph-anchor');
    const lmMorph = unfoldScene.landmarks.find((l) => l.id === 'repr_lm_unfold_morph');
    expect(lmMorph).toBeDefined();
    expect(lmMorph!.world[1]).toBeGreaterThan(0.4);
    expect(lmMorph!.world[1]).toBeLessThan(2.45);
  });
});

// ============================================================================
// 4. REAL RAYCAST PICKING ROUND-TRIP (`pickMacroBay` -> `pickHitToSigmaCell`)
// ============================================================================

describe('4. Real 3D Raycast Picking Round-Trip (src/render/pick.ts -> pickHitToSigmaCell)', () => {
  it('picks Layer-0 weir, Layer-N_L cap, and Focus spine layer in View 1 Macro via real pickMacroBay rays', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 2, guidanceScale: 2.0, sampler: 'U2_ddim' });
    const scene = buildSigmaMacroScene(session, {
      focusLayerIndex: 13,
      ablateLayerIndex: 26,
      openingBeatMorph: 1.0,
    });

    const targets: ReadonlyArray<{
      readonly partId: string;
      readonly expectedRole: string;
      readonly expectedLayer: number | null;
      readonly row?: number;
      readonly col?: number;
      readonly expectMaskedCell?: boolean;
    }> = [
      {
        partId: SIGMA_MACRO_PART_IDS.layer0Weir,
        expectedRole: 'layer0_weir',
        expectedLayer: 0,
        row: 2,
        col: 5,
      },
      {
        partId: SIGMA_MACRO_PART_IDS.layerNLCap,
        expectedRole: 'layer_nl_cap',
        expectedLayer: 26,
        row: 0,
        col: 7, // Op 8 (SwiGLU) is pruned & masked on Row 0 -> popover formats `MASKED`, never `∞`!
        expectMaskedCell: true,
      },
      {
        partId: SIGMA_MACRO_PART_IDS.focusLayer,
        expectedRole: 'spine_layer',
        expectedLayer: 13,
        row: 3,
        col: 11,
      },
      {
        partId: SIGMA_MACRO_PART_IDS.layerNMinus1,
        expectedRole: 'spine_layer',
        expectedLayer: 25,
        row: 1,
        col: 4,
      },
      {
        partId: SIGMA_MACRO_PART_IDS.uQuarantineLane,
        expectedRole: 'u_quarantine_lane',
        expectedLayer: null,
      },
    ];

    for (const target of targets) {
      const box = scene.pickBoxes.find((pb) => pb.partId === target.partId);
      expect(box, `Macro PickBox '${target.partId}' must exist`).toBeDefined();

      const ray = makeRayAtPickBox(box!, {
        row: target.row,
        col: target.col,
        clearance: 0.22,
      });
      const hit = pickMacroBay(ray, scene.pickBoxes, []);
      expect(hit, `pickMacroBay must hit '${target.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(target.partId);
      expect(hit!.isFascia).toBe(false);

      const decoded = pickHitToSigmaCell(hit, scene);
      expect(decoded, `pickHitToSigmaCell must decode '${target.partId}'`).not.toBeNull();
      expect(decoded!.viewId).toBe('macro');
      expect(decoded!.role).toBe(target.expectedRole);
      expect(decoded!.partId).toBe(target.partId);
      expect(decoded!.layerIndex).toBe(target.expectedLayer);
      expect(findForbiddenSigmaString(decoded!.title)).toBeNull();
      expect(findForbiddenSigmaString(decoded!.summary)).toBeNull();

      if (target.row !== undefined && target.col !== undefined) {
        expect(decoded!.row).toBe(target.row);
        expect(decoded!.col).toBe(target.col);
        if (decoded!.popover !== undefined) {
          expect(findForbiddenSigmaString(decoded!.popover.valueText)).toBeNull();
          if (target.expectMaskedCell === true) {
            expect(decoded!.popover.valueText).toContain('MASKED');
          }
        }
      }
    }

    // Full perspective camera round-trip (`fitPerspectiveToBounds` -> `projectWorldToClientCss` -> `clientPointToRay` -> `pickMacroBay`)
    const capBox = scene.pickBoxes.find((pb) => pb.partId === SIGMA_MACRO_PART_IDS.layerNLCap)!;
    const metrics = makeViewportMetrics(0, 0, 1440, 900, 1, 0, 0);
    const pose = fitPerspectiveToBounds(scene.bounds, 0, 8, metrics.innerWidth, metrics.innerHeight);
    const camSnap = buildCameraSnapshot(pose, scene.bounds, metrics);
    const projected = projectWorldToClientCss(capBox.frame!.center, camSnap);
    expect(projected.visible).toBe(true);
    const screenRay = clientPointToRay(projected.x, projected.y, camSnap);
    const screenHit = pickMacroBay(screenRay, scene.pickBoxes, []);
    expect(screenHit).not.toBeNull();
    expect(screenHit!.partId).toBe(SIGMA_MACRO_PART_IDS.layerNLCap);
    const screenDecoded = pickHitToSigmaCell(screenHit, scene)!;
    expect(screenDecoded.role).toBe('layer_nl_cap');
    expect(screenDecoded.layerIndex).toBe(26);
  });

  it('picks targets across all 3 View 2 Representation stages (readout, unfold, geometry) via real pickMacroBay rays', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 2, guidanceScale: 2.0, sampler: 'U2_ddim' });

    // Stage 1: readout
    const readoutScene = buildSigmaRepresentationScene(session, {
      stage: 'readout',
      showA11Proof: true,
    });
    const readoutTargets: ReadonlyArray<{
      readonly partId: string;
      readonly role: string;
      readonly row?: number;
      readonly col?: number;
    }> = [
      { partId: 'repr_plinth_a_hidden', role: 'readout_head', row: 0, col: 7 },
      { partId: 'repr_plinth_b_logit_post', role: 'logit_post', row: 4, col: 9 },
      { partId: 'repr_terminal_map_shutter', role: 'map_shutter' },
      { partId: 'repr_plinth_d_ec_strip', role: 'sphere_ec', row: 0, col: 5 },
    ];
    for (const t of readoutTargets) {
      const box = readoutScene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `Readout PickBox '${t.partId}' must exist`).toBeDefined();
      const ray = makeRayAtPickBox(box!, { row: t.row, col: t.col, clearance: 0.2 });
      const hit = pickMacroBay(ray, readoutScene.pickBoxes, []);
      expect(hit, `Readout pickMacroBay must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);
      const decoded = pickHitToSigmaCell(hit, readoutScene)!;
      expect(decoded.viewId).toBe('representation');
      expect(decoded.role).toBe(t.role);
      expect(decoded.partId).toBe(t.partId);
      if (t.row !== undefined && t.col !== undefined) {
        expect(decoded.row).toBe(t.row);
        expect(decoded.col).toBe(t.col);
        expect(decoded.popover).toBeDefined();
        expect(findForbiddenSigmaString(decoded.popover!.valueText)).toBeNull();
      }
    }

    // Stage 2: unfold
    const unfoldScene = buildSigmaRepresentationScene(session, { stage: 'unfold' });
    const unfoldTargets: ReadonlyArray<{
      readonly partId: string;
      readonly role: string;
      readonly row?: number;
      readonly col?: number;
    }> = [
      { partId: 'repr_unfold_ec_strip', role: 'unfold_vector', row: 0, col: 3 },
      { partId: 'repr_unfold_zt_strip', role: 'unfold_vector', row: 0, col: 12 },
      { partId: 'repr_unfold_q3_matrix', role: 'unfold_vector', row: 1, col: 8 },
      { partId: 'repr_unfold_a04_strip', role: 'unfold_vector', row: 0, col: 6 },
    ];
    for (const t of unfoldTargets) {
      const box = unfoldScene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `Unfold PickBox '${t.partId}' must exist`).toBeDefined();
      const ray = makeRayAtPickBox(box!, { row: t.row, col: t.col, clearance: 0.2 });
      const hit = pickMacroBay(ray, unfoldScene.pickBoxes, []);
      expect(hit, `Unfold pickMacroBay must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);
      const decoded = pickHitToSigmaCell(hit, unfoldScene)!;
      expect(decoded.viewId).toBe('representation');
      expect(decoded.role).toBe(t.role);
      expect(decoded.row).toBe(t.row);
      expect(decoded.col).toBe(t.col);
    }

    // Stage 3: geometry
    const geomScene = buildSigmaRepresentationScene(session, {
      stage: 'geometry',
      a68RegKind: 'ms_susreg',
    });
    // Test unobstructed A-04 rail against full scene.pickBoxes, plus tight local clearance for 3D sphere markers
    const a04Box = geomScene.pickBoxes.find((pb) => pb.partId === 'repr_a04_norm_strip')!;
    expect(a04Box).toBeDefined();
    const a04Hit = pickMacroBay(
      makeRayAtPickBox(a04Box, { row: 1, col: 10, clearance: 0.25 }),
      geomScene.pickBoxes,
      [],
    );
    expect(a04Hit).not.toBeNull();
    expect(a04Hit!.partId).toBe('repr_a04_norm_strip');
    const a04Decoded = pickHitToSigmaCell(a04Hit, geomScene)!;
    expect(a04Decoded.viewId).toBe('representation');
    expect(a04Decoded.role).toBe('unfold_vector');
    expect(a04Decoded.row).toBe(1);
    expect(a04Decoded.col).toBe(10);

    const sphereTargets: ReadonlyArray<{ readonly partId: string; readonly role: string }> = [
      { partId: 'repr_sphere_ec', role: 'sphere_ec' },
      { partId: 'repr_sphere_zt', role: 'sphere_zt' },
      { partId: 'repr_sphere_anchor_0', role: 'sphere_anchor' },
      { partId: 'repr_a68_repulsion_0', role: 'repulsion_arrow' },
    ];
    const probeDirs: readonly Vec3[] = [
      [0, 0, 1],
      [0, 0, -1],
      [1, 0, 0],
      [-1, 0, 0],
      [0, 1, 0],
      [0, -1, 0],
    ];
    for (const t of sphereTargets) {
      const box = geomScene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `Geometry PickBox '${t.partId}' must exist`).toBeDefined();
      const cx = 0.5 * (box!.min[0] + box!.max[0]);
      const cy = 0.5 * (box!.min[1] + box!.max[1]);
      const cz = 0.5 * (box!.min[2] + box!.max[2]);
      const halfExt: Vec3 = [
        0.5 * (box!.max[0] - box!.min[0]),
        0.5 * (box!.max[1] - box!.min[1]),
        0.5 * (box!.max[2] - box!.min[2]),
      ];

      // Fire real 3D rays against the FULL geomScene.pickBoxes array from an unobstructed face normal
      let hit = null;
      for (const dir of probeDirs) {
        const clearance = 0.02;
        const origin: Vec3 = [
          cx + dir[0] * (halfExt[0] + clearance),
          cy + dir[1] * (halfExt[1] + clearance),
          cz + dir[2] * (halfExt[2] + clearance),
        ];
        const candidate = pickMacroBay(
          { origin, direction: [-dir[0], -dir[1], -dir[2]] },
          geomScene.pickBoxes,
          [],
        );
        if (candidate !== null && candidate.partId === t.partId) {
          hit = candidate;
          break;
        }
      }
      expect(hit, `Geometry pickMacroBay (full pickBoxes) must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);
      const decoded = pickHitToSigmaCell(hit, geomScene)!;
      expect(decoded.viewId).toBe('representation');
      expect(decoded.role).toBe(t.role);
      expect(decoded.partId).toBe(t.partId);
      expect(findForbiddenSigmaString(decoded.title)).toBeNull();
      expect(findForbiddenSigmaString(decoded.summary)).toBeNull();
    }

    // Verify untouched `src/render/pick.ts` still enforces `kvHeadIndex?: 0 | 1` with zero Sigma edits
    const pickSrc = readFileSync(resolve(process.cwd(), 'src/render/pick.ts'), 'utf-8');
    expect(pickSrc).toContain('readonly kvHeadIndex?: 0 | 1;');
    expect(pickSrc).not.toMatch(/sigma/i);
  });
});

// ============================================================================
// 5. CLEAN-ROOM ISOLATION & CLEAN UI STRINGS CHECK
// ============================================================================

describe('5. Clean-Room Isolation & Clean UI Strings Audit (src/sigma/scene/*.ts)', () => {
  it('enforces allowed-imports whitelist, zero sibling/UI/sheetInspector imports, zero DOM/WebGL/Node built-ins, and zero Math.random()', () => {
    const sceneDir = resolve(process.cwd(), 'src/sigma/scene');
    const files = readdirSync(sceneDir)
      .filter((f) => f.endsWith('.ts'))
      .sort();
    expect(files).toEqual(
      expect.arrayContaining(['types.ts', 'provenance.ts', 'macroScene.ts', 'representationScene.ts']),
    );

    const allowedSpecifierPatterns: readonly RegExp[] = [
      /^\.\.\/\.\.\/render\/[A-Za-z0-9_-]+$/,
      /^\.\.\/\.\.\/scene\/atlasPacker$/,
      /^\.\.\/\.\.\/shared\/(?:overlayLayout|format)$/,
      /^\.\.?\/[A-Za-z0-9_/-]+$/,
    ];

    const forbiddenSpecifierPatterns: readonly RegExp[] = [
      /(?:^|\/)(?:twotower|diffusion|uni|dory)(?:\/|$)/,
      /sheetInspector/,
      /^\.\.\/\.\.\/ui\//,
      /^\.\.\/\.\.\/model\//,
      /^\.\.\/\.\.\/math\//,
      /^\.\.\/\.\.\/story\//,
      /^\.\.\/\.\.\/main$/,
      /^node:/,
      /^(?:fs|path|url|crypto|os|process|child_process|worker_threads)$/,
    ];

    const forbiddenRuntimePatterns: ReadonlyArray<readonly [string, RegExp]> = [
      ['Math.random()', /\bMath\.random\s*\(/],
      ['document DOM access', /\bdocument\s*\./],
      ['window global access', /\bwindow\s*\./],
      ['WebGL2RenderingContext', /\bWebGL2RenderingContext\b/],
      ['globalThis.document', /\bglobalThis\.document\b/],
      ['process.env / process.cwd', /\bprocess\.(?:env|cwd|argv|exit)\b/],
      ['dynamic import()', /\bimport\s*\(/],
      ['require()', /\brequire\s*\(/],
    ];

    for (const file of files) {
      const fullPath = resolve(sceneDir, file);
      const rawSrc = readFileSync(fullPath, 'utf-8');
      const codeOnly = stripTypeScriptComments(rawSrc);

      // Extract all static import/export `from '...'` specifiers
      const specRegex = /\b(?:import|export)\b[\s\S]*?\bfrom\s+['"]([^'"]+)['"]/g;
      let match: RegExpExecArray | null = specRegex.exec(codeOnly);
      while (match !== null) {
        const spec = match[1]!;
        for (const badRe of forbiddenSpecifierPatterns) {
          expect(spec, `Forbidden import '${spec}' in src/sigma/scene/${file}`).not.toMatch(badRe);
        }
        const isAllowed = allowedSpecifierPatterns.some((okRe) => okRe.test(spec));
        expect(isAllowed, `Import '${spec}' in src/sigma/scene/${file} outside allowed whitelist`).toBe(
          true,
        );
        // Must omit `.js` extension in relative TS imports
        expect(spec, `Relative TS import '${spec}' in ${file} must omit .js`).not.toMatch(/\.js$/);
        match = specRegex.exec(codeOnly);
      }

      // Check zero DOM, WebGL2 execution, Node built-ins, or Math.random() in executable code
      for (const [label, pattern] of forbiddenRuntimePatterns) {
        expect(codeOnly, `Forbidden ${label} in src/sigma/scene/${file}`).not.toMatch(pattern);
      }
    }
  });

  it('guarantees zero forbidden UI strings (Infinity / ∞ / NaN / undefined) across edge-case View 1 & View 2 scenes', () => {
    // Exercise extreme configurations: HF-Eager + premature ablation + Op-LogitPost OFF + A-11 ON + A-06 drag + A-68 zero_reg
    const edgeSession = makeSession({
      scale: '8b',
      mode: 'A',
      hfEager: true,
      disableOutputPrior: true,
      prefill: true,
    });
    edgeSession.stepModeA({ numSteps: 2, guidanceScale: 1.0, sampler: 'U1_ddpm' });

    const edgeMacro = buildSigmaMacroScene(edgeSession, {
      focusLayerIndex: 17,
      ablateLayerIndex: 33,
      openingBeatMorph: 0.5,
      showXRayPrecisionTint: true,
    });
    assertSigmaSceneHealthy(edgeMacro, 'edge:macro');
    assertZeroForbiddenStringsDeep(edgeMacro, 'edge:macro');

    const dragVec = new Float64Array(16).fill(0.25);
    for (const stage of ['readout', 'unfold', 'geometry'] as const) {
      const edgeRepr = buildSigmaRepresentationScene(edgeSession, {
        stage,
        showA11Proof: true,
        a11ScaleC: 6.0,
        basisMode: 'steering',
        dragDeltaZ: dragVec,
        a68RegKind: 'zero_reg',
        a68Steps: 8,
      });
      assertSigmaSceneHealthy(edgeRepr, `edge:repr:${stage}`);
      assertZeroForbiddenStringsDeep(edgeRepr, `edge:repr:${stage}`);
    }
  });
});

describe('Macro and readout physical frames', () => {
  for (const scale of ['3b','8b'] as const) {
    it(scale + ' maps the top KV row to the last layer and decodes U, auxiliary and penultimate corners', () => {
      const s = makeSession({scale,prefill:true});
      s.stepModeA({numSteps:2, guidanceScale:2});
      const scene = buildSigmaMacroScene(s);
      const slab = s.getActiveBranch().kvCache;
      const n = slab.keys.length;
      const width = s.getWeightsForScale(scale).config.kvProjOutDim;
      const kv = scene.pickMetaByPartId[SIGMA_MACRO_PART_IDS.kvSlab].cellGrid!;
      let max = 1e-8;
      for (let l=0;l<n;l++) for(let c=0;c<slab.materializedLen;c++) {
        const norm = (a: Float32Array) => l2Norm(a.subarray(c*width,(c+1)*width));
        max=Math.max(max,(norm(slab.keys[l])+norm(slab.values[l]))/2);
      }
      for (let r=0;r<n;r++) {
        const l = n-1-r;
        const expected = (l2Norm(slab.keys[l].subarray(0,width)) + l2Norm(slab.values[l].subarray(0,width)))/2;
        expect(kv.values[r*16]).toBeCloseTo(expected/max,5);
        expect(kv.rowLabels![r]).toBe('L'+(l+1));
        expect(kv.masked![r*16+15]).toBe(1);
      }
      for (const id of [SIGMA_MACRO_PART_IDS.uQuarantineLane, SIGMA_MACRO_PART_IDS.auxStrip, SIGMA_MACRO_PART_IDS.layerNMinus1]) {
        const b = scene.pickBoxes.find(p=>p.partId===id)!;
        const g = scene.pickMetaByPartId[id].cellGrid!;
        expect(b.frame).toBeDefined();
        for(let row=0;row<g.rows;row++) for(const col of [0,g.cols-1]) {
          const hit = pickMacroBay(makeRayAtPickBox(b,{row,col,clearance:0.04}), scene.pickBoxes, []);
          const picked = pickHitToSigmaCell(hit,scene)!;
          expect([picked.partId, picked.row, picked.col]).toEqual([id,row,col]);
          expect(picked.cellGrid!.values[row*g.cols+col]).toBe(g.values[row*g.cols+col]);
        }
      }
    });
  }
  it('centres highlighted spikes on the rendered probability texels', () => {
    const scene = buildSigmaRepresentationScene(makeSession({prefill:true}),{stage:'readout'});
    const spikes=scene.pickBoxes.filter(p=>p.partId?.startsWith('repr_prob_spike_'));
    expect(spikes.length).toBeGreaterThan(0);
    for (const spike of spikes) {
      const v=Number(spike.partId!.split('_').at(-1));
      expect((spike.min[0]+spike.max[0])/2).toBeCloseTo(2.25+((v%16)-7.5)*3.4/16,5);
      expect((spike.min[2]+spike.max[2])/2).toBeCloseTo((Math.floor(v/16)-7.5)*3.4/16,5);
    }
  });
  it('routes penultimate to ablation, ignores layer zero and clamps ordinary focus', async () => {
    const {macroClickAction} = await import('../src/sigma/scene/macroScene');
    expect(macroClickAction('macro_layer_n_minus_1','spine_layer',25,26,false)).toEqual({ablate:25});
    expect(macroClickAction('macro_layer0_weir','layer0_weir',0,26,false)).toBeNull();
    expect(macroClickAction('x','spine_layer',0,26,false)).toBeNull();
    const vd = buildSigmaMacroScene(makeSession(),{focusLayerIndex:26}).viewData;
    expect(vd.kind === 'macro' && vd.focusLayerIndex).toBe(24);
  });
});

it('distinguishes dock terminal latents and MAP logits from the last denoising transition', () => {
  const s=makeSession({prefill:true});
  s.stepModeA({numSteps:3});
  const t=s.getActiveBranch().lastModeATrace!;
  const v=buildSigmaRepresentationScene(s,{stage:'geometry', inspectionStep:3}).viewData;
  if(v.kind!=='representation') throw Error('missing terminal');
  expect(v.gamma).toBe(t.terminalGamma);
  expect(v.zt16dNorm).toBeCloseTo(Math.hypot(...t.finalZT.subarray(0,16)),10);
  expect(v.argmaxTokenId).toBe(t.terminalReadout.argmaxTokenIds[0]);
});

describe('Render-3D hardening regressions (V38, V41, V42)', () => {
  it('V41: validateSigmaSceneGeometry rejects NaN/Infinity in scene.glass and scene.floor', () => {
    const s = makeSession({ prefill: true });
    s.stepModeA({ numSteps: 2, guidanceScale: 1.5 });
    const cleanGeom = buildSigmaRepresentationScene(s, { stage: 'geometry' });
    expect(validateSigmaSceneGeometry(cleanGeom).ok).toBe(true);

    const badGlass = validateSigmaSceneGeometry({
      ...cleanGeom,
      glass: [
        ...(cleanGeom.glass ?? []),
        { kind: 'sphere', center: [Number.NaN, 0, 0], radius: 0.1, tint: [0, 0.5, 0.5], signal: 0.5 },
      ],
    });
    expect(badGlass.ok).toBe(false);
    expect(badGlass.stats.nonFiniteFloatCount).toBeGreaterThanOrEqual(1);

    const badTube = validateSigmaSceneGeometry({
      ...cleanGeom,
      glass: [
        ...(cleanGeom.glass ?? []),
        {
          kind: 'tube',
          points: [[0, 0, 0], [0, Number.POSITIVE_INFINITY, 0]],
          radius: 0.02,
          tint: [0, 0.5, 0.5],
          signal: 0.5,
        },
      ],
    });
    expect(badTube.ok).toBe(false);
    expect(badTube.stats.nonFiniteFloatCount).toBeGreaterThanOrEqual(1);

    const badFloor = validateSigmaSceneGeometry({
      ...cleanGeom,
      floor: { y: Number.NaN, radius: Number.POSITIVE_INFINITY, contacts: [[0, Number.NaN, 1, 1]] },
    });
    expect(badFloor.ok).toBe(false);
    expect(badFloor.stats.nonFiniteFloatCount).toBe(3);
  });

  it('V42: View 1 elevated top-deck raycasts hit Layer-N_L Cap, Focus, and Penultimate while front-sheet cell picking stays exact', () => {
    const s = makeSession({ prefill: true });
    s.stepModeA({ numSteps: 2, guidanceScale: 1.5 });
    const scene = buildSigmaMacroScene(s, { focusLayerIndex: 13 });
    expect(validateSigmaSceneGeometry(scene).ok).toBe(true);

    const metrics = makeViewportMetrics(0, 0, 1440, 900, 1, 0, 0);
    const pose = fitPerspectiveToBounds(
      scene.bounds,
      scene.cameraPreset.azimuthDeg,
      scene.cameraPreset.elevationDeg,
      metrics.innerWidth,
      metrics.innerHeight,
    );
    const camSnap = buildCameraSnapshot(pose, scene.bounds, metrics);

    const capBox = scene.pickBoxes.find((pb) => pb.partId === SIGMA_MACRO_PART_IDS.layerNLCap)!;
    const focusBox = scene.pickBoxes.find((pb) => pb.partId === SIGMA_MACRO_PART_IDS.focusLayer)!;
    const penultBox = scene.pickBoxes.find((pb) => pb.partId === SIGMA_MACRO_PART_IDS.layerNMinus1)!;

    for (const [partId, topPt] of [
      [SIGMA_MACRO_PART_IDS.layerNLCap, [0, capBox.frame!.center[1] + 0.44, 0] as Vec3],
      [SIGMA_MACRO_PART_IDS.focusLayer, [0, focusBox.frame!.center[1] + 0.45, 0] as Vec3],
      [SIGMA_MACRO_PART_IDS.layerNMinus1, [0, penultBox.frame!.center[1] + 0.18, 0] as Vec3],
    ] as const) {
      const proj = projectWorldToClientCss(topPt, camSnap);
      expect(proj.visible).toBe(true);
      const hit = pickMacroBay(clientPointToRay(proj.x, proj.y, camSnap), scene.pickBoxes, []);
      expect(hit?.partId).toBe(partId);
      const decoded = pickHitToSigmaCell(hit, scene)!;
      expect(decoded.partId).toBe(partId);
      expect(decoded.row).toBeNull();
      expect(decoded.col).toBeNull();
    }

    // Front-face framed sheet picking still hits the framed PickBox first and decodes exact (row, col)
    const capFrontHit = pickMacroBay(makeRayAtPickBox(capBox, { row: 0, col: 7, clearance: 0.2 }), scene.pickBoxes, []);
    const capFrontDecoded = pickHitToSigmaCell(capFrontHit, scene)!;
    expect(capFrontDecoded.partId).toBe(SIGMA_MACRO_PART_IDS.layerNLCap);
    expect([capFrontDecoded.row, capFrontDecoded.col]).toEqual([0, 7]);
  });

  it('V38: View 2 omits dead RG32F atlas slices and keeps atlasContentKey unchanged on A-68 toggle', () => {
    const s = makeSession({ prefill: true });
    s.stepModeA({ numSteps: 2, guidanceScale: 1.5 });

    const readout = buildSigmaRepresentationScene(s, { stage: 'readout', showA11Proof: true });
    expect(readout.atlasAudit.regions.some((r) => r.id === 'readout_a11_norms')).toBe(false);

    const geomMs = buildSigmaRepresentationScene(s, { stage: 'geometry', a68RegKind: 'ms_susreg' });
    const geomSus = buildSigmaRepresentationScene(s, { stage: 'geometry', a68RegKind: 'susreg' });
    const geomZero = buildSigmaRepresentationScene(s, { stage: 'geometry', a68RegKind: 'zero_reg' });

    for (const sc of [geomMs, geomSus, geomZero]) {
      expect(sc.atlasAudit.regions.some((r) => r.id === 'geom_topk_anchors')).toBe(false);
      expect(sc.atlasAudit.regions.some((r) => r.id === 'geom_a68_constellation')).toBe(false);
    }
    expect(geomSus.atlasContentKey).toBe(geomMs.atlasContentKey);
    expect(geomZero.atlasContentKey).toBe(geomMs.atlasContentKey);
  });
});

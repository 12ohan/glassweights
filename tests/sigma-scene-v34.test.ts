/**
 * SIGMA4 Wave 2 Slice 4D — Exhaustive Headless Spatial Scene, Unified 4-View Dispatcher,
 * Combined Atlas Budget, Scientific Invariant, Real Raycast Picking & Clean-Room Isolation
 * Suite for Views 3 (`Steering & Samplers`) & 4 (`Formation & Braids`)
 * (`tests/sigma-scene-v34.test.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§10.4, §12, §15 SIGMA4).
 *
 * Enforces every `SIGMA4` exit-gate contract:
 *   1. View 3 `Steering & Samplers` (`steeringScene.ts`):
 *      - All 4 subtabs (`cfg | score_temp | self_cond | sampler`) across `3b` & `8b`.
 *      - Normal `rank = 2` cone AND Guard #5 degenerate `rank = 1` (`e_u == e_c`) & `rank = 0`
 *        (`e_u == e_c` & `z_t / alpha_t == e_c`) fallbacks with zero fabricated 2D fan.
 *      - `U1 / U2 / U3` CRN samplers incl. Paper Alg. 3 (`M`) vs. HF generate (`M + 1`).
 *      - Exact dual sign-flip triggers (`U1: tau < kappa`, `U2: tau < eta`, `U3: never flips`).
 *      - `R_clip = 2.5` clipping (honest unclipped 16D `||e_hat||_2` vs. clipped 3D display) &
 *        exact ray-sphere exit `s_max(d)` crossing `||x_exit||_2 === 1`.
 *      - Emerald unsteered self-conditioning siphon (`e_fb === e_c`, NEVER `e_hat`) & `A-17`
 *        zero contraction-row halving (`L'`, `2L'`, `3L'`).
 *      - `<= 64 KiB` (`65,536 B`) `RG32F` atlas, `0` collisions, binary `G in {0.0, 1.0}`.
 *   2. View 4 `Formation & Braids` (`formationScene.ts`):
 *      - TRUE `Z/Y`-data-buffer swap (`trajectory` vs. `stability`): vertex buffers & atlas
 *        genuinely change while `cameraPreset` & `bounds` stay 100% identical (NEVER camera rotation!).
 *      - Strictly piecewise-linear segments (`U1`/`U2`, exact step-to-step straight segments,
 *        zero cubic spline interpolation) and discrete vertical jump stems (`U3`).
 *      - `A-43` mass conservation (`sum Top-K + Other === 1.0` at every `(slot, step)`, zero
 *        mid-window hard freezing).
 *      - Guard #1 `0.9` post-hoc stabilization ranks (lowest-rank competition ties `1, 1, 3, ...`
 *        + explicit `NEVER >= 0.9` badge when final prob `< 0.9`).
 *      - `A-45` doomed trailing-slot (`i* >= S`) drag genuinely perturbs committed slots `j < S`
 *        under BOTH `ExactMiniature` and `AnalyticPosterior`.
 *      - `A-77` Analytic Posterior permanent quarantine plaque
 *        (`ANALYTIC REFERENCE DENOISER — NOT A SIGMA TRANSFORMER FORWARD PASS`) and zero `Op-FB` link.
 *      - `A-44` 3-paradigm comparator strip (`AR` vs. `Discrete Masked` vs. `Sigma`) using ZERO
 *        `src/diffusion/` imports, with live `RG32F` binary `G in {0.0, 1.0}` `[MASK]` hatching.
 *      - `<= 64 KiB` (`65,536 B`) `RG32F` atlas, `0` collisions, binary `G in {0.0, 1.0}`.
 *   3. Unified 4-View Dispatcher & Combined 4-View Atlas Budget Proof (`src/sigma/scene/index.ts`):
 *      - Builds all 4 Hero 3D views (`macro`, `representation`, `steering`, `formation`) via
 *        `buildSigmaSpatialScene`, proving combined total atlas bytes `<= 393,216 B`
 *        (`384.00 KiB <= 512.00 KiB` ceiling), `0` NaN/Inf, `0` collisions, `0` forbidden strings.
 *   4. Real Raycast Picking Round-Trip (`src/render/pick.ts` `pickMacroBay` -> `pickHitToSigmaCell`)
 *      across View 3 (`steering`) & View 4 (`formation`), including perspective `clientPointToRay`.
 *   5. Clean-Room Isolation Scan across ALL `.ts` files in `src/sigma/scene/` (+ `archReadouts.ts`).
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
import { localToWorldOnFrame } from '../src/render/sheetFrame';
import {
  SHEET_BASIS_FLOATS,
  SHEET_INSTANCE_FLOATS,
  SHEET_KIND_CAUSAL_SOFTMAX,
  SHEET_REVEAL_FLOATS,
} from '../src/render/sheets';
import {
  SIGMA_BOS_TOKEN_ID,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_POLICY_HF_SHIPPED,
  computeEtaFp64,
  computeKappaFp64,
  createA77ChainModel,
  createSigmaSession,
  getDefaultCoResidentSigmaWeights,
  rolloutA77Trajectory,
  type SigmaKvCacheSlab,
  type SigmaMode,
  type SigmaModeATraceResult,
  type SigmaModelScale,
  type SigmaSession,
} from '../src/sigma/index';
import {
  SIGMA_A77_QUARANTINE_PLAQUE,
  SIGMA_EXPECTED_4VIEW_ATLAS_BYTES,
  SIGMA_FORMATION_PART_IDS,
  SIGMA_MACRO_PART_IDS,
  SIGMA_MAX_TOTAL_ATLAS_BYTES,
  SIGMA_REPR_DEFAULT_UNFOLD_T,
  SIGMA_RMS_PROJECTED_RADIUS_LABEL,
  SIGMA_SCENE_BUILDERS,
  SIGMA_SPATIAL_3D_VIEW_IDS,
  SIGMA_STABILIZATION_NEVER_BADGE,
  SIGMA_STEERING_CONE_LABEL,
  SIGMA_STEERING_DEFAULT_R_CLIP,
  SIGMA_STEERING_PART_IDS,
  SIGMA_STEERING_SPHERE_ORIGIN,
  SIGMA_STEERING_WORLD_SCALE,
  auditSigmaAtlasLayout,
  buildSigmaFormationScene,
  buildSigmaMacroScene,
  buildSigmaRepresentationScene,
  buildSigmaSpatialScene,
  buildSigmaSteeringScene,
  computeSigmaAtlasContentKey,
  findForbiddenSigmaString,
  getSigmaViewDescriptor,
  pickHitToSigmaCell,
  validateSigmaSceneGeometry,
  type FormationViewTelemetry,
  type MacroViewTelemetry,
  type RepresentationViewTelemetry,
  type SigmaFormationViewTelemetryEx,
  type SigmaSpatial3DViewId,
  type SigmaSpatialScene,
  type SigmaSteeringSubtab,
  type SteeringViewTelemetry,
} from '../src/sigma/scene/index';

// ============================================================================
// SHARED DETERMINISTIC FIXTURES & VERIFICATION HELPERS
// ============================================================================

const CO_RESIDENT = getDefaultCoResidentSigmaWeights();
const CANONICAL_PROMPT: readonly number[] = [SIGMA_BOS_TOKEN_ID, 6, 64, 65];
const VIEW_64K_BUDGET = 65_536;
const VIEW_128K_BUDGET = 131_072;

function makeSession(
  params: {
    readonly scale?: SigmaModelScale;
    readonly mode?: SigmaMode;
    readonly hfEager?: boolean;
    readonly disableOutputPrior?: boolean;
    readonly prefill?: boolean;
  } = {},
): SigmaSession {
  const basePolicy =
    params.hfEager === true
      ? SIGMA_POLICY_HF_SHIPPED
      : SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL;
  return createSigmaSession({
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

function collectAllStrings(
  value: unknown,
  path: string,
  out: Array<{ path: string; text: string }>,
): void {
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
 * Exhaustive geometry, 5-pass buffer stride, finiteness, binary `RG32F` mask, atlas budget,
 * and clean-string assertion invoked across every View 1–4 scene build.
 */
function assertSigmaSceneHealthy(
  scene: SigmaSpatialScene,
  label: string,
  maxAtlasBytes = VIEW_64K_BUDGET,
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

  // Independent finiteness check across all 5 buffers + atlas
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

/** Extract the raw `R` scalar values stored in a registered `RG32F` atlas region. */
function readAtlasRegionRValues(scene: SigmaSpatialScene, regionId: string): Float32Array {
  const reg = scene.atlasAudit.regions.find((r) => r.id === regionId);
  expect(reg, `Atlas region '${regionId}' must exist in ${scene.viewId}`).toBeDefined();
  const out = new Float32Array(reg!.rows * reg!.cols);
  const w = scene.atlas.width;
  for (let r = 0; r < reg!.rows; r += 1) {
    for (let c = 0; c < reg!.cols; c += 1) {
      const idx = ((reg!.y0 + r) * w + (reg!.x0 + c)) * 2;
      out[r * reg!.cols + c] = scene.atlas.data[idx]!;
    }
  }
  return out;
}

/** Extract the raw `G` mask values stored in a registered `RG32F` atlas region. */
function readAtlasRegionGValues(scene: SigmaSpatialScene, regionId: string): Float32Array {
  const reg = scene.atlasAudit.regions.find((r) => r.id === regionId);
  expect(reg, `Atlas region '${regionId}' must exist in ${scene.viewId}`).toBeDefined();
  const out = new Float32Array(reg!.rows * reg!.cols);
  const w = scene.atlas.width;
  for (let r = 0; r < reg!.rows; r += 1) {
    for (let c = 0; c < reg!.cols; c += 1) {
      const idx = ((reg!.y0 + r) * w + (reg!.x0 + c)) * 2;
      out[r * reg!.cols + c] = scene.atlas.data[idx + 1]!;
    }
  }
  return out;
}

/**
 * Construct a real 3D ray aimed directly at a `PickBox` center (or specific `(row, col)` sheet cell)
 * from an unobstructed clearance distance along its outward face normal.
 */
function makeRayAtPickBox(
  box: PickBox,
  options: { readonly row?: number; readonly col?: number; readonly clearance?: number } = {},
): Ray {
  const clearance = options.clearance ?? 0.18;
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

/**
 * Probe all 6 cardinal outward normals of an AABB `PickBox` against the full `pickBoxes` list
 * so tightly-nested 3D markers pick cleanly without relying on a single arbitrary direction.
 */
function probeAabbPickBox(box: PickBox, allPickBoxes: readonly PickBox[]) {
  const cx = 0.5 * (box.min[0] + box.max[0]);
  const cy = 0.5 * (box.min[1] + box.max[1]);
  const cz = 0.5 * (box.min[2] + box.max[2]);
  const halfExt: Vec3 = [
    0.5 * (box.max[0] - box.min[0]),
    0.5 * (box.max[1] - box.min[1]),
    0.5 * (box.max[2] - box.min[2]),
  ];
  const probeDirs: readonly Vec3[] = [
    [0, 0, 1],
    [0, 0, -1],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
  ];
  for (const clearance of [0.02, 0.14]) {
    for (const dir of probeDirs) {
      const origin: Vec3 = [
        cx + dir[0] * (halfExt[0] + clearance),
        cy + dir[1] * (halfExt[1] + clearance),
        cz + dir[2] * (halfExt[2] + clearance),
      ];
      const hit = pickMacroBay(
        { origin, direction: [-dir[0], -dir[1], -dir[2]] },
        allPickBoxes,
        [],
      );
      if (hit !== null && hit.partId === box.partId) {
        return hit;
      }
    }
  }
  return null;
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

/** Compare two typed arrays for any numeric difference exceeding `eps`. */
function countFloatDiffs(a: Float32Array, b: Float32Array, eps = 1e-5): number {
  const len = Math.min(a.length, b.length);
  let diffs = Math.abs(a.length - b.length);
  for (let i = 0; i < len; i += 1) {
    if (Math.abs(a[i]! - b[i]!) > eps) {
      diffs += 1;
    }
  }
  return diffs;
}

// ============================================================================
// 1. VIEW 3 (`STEERING & SAMPLERS`) EXHAUSTIVE TESTS
// ============================================================================

describe('1. View 3 (Steering & Samplers) — 4 Subtabs, Rank 2|1|0, U1/U2/U3, Sign Flips, R_clip & Unsteered Siphon', () => {
  it('builds all 4 subtabs (cfg | score_temp | self_cond | sampler) cleanly across 3B/8B within <= 64 KiB atlas, 0 collisions, binary G, and zero KV mutation', () => {
    const subtabs: readonly SigmaSteeringSubtab[] = ['cfg', 'score_temp', 'self_cond', 'sampler'];

    for (const scale of ['3b', '8b'] as const) {
      const session = makeSession({ scale, mode: 'A', prefill: true });
      session.stepModeA({ numSteps: 3, guidanceScale: 2.0, scoreTemp: 0.75, sampler: 'U2_ddim' });
      const kvSnap = snapshotKvBits(session.getActiveBranch().kvCache);

      const scenesBySubtab = new Map<SigmaSteeringSubtab, SigmaSpatialScene>();
      for (const subtab of subtabs) {
        const scene = buildSigmaSteeringScene(session, {
          subtab,
          w: 2.2,
          tau: 0.72,
          samplerKind: subtab === 'sampler' ? 'U1_ddpm' : 'U2_ddim',
        });
        assertSigmaSceneHealthy(scene, `steering:${scale}:${subtab}`, VIEW_64K_BUDGET);
        assertZeroForbiddenStringsDeep(scene, `steering:${scale}:${subtab}`);
        assertKvBitIdentical(session.getActiveBranch().kvCache, kvSnap, `steering:${scale}:${subtab}`);

        expect(scene.viewId).toBe('steering');
        expect(scene.atlas.width).toBe(128);
        expect(scene.atlas.height).toBe(64);
        expect(scene.atlas.data.byteLength).toBe(VIEW_64K_BUDGET);

        const vd = scene.viewData as SteeringViewTelemetry;
        expect(vd.kind).toBe('steering');
        expect(vd.subtab).toBe(subtab);
        expect(vd.steeringConeLabel).toBe(SIGMA_STEERING_CONE_LABEL);
        expect(vd.unsteeredSelfCondCarried).toBe(true);
        expect(vd.rClip).toBe(SIGMA_STEERING_DEFAULT_R_CLIP);

        // §12 Graveyard Bans: NEVER "reflex cone" and NEVER "arithmetic expected radius"
        const allStrings: Array<{ path: string; text: string }> = [];
        collectAllStrings(scene.landmarks, 'lm', allStrings);
        collectAllStrings(scene.provenanceBadges, 'badges', allStrings);
        collectAllStrings(scene.pickMetaByPartId, 'meta', allStrings);
        for (const s of allStrings) {
          expect(s.text).not.toMatch(/reflex\s+cone/i);
          expect(s.text).not.toMatch(/arithmetic\s+expected\s+radius/i);
        }

        // Verify A-15 3-plate (+ e_hat) RG32F regions & exact commutative affine sum identity
        const ecPlate = readAtlasRegionRValues(scene, 'a15_plate_ec');
        const euPlate = readAtlasRegionRValues(scene, 'a15_plate_eu');
        const zAlphaPlate = readAtlasRegionRValues(scene, 'a15_plate_z_alpha');
        const eHatPlate = readAtlasRegionRValues(scene, 'a15_plate_ehat');
        expect(ecPlate).toHaveLength(16);
        expect(euPlate).toHaveLength(16);
        expect(zAlphaPlate).toHaveLength(16);
        expect(eHatPlate).toHaveLength(16);

        const w = vd.guidanceScale;
        const tau = vd.scoreTemp;
        const cEc = w / tau;
        const cEu = (1 - w) / tau;
        const cZ = 1 - 1 / tau;
        expect(cEc + cEu + cZ).toBeCloseTo(1.0, 10);
        for (let j = 0; j < 16; j += 1) {
          const expected = cEc * ecPlate[j]! + cEu * euPlate[j]! + cZ * zAlphaPlate[j]!;
          expect(Math.abs(eHatPlate[j]! - expected)).toBeLessThan(1e-4);
        }

        // Verify A-17 zero-halving contraction-row table (`L'=8`, `2L'=16`, `3L'=24`)
        const a17Vals = readAtlasRegionRValues(scene, 'a17_row_counts');
        expect(a17Vals).toHaveLength(10);
        expect(a17Vals[0]).toBe(8); // unguided w/o SC
        expect(a17Vals[5]).toBe(16); // pre-norm LCFG + SC = 2*L' (ZERO halving!)
        expect(a17Vals[7]).toBe(16); // pre-norm LT + SC = 2*L' (DOUBLED!)
        expect(a17Vals[9]).toBe(24); // pre-norm LT + Emb-CFG + SC = 3*L'

        scenesBySubtab.set(subtab, scene);
      }

      // Switching subtabs genuinely changes rendered emphasis (lines/sheets/flow) while preserving continuous landmarks
      const cfgScene = scenesBySubtab.get('cfg')!;
      const sectors = cfgScene.glass!.filter(item => item.kind === 'sector');
      expect(sectors).toHaveLength(2);
      expect(sectors[0].apex).toEqual(sectors[1].apex);
      for (const point of sectors[0].rim) {
        const offset = point.map((v, i) => v - SIGMA_STEERING_SPHERE_ORIGIN[i]);
        expect(Math.hypot(...offset) / SIGMA_STEERING_WORLD_SCALE).toBeCloseTo(SIGMA_STEERING_DEFAULT_R_CLIP, 6);
      }
      const stScene = scenesBySubtab.get('score_temp')!;
      const scScene = scenesBySubtab.get('self_cond')!;
      const smpScene = scenesBySubtab.get('sampler')!;
      expect(countFloatDiffs(cfgScene.lines, stScene.lines)).toBeGreaterThan(0);
      expect(countFloatDiffs(cfgScene.lines, scScene.lines)).toBeGreaterThan(0);
      expect(countFloatDiffs(cfgScene.lines, smpScene.lines)).toBeGreaterThan(0);

      // Verify back-to-front translucent sorting callback works and responds to +Z <-> -Z flip
      expect(cfgScene.sortTranslucentForCamera).toBeDefined();
      const meshPos = cfgScene.sortTranslucentForCamera!([0, 3, 25]);
      const meshNeg = cfgScene.sortTranslucentForCamera!([0, 3, -25]);
      expect(meshPos.vertices.length).toBe(cfgScene.flatFlowVertices.length);
      expect(meshPos.indices.length).toBe(cfgScene.flatFlowIndices.length);
      expect(meshNeg.indices.length).toBe(cfgScene.flatFlowIndices.length);
      const firstZPos = triangleCentroidZ(meshPos.vertices, meshPos.indices, 0);
      const lastZPos = triangleCentroidZ(meshPos.vertices, meshPos.indices, meshPos.indices.length / 3 - 1);
      const firstZNeg = triangleCentroidZ(meshNeg.vertices, meshNeg.indices, 0);
      const lastZNeg = triangleCentroidZ(meshNeg.vertices, meshNeg.indices, meshNeg.indices.length / 3 - 1);
      expect(firstZPos).toBeLessThan(lastZPos);
      expect(firstZNeg).toBeGreaterThan(lastZNeg);
    }

    // Also test fresh fallback path (session with NO prior `lastModeATrace`) & unguided `w = 1`
    const freshSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    const freshScene = buildSigmaSteeringScene(freshSession, { subtab: 'cfg', w: 1.0, tau: 1.0 });
    assertSigmaSceneHealthy(freshScene, 'steering:fresh-fallback', VIEW_64K_BUDGET);
    assertZeroForbiddenStringsDeep(freshScene, 'steering:fresh-fallback');
  });

  it('verifies normal rank = 2 cone AND Guard #5 degenerate rank = 1 (natural e_u == e_c) & rank = 0 fallbacks', () => {
    // 1. Normal rank = 2 cone (prefilled prompt + active CFG trace -> e_c != e_u, linearly independent u & v)
    const rank2Session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    rank2Session.stepModeA({ numSteps: 3, guidanceScale: 2.0, scoreTemp: 0.75, sampler: 'U2_ddim' });
    const rank2Scene = buildSigmaSteeringScene(rank2Session, {
      subtab: 'cfg',
      w: 2.2,
      tau: 0.7,
      samplerKind: 'U2_ddim',
    });
    assertSigmaSceneHealthy(rank2Scene, 'steering:rank2', VIEW_64K_BUDGET);
    assertZeroForbiddenStringsDeep(rank2Scene, 'steering:rank2');
    const vd2 = rank2Scene.viewData as SteeringViewTelemetry;
    expect(vd2.rank).toBe(2);
    expect(vd2.isInvertible2D).toBe(true);
    expect(vd2.conditionNumber).not.toBeNull();
    expect(vd2.conditionNumber!).toBeGreaterThanOrEqual(1.0);
    expect(vd2.conditionNumber!).toBeLessThan(1e3);
    expect(vd2.cone.normU).toBeGreaterThan(1e-6);
    expect(vd2.cone.normV).toBeGreaterThan(1e-6);
    expect(vd2.coplanarDisk.diskRadius).toBeGreaterThan(0);
    expect(rank2Scene.pickMetaByPartId[SIGMA_STEERING_PART_IDS.coneBoundedBox]).toBeDefined();
    expect(rank2Scene.landmarks.find((l) => l.id === 'steering_lm_cone')?.label).toBe(
      'Reachable Affine Steering Cone',
    );

    // 2. Natural degenerate rank = 1 (`e_u == e_c` at empty-prefix step 0 where C & U have identical inputs!)
    const rank1Session = makeSession({ scale: '3b', mode: 'A', prefill: false });
    rank1Session.stepModeA({
      numSteps: 1,
      guidanceScale: 2.0,
      scoreTemp: 0.75,
      sampler: 'U2_ddim',
      useSelfCond: false,
      commitAfterWindow: false,
    });
    const rank1Scene = buildSigmaSteeringScene(rank1Session, {
      subtab: 'cfg',
      w: 2.0,
      tau: 0.75,
      samplerKind: 'U2_ddim',
    });
    assertSigmaSceneHealthy(rank1Scene, 'steering:rank1-natural', VIEW_64K_BUDGET);
    assertZeroForbiddenStringsDeep(rank1Scene, 'steering:rank1-natural');
    const vd1 = rank1Scene.viewData as SteeringViewTelemetry;
    expect(vd1.cone.normU).toBeLessThanOrEqual(1e-6); // e_u === e_c naturally!
    expect(vd1.cone.normV).toBeGreaterThan(1e-6);
    expect(vd1.rank).toBe(1);
    expect(vd1.isInvertible2D).toBe(false);
    expect(vd1.conditionNumber).toBeNull();
    // Must degrade to 1D active ray — NEVER fabricate the 2D UI bounded cone box!
    expect(rank1Scene.pickMetaByPartId[SIGMA_STEERING_PART_IDS.coneBoundedBox]).toBeUndefined();
    expect(rank1Scene.landmarks.find((l) => l.id === 'steering_lm_cone')?.label).toBe(
      '1D Steering Ray Fallback (Rank 1)',
    );

    // 3. Controlled degenerate rank = 0 (`e_u == e_c` AND `z_t / alpha_t == e_c` -> both rays vanish!)
    const rank0Session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    rank0Session.stepModeA({ numSteps: 2, guidanceScale: 2.0, scoreTemp: 0.75, sampler: 'U2_ddim' });
    const branch0 = rank0Session.getActiveBranch();
    const origTrace = branch0.lastModeATrace!;
    const lastIdx = origTrace.steps.length - 1;
    const origStep = origTrace.steps[lastIdx]!;
    const exactEc = Float32Array.from(origStep.eC);
    const exactZ = new Float64Array(origStep.zT.length);
    for (let i = 0; i < exactEc.length; i += 1) {
      exactZ[i] = origStep.alpha * exactEc[i]!;
    }
    const degenerateStep = {
      ...origStep,
      eC: exactEc,
      eCond: exactEc,
      eU: Float32Array.from(exactEc),
      eUncond: Float32Array.from(exactEc),
      zT: exactZ,
    };
    const nextSteps = origTrace.steps.map((s, idx) => (idx === lastIdx ? degenerateStep : s));
    branch0.lastModeATrace = {
      ...origTrace,
      steps: nextSteps,
    };

    const rank0Scene = buildSigmaSteeringScene(rank0Session, {
      subtab: 'cfg',
      w: 2.5,
      tau: 0.5,
      samplerKind: 'U2_ddim',
      slotIndex: 0,
    });
    assertSigmaSceneHealthy(rank0Scene, 'steering:rank0', VIEW_64K_BUDGET);
    assertZeroForbiddenStringsDeep(rank0Scene, 'steering:rank0');
    const vd0 = rank0Scene.viewData as SteeringViewTelemetry;
    expect(vd0.cone.normU).toBeLessThanOrEqual(1e-6);
    expect(vd0.cone.normV).toBeLessThanOrEqual(1e-6);
    expect(vd0.rank).toBe(0);
    expect(vd0.isInvertible2D).toBe(false);
    expect(vd0.conditionNumber).toBeNull();
    expect(rank0Scene.pickMetaByPartId[SIGMA_STEERING_PART_IDS.coneBoundedBox]).toBeUndefined();
    expect(rank0Scene.landmarks.find((l) => l.id === 'steering_lm_cone')?.label).toBe(
      'Fixed Point e_c (Rank 0)',
    );
    expect(rank0Scene.summaryMetrics[0]?.value).toBe('Rank 0 (fixed point)');

    // 4. Rank 1 antiparallel collinear subcase (`u ~= -v`, both active): renders BOTH opposing rays!
    const antiSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    antiSession.stepModeA({ numSteps: 2, guidanceScale: 2.0, scoreTemp: 0.75, sampler: 'U2_ddim' });
    const branchAnti = antiSession.getActiveBranch();
    const antiOrigTrace = branchAnti.lastModeATrace!;
    const antiLastIdx = antiOrigTrace.steps.length - 1;
    const antiOrigStep = antiOrigTrace.steps[antiLastIdx]!;
    const antiEc = Float32Array.from(antiOrigStep.eC);
    const antiEu = Float32Array.from(antiOrigStep.eU!);
    // Construct z_t so v = e_c - z_t / alpha_t = -(e_c - e_u) = -u (strictly antiparallel collinear!)
    const antiZ = new Float64Array(antiOrigStep.zT.length);
    for (let i = 0; i < antiEc.length; i += 1) {
      const uVal = antiEc[i]! - antiEu[i]!;
      antiZ[i] = antiOrigStep.alpha * (antiEc[i]! + uVal);
    }
    const antiStep = {
      ...antiOrigStep,
      eC: antiEc,
      eCond: antiEc,
      eU: antiEu,
      eUncond: antiEu,
      zT: antiZ,
    };
    branchAnti.lastModeATrace = {
      ...antiOrigTrace,
      steps: antiOrigTrace.steps.map((s, idx) => (idx === antiLastIdx ? antiStep : s)),
    };
    const antiScene = buildSigmaSteeringScene(antiSession, {
      subtab: 'cfg',
      w: 2.0,
      tau: 0.75,
      samplerKind: 'U2_ddim',
      slotIndex: 0,
    });
    assertSigmaSceneHealthy(antiScene, 'steering:rank1-antiparallel', VIEW_64K_BUDGET);
    const vdAnti = antiScene.viewData as SteeringViewTelemetry;
    expect(vdAnti.rank).toBe(1);
    expect(vdAnti.cone.normU).toBeGreaterThan(1e-6);
    expect(vdAnti.cone.normV).toBeGreaterThan(1e-6);
    expect(antiScene.summaryMetrics[0]?.value).toBe('Rank 1 (1D fallback)');
    // Single-ray rank-1 has fewer cone segments than antiparallel dual-ray rank-1
    expect(antiScene.lineCount).toBeGreaterThan(rank0Scene.lineCount);
    for (const scene of [rank0Scene, rank1Scene, antiScene]) {
      expect(scene.glass!.some(item => item.kind === 'sector')).toBe(false);
    }
  });

  it('isolates CRN comparator cache across sessions with equal prefixLen & crnSeed but distinct prompt tokens', () => {
    const sessA = createSigmaSession({
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: [SIGMA_BOS_TOKEN_ID, 6, 12, 18, 24],
    });
    const sessB = createSigmaSession({
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: [SIGMA_BOS_TOKEN_ID, 91, 92, 93, 94],
    });
    expect(sessA.getActiveBranch().kvCache.materializedLen).toBe(
      sessB.getActiveBranch().kvCache.materializedLen,
    );
    expect(sessA.getActiveBranch().crnSeed).toBe(sessB.getActiveBranch().crnSeed);

    const sceneA = buildSigmaSteeringScene(sessA, { subtab: 'sampler', w: 2.0, tau: 0.75 });
    const sceneB = buildSigmaSteeringScene(sessB, { subtab: 'sampler', w: 2.0, tau: 0.75 });
    assertSigmaSceneHealthy(sceneA, 'steering:crn-prompt-a', VIEW_64K_BUDGET);
    assertSigmaSceneHealthy(sceneB, 'steering:crn-prompt-b', VIEW_64K_BUDGET);

    const vdA = sceneA.viewData as SteeringViewTelemetry;
    const vdB = sceneB.viewData as SteeringViewTelemetry;
    const u2A = vdA.samplerTracks.find((t) => t.sampler === 'U2_ddim')!;
    const u2B = vdB.samplerTracks.find((t) => t.sampler === 'U2_ddim')!;
    expect(Math.abs(u2A.finalZtNorm - u2B.finalZtNorm)).toBeGreaterThan(1e-7);
  });

  it('verifies CRN U1/U2/U3 samplers (Paper Alg. 3 M vs. HF M+1) and exact dual sign-flip triggers (U1: tau < kappa, U2: tau < eta, U3: never)', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 4, guidanceScale: 2.0, scoreTemp: 1.0, sampler: 'U2_ddim' });
    const weights = session.getWeightsForScale('3b');

    // Paper Alg. 3 (M = 4 passes) vs. HF generate() (M + 1 = 5 passes)
    const paperScene = buildSigmaSteeringScene(session, {
      subtab: 'sampler',
      w: 1.8,
      tau: 1.0,
      samplerKind: 'U3_phased_dmd',
      dmdVariant: 'paper_alg3_M',
    });
    const hfScene = buildSigmaSteeringScene(session, {
      subtab: 'sampler',
      w: 1.8,
      tau: 1.0,
      samplerKind: 'U3_phased_dmd',
      dmdVariant: 'hf_generate_M_plus_1',
    });
    assertSigmaSceneHealthy(paperScene, 'steering:u3-paper', VIEW_64K_BUDGET);
    assertSigmaSceneHealthy(hfScene, 'steering:u3-hf', VIEW_64K_BUDGET);
    assertZeroForbiddenStringsDeep(paperScene, 'steering:u3-paper');
    assertZeroForbiddenStringsDeep(hfScene, 'steering:u3-hf');

    const vdPaper = paperScene.viewData as SteeringViewTelemetry;
    const vdHf = hfScene.viewData as SteeringViewTelemetry;

    expect(vdPaper.samplerTracks).toHaveLength(3);
    expect(vdHf.samplerTracks).toHaveLength(3);

    const [u1Paper, u2Paper, u3Paper] = vdPaper.samplerTracks;
    const [, , u3Hf] = vdHf.samplerTracks;

    // CRN: U1 and U2 start from the EXACT same Gaussian z_1 seed
    expect(u1Paper!.sampler).toBe('U1_ddpm');
    expect(u2Paper!.sampler).toBe('U2_ddim');
    expect(u1Paper!.points3D.length).toBe(u1Paper!.stepCount + 1);
    expect(u2Paper!.points3D.length).toBe(u2Paper!.stepCount + 1);
    for (let axis = 0; axis < 3; axis += 1) {
      expect(Math.abs(u1Paper!.points3D[0]![axis]! - u2Paper!.points3D[0]![axis]!)).toBeLessThan(1e-6);
    }

    // Paper Alg. 3 M vs. HF M+1 contract (S10)
    expect(u3Paper!.sampler).toBe('U3_phased_dmd');
    expect(u3Paper!.dmdVariant).toBe('paper_alg3_M');
    expect(u3Hf!.dmdVariant).toBe('hf_generate_M_plus_1');
    expect(u3Paper!.stepCount).toBe(4);
    expect(u3Hf!.stepCount).toBe(5);
    expect(u3Hf!.stepCount).toBe(u3Paper!.stepCount + 1);

    // Paper halts at bar_gamma_{M-1} > gamma_0; HF runs extra pass down to gamma_0
    const paperHaltGamma = u3Paper!.stepGammas[u3Paper!.stepGammas.length - 1]!;
    const hfHaltGamma = u3Hf!.stepGammas[u3Hf!.stepGammas.length - 1]!;
    expect(paperHaltGamma).toBeGreaterThan(weights.gammaBounds[0] + 0.1);
    expect(hfHaltGamma).toBeCloseTo(weights.gammaBounds[0], 5);

    const paperDmdBadge = paperScene.provenanceBadges.find((b) => b.id === 'steering_dmd_badge');
    const hfDmdBadge = hfScene.provenanceBadges.find((b) => b.id === 'steering_dmd_badge');
    expect(paperDmdBadge?.tone).toBe('canonical');
    expect(hfDmdBadge?.tone).toBe('impl_diff');
    expect(hfDmdBadge?.ledgerId).toBe('S10');

    // Exact dual sign-flip threshold verification (`0 < eta < kappa < 1`)
    const kappa = computeKappaFp64(vdPaper.gammaS, vdPaper.gammaT);
    const eta = computeEtaFp64(vdPaper.gammaS, vdPaper.gammaT);
    expect(eta).toBeGreaterThan(0);
    expect(kappa).toBeGreaterThan(eta);
    expect(kappa).toBeLessThan(1);

    // Regime 1: tau = 1.0 >= kappa -> NEITHER U1 nor U2 flips
    const noFlipU1 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: 1.0,
      samplerKind: 'U1_ddpm',
    });
    const noFlipU2 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: 1.0,
      samplerKind: 'U2_ddim',
    });
    expect((noFlipU1.viewData as SteeringViewTelemetry).signFlip.isSignFlipped).toBe(false);
    expect((noFlipU1.viewData as SteeringViewTelemetry).signFlip.coeffZ).toBeGreaterThanOrEqual(0);
    expect((noFlipU2.viewData as SteeringViewTelemetry).signFlip.isSignFlipped).toBe(false);
    expect((noFlipU2.viewData as SteeringViewTelemetry).signFlip.coeffZ).toBeGreaterThanOrEqual(0);
    expect(noFlipU1.provenanceBadges.find((b) => b.id === 'steering_signflip_badge')).toBeUndefined();

    // Regime 2: eta < tauMid < kappa -> U1 FLIPS (c_z < 0), U2 DOES NOT FLIP (c_z > 0)!
    const tauMid = 0.5 * (eta + kappa);
    const midU1 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: tauMid,
      samplerKind: 'U1_ddpm',
    });
    const midU2 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: tauMid,
      samplerKind: 'U2_ddim',
    });
    assertSigmaSceneHealthy(midU1, 'steering:signflip-mid-u1', VIEW_64K_BUDGET);
    assertSigmaSceneHealthy(midU2, 'steering:signflip-mid-u2', VIEW_64K_BUDGET);
    const midVd1 = midU1.viewData as SteeringViewTelemetry;
    const midVd2 = midU2.viewData as SteeringViewTelemetry;
    expect(midVd1.signFlip.isSignFlipped).toBe(true);
    expect(midVd1.signFlip.coeffZ).toBeLessThan(0);
    expect(midVd1.signFlip.thresholdTau).toBeCloseTo(kappa, 10);
    expect(midU1.provenanceBadges.find((b) => b.id === 'steering_signflip_badge')).toBeDefined();

    expect(midVd2.signFlip.isSignFlipped).toBe(false);
    expect(midVd2.signFlip.coeffZ).toBeGreaterThan(0);
    expect(midVd2.signFlip.thresholdTau).toBeCloseTo(eta, 10);
    expect(midU2.provenanceBadges.find((b) => b.id === 'steering_signflip_badge')).toBeUndefined();

    // Regime 3: tauLow < eta -> BOTH U1 and U2 FLIP (c_z < 0), while U3 NEVER FLIPS (c_z === 0)!
    const tauLow = Math.max(0.05, 0.45 * eta);
    expect(tauLow).toBeLessThan(eta);
    const lowU1 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: tauLow,
      samplerKind: 'U1_ddpm',
    });
    const lowU2 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: tauLow,
      samplerKind: 'U2_ddim',
    });
    const lowU3 = buildSigmaSteeringScene(session, {
      subtab: 'score_temp',
      w: 1.5,
      tau: tauLow,
      samplerKind: 'U3_phased_dmd',
    });
    assertSigmaSceneHealthy(lowU1, 'steering:signflip-low-u1', VIEW_64K_BUDGET);
    assertSigmaSceneHealthy(lowU2, 'steering:signflip-low-u2', VIEW_64K_BUDGET);
    assertSigmaSceneHealthy(lowU3, 'steering:signflip-low-u3', VIEW_64K_BUDGET);

    expect((lowU1.viewData as SteeringViewTelemetry).signFlip.isSignFlipped).toBe(true);
    expect((lowU1.viewData as SteeringViewTelemetry).signFlip.coeffZ).toBeLessThan(0);
    expect((lowU2.viewData as SteeringViewTelemetry).signFlip.isSignFlipped).toBe(true);
    expect((lowU2.viewData as SteeringViewTelemetry).signFlip.coeffZ).toBeLessThan(0);
    expect(lowU2.provenanceBadges.find((b) => b.id === 'steering_signflip_badge')).toBeDefined();

    const lowVd3 = lowU3.viewData as SteeringViewTelemetry;
    expect(lowVd3.signFlip.isSignFlipped).toBe(false);
    expect(lowVd3.signFlip.coeffZ).toBe(0);
    expect(lowVd3.samplerTracks[2]!.hasSignFlipStep).toBe(false);
    expect(lowU3.provenanceBadges.find((b) => b.id === 'steering_signflip_badge')).toBeUndefined();
  });

  it('enforces R_clip = 2.5 clipping with exact S^15 ray-sphere exit and emerald unsteered siphon (e_fb === e_c)', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    const traceOut = session.stepModeA({
      numSteps: 3,
      guidanceScale: 2.5,
      scoreTemp: 0.5,
      sampler: 'U2_ddim',
      useSelfCond: true,
    });

    // Direct proof on the live multi-step trace: `e_fb` entering step k+1 === unsteered `e_c` of step k (NEVER `e_hat`!)
    expect(traceOut.trace.steps.length).toBe(3);
    for (let k = 1; k < traceOut.trace.steps.length; k += 1) {
      const prev = traceOut.trace.steps[k - 1]!;
      const curr = traceOut.trace.steps[k]!;
      let maxDiffEc = 0;
      let maxDiffEHat = 0;
      for (let i = 0; i < prev.eCond.length; i += 1) {
        const dEc = Math.abs(curr.eFbIn[i]! - prev.eCond[i]!);
        const dHat = Math.abs(curr.eFbIn[i]! - prev.eHat[i]!);
        if (dEc > maxDiffEc) maxDiffEc = dEc;
        if (dHat > maxDiffEHat) maxDiffEHat = dHat;
      }
      expect(maxDiffEc, `Step ${k} e_fb MUST equal unsteered e_c`).toBe(0);
      expect(maxDiffEHat, `Step ${k} e_fb MUST differ from steered e_hat`).toBeGreaterThan(1e-3);
    }

    // Aggressive steering pushing 16D `||e_hat||_2` well past `R_clip = 2.5`
    const clippedScene = buildSigmaSteeringScene(session, {
      subtab: 'cfg',
      w: 8.0,
      tau: 0.12,
      rClip: 2.5,
      samplerKind: 'U2_ddim',
    });
    assertSigmaSceneHealthy(clippedScene, 'steering:rclip-2.5', VIEW_64K_BUDGET);
    assertZeroForbiddenStringsDeep(clippedScene, 'steering:rclip-2.5');
    const vdClip = clippedScene.viewData as SteeringViewTelemetry;

    expect(vdClip.rClip).toBe(2.5);
    expect(vdClip.cone.normECond).toBeLessThanOrEqual(1.0 + 1e-6);
    expect(vdClip.cone.normEHat).toBeGreaterThan(2.5);
    expect(vdClip.cone.escapesUnitBall).toBe(true);
    expect(vdClip.cone.sphereExitParam).not.toBeNull();
    expect(vdClip.cone.sphereExitParam!).toBeGreaterThan(0);
    expect(vdClip.cone.sphereExitParam!).toBeLessThan(1);

    // Exact ray-sphere crossing check: ||e_c + s_max * (e_hat - e_c)||_2 === 1.0!
    const sMax = vdClip.cone.sphereExitParam!;
    const exitVec = new Float64Array(16);
    for (let j = 0; j < 16; j += 1) {
      exitVec[j] = vdClip.cone.eCond[j]! + sMax * (vdClip.cone.eHat[j]! - vdClip.cone.eCond[j]!);
    }
    expect(l2Norm(exitVec)).toBeCloseTo(1.0, 5);
    expect(clippedScene.pickBoxes.find((b) => b.partId === SIGMA_STEERING_PART_IDS.exitMarker)).toBeDefined();

    // 3D display marker for e_hat MUST be clipped strictly within `R_clip * WORLD_SCALE` of sphere origin
    const eHatBox = clippedScene.pickBoxes.find((b) => b.partId === SIGMA_STEERING_PART_IDS.pointEHat)!;
    expect(eHatBox).toBeDefined();
    const eHatCenter: Vec3 = [
      0.5 * (eHatBox.min[0] + eHatBox.max[0]),
      0.5 * (eHatBox.min[1] + eHatBox.max[1]),
      0.5 * (eHatBox.min[2] + eHatBox.max[2]),
    ];
    const distFromOrigin = Math.hypot(
      eHatCenter[0] - SIGMA_STEERING_SPHERE_ORIGIN[0],
      eHatCenter[1] - SIGMA_STEERING_SPHERE_ORIGIN[1],
      eHatCenter[2] - SIGMA_STEERING_SPHERE_ORIGIN[2],
    );
    expect(distFromOrigin).toBeLessThanOrEqual(2.5 * SIGMA_STEERING_WORLD_SCALE + 1e-4);

    // Tighter custom `rClip = 1.6` shrinks the 3D clipped display radius accordingly
    const tighterScene = buildSigmaSteeringScene(session, {
      subtab: 'cfg',
      w: 8.0,
      tau: 0.12,
      rClip: 1.6,
      samplerKind: 'U2_ddim',
    });
    assertSigmaSceneHealthy(tighterScene, 'steering:rclip-1.6', VIEW_64K_BUDGET);
    const tightBox = tighterScene.pickBoxes.find((b) => b.partId === SIGMA_STEERING_PART_IDS.pointEHat)!;
    const tightDist = Math.hypot(
      0.5 * (tightBox.min[0] + tightBox.max[0]) - SIGMA_STEERING_SPHERE_ORIGIN[0],
      0.5 * (tightBox.min[1] + tightBox.max[1]) - SIGMA_STEERING_SPHERE_ORIGIN[1],
      0.5 * (tightBox.min[2] + tightBox.max[2]) - SIGMA_STEERING_SPHERE_ORIGIN[2],
    );
    expect(tightDist).toBeLessThanOrEqual(1.6 * SIGMA_STEERING_WORLD_SCALE + 1e-4);

    // Emerald unsteered siphon invariants (`e_fb === e_c` invariant across varying `(w, tau)`)
    const mildScene = buildSigmaSteeringScene(session, {
      subtab: 'self_cond',
      w: 1.0,
      tau: 1.0,
      samplerKind: 'U2_ddim',
    });
    assertSigmaSceneHealthy(mildScene, 'steering:siphon-mild', VIEW_64K_BUDGET);
    const ecPlateClipped = readAtlasRegionRValues(clippedScene, 'a15_plate_ec');
    const ecPlateMild = readAtlasRegionRValues(mildScene, 'a15_plate_ec');
    const eHatPlateClipped = readAtlasRegionRValues(clippedScene, 'a15_plate_ehat');
    const eHatPlateMild = readAtlasRegionRValues(mildScene, 'a15_plate_ehat');
    // Unsteered e_c plate is bit-identical regardless of steering strength, while e_hat shifts dramatically!
    expect(Array.from(ecPlateClipped)).toEqual(Array.from(ecPlateMild));
    expect(countFloatDiffs(eHatPlateClipped, eHatPlateMild, 1e-2)).toBeGreaterThan(0);

    const siphonMeta = mildScene.pickMetaByPartId[SIGMA_STEERING_PART_IDS.siphonEFb];
    expect(siphonMeta).toBeDefined();
    expect(siphonMeta!.badge).toContain('e_fb === e_c');
    expect(siphonMeta!.summary).toContain('NEVER e_hat');
    expect((mildScene.viewData as SteeringViewTelemetry).unsteeredSelfCondCarried).toBe(true);

    // Visual Gate 1 spatial clearance & CRN cache precision guards:
    // A-41 CRN sampler stage sits cleanly to the right of the `R_clip = 2.5` cone radius (`3.875`),
    // and sub-5e-4 `tau` parameter sweeps never coalesce inside the CRN comparator cache.
    const lmA41 = clippedScene.landmarks.find((l) => l.id === 'steering_lm_a41');
    expect(lmA41).toBeDefined();
    expect(lmA41!.align).toBe('right');
    expect(lmA41!.world[0]).toBeGreaterThan(2.5 * SIGMA_STEERING_WORLD_SCALE + 2.0);

    const fineA = buildSigmaSteeringScene(session, {
      subtab: 'sampler',
      w: 2.0,
      tau: 0.7501,
      samplerKind: 'U2_ddim',
    });
    const fineB = buildSigmaSteeringScene(session, {
      subtab: 'sampler',
      w: 2.0,
      tau: 0.7504,
      samplerKind: 'U2_ddim',
    });
    const vdFineA = fineA.viewData as SteeringViewTelemetry;
    const vdFineB = fineB.viewData as SteeringViewTelemetry;
    expect(vdFineA.samplerTracks[1]!.finalZtNorm).not.toBe(vdFineB.samplerTracks[1]!.finalZtNorm);
  });

  it('guards resolveSteeringState against mismatched trace scale/weightHash and aligns Mode A_prime dmdSelfCondFlag=0 override in View 4 A-45 drag', () => {
    // 1. View 3 defensive trace scale/weightHash check
    const session3b = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session3b.stepModeA({ numSteps: 2, guidanceScale: 2.0, scoreTemp: 0.75, sampler: 'U2_ddim' });
    const branch3b = session3b.getActiveBranch() as unknown as {
      lastModeATrace?: { scale: string; weightHash: string };
    };
    const origTrace = branch3b.lastModeATrace;
    expect(origTrace).toBeDefined();
    branch3b.lastModeATrace = { ...(origTrace as object), scale: '8b', weightHash: 'stale_hash' } as unknown as {
      scale: string;
      weightHash: string;
    };
    const fallbackScene = buildSigmaSteeringScene(session3b, { subtab: 'cfg', w: 2.0, tau: 0.75 });
    assertSigmaSceneHealthy(fallbackScene, 'steering:stale-trace-fallback', VIEW_64K_BUDGET);
    branch3b.lastModeATrace = origTrace;

    // 2. View 4 Mode A_prime per-call `dmdSelfCondFlag: 0` override on a `policy.dmdSelfCondFlag === 1` branch
    const sessionDmd = makeSession({ scale: '3b', mode: 'A_prime', prefill: true });
    expect(sessionDmd.getActiveBranch().policy.dmdSelfCondFlag).toBe(1);
    sessionDmd.stepModeAPrime({
      numPhases: 4,
      dmdSelfCondFlag: 0,
      commitStride: 4,
    });
    const tinyDeltaZ = new Float64Array(16);
    tinyDeltaZ[0] = 1e-8;
    const tinyDragScene = buildSigmaFormationScene(sessionDmd, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'ExactMiniature',
      draggedSlotIndex: 5,
      dragDeltaZ: tinyDeltaZ,
    });
    assertSigmaSceneHealthy(tinyDragScene, 'formation:dmd-override-tiny-drag', VIEW_128K_BUDGET);
    const tinyDragVd = tinyDragScene.viewData as FormationViewTelemetry;
    expect(tinyDragVd.lookaheadDrag).not.toBeNull();
    expect(tinyDragVd.lookaheadDrag!.maxCommittedSlotProbDelta).toBeLessThan(1e-5);
  });
});

// ============================================================================
// 2. VIEW 4 (`FORMATION & BRAIDS`) EXHAUSTIVE TESTS
// ============================================================================

describe('2. View 4 (Formation & Braids) — True Z/Y Swap, Piecewise-Linear, A-43, Guard #1, A-45, A-77 & A-44', () => {
  it('proves TRUE Z/Y-data-buffer swap between trajectory and stability while keeping cameraPreset 100% identical (NEVER a camera rotation!)', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 6, guidanceScale: 1.5, scoreTemp: 0.85, sampler: 'U2_ddim' });
    const kvSnap = snapshotKvBits(session.getActiveBranch().kvCache);

    const trajScene = buildSigmaFormationScene(session, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'ExactMiniature',
    });
    const stabScene = buildSigmaFormationScene(session, {
      zAxisMode: 'stability',
      commitStrideS: 4,
      source: 'ExactMiniature',
    });

    assertSigmaSceneHealthy(trajScene, 'formation:trajectory', VIEW_128K_BUDGET);
    assertSigmaSceneHealthy(stabScene, 'formation:stability', VIEW_128K_BUDGET);
    assertZeroForbiddenStringsDeep(trajScene, 'formation:trajectory');
    assertZeroForbiddenStringsDeep(stabScene, 'formation:stability');
    assertKvBitIdentical(session.getActiveBranch().kvCache, kvSnap, 'formation:z-swap');

    expect(trajScene.atlas.width).toBe(128);
    expect(trajScene.atlas.height).toBe(128);
    expect(trajScene.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);
    expect(stabScene.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);

    // 1. Camera preset & bounding envelope MUST be 100% identical (ZERO camera rotation!)
    expect(stabScene.cameraPreset.azimuthDeg).toBe(trajScene.cameraPreset.azimuthDeg);
    expect(stabScene.cameraPreset.elevationDeg).toBe(trajScene.cameraPreset.elevationDeg);
    expect(stabScene.cameraPreset.distanceScale).toBe(trajScene.cameraPreset.distanceScale);
    expect(stabScene.cameraPreset.targetOffset).toEqual(trajScene.cameraPreset.targetOffset);
    expect(stabScene.cameraPreset.bounds).toEqual(trajScene.cameraPreset.bounds);
    expect(stabScene.bounds).toEqual(trajScene.bounds);

    // 2. Geometry vertex buffers AND RG32F atlas MUST genuinely change!
    expect(countFloatDiffs(trajScene.lines, stabScene.lines, 1e-4)).toBeGreaterThan(0);
    expect(countFloatDiffs(trajScene.solids, stabScene.solids, 1e-4)).toBeGreaterThan(0);
    expect(countFloatDiffs(trajScene.atlas.data, stabScene.atlas.data, 1e-4)).toBeGreaterThan(0);
    expect(stabScene.atlasContentKey).not.toBe(trajScene.atlasContentKey);

    // 3. Telemetry and active-elevation atlas verify exact data semantics (`q_1^T z_t` vs `||e_c||_2 in [0, 1]`)
    const trajVd = trajScene.viewData as FormationViewTelemetry;
    const stabVd = stabScene.viewData as FormationViewTelemetry;
    expect(trajVd.zAxisMode).toBe('trajectory');
    expect(stabVd.zAxisMode).toBe('stability');
    expect(trajVd.zAxisSwappedDataBuffer).toBe(true);
    expect(stabVd.zAxisSwappedDataBuffer).toBe(true);

    const activeTraj = readAtlasRegionRValues(trajScene, 'formation_elevation_active');
    const refProjQ1 = readAtlasRegionRValues(trajScene, 'formation_traj_proj_q1');
    const activeStab = readAtlasRegionRValues(stabScene, 'formation_elevation_active');
    const refStabEc = readAtlasRegionRValues(stabScene, 'formation_stability_ec_norm');

    expect(Array.from(activeTraj)).toEqual(Array.from(refProjQ1));
    expect(Array.from(activeStab)).toEqual(Array.from(refStabEc));
    for (let i = 0; i < activeStab.length; i += 1) {
      expect(activeStab[i]!).toBeGreaterThanOrEqual(0);
      expect(activeStab[i]!).toBeLessThanOrEqual(1.0 + 1e-6);
    }

    // Verify back-to-front translucent sorting callback works and flips across +Z <-> -Z
    expect(trajScene.sortTranslucentForCamera).toBeDefined();
    const posMesh = trajScene.sortTranslucentForCamera!([0, 4, 24]);
    const negMesh = trajScene.sortTranslucentForCamera!([0, 4, -24]);
    expect(posMesh.indices.length).toBe(trajScene.flatFlowIndices.length);
    expect(negMesh.indices.length).toBe(trajScene.flatFlowIndices.length);
    const zFirstPos = triangleCentroidZ(posMesh.vertices, posMesh.indices, 0);
    const zLastPos = triangleCentroidZ(posMesh.vertices, posMesh.indices, posMesh.indices.length / 3 - 1);
    const zFirstNeg = triangleCentroidZ(negMesh.vertices, negMesh.indices, 0);
    const zLastNeg = triangleCentroidZ(negMesh.vertices, negMesh.indices, negMesh.indices.length / 3 - 1);
    expect(zFirstPos).toBeLessThan(zLastPos);
    expect(zFirstNeg).toBeGreaterThan(zLastNeg);
  });

  it('proves strictly piecewise-linear step-to-step segments (NO cubic splines) for U1/U2 and jump stems for U3', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    const numSteps = 5;
    session.stepModeA({ numSteps, guidanceScale: 1.0, scoreTemp: 1.0, sampler: 'U2_ddim' });

    const scene = buildSigmaFormationScene(session, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'ExactMiniature',
    });
    assertSigmaSceneHealthy(scene, 'formation:piecewise-linear', VIEW_128K_BUDGET);
    const vd = scene.viewData as FormationViewTelemetry;
    expect(vd.renderingGeometry).toBe('piecewise_linear');
    expect(vd.numSteps).toBe(numSteps);

    // Exact expected discrete step Z-coordinates (`Z_HALF_SPAN = 3.4`, `evalSteps = numSteps + 1`)
    const stepCount = numSteps + 1;
    const zHalfSpan = 3.4;
    const expectedZs = Array.from(
      { length: stepCount },
      (_, k) => -zHalfSpan + (k / (stepCount - 1)) * (2 * zHalfSpan),
    );
    const slotPitch = 1.25;

    // Inspect raw `scene.lines` buffer (`LINE_INSTANCE_FLOATS = 18`: `[ax,ay,az, bx,by,bz, ...]`)
    // For EVERY slot j, verify there are EXACTLY `numSteps` straight segments spanning `z_k -> z_{k+1}`
    // with ZERO intermediate spline-subdivision vertices!
    for (let j = 0; j < vd.blockSize; j += 1) {
      const xj = (j - (vd.blockSize - 1) * 0.5) * slotPitch;
      const trackSegs: Array<{ az: number; bz: number; ay: number; by: number }> = [];

      for (let i = 0; i < scene.lineCount; i += 1) {
        const off = i * LINE_INSTANCE_FLOATS;
        const ax = scene.lines[off]!;
        const ay = scene.lines[off + 1]!;
        const az = scene.lines[off + 2]!;
        const bx = scene.lines[off + 3]!;
        const by = scene.lines[off + 4]!;
        const bz = scene.lines[off + 5]!;

        // Elevated track segments lie strictly at x = xj, y >= 0.65, and connect consecutive steps (az != bz)
        if (
          Math.abs(ax - xj) < 1e-4 &&
          Math.abs(bx - xj) < 1e-4 &&
          ay >= 0.6 &&
          by >= 0.6 &&
          Math.abs(bz - az) > 1e-4
        ) {
          trackSegs.push({ az, bz, ay, by });
        }
      }

      expect(trackSegs, `Slot ${j} must have exact ${numSteps} piecewise-linear segments (0 splines)`).toHaveLength(
        numSteps,
      );
      for (let k = 0; k < numSteps; k += 1) {
        expect(trackSegs[k]!.az).toBeCloseTo(expectedZs[k]!, 4);
        expect(trackSegs[k]!.bz).toBeCloseTo(expectedZs[k + 1]!, 4);
      }
    }

    // U3 Phased DMD (`mode: 'A_prime'`) emits discrete vertical jump stems (not smooth splines)
    const dmdSession = makeSession({ scale: '3b', mode: 'A_prime', prefill: true });
    dmdSession.stepModeAPrime({ numPhases: 4, dmdVariant: 'paper_alg3_M' });
    const dmdScene = buildSigmaFormationScene(dmdSession, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'ExactMiniature',
    });
    assertSigmaSceneHealthy(dmdScene, 'formation:u3-jump-stems', VIEW_128K_BUDGET);
    assertZeroForbiddenStringsDeep(dmdScene, 'formation:u3-jump-stems');
    const dmdVd = dmdScene.viewData as FormationViewTelemetry;
    expect(dmdVd.samplerKind).toBe('U3_phased_dmd');
    expect(dmdVd.renderingGeometry).toBe('jump_stems');

    // Confirm vertical jump stems (`ax === bx === xj`, `az === bz === z_k`, rising from braid deck `y ~ 0.16`)
    const x0 = -(dmdVd.blockSize - 1) * 0.5 * slotPitch;
    let verticalStemsSlot0 = 0;
    for (let i = 0; i < dmdScene.lineCount; i += 1) {
      const off = i * LINE_INSTANCE_FLOATS;
      const ax = dmdScene.lines[off]!;
      const ay = dmdScene.lines[off + 1]!;
      const az = dmdScene.lines[off + 2]!;
      const bx = dmdScene.lines[off + 3]!;
      const by = dmdScene.lines[off + 4]!;
      const bz = dmdScene.lines[off + 5]!;
      if (
        Math.abs(ax - x0) < 1e-4 &&
        Math.abs(bx - x0) < 1e-4 &&
        Math.abs(az - bz) < 1e-4 &&
        ay < 0.25 &&
        by >= 0.65
      ) {
        verticalStemsSlot0 += 1;
      }
    }
    expect(verticalStemsSlot0).toBe(dmdVd.numSteps + 1);
  });

  it('proves A-43 braid mass conservation (sum Top-K + Other === 1.0 at every step) and zero mid-window hard freezing', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 6, guidanceScale: 1.5, scoreTemp: 0.9, sampler: 'U2_ddim' });

    for (const source of ['ExactMiniature', 'AnalyticPosterior'] as const) {
      for (const topKBraids of [1, 2, 4] as const) {
        const scene = buildSigmaFormationScene(session, {
          zAxisMode: 'trajectory',
          commitStrideS: 4,
          source,
          topKBraids,
        });
        assertSigmaSceneHealthy(scene, `formation:a43:${source}:K${topKBraids}`, VIEW_128K_BUDGET);
        const vd = scene.viewData as FormationViewTelemetry;

        expect(vd.midWindowHardFrozenSlots).toBe(0);
        expect(vd.topKBraids).toBe(topKBraids);
        expect(vd.maxBraidMassConservationError).toBeLessThanOrEqual(1e-6);

        const evalSteps = vd.numSteps + 1;
        for (let j = 0; j < vd.blockSize; j += 1) {
          const slotRibbons = vd.braids.filter((b) => b.slotIndex === j);
          expect(slotRibbons).toHaveLength(topKBraids + 1);

          const tokenRibbons = slotRibbons.filter((b) => !b.isOtherMassRibbon);
          const otherRibbons = slotRibbons.filter((b) => b.isOtherMassRibbon);
          expect(tokenRibbons).toHaveLength(topKBraids);
          expect(otherRibbons).toHaveLength(1);
          expect(otherRibbons[0]!.tokenId).toBeNull();
          expect(otherRibbons[0]!.tokenText).toBe('Other');

          for (let k = 0; k < evalSteps; k += 1) {
            let sum = 0;
            for (const rib of slotRibbons) {
              const p = rib.stepProbs[k]!;
              expect(Number.isFinite(p)).toBe(true);
              expect(p).toBeGreaterThanOrEqual(0);
              expect(p).toBeLessThanOrEqual(1.0 + 1e-6);
              sum += p;
            }
            expect(
              Math.abs(sum - 1.0),
              `${source} K=${topKBraids} slot=${j} step=${k} mass conservation`,
            ).toBeLessThanOrEqual(1e-6);
          }
        }

        // Also check the packed `formation_braid_probs` RG32F atlas rows sum to 1.0 per slot!
        const braidAtlas = readAtlasRegionRValues(scene, 'formation_braid_probs');
        const reg = scene.atlasAudit.regions.find((r) => r.id === 'formation_braid_probs')!;
        const perSlotCols = topKBraids + 1;
        for (let r = 0; r < reg.rows; r += 1) {
          for (let j = 0; j < vd.blockSize; j += 1) {
            let rowSlotSum = 0;
            for (let b = 0; b < perSlotCols; b += 1) {
              rowSlotSum += braidAtlas[r * reg.cols + j * perSlotCols + b]!;
            }
            expect(Math.abs(rowSlotSum - 1.0)).toBeLessThan(1e-5);
          }
        }
      }
    }
  });

  it('proves Guard #1 0.9 post-hoc stabilization ranks (lowest-rank competition ties + NEVER >= 0.9 badge when terminal prob < 0.9)', () => {
    // 1. Live ExactMiniature & AnalyticPosterior stabilization consistency check
    const liveSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    liveSession.stepModeA({ numSteps: 6, guidanceScale: 1.5, sampler: 'U2_ddim' });
    for (const source of ['ExactMiniature', 'AnalyticPosterior'] as const) {
      const scene = buildSigmaFormationScene(liveSession, { source, commitStrideS: 4 });
      assertSigmaSceneHealthy(scene, `formation:guard1-live:${source}`, VIEW_128K_BUDGET);
      const vd = scene.viewData as FormationViewTelemetry;
      expect(vd.stabilization).toHaveLength(vd.blockSize);

      let manualNeverCount = 0;
      for (const entry of vd.stabilization) {
        if (entry.terminalProb < 0.9) {
          expect(entry.neverStabilized).toBe(true);
          expect(entry.stabilizationStep).toBeNull();
          expect(entry.competitionRank).toBeNull();
          expect(entry.badge).toBe(SIGMA_STABILIZATION_NEVER_BADGE);
          manualNeverCount += 1;
        } else {
          expect(entry.neverStabilized).toBe(false);
          expect(entry.stabilizationStep).not.toBeNull();
          expect(entry.competitionRank).not.toBeNull();
          expect(entry.competitionRank!).toBeGreaterThanOrEqual(1);
        }
      }
      expect(vd.neverStabilizedCount).toBe(manualNeverCount);
    }

    // 2. Deterministic Guard #1 competition-tie + post-hoc suffix + `NEVER >= 0.9` proof inside `buildSigmaFormationScene`:
    //    - Slots 0 & 2 stabilize at k*=1 -> tied lowest rank #1, #1
    //    - Slot 1 stabilizes at k*=2     -> skips #2, receives rank #3
    //    - Slot 3 dips below 0.9 at k=2 then recovers at k*=3 -> rank #4 (strict retrospective suffix rule!)
    //    - Slots 4..7 finish at p=0.62 < 0.9 -> NEVER >= 0.9, competitionRank === null
    const craftedSession = makeSession({ scale: '3b', mode: 'A', prefill: true });
    craftedSession.stepModeA({ numSteps: 3, guidanceScale: 1.0, sampler: 'U2_ddim' });
    const branch = craftedSession.getActiveBranch();
    const baseTrace = branch.lastModeATrace!;
    const weights3b = craftedSession.getWeightsForScale('3b');
    const V = weights3b.config.vocabSize;
    const dE = weights3b.config.latentDim;
    const L = baseTrace.blockSize; // 8

    // Eval steps k = 0, 1, 2 (in trace.steps) and k = 3 (terminalReadout)
    const targetWinProbBySlotStep: readonly (readonly [number, number, number, number])[] = [
      [0.45, 0.94, 0.96, 0.98], // slot 0 -> k*=1, rank #1 (tied with slot 2)
      [0.40, 0.72, 0.93, 0.97], // slot 1 -> k*=2, rank #3 (skips #2!)
      [0.50, 0.92, 0.95, 0.99], // slot 2 -> k*=1, rank #1 (tied with slot 0)
      [0.40, 0.93, 0.55, 0.95], // slot 3 -> dips at k=2, so k*=3, rank #4!
      [0.35, 0.50, 0.60, 0.62], // slot 4 -> NEVER >= 0.9
      [0.30, 0.48, 0.58, 0.62], // slot 5 -> NEVER >= 0.9
      [0.32, 0.52, 0.61, 0.62], // slot 6 -> NEVER >= 0.9
      [0.28, 0.45, 0.55, 0.62], // slot 7 -> NEVER >= 0.9
    ];

    const makeCraftedProbs = (stepK: number): {
      probs: Float32Array;
      argmax: Int32Array;
      maxProbs: Float32Array;
      expectedEmbed: Float32Array;
      expectedEmbedNorms: Float32Array;
    } => {
      const probs = new Float32Array(L * V);
      const argmax = new Int32Array(L);
      const maxProbs = new Float32Array(L);
      const expectedEmbed = new Float32Array(L * dE);
      const expectedEmbedNorms = new Float32Array(L);
      for (let j = 0; j < L; j += 1) {
        const winTok = 64 + j;
        const pWin = targetWinProbBySlotStep[j]![stepK]!;
        const pRest = (1.0 - pWin) / (V - 1);
        for (let v = 0; v < V; v += 1) {
          const p = v === winTok ? pWin : pRest;
          probs[j * V + v] = p;
          for (let d = 0; d < dE; d += 1) {
            expectedEmbed[j * dE + d] = expectedEmbed[j * dE + d]! + p * weights3b.eTilde[v * dE + d]!;
          }
        }
        argmax[j] = winTok;
        maxProbs[j] = pWin;
        let normSq = 0;
        for (let d = 0; d < dE; d += 1) {
          const val = expectedEmbed[j * dE + d]!;
          normSq += val * val;
        }
        expectedEmbedNorms[j] = Math.sqrt(normSq);
      }
      return { probs, argmax, maxProbs, expectedEmbed, expectedEmbedNorms };
    };

    const craftedSteps = baseTrace.steps.map((st, k) => {
      const c = makeCraftedProbs(k);
      return {
        ...st,
        probs: c.probs,
        argmaxTokenIds: c.argmax,
        maxProbs: c.maxProbs,
        eCond: c.expectedEmbed,
        eC: c.expectedEmbed,
        expectedEmbedNorms: c.expectedEmbedNorms,
      };
    });
    const termCrafted = makeCraftedProbs(3);
    const craftedTrace: SigmaModeATraceResult = {
      ...baseTrace,
      steps: craftedSteps,
      terminalReadout: {
        ...baseTrace.terminalReadout,
        terminalMapBypassed: false,
        probs: termCrafted.probs,
        argmaxTokenIds: termCrafted.argmax,
        maxProbs: termCrafted.maxProbs,
        expectedEmbed: termCrafted.expectedEmbed,
        expectedEmbedNorms: termCrafted.expectedEmbedNorms,
      },
    };
    branch.lastModeATrace = craftedTrace;

    const stabScene = buildSigmaFormationScene(craftedSession, {
      zAxisMode: 'stability',
      commitStrideS: 4,
      source: 'ExactMiniature',
    });
    assertSigmaSceneHealthy(stabScene, 'formation:guard1-crafted', VIEW_128K_BUDGET);
    assertZeroForbiddenStringsDeep(stabScene, 'formation:guard1-crafted');

    const vd = stabScene.viewData as FormationViewTelemetry;
    expect(vd.neverStabilizedCount).toBe(4);
    expect(vd.stabilization.map((e) => e.stabilizationStep)).toEqual([
      1, 2, 1, 3, null, null, null, null,
    ]);
    expect(vd.stabilization.map((e) => e.competitionRank)).toEqual([
      1, 3, 1, 4, null, null, null, null,
    ]);
    expect(vd.stabilization.map((e) => e.neverStabilized)).toEqual([
      false, false, false, false, true, true, true, true,
    ]);
    for (let j = 4; j < 8; j += 1) {
      expect(vd.stabilization[j]!.badge).toBe(SIGMA_STABILIZATION_NEVER_BADGE);
      expect(stabScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.slotStabilization(j)]!.badge).toBe(
        SIGMA_STABILIZATION_NEVER_BADGE,
      );
    }
    expect(stabScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.slotStabilization(0)]!.badge).toBe(
      'RANK #1 (k*=1)',
    );
    expect(stabScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.slotStabilization(1)]!.badge).toBe(
      'RANK #3 (k*=2)',
    );
    expect(stabScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.slotStabilization(2)]!.badge).toBe(
      'RANK #1 (k*=1)',
    );
    expect(stabScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.slotStabilization(3)]!.badge).toBe(
      'RANK #4 (k*=3)',
    );
  });

  it('proves A-45 doomed trailing-slot (i* >= S) drag perturbs committed slots j < S under BOTH ExactMiniature and AnalyticPosterior', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 6, guidanceScale: 1.5, scoreTemp: 0.9, sampler: 'U2_ddim' });
    const kvSnap = snapshotKvBits(session.getActiveBranch().kvCache);

    const tinyDeltaZ = new Float64Array(16);
    tinyDeltaZ[0] = 1e-8; // Above non-zero guard (||dz||^2 = 1e-16 > 1e-18), vanishing perturbation control

    const dragDeltaZ = new Float64Array(16);
    for (let d = 0; d < 16; d += 1) {
      dragDeltaZ[d] = (d % 2 === 0 ? 1.35 : -1.15) * (1 + 0.05 * d);
    }

    // Confirm default commitAfterWindow=true advanced KV cache past the pre-commit window prefix!
    const preCommitLen = session.getActiveBranch().lastModeATrace!.steps[0]!.coord.kvMaterializedLen;
    expect(session.getActiveBranch().kvCache.materializedLen).toBeGreaterThan(preCommitLen);

    for (const source of ['ExactMiniature', 'AnalyticPosterior'] as const) {
      const idleScene = buildSigmaFormationScene(session, {
        zAxisMode: 'trajectory',
        commitStrideS: 4,
        source,
      });
      const tinyDragScene = buildSigmaFormationScene(session, {
        zAxisMode: 'trajectory',
        commitStrideS: 4,
        source,
        draggedSlotIndex: 6,
        dragDeltaZ: tinyDeltaZ,
      });
      const dragScene = buildSigmaFormationScene(session, {
        zAxisMode: 'trajectory',
        commitStrideS: 4,
        source,
        draggedSlotIndex: 6, // Doomed trailing slot i* = 6 >= S = 4!
        dragDeltaZ,
      });

      assertSigmaSceneHealthy(idleScene, `formation:a45-idle:${source}`, VIEW_128K_BUDGET);
      assertSigmaSceneHealthy(tinyDragScene, `formation:a45-tiny:${source}`, VIEW_128K_BUDGET);
      assertSigmaSceneHealthy(dragScene, `formation:a45-drag:${source}`, VIEW_128K_BUDGET);
      assertZeroForbiddenStringsDeep(dragScene, `formation:a45-drag:${source}`);
      assertKvBitIdentical(session.getActiveBranch().kvCache, kvSnap, `formation:a45:${source}`);

      const idleVd = idleScene.viewData as FormationViewTelemetry;
      const tinyVd = tinyDragScene.viewData as FormationViewTelemetry;
      const dragVd = dragScene.viewData as FormationViewTelemetry;

      // Control assertion: vanishing perturbation ||dragDeltaZ|| = 1e-8 MUST yield delta -> 0
      // (proving exact pre-commit KV prefix rewind & RoPE alignment with zero post-commit future-token leak!)
      expect(tinyVd.lookaheadDrag).not.toBeNull();
      const tinyDrag = tinyVd.lookaheadDrag!;
      expect(
        tinyDrag.maxCommittedSlotProbDelta,
        `${source}: vanishing dragDeltaZ must produce near-zero prob delta (no KV/RoPE mismatch)`,
      ).toBeLessThan(1e-5);
      expect(
        tinyDrag.maxCommittedSlotEmbedDelta,
        `${source}: vanishing dragDeltaZ must produce near-zero embed delta (no KV/RoPE mismatch)`,
      ).toBeLessThan(1e-5);
      expect(tinyDrag.committedArgmaxFlipped).toBe(false);

      expect(idleVd.lookaheadDrag).toBeNull();
      expect(idleVd.committedSlotCount).toBe(4);
      expect(idleVd.discardedLookaheadCount).toBe(4);
      expect(idleVd.trueNfePerToken).toBeCloseTo((idleVd.numSteps + 1) / 4, 8);
      expect(idleVd.nominalNfePerToken).toBeCloseTo(idleVd.numSteps / 4, 8);
      expect(idleVd.trueNfePerToken).toBeGreaterThan(idleVd.nominalNfePerToken);

      expect(dragVd.lookaheadDrag).not.toBeNull();
      const drag = dragVd.lookaheadDrag!;
      expect(drag.draggedSlotIndex).toBe(6);
      expect(drag.isDoomedTrailingSlot).toBe(true);
      expect(drag.perSlotProbDelta).toHaveLength(dragVd.blockSize);
      // Doomed trailing slot i* = 6 MUST genuinely perturb committed prefix slots j < 4!
      expect(drag.maxCommittedSlotProbDelta, `${source}: doomed slot must perturb prefix probs`).toBeGreaterThan(
        Math.max(1e-4, tinyDrag.maxCommittedSlotProbDelta * 100),
      );
      expect(drag.maxCommittedSlotEmbedDelta, `${source}: doomed slot must perturb prefix embeds`).toBeGreaterThan(
        Math.max(1e-4, tinyDrag.maxCommittedSlotEmbedDelta * 100),
      );
      const prefixDeltas = drag.perSlotProbDelta.slice(0, 4);
      expect(Math.max(...prefixDeltas)).toBeCloseTo(drag.maxCommittedSlotProbDelta, 8);
      expect(Math.max(...prefixDeltas)).toBeGreaterThan(0);

      // Atlas reflects live A-45 delta values and changes content key
      expect(dragScene.atlasContentKey).not.toBe(idleScene.atlasContentKey);
      const deltaAtlas = readAtlasRegionRValues(dragScene, 'formation_a45_drag_delta');
      let maxPrefixAtlasDelta = 0;
      for (let j = 0; j < 4; j += 1) {
        if (deltaAtlas[j]! > maxPrefixAtlasDelta) maxPrefixAtlasDelta = deltaAtlas[j]!;
      }
      expect(maxPrefixAtlasDelta).toBeGreaterThan(0);
      expect(dragScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.a45DeltaSheet]!.badge).toBe(
        'DOOMED SLOT COUPLED TO PREFIX',
      );
    }

    // Verify full-block commit (`S = L' = 8`) yields 0 discarded lookahead slots
    const fullCommitScene = buildSigmaFormationScene(session, {
      commitStrideS: 8,
      source: 'ExactMiniature',
    });
    assertSigmaSceneHealthy(fullCommitScene, 'formation:full-commit', VIEW_128K_BUDGET);
    const fullVd = fullCommitScene.viewData as FormationViewTelemetry;
    expect(fullVd.committedSlotCount).toBe(8);
    expect(fullVd.discardedLookaheadCount).toBe(0);
  });

  it('proves A-77 Analytic Posterior quarantine plaque, zero Op-FB link, and Markov-sufficiency Zero-SC invariance', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 6, guidanceScale: 1.5, sampler: 'U2_ddim' });

    const exactScene = buildSigmaFormationScene(session, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'ExactMiniature',
    });
    const a77Scene = buildSigmaFormationScene(session, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'AnalyticPosterior',
    });

    assertSigmaSceneHealthy(exactScene, 'formation:exact-vs-a77', VIEW_128K_BUDGET);
    assertSigmaSceneHealthy(a77Scene, 'formation:a77-quarantine', VIEW_128K_BUDGET);
    assertZeroForbiddenStringsDeep(a77Scene, 'formation:a77-quarantine');

    const exactVd = exactScene.viewData as SigmaFormationViewTelemetryEx;
    const a77Vd = a77Scene.viewData as SigmaFormationViewTelemetryEx;

    // Exact quarantine plaque on AnalyticPosterior, strictly absent on ExactMiniature
    expect(a77Vd.source).toBe('AnalyticPosterior');
    expect(a77Vd.quarantinePlaque).toBe(SIGMA_A77_QUARANTINE_PLAQUE);
    expect(a77Vd.quarantinePlaque).toBe(
      'ANALYTIC REFERENCE DENOISER — NOT A SIGMA TRANSFORMER FORWARD PASS',
    );
    expect(a77Vd.zeroScGuaranteed).toBe(true);
    expect(a77Scene.coord.trajectorySource).toBe('AnalyticPosterior');

    expect(exactVd.source).toBe('ExactMiniature');
    expect(exactVd.quarantinePlaque).toBeNull();
    expect(exactVd.zeroScGuaranteed).toBe(false);

    // Permanent quarantine badge & landmark surfaced in scene UI metadata
    expect(
      a77Scene.provenanceBadges.some((b) => b.label === SIGMA_A77_QUARANTINE_PLAQUE),
    ).toBe(true);
    const a77Lm = a77Scene.landmarks.find((l) => l.id === 'formation_lm_a77_quarantine');
    expect(a77Lm).toBeDefined();
    expect(a77Lm!.sublabel).toBe(SIGMA_A77_QUARANTINE_PLAQUE);
    expect(exactScene.landmarks.find((l) => l.id === 'formation_lm_a77_quarantine')).toBeUndefined();

    // Direct Markov-Sufficiency Zero-SC (`Op-FB`) proof: injecting a huge e_fb into A-77 yields 0.000000 delta!
    const weights = session.getWeightsForScale('3b');
    const a77Model = createA77ChainModel(weights.eTilde, 0x12345678, { blockSize: 8, latentDim: 16 });
    const hugeEFb = new Float32Array(8 * 16).fill(42.0);
    const rolloutNull = rolloutA77Trajectory(a77Model, {
      sampler: 'U2_ddim',
      timeGrid: 'G2_uniform_gamma',
      steps: 6,
      gammaBounds: weights.gammaBounds,
      bernsteinIncrements: weights.bernsteinIncrements,
      scoreTemp: 1.0,
      blockSize: 8,
      commitStride: 4,
      seed: 0xabcdef01,
      ignoredSelfCondEfb: null,
    });
    const rolloutHuge = rolloutA77Trajectory(a77Model, {
      sampler: 'U2_ddim',
      timeGrid: 'G2_uniform_gamma',
      steps: 6,
      gammaBounds: weights.gammaBounds,
      bernsteinIncrements: weights.bernsteinIncrements,
      scoreTemp: 1.0,
      blockSize: 8,
      commitStride: 4,
      seed: 0xabcdef01,
      ignoredSelfCondEfb: hugeEFb,
    });
    expect(rolloutNull.quarantinedFromBackbone).toBe(true);
    expect(rolloutHuge.quarantinedFromBackbone).toBe(true);
    expect(rolloutNull.badge).toBe(SIGMA_A77_QUARANTINE_PLAQUE);
    expect(rolloutHuge.badge).toBe(SIGMA_A77_QUARANTINE_PLAQUE);
    expect(rolloutHuge.terminalPosterior.probs).toEqual(rolloutNull.terminalPosterior.probs);
    expect(rolloutHuge.terminalPosterior.expectedEmbed).toEqual(rolloutNull.terminalPosterior.expectedEmbed);

    // Static check: `formationScene.ts` strictly quarantines A-77 with `ignoredSelfCondEfb: null` & zero `Op-FB` link
    const formationSrc = stripTypeScriptComments(
      readFileSync(resolve(process.cwd(), 'src/sigma/scene/formationScene.ts'), 'utf-8'),
    );
    expect(formationSrc).toContain('ignoredSelfCondEfb: null');
    expect(formationSrc).not.toMatch(/\bassembleLayer0Continuous\b/);
    expect(formationSrc).not.toMatch(/\brunBackboneForward\b/);
  });

  it('proves A-44 3-paradigm strip uses ZERO src/diffusion/ imports and packs live binary RG32F [MASK] hatching within <= 64 KiB', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 6, guidanceScale: 1.5, sampler: 'U2_ddim' });

    const collapsedScene = buildSigmaFormationScene(session, {
      showParadigmCompare: false,
      commitStrideS: 4,
    });
    const expandedScene = buildSigmaFormationScene(session, {
      showParadigmCompare: true,
      commitStrideS: 4,
      draggedSlotIndex: 6,
      dragDeltaZ: new Float64Array(16).fill(0.8),
    });

    assertSigmaSceneHealthy(collapsedScene, 'formation:a44-collapsed', VIEW_128K_BUDGET);
    assertSigmaSceneHealthy(expandedScene, 'formation:a44-expanded', VIEW_128K_BUDGET);
    assertZeroForbiddenStringsDeep(expandedScene, 'formation:a44-expanded');

    const collapsedVd = collapsedScene.viewData as FormationViewTelemetry;
    const expandedVd = expandedScene.viewData as FormationViewTelemetry;
    expect(collapsedVd.showParadigmCompare).toBe(false);
    expect(collapsedVd.maskedParadigmRef).toBeNull();
    expect(collapsedScene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.paradigmRail]).toBeDefined();

    expect(expandedVd.showParadigmCompare).toBe(true);
    expect(expandedVd.maskedParadigmRef).not.toBeNull();
    expect(expandedVd.maskedParadigmRef!.blockSize).toBe(expandedVd.blockSize);

    // All 3 paradigm sheets exist in pickBoxes, pickMeta, and RG32F atlas
    for (const partId of [
      SIGMA_FORMATION_PART_IDS.paradigmAr,
      SIGMA_FORMATION_PART_IDS.paradigmMasked,
      SIGMA_FORMATION_PART_IDS.paradigmSigma,
    ]) {
      expect(expandedScene.pickBoxes.find((b) => b.partId === partId)).toBeDefined();
      expect(expandedScene.pickMetaByPartId[partId]).toBeDefined();
      expect(expandedScene.atlasAudit.regions.find((r) => r.id === partId)).toBeDefined();
    }

    // Masked paradigm sheet is a live `SHEET_KIND_CAUSAL_SOFTMAX` with binary G in {0.0, 1.0} containing BOTH masked & unmasked texels!
    const maskedReg = expandedScene.atlasAudit.regions.find(
      (r) => r.id === SIGMA_FORMATION_PART_IDS.paradigmMasked,
    )!;
    expect(maskedReg.isMaskedSheet).toBe(true);
    const maskedSheetAudit = expandedScene.sheetMaskAuditMeta.find(
      (m) => m.regionId === SIGMA_FORMATION_PART_IDS.paradigmMasked,
    );
    expect(maskedSheetAudit).toBeDefined();
    expect(maskedSheetAudit!.sheetKind).toBe(SHEET_KIND_CAUSAL_SOFTMAX);
    expect(maskedSheetAudit!.hasLiveTexRect).toBe(true);

    const gVals = readAtlasRegionGValues(expandedScene, SIGMA_FORMATION_PART_IDS.paradigmMasked);
    let countMasked = 0;
    let countVisible = 0;
    for (let i = 0; i < gVals.length; i += 1) {
      expect(gVals[i] === 0.0 || gVals[i] === 1.0).toBe(true);
      if (gVals[i] === 1.0) countMasked += 1;
      if (gVals[i] === 0.0) countVisible += 1;
    }
    expect(countMasked, 'A-44 Discrete Masked strip must exhibit live [MASK] G=1.0 cells').toBeGreaterThan(0);
    expect(countVisible, 'A-44 Discrete Masked strip must exhibit unmasked G=0.0 cells').toBeGreaterThan(0);

    // Static isolation check: ZERO `src/diffusion/` imports in formationScene.ts or archReadouts.ts!
    for (const relPath of ['src/sigma/scene/formationScene.ts', 'src/sigma/archReadouts.ts']) {
      const code = stripTypeScriptComments(readFileSync(resolve(process.cwd(), relPath), 'utf-8'));
      expect(code, `${relPath} must contain ZERO diffusion imports`).not.toMatch(
        /from\s+['"][^'"]*(?:^|\/)diffusion(?:\/|['"])/,
      );
    }
  });
});

// ============================================================================
// 3. COMBINED 4-VIEW ATLAS BUDGET PROOF & UNIFIED DISPATCHER (`index.ts`)
// ============================================================================

describe('3. Unified 4-View Dispatcher (buildSigmaSpatialScene) & Combined 4-View Atlas Budget Proof', () => {
  it('routes all 4 True-3D views via buildSigmaSpatialScene and proves total combined atlas <= 458,752 B (448.00 KiB <= 512.00 KiB)', () => {
    // Verify barrel re-exports from all 6 submodules exist cleanly on `src/sigma/scene/index.ts`
    expect(SIGMA_MACRO_PART_IDS.layerNLCap).toBe('macro_layer_nl_cap');
    expect(SIGMA_REPR_DEFAULT_UNFOLD_T).toBe(0.55);
    expect(SIGMA_STEERING_PART_IDS.cone).toBe('steering_cone');
    expect(SIGMA_FORMATION_PART_IDS.guillotine).toBe('formation_stride_guillotine');
    expect(SIGMA_RMS_PROJECTED_RADIUS_LABEL).toContain('RMS projected radius');
    expect(Object.keys(SIGMA_SCENE_BUILDERS)).toEqual([...SIGMA_SPATIAL_3D_VIEW_IDS]);
    expect(SIGMA_SCENE_BUILDERS.macro).toBe(buildSigmaMacroScene);
    expect(SIGMA_SCENE_BUILDERS.representation).toBe(buildSigmaRepresentationScene);
    expect(SIGMA_SCENE_BUILDERS.steering).toBe(buildSigmaSteeringScene);
    expect(SIGMA_SCENE_BUILDERS.formation).toBe(buildSigmaFormationScene);

    for (const scale of ['3b', '8b'] as const) {
      const session = makeSession({ scale, mode: 'A', prefill: true });
      session.stepModeA({ numSteps: 4, guidanceScale: 2.0, scoreTemp: 0.75, sampler: 'U2_ddim' });
      const kvSnap = snapshotKvBits(session.getActiveBranch().kvCache);

      const macro = buildSigmaSpatialScene('macro', session, {
        focusLayerIndex: scale === '8b' ? 17 : 13,
        ablateLayerIndex: scale === '8b' ? 34 : 26,
        openingBeatMorph: 1.0,
      });
      const representation = buildSigmaSpatialScene('representation', session, {
        stage: 'geometry',
        basisMode: 'trajectory',
        a68RegKind: 'ms_susreg',
        a68Steps: 10,
      });
      const steering = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: 2.0,
        tau: 0.75,
        samplerKind: 'U2_ddim',
      });
      const formation = buildSigmaSpatialScene('formation', session, {
        zAxisMode: 'stability',
        commitStrideS: 4,
        source: 'ExactMiniature',
        showParadigmCompare: true,
        draggedSlotIndex: 6,
        dragDeltaZ: new Float64Array(16).fill(0.5),
      });

      const all4: readonly SigmaSpatialScene[] = [macro, representation, steering, formation];
      expect((macro.viewData as MacroViewTelemetry).kind).toBe('macro');
      expect((representation.viewData as RepresentationViewTelemetry).kind).toBe('representation');
      expect((steering.viewData as SteeringViewTelemetry).kind).toBe('steering');
      expect((formation.viewData as FormationViewTelemetry).kind).toBe('formation');

      // Per-view exact byte budgets
      expect(macro.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);
      expect(representation.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);
      expect(steering.atlas.data.byteLength).toBe(VIEW_64K_BUDGET);
      expect(formation.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);

      let combinedAtlasBytes = 0;
      for (const scene of all4) {
        const desc = getSigmaViewDescriptor(scene.viewId);
        assertSigmaSceneHealthy(scene, `4view:${scale}:${scene.viewId}`, desc.atlasBudgetBytes);
        assertZeroForbiddenStringsDeep(scene, `4view:${scale}:${scene.viewId}`);
        combinedAtlasBytes += scene.atlas.data.byteLength;
      }

      // Combined 4-View Atlas Budget Proof: 128 + 128 + 64 + 128 = 448.00 KiB = 458,752 B <= 512.00 KiB (524,288 B)!
      expect(combinedAtlasBytes).toBe(SIGMA_EXPECTED_4VIEW_ATLAS_BYTES);
      expect(combinedAtlasBytes).toBeLessThanOrEqual(458_752);
      expect(combinedAtlasBytes).toBeLessThanOrEqual(SIGMA_MAX_TOTAL_ATLAS_BYTES);

      // Bit-exact zero KV cache mutation across building all 4 Hero 3D views
      assertKvBitIdentical(session.getActiveBranch().kvCache, kvSnap, `4view:${scale}:kv-readonly`);
    }

    // Reject unknown runtime viewId cleanly with RangeError
    const errSession = makeSession({ scale: '3b', mode: 'A' });
    expect(() =>
      buildSigmaSpatialScene('invalid_view' as unknown as SigmaSpatial3DViewId, errSession),
    ).toThrow(RangeError);
  });
});

// ============================================================================
// 4. REAL 3D RAYCAST PICKING ROUND-TRIP ON VIEW 3 & VIEW 4
// ============================================================================

describe('4. Real 3D Raycast Picking Round-Trip (pickMacroBay -> pickHitToSigmaCell) on View 3 & View 4', () => {
  it('picks A-15 sheets, emerald siphon, cone markers, and sampler tracks in View 3 Steering via real pickMacroBay rays', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 3, guidanceScale: 2.0, scoreTemp: 0.7, sampler: 'U2_ddim' });
    const scene = buildSigmaSpatialScene('steering', session, {
      subtab: 'cfg',
      w: 2.4,
      tau: 0.65,
      samplerKind: 'U2_ddim',
    });

    // 1. Sheet-cell picking on all four `A-15` 1x16 `RG32F` plates
    const plateTargets: ReadonlyArray<{ readonly partId: string; readonly col: number }> = [
      { partId: SIGMA_STEERING_PART_IDS.plateEc, col: 3 },
      { partId: SIGMA_STEERING_PART_IDS.plateEu, col: 7 },
      { partId: SIGMA_STEERING_PART_IDS.plateZOverAlpha, col: 11 },
      { partId: SIGMA_STEERING_PART_IDS.plateEHat, col: 14 },
    ];
    for (const t of plateTargets) {
      const box = scene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `View 3 PickBox '${t.partId}' must exist`).toBeDefined();
      const ray = makeRayAtPickBox(box!, { row: 0, col: t.col, clearance: 0.2 });
      const hit = pickMacroBay(ray, scene.pickBoxes, []);
      expect(hit, `pickMacroBay must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);
      expect(hit!.isFascia).toBe(false);

      const decoded = pickHitToSigmaCell(hit, scene);
      expect(decoded, `pickHitToSigmaCell must decode '${t.partId}'`).not.toBeNull();
      expect(decoded!.viewId).toBe('steering');
      expect(decoded!.role).toBe('steering_plate');
      expect(decoded!.partId).toBe(t.partId);
      expect(decoded!.row).toBe(0);
      expect(decoded!.col).toBe(t.col);
      expect(decoded!.popover).toBeDefined();
      expect(findForbiddenSigmaString(decoded!.popover!.valueText)).toBeNull();
      expect(findForbiddenSigmaString(decoded!.title)).toBeNull();
      expect(findForbiddenSigmaString(decoded!.summary)).toBeNull();
    }

    // 2. Oriented cone plane picking (`steering_cone`)
    const coneBox = scene.pickBoxes.find((pb) => pb.partId === SIGMA_STEERING_PART_IDS.cone);
    expect(coneBox, `View 3 PickBox '${SIGMA_STEERING_PART_IDS.cone}' must exist`).toBeDefined();
    const coneRay = makeRayAtPickBox(coneBox!, { clearance: 0.25 });
    const coneHit = pickMacroBay(coneRay, scene.pickBoxes, []);
    expect(coneHit, 'pickMacroBay must hit steering_cone').not.toBeNull();
    expect(coneHit!.partId).toBe(SIGMA_STEERING_PART_IDS.cone);
    const coneDecoded = pickHitToSigmaCell(coneHit, scene)!;
    expect(coneDecoded.viewId).toBe('steering');
    expect(coneDecoded.role).toBe('steering_cone');
    expect(coneDecoded.title).toBe(SIGMA_STEERING_CONE_LABEL);

    // 3. 3D AABB picking on siphon, A-17 deck, sphere markers, and CRN sampler tracks
    const aabbTargets: ReadonlyArray<{ readonly partId: string; readonly expectedRole: string }> = [
      { partId: SIGMA_STEERING_PART_IDS.siphonEFb, expectedRole: 'feedback_loop' },
      { partId: SIGMA_STEERING_PART_IDS.a17Plinth, expectedRole: 'feedback_loop' },
      { partId: SIGMA_STEERING_PART_IDS.sphereUnit, expectedRole: 'sphere_anchor' },
      { partId: SIGMA_STEERING_PART_IDS.pointEc, expectedRole: 'sphere_ec' },
      { partId: SIGMA_STEERING_PART_IDS.pointEu, expectedRole: 'u_quarantine_lane' },
      { partId: SIGMA_STEERING_PART_IDS.pointZOverAlpha, expectedRole: 'sphere_zt' },
      { partId: SIGMA_STEERING_PART_IDS.pointEHat, expectedRole: 'steering_cone' },
      { partId: SIGMA_STEERING_PART_IDS.trackU1, expectedRole: 'sampler_track' },
      { partId: SIGMA_STEERING_PART_IDS.trackU2, expectedRole: 'sampler_track' },
      { partId: SIGMA_STEERING_PART_IDS.trackU3, expectedRole: 'sampler_track' },
    ];
    for (const t of aabbTargets) {
      const box = scene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `View 3 PickBox '${t.partId}' must exist`).toBeDefined();
      const hit = probeAabbPickBox(box!, scene.pickBoxes);
      expect(hit, `pickMacroBay must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);

      const decoded = pickHitToSigmaCell(hit, scene);
      expect(decoded).not.toBeNull();
      expect(decoded!.viewId).toBe('steering');
      expect(decoded!.role).toBe(t.expectedRole);
      expect(decoded!.partId).toBe(t.partId);
      expect(findForbiddenSigmaString(decoded!.title)).toBeNull();
      expect(findForbiddenSigmaString(decoded!.summary)).toBeNull();
    }

    // 3. Full perspective camera round-trip (`fitPerspectiveToBounds` -> `projectWorldToClientCss` -> `clientPointToRay` -> `pickMacroBay`)
    const eHatPlateBox = scene.pickBoxes.find((pb) => pb.partId === SIGMA_STEERING_PART_IDS.plateEHat)!;
    const metrics = makeViewportMetrics(0, 0, 1440, 900, 1, 0, 0);
    const pose = fitPerspectiveToBounds(
      scene.bounds,
      scene.cameraPreset.azimuthDeg,
      scene.cameraPreset.elevationDeg,
      metrics.innerWidth,
      metrics.innerHeight,
    );
    const camSnap = buildCameraSnapshot(pose, scene.bounds, metrics);
    const projected = projectWorldToClientCss(eHatPlateBox.frame!.center, camSnap);
    expect(projected.visible).toBe(true);
    const screenRay = clientPointToRay(projected.x, projected.y, camSnap);
    const screenHit = pickMacroBay(screenRay, scene.pickBoxes, []);
    expect(screenHit).not.toBeNull();
    expect(screenHit!.partId).toBe(SIGMA_STEERING_PART_IDS.plateEHat);
    const screenDecoded = pickHitToSigmaCell(screenHit, scene)!;
    expect(screenDecoded.viewId).toBe('steering');
    expect(screenDecoded.role).toBe('steering_plate');
  });

  it('picks floor elevation sheet, A-45 delta sheet, Guillotine, braids, tracks, drag handles, and A-44 masked cells in View 4 Formation', () => {
    const session = makeSession({ scale: '3b', mode: 'A', prefill: true });
    session.stepModeA({ numSteps: 6, guidanceScale: 1.5, sampler: 'U2_ddim' });
    const scene = buildSigmaSpatialScene('formation', session, {
      zAxisMode: 'trajectory',
      commitStrideS: 4,
      source: 'ExactMiniature',
      draggedSlotIndex: 6,
      dragDeltaZ: new Float64Array(16).fill(0.9),
      showParadigmCompare: true,
    });

    // 1. Find a guaranteed `[MASK]` cell (`G === 1.0`) on `formation_paradigm_masked` to verify clean `MASKED` popover!
    const maskedMeta = scene.pickMetaByPartId[SIGMA_FORMATION_PART_IDS.paradigmMasked]!;
    expect(maskedMeta.cellGrid?.masked).toBeDefined();
    const maskedCols = maskedMeta.cellGrid!.cols;
    const maskedRows = maskedMeta.cellGrid!.rows;
    let maskedRow = -1;
    let maskedCol = -1;
    for (let r = 0; r < maskedRows && maskedRow < 0; r += 1) {
      for (let c = 0; c < maskedCols; c += 1) {
        if (maskedMeta.cellGrid!.masked![r * maskedCols + c]! > 0.5) {
          maskedRow = r;
          maskedCol = c;
          break;
        }
      }
    }
    expect(maskedRow).toBeGreaterThanOrEqual(0);
    expect(maskedCol).toBeGreaterThanOrEqual(0);

    // 2. Sheet-cell picking on floor elevation, A-45 delta strip, and all 3 A-44 paradigm strips
    const sheetTargets: ReadonlyArray<{
      readonly partId: string;
      readonly expectedRole: string;
      readonly row: number;
      readonly col: number;
      readonly expectMasked?: boolean;
    }> = [
      {
        partId: SIGMA_FORMATION_PART_IDS.floorElevationSheet,
        expectedRole: 'formation_track',
        row: 2,
        col: 3,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.a45DeltaSheet,
        expectedRole: 'formation_track',
        row: 0,
        col: 2,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.paradigmAr,
        expectedRole: 'paradigm_strip',
        row: 1,
        col: 1,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.paradigmMasked,
        expectedRole: 'paradigm_strip',
        row: maskedRow,
        col: maskedCol,
        expectMasked: true,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.paradigmSigma,
        expectedRole: 'paradigm_strip',
        row: 2,
        col: 5,
      },
    ];
    for (const t of sheetTargets) {
      const box = scene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `View 4 PickBox '${t.partId}' must exist`).toBeDefined();
      const ray = makeRayAtPickBox(box!, { row: t.row, col: t.col, clearance: 0.22 });
      const hit = pickMacroBay(ray, scene.pickBoxes, []);
      expect(hit, `pickMacroBay must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);

      const decoded = pickHitToSigmaCell(hit, scene);
      expect(decoded, `pickHitToSigmaCell must decode '${t.partId}'`).not.toBeNull();
      expect(decoded!.viewId).toBe('formation');
      expect(decoded!.role).toBe(t.expectedRole);
      expect(decoded!.row).toBe(t.row);
      expect(decoded!.col).toBe(t.col);
      expect(decoded!.popover).toBeDefined();
      expect(findForbiddenSigmaString(decoded!.popover!.valueText)).toBeNull();
      if (t.expectMasked === true) {
        expect(decoded!.popover!.valueText).toContain('MASKED');
      }
    }

    // 3. 3D AABB picking on Guillotine, braid lane, trajectory track, doomed drag handle, and stabilization plinth
    const aabbTargets: ReadonlyArray<{
      readonly partId: string;
      readonly expectedRole: string;
      readonly expectedSlot: number;
    }> = [
      {
        partId: SIGMA_FORMATION_PART_IDS.guillotine,
        expectedRole: 'stride_guillotine',
        expectedSlot: 4,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.slotBraid(0),
        expectedRole: 'braid_ribbon',
        expectedSlot: 0,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.slotTrack(0),
        expectedRole: 'formation_track',
        expectedSlot: 0,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.slotDragHandle(6),
        expectedRole: 'formation_track',
        expectedSlot: 6,
      },
      {
        partId: SIGMA_FORMATION_PART_IDS.slotStabilization(0),
        expectedRole: 'formation_track',
        expectedSlot: 0,
      },
    ];
    for (const t of aabbTargets) {
      const box = scene.pickBoxes.find((pb) => pb.partId === t.partId);
      expect(box, `View 4 PickBox '${t.partId}' must exist`).toBeDefined();
      const hit = probeAabbPickBox(box!, scene.pickBoxes);
      expect(hit, `pickMacroBay must hit '${t.partId}'`).not.toBeNull();
      expect(hit!.partId).toBe(t.partId);

      const decoded = pickHitToSigmaCell(hit, scene)!;
      expect(decoded.viewId).toBe('formation');
      expect(decoded.role).toBe(t.expectedRole);
      expect(decoded.slotIndex).toBe(t.expectedSlot);
      expect(findForbiddenSigmaString(decoded.title)).toBeNull();
      expect(findForbiddenSigmaString(decoded.summary)).toBeNull();
    }

    // 4. Full perspective camera round-trip on the unobstructed left-wing floor elevation sheet
    const floorBox = scene.pickBoxes.find(
      (pb) => pb.partId === SIGMA_FORMATION_PART_IDS.floorElevationSheet,
    )!;
    const metrics = makeViewportMetrics(0, 0, 1440, 900, 1, 0, 0);
    const pose = fitPerspectiveToBounds(
      scene.bounds,
      scene.cameraPreset.azimuthDeg,
      scene.cameraPreset.elevationDeg,
      metrics.innerWidth,
      metrics.innerHeight,
    );
    const camSnap = buildCameraSnapshot(pose, scene.bounds, metrics);
    const projected = projectWorldToClientCss(floorBox.frame!.center, camSnap);
    expect(projected.visible).toBe(true);
    const screenRay = clientPointToRay(projected.x, projected.y, camSnap);
    const screenHit = pickMacroBay(screenRay, scene.pickBoxes, []);
    expect(screenHit).not.toBeNull();
    expect(screenHit!.partId).toBe(SIGMA_FORMATION_PART_IDS.floorElevationSheet);
    const screenDecoded = pickHitToSigmaCell(screenHit, scene)!;
    expect(screenDecoded.viewId).toBe('formation');
    expect(screenDecoded.role).toBe('formation_track');
  });
});

// ============================================================================
// 5. CLEAN-ROOM ISOLATION SCAN ACROSS ALL FILES IN `src/sigma/scene/`
// ============================================================================

describe('5. Clean-Room Isolation Scan Across ALL Files in src/sigma/scene/', () => {
  it('enforces allowed-imports whitelist, zero sibling/UI/sheetInspector imports, zero DOM/WebGL/Node built-ins, and zero Math.random() across all 7 scene modules', () => {
    const sceneDir = resolve(process.cwd(), 'src/sigma/scene');
    const files = readdirSync(sceneDir)
      .filter((f) => f.endsWith('.ts'))
      .sort();

    expect(files).toEqual([
      'formationScene.ts',
      'index.ts',
      'macroScene.ts',
      'provenance.ts',
      'representationScene.ts',
      'steeringScene.ts',
      'types.ts',
    ]);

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
        expect(spec, `Relative TS import '${spec}' in ${file} must omit .js`).not.toMatch(/\.js$/);
        match = specRegex.exec(codeOnly);
      }

      for (const [label, pattern] of forbiddenRuntimePatterns) {
        expect(codeOnly, `Forbidden ${label} in src/sigma/scene/${file}`).not.toMatch(pattern);
      }
    }

    // Confirm `src/render/pick.ts` remains 100% untouched by Sigma
    const pickSrc = readFileSync(resolve(process.cwd(), 'src/render/pick.ts'), 'utf-8');
    expect(pickSrc).toContain('readonly kvHeadIndex?: 0 | 1;');
    expect(pickSrc).not.toMatch(/sigma/i);
  });
});

it('hits all physical sampler legends from the default camera through real projected rays', () => {
  const s = makeSession({prefill:true});
  s.stepModeA({numSteps:3, guidanceScale:2});
  const scene = buildSigmaSteeringScene(s);
  const m = makeViewportMetrics(0,0,1440,900,1,0,0);
  const p = scene.cameraPreset;
  const camera = buildCameraSnapshot(fitPerspectiveToBounds(p.bounds,p.azimuthDeg,p.elevationDeg,m.innerWidth,m.innerHeight),p.bounds,m);
  for (const [idx,id] of [SIGMA_STEERING_PART_IDS.trackU1,SIGMA_STEERING_PART_IDS.trackU2,SIGMA_STEERING_PART_IDS.trackU3].entries()) {
    const xy = projectWorldToClientCss([6.55+(idx-1)*0.78,0.22,0.27],camera);
    expect(xy.visible).toBe(true);
    const hit = pickMacroBay(clientPointToRay(xy.x,xy.y,camera),scene.pickBoxes,[]);
    expect(hit?.partId).toBe(id);
    expect(scene.pickBoxes.filter(b=>b.partId===id).length).toBeGreaterThan(1);
  }
});

it('V38: Views 3 and 4 omit dead RG32F atlas regions while preserving tested telemetry slices', () => {
  const s = makeSession({ prefill: true });
  s.stepModeA({ numSteps: 3, guidanceScale: 2 });
  const steer = buildSigmaSteeringScene(s, { subtab: 'cfg' });
  const steerIds = new Set(steer.atlasAudit.regions.map((r) => r.id));
  expect(steerIds.has('a14_cone_vectors')).toBe(false);
  expect(steerIds.has('a41_crn_u1_track')).toBe(false);
  expect(steerIds.has('a41_crn_u2_track')).toBe(false);
  expect(steerIds.has('a41_crn_u3_track')).toBe(false);
  expect(steerIds.has('a17_row_counts')).toBe(true);

  const form = buildSigmaFormationScene(s, { zAxisMode: 'trajectory', showParadigmCompare: true });
  const formIds = new Set(form.atlasAudit.regions.map((r) => r.id));
  expect(formIds.has('formation_stabilization_pstar')).toBe(false);
  expect(formIds.has('formation_traj_proj_q1')).toBe(true);
  expect(formIds.has('formation_stability_ec_norm')).toBe(true);
  expect(formIds.has('formation_braid_probs')).toBe(true);
});

describe('Axis A — 40-Step Formation 1:1 Atlas (128x128 <= 512 KiB) & Steering 6/16/32 CRN Scaling', () => {
  it('renders N=40 Mode A steps at exact 1:1 fidelity (41 atlas rows, zero subsampling) inside 128x128 (128 KiB) on 3B & 8B and subsamples cleanly above 64', () => {
    for (const scale of ['3b', '8b'] as const) {
      const s = makeSession({ scale, mode: 'A', prefill: true });
      s.stepModeA({ numSteps: 40, guidanceScale: 1.5, scoreTemp: 0.85, sampler: 'U2_ddim' });
      const kvSnap = snapshotKvBits(s.getActiveBranch().kvCache);

      const scene40 = buildSigmaFormationScene(s, {
        zAxisMode: 'trajectory',
        commitStrideS: 4,
        source: 'ExactMiniature',
        showParadigmCompare: true,
        draggedSlotIndex: 5,
        dragDeltaZ: new Float64Array(16).fill(0.2),
      });
      assertSigmaSceneHealthy(scene40, `formation40:${scale}`, VIEW_128K_BUDGET);
      assertZeroForbiddenStringsDeep(scene40, `formation40:${scale}`);
      assertKvBitIdentical(s.getActiveBranch().kvCache, kvSnap, `formation40:${scale}:kv`);
      expect(scene40.atlas.width).toBe(128);
      expect(scene40.atlas.height).toBe(128);
      expect(scene40.atlas.data.byteLength).toBe(VIEW_128K_BUDGET);
      expect(scene40.atlas.data.byteLength).toBeLessThanOrEqual(SIGMA_MAX_TOTAL_ATLAS_BYTES);
      expect((scene40.viewData as FormationViewTelemetry).numSteps).toBe(40);
      const elevRegion = scene40.atlasAudit.regions.find((r) => r.id === 'formation_elevation_active')!;
      expect(elevRegion.rows).toBe(41); // Exact 1:1 rows for steps 0..40!
      expect(scene40.activeCellGrids![0]!.rowLabels).toHaveLength(41);
      expect(scene40.activeCellGrids![0]!.rowLabels![40]).toBe('k40');
    }

    // Subsampling fallback above ATLAS_MAX_STEPS = 64 (e.g. N=70 -> 71 eval steps -> 64 rows k0..k70)
    const sHigh = makeSession({ scale: '3b', mode: 'A', prefill: true });
    sHigh.stepModeA({ numSteps: 70, guidanceScale: 1.0, sampler: 'U2_ddim' });
    const scene70 = buildSigmaFormationScene(sHigh, {
      zAxisMode: 'stability',
      commitStrideS: 4,
      source: 'ExactMiniature',
      showParadigmCompare: true,
    });
    assertSigmaSceneHealthy(scene70, 'formation70:subsample', VIEW_128K_BUDGET);
    const elev70 = scene70.atlasAudit.regions.find((r) => r.id === 'formation_elevation_active')!;
    expect(elev70.rows).toBe(64);
    expect(scene70.activeCellGrids![0]!.rowLabels![0]).toBe('k0');
    expect(scene70.activeCellGrids![0]!.rowLabels![63]).toBe('k70');
  });

  it('scales View 3 Steering CRN sampler trajectories across 6 / 16 / 32 steps smoothly within 64 KiB atlas and zero KV mutation', () => {
    const s = makeSession({ scale: '3b', mode: 'A', prefill: true });
    s.stepModeA({ numSteps: 4, guidanceScale: 2.0, scoreTemp: 0.75 });
    const kvSnap = snapshotKvBits(s.getActiveBranch().kvCache);

    for (const crnSteps of [6, 16, 32] as const) {
      const steer = buildSigmaSteeringScene(s, {
        subtab: 'sampler',
        w: 2.0,
        tau: 0.75,
        samplerKind: 'U2_ddim',
        crnSamplerSteps: crnSteps,
      });
      assertSigmaSceneHealthy(steer, `steering:crn-${crnSteps}`, VIEW_64K_BUDGET);
      assertZeroForbiddenStringsDeep(steer, `steering:crn-${crnSteps}`);
      const vd = steer.viewData as SteeringViewTelemetry;
      expect(vd.crnSamplerSteps).toBe(crnSteps);
      expect(vd.samplerTracks[0]!.stepCount).toBe(crnSteps);
      expect(vd.samplerTracks[0]!.points3D).toHaveLength(crnSteps + 1);
      expect(vd.samplerTracks[1]!.stepCount).toBe(crnSteps);
      expect(vd.samplerTracks[1]!.points3D).toHaveLength(crnSteps + 1);
    }
    assertKvBitIdentical(s.getActiveBranch().kvCache, kvSnap, 'steering:crn-32:kv');
  });
});

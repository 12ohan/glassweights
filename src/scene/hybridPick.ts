/**
 * Hybrid Nemotron 3 Nano / TwoTower Logical Cell Picking Resolvers
 * (`src/scene/hybridPick.ts`)
 *
 * Maps generic WebGL2 `PickHit` results from `src/render/pick.ts` onto logical
 * GQA, Mamba-2, and Granular MoE cell references. Kept out of `src/render/pick.ts`
 * so non-hybrid visualizers (Diffusion-14B, NLD-Uni, future models) never pull
 * Nano's hybrid simulators into `shared(allN)`.
 */

import { inferGqaCellHead, type GqaCellRef, type GqaTensorKey } from '../math/gqaSim';
import {
  inferMambaCellHead,
  MAMBA_SIM_CONFIG,
  mambaGroupForHead,
  type MambaCellRef,
  type MambaTensorKey,
} from '../math/mambaSim';
import {
  MOE_SIM_CONFIG,
  type MoeCellRef,
  type MoeTensorKey,
} from '../math/moeSim';
import type { Vec3 } from '../model/spec';
import {
  DEFAULT_FOV_DEG,
  MAX_CAMERA_DISTANCE,
  MIN_CAMERA_DISTANCE,
  type CameraPose,
} from '../model/state';
import {
  aabbCorners,
  computeCameraBasis,
  dot3,
  type AABB,
  type ViewportMetrics,
} from '../render/camera';
import {
  LINE_INSTANCE_FLOATS,
  LINE_STYLE_GUIDE,
  pushBoxFrameXZ,
  pushDashedFrameXZ,
  pushFreeGuideLine,
} from '../render/linePacking';
import type { PickBox, PickHit } from '../render/pick';
import { FlowRibbonBuilder } from '../render/ribbons';
import {
  makeSheetFrame3D,
  sheetFrameWorldAabb,
  type SheetBasisAxes,
} from '../render/sheetFrame';
import {
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_INSTANCE_FLOATS,
  SHEET_KIND_GHOST_RAIL,
  SHEET_KIND_STANDARD,
  SHEET_REVEAL_FLOATS,
} from '../render/sheets';
import type { SheetGeomRecord } from './sheetInspector';
import {
  SOLID_INSTANCE_FLOATS,
  type DimensionCaliper,
  type LandmarkAnchor,
} from './spine';

const GQA_TENSOR_KEYS = new Set<string>([
  'input', 'rmsnorm', 'w_q', 'w_k', 'w_v', 'q', 'kv_k', 'kv_v',
  'scores', 'softmax', 'v_out', 'concat', 'w_o', 'residual',
]);

const MAMBA_TENSOR_KEYS = new Set<string>([
  'input', 'rmsnorm', 'w_in', 'z', 'xbc_pre', 'conv_buf', 'x',
  'b', 'c', 'dt', 'h_prev', 'h_curr', 'y', 'y_norm', 'w_out', 'residual',
]);

const MAMBA_SEQUENCE_TENSOR_KEYS = new Set<string>([
  'input', 'rmsnorm', 'z', 'xbc_pre', 'x', 'b', 'c', 'dt', 'y', 'y_norm', 'residual',
]);

const MOE_TENSOR_KEYS = new Set<string>([
  'input', 'rmsnorm', 'u_mod', 'w_router', 'router_bank', 'topk_weights',
  'routed_w_up', 'routed_pre', 'routed_act', 'routed_w_down', 'routed_sum',
  'shared_w_up', 'shared_act', 'shared_w_down', 'shared_out', 'moe_out', 'residual',
]);

/** Resolve a ray-cast PickHit on a live GQA sheet into an exact logical GqaCellRef. */
export function pickHitToGqaCell(
  hit: PickHit | null,
  activeGroup0Head = 0,
  activeGroup1Head = 16,
): GqaCellRef | null {
  if (
    !hit ||
    !hit.tensorKey ||
    !GQA_TENSOR_KEYS.has(hit.tensorKey) ||
    hit.hitRow === undefined ||
    hit.hitCol === undefined
  ) {
    return null;
  }
  const tensor = hit.tensorKey as GqaTensorKey;
  if (tensor === 'scores' || tensor === 'softmax') {
    const grp: 0 | 1 = hit.kvHeadIndex === 1 ? 1 : 0;
    const headIdx = grp === 0 ? activeGroup0Head : activeGroup1Head;
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
      headIndex: headIdx,
      kvHeadIndex: grp,
    };
  }
  if (tensor === 'kv_k' || tensor === 'kv_v') {
    return {
      tensor,
      row: 0,
      col: hit.hitCol,
      kvHeadIndex: hit.kvHeadIndex === 1 ? 1 : 0,
      tokenIndex: hit.tokenIndex ?? 0,
    };
  }
  const baseCell: GqaCellRef = {
    tensor,
    row: hit.hitRow,
    col: hit.hitCol,
    headIndex: hit.headIndex,
    kvHeadIndex: hit.kvHeadIndex,
  };
  const inferredHead = inferGqaCellHead(baseCell);
  if (inferredHead !== null && baseCell.headIndex === undefined) {
    return {
      ...baseCell,
      headIndex: inferredHead,
      kvHeadIndex: baseCell.kvHeadIndex ?? (inferredHead < 16 ? 0 : 1),
    };
  }
  return baseCell;
}

/** Resolve a ray-cast PickHit on a live Mamba-2 sheet into an exact logical MambaCellRef. */
export function pickHitToMambaCell(
  hit: PickHit | null,
  activeMambaHead = 0,
  tokens = 8,
): MambaCellRef | null {
  if (
    !hit ||
    !hit.tensorKey ||
    !MAMBA_TENSOR_KEYS.has(hit.tensorKey) ||
    hit.hitRow === undefined ||
    hit.hitCol === undefined
  ) {
    return null;
  }
  const tensor = hit.tensorKey as MambaTensorKey;
  if (tensor === 'conv_buf') {
    const slot = hit.tapIndex ?? hit.tokenIndex ?? 0;
    return {
      tensor,
      row: slot,
      col: hit.hitCol,
      tapIndex: slot,
      tokenIndex: hit.stateTokenIndex ?? Math.max(0, tokens - 1),
    };
  }
  if (tensor === 'h_prev' || tensor === 'h_curr') {
    const headIdx = hit.headIndex ?? activeMambaHead;
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
      headIndex: headIdx,
      groupIndex: mambaGroupForHead(headIdx),
      tokenIndex: hit.tokenIndex ?? Math.max(0, tokens - 1),
    };
  }
  if (tensor === 'b' || tensor === 'c') {
    const grp = Math.floor(hit.hitCol / MAMBA_SIM_CONFIG.dState);
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
      groupIndex: grp,
      tokenIndex: hit.hitRow,
    };
  }
  const baseCell: MambaCellRef = {
    tensor,
    row: hit.hitRow,
    col: hit.hitCol,
    headIndex: hit.headIndex,
    groupIndex: hit.groupIndex,
    tokenIndex: MAMBA_SEQUENCE_TENSOR_KEYS.has(tensor) ? hit.hitRow : undefined,
  };
  const inferredHead = inferMambaCellHead(baseCell);
  if (inferredHead !== null && baseCell.headIndex === undefined) {
    return {
      ...baseCell,
      headIndex: inferredHead,
      groupIndex: baseCell.groupIndex ?? mambaGroupForHead(inferredHead),
    };
  }
  return baseCell;
}

/** Resolve a ray-cast PickHit on a live MoE sheet into an exact logical MoeCellRef. */
export function pickHitToMoeCell(
  hit: PickHit | null,
  focusToken: number,
  focusExpert: number,
  topkIndices?: readonly number[] | Int32Array,
): MoeCellRef | null {
  if (
    !hit ||
    !hit.tensorKey ||
    !MOE_TENSOR_KEYS.has(hit.tensorKey) ||
    hit.hitRow === undefined ||
    hit.hitCol === undefined
  ) {
    return null;
  }
  const tensor = hit.tensorKey as MoeTensorKey;
  const tokIdx = hit.tokenIndex ?? focusToken;

  if (tensor === 'router_bank') {
    const eid = hit.headIndex ?? focusExpert;
    const bankRow = Math.floor(eid / MOE_SIM_CONFIG.bankCols);
    const bankCol = eid % MOE_SIM_CONFIG.bankCols;
    return {
      tensor,
      row: bankRow,
      col: bankCol,
      tokenIndex: tokIdx,
      expertId: eid,
    };
  }
  if (tensor === 'topk_weights') {
    const slot = Math.max(0, Math.min(MOE_SIM_CONFIG.topK - 1, hit.hitCol));
    const eid = topkIndices && topkIndices[slot] !== undefined ? topkIndices[slot] : focusExpert;
    return {
      tensor,
      row: 0,
      col: slot,
      tokenIndex: tokIdx,
      expertId: eid,
      rankSlot: slot,
    };
  }
  if (
    tensor === 'routed_w_up' ||
    tensor === 'routed_pre' ||
    tensor === 'routed_act' ||
    tensor === 'routed_w_down'
  ) {
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
      tokenIndex: tokIdx,
      expertId: hit.headIndex ?? focusExpert,
    };
  }
  if (tensor === 'w_router') {
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
      expertId: hit.hitRow,
    };
  }
  if (tensor === 'shared_w_up' || tensor === 'shared_w_down') {
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
    };
  }
  if (tensor === 'shared_act') {
    return {
      tensor,
      row: hit.hitRow,
      col: hit.hitCol,
      tokenIndex: tokIdx,
    };
  }
  return {
    tensor,
    row: hit.hitRow,
    col: hit.hitCol,
    tokenIndex: hit.hitRow,
  };
}


export interface HybridSpatialCameraOptions {
  readonly topInsetPx?: number;
  readonly bottomInsetPx?: number;
  readonly isNarrow?: boolean;
  readonly azimuthDeg?: number;
  readonly elevationDeg?: number;
}

export interface HybridSpatialCameraDefaults {
  readonly narrowMaxWidth: number;
  readonly narrowAzimuthDeg: number;
  readonly wideAzimuthDeg: number;
  readonly narrowElevationDeg: number;
  readonly wideElevationDeg: number;
  readonly narrowFillX: number;
  readonly wideFillX: number;
  readonly narrowFillY: number;
  readonly wideFillY: number;
}

export const HYBRID_SPATIAL_CAM_DEFAULTS: HybridSpatialCameraDefaults = {
  narrowMaxWidth: 760,
  narrowAzimuthDeg: 17,
  wideAzimuthDeg: 20,
  narrowElevationDeg: 25,
  wideElevationDeg: 23.5,
  narrowFillX: 0.94,
  wideFillX: 0.96,
  narrowFillY: 0.90,
  wideFillY: 0.93,
};

export function fitHybridSpatialCamera(
  bounds: AABB,
  metrics: ViewportMetrics,
  defaults: HybridSpatialCameraDefaults,
  options?: HybridSpatialCameraOptions,
): CameraPose {
  const isNarrow = options?.isNarrow ?? metrics.innerWidth < defaults.narrowMaxWidth;
  const topInset = Math.max(0, options?.topInsetPx ?? (isNarrow ? 12 : 84));
  const bottomInset = Math.max(0, options?.bottomInsetPx ?? (isNarrow ? 12 : 118));
  const azimuthDeg = options?.azimuthDeg ?? (isNarrow ? defaults.narrowAzimuthDeg : defaults.wideAzimuthDeg);
  const elevationDeg = options?.elevationDeg ?? (isNarrow ? defaults.narrowElevationDeg : defaults.wideElevationDeg);
  const fovDeg = DEFAULT_FOV_DEG;
  const fillX = isNarrow ? defaults.narrowFillX : defaults.wideFillX;
  const fillY = isNarrow ? defaults.narrowFillY : defaults.wideFillY;

  const basis = computeCameraBasis(azimuthDeg, elevationDeg);
  const corners = aabbCorners(bounds);

  let minR = Infinity, maxR = -Infinity;
  let minU = Infinity, maxU = -Infinity;
  let minE = Infinity, maxE = -Infinity;

  for (const p of corners) {
    const r = dot3(p, basis.right);
    const u = dot3(p, basis.up);
    const e = dot3(p, basis.eyeDir);
    if (r < minR) minR = r;
    if (r > maxR) maxR = r;
    if (u < minU) minU = u;
    if (u > maxU) maxU = u;
    if (e < minE) minE = e;
    if (e > maxE) maxE = e;
  }

  const midR = 0.5 * (minR + maxR);
  const midU = 0.5 * (minU + maxU);
  const midE = 0.5 * (minE + maxE);

  const safeW = Math.max(1, metrics.innerWidth);
  const safeH = Math.max(1, metrics.innerHeight);
  const clampedTop = Math.min(topInset, safeH * 0.42);
  const clampedBottom = Math.min(bottomInset, safeH * 0.42);
  const usableH = Math.max(80, safeH - clampedTop - clampedBottom);
  const usableFracY = Math.max(0.25, Math.min(1, usableH / safeH));

  const aspect = Math.max(0.25, safeW / safeH);
  const tanHalfFovY = Math.tan((fovDeg * 0.5) * (Math.PI / 180));
  const tanHalfFovX = tanHalfFovY * aspect;

  const ndcYCenter = (clampedBottom - clampedTop) / safeH;
  const ndcYHalfSpan = Math.max(0.15, fillY * usableFracY);
  const ndcYMax = ndcYCenter + ndcYHalfSpan;
  const ndcYMin = ndcYCenter - ndcYHalfSpan;

  let requiredDist = MIN_CAMERA_DISTANCE;
  for (const p of corners) {
    const dr = dot3(p, basis.right) - midR;
    const du = dot3(p, basis.up) - midU;
    const de = dot3(p, basis.eyeDir) - midE;

    const dX = de + Math.abs(dr) / (tanHalfFovX * fillX);
    const dYTop = (du / tanHalfFovY + de * ndcYMax) / ndcYHalfSpan;
    const dYBot = (-du / tanHalfFovY - de * ndcYMin) / ndcYHalfSpan;
    const dCorner = Math.max(dX, dYTop, dYBot, de + 2.0);
    if (dCorner > requiredDist) requiredDist = dCorner;
  }

  const distance = Math.max(MIN_CAMERA_DISTANCE, Math.min(MAX_CAMERA_DISTANCE, requiredDist));
  const targetShiftU = -ndcYCenter * distance * tanHalfFovY;

  const target: Vec3 = [
    midR * basis.right[0] + (midU + targetShiftU) * basis.up[0] + midE * basis.eyeDir[0],
    midR * basis.right[1] + (midU + targetShiftU) * basis.up[1] + midE * basis.eyeDir[1],
    midR * basis.right[2] + (midU + targetShiftU) * basis.up[2] + midE * basis.eyeDir[2],
  ];

  return { target, azimuthDeg, elevationDeg, distance, fovDeg };
}

export interface BaseSpatialSheetSpec {
  readonly cx: number;
  readonly cy: number;
  readonly cz: number;
  readonly ex: number;
  readonly ey: number;
  readonly ez: number;
  readonly axes: SheetBasisAxes;
  readonly gridCols: number;
  readonly gridRows: number;
  readonly sheetKind?: number;
  readonly role: number;
  readonly cellFamily: number;
  readonly fp8Flag: number;
  readonly highlight: number;
  readonly seed: number;
  readonly partId: string;
  readonly headIndex?: number;
  readonly kvHeadIndex?: 0 | 1;
  readonly groupIndex?: number;
  readonly tensorKey?: string;
  readonly tokenIndex?: number;
  readonly tapIndex?: number;
  readonly stateTokenIndex?: number;
  readonly atlasSlice?: { readonly rect: readonly [number, number, number, number]; readonly scale: number; readonly mode: number };
  readonly registryKey?: string;
}

export class HybridSpatialBuilder {
  readonly sheetFloats: number[] = [];
  readonly basisFloats: number[] = [];
  readonly revealFloats: number[] = [];
  readonly solidFloats: number[] = [];
  readonly lineFloats: number[] = [];
  readonly pickBoxes: PickBox[] = [];
  readonly landmarks: LandmarkAnchor[] = [];
  readonly calipers: DimensionCaliper[] = [];
  readonly flow = new FlowRibbonBuilder();
  readonly sheetRegistry = new Map<string, SheetGeomRecord>();
  readonly activeOpPartIds = new Set<string>();
  protected readonly bayId: number;

  constructor(bayId: number) {
    this.bayId = bayId;
  }

  protected pushBaseSheet(
    s: BaseSpatialSheetSpec,
    reveal?: readonly [number, number, number, number],
    markNonInteractiveGhost = true,
  ): SheetGeomRecord {
    const frame = makeSheetFrame3D(
      [s.cx, s.cy, s.cz],
      [s.ex, s.ey, s.ez],
      s.axes.axisU,
      s.axes.axisN,
    );
    const rect = s.atlasSlice ? s.atlasSlice.rect : ([0, 0, 0, 0] as const);
    const scale = s.atlasSlice ? s.atlasSlice.scale : 1.0;
    const modeFlag = s.atlasSlice ? s.atlasSlice.mode : 0;
    const sheetKind = s.sheetKind ?? SHEET_KIND_STANDARD;

    this.sheetFloats.push(
      s.cx, s.cy, s.cz,
      s.ex, s.ey, s.ez,
      s.gridCols, s.gridRows,
      sheetKind,
      s.role,
      s.fp8Flag,
      s.highlight,
      s.seed,
      rect[0], rect[1], rect[2], rect[3],
      scale,
      modeFlag, 0,
    );
    this.basisFloats.push(
      frame.axisU[0], frame.axisU[1], frame.axisU[2],
      frame.axisN[0], frame.axisN[1], frame.axisN[2],
    );
    if (reveal) {
      this.revealFloats.push(reveal[0], reveal[1], reveal[2], reveal[3]);
    }
    this.solidFloats.push(
      s.cx, s.cy, s.cz,
      s.ex, s.ey, s.ez,
      s.cellFamily,
      s.fp8Flag,
      s.seed,
      this.bayId,
      0.2,
      s.highlight === SHEET_HL_ACTIVE ? 1 : s.highlight === SHEET_HL_BF16_GOLD ? 2 : 0,
    );
    const pickFrame = makeSheetFrame3D(
      frame.center,
      [frame.extent[0], Math.max(frame.extent[1], 0.085), frame.extent[2]],
      frame.axisU,
      frame.axisN,
    );
    const worldAabb = sheetFrameWorldAabb(pickFrame);
    const box: PickBox = {
      ...(markNonInteractiveGhost ? { nonInteractive: sheetKind === SHEET_KIND_GHOST_RAIL } : {}),
      bayId: this.bayId,
      partId: s.partId,
      headIndex: s.headIndex,
      ...(s.kvHeadIndex !== undefined ? { kvHeadIndex: s.kvHeadIndex } : {}),
      ...(s.groupIndex !== undefined ? { groupIndex: s.groupIndex } : {}),
      tensorKey: s.tensorKey,
      gridCols: s.tensorKey ? s.gridCols : undefined,
      gridRows: s.tensorKey ? s.gridRows : undefined,
      tokenIndex: s.tokenIndex,
      ...(s.tapIndex !== undefined ? { tapIndex: s.tapIndex } : {}),
      ...(s.stateTokenIndex !== undefined ? { stateTokenIndex: s.stateTokenIndex } : {}),
      min: worldAabb.min,
      max: worldAabb.max,
      frame: pickFrame,
    };
    this.pickBoxes.push(box);

    const rec: SheetGeomRecord = {
      cx: s.cx, cy: s.cy, cz: s.cz,
      ex: s.ex, ey: s.ey, ez: s.ez,
      gridCols: s.gridCols, gridRows: s.gridRows,
      frame,
    };
    if (s.registryKey) this.sheetRegistry.set(s.registryKey, rec);
    return rec;
  }

  addGuideLine(
    ax: number, ay: number, az: number,
    bx: number, by: number, bz: number,
    cssWidth = 1.0,
    style = LINE_STYLE_GUIDE,
    alpha = 0.55,
  ): void {
    pushFreeGuideLine(this.lineFloats, ax, ay, az, bx, by, bz, cssWidth, style, alpha);
  }

  addBoxFrameXZ(
    x0: number, z0: number, x1: number, z1: number, y: number,
    cssWidth = 1.0, style = LINE_STYLE_GUIDE, alpha = 0.45,
  ): void {
    pushBoxFrameXZ(this.lineFloats, x0, z0, x1, z1, y, cssWidth, style, alpha);
  }

  addDashedFrameXZ(
    x0: number, z0: number, x1: number, z1: number, y: number,
    style = LINE_STYLE_GUIDE, alpha = 0.42, dash = 0.22, gap = 0.14,
  ): void {
    pushDashedFrameXZ(this.lineFloats, x0, z0, x1, z1, y, style, alpha, dash, gap, 0.9);
  }

  protected packBuffers(includeReveal: boolean) {
    const flowPacked = this.flow.pack();
    const sheetCount = this.sheetFloats.length / SHEET_INSTANCE_FLOATS;
    return {
      sheetData: new Float32Array(this.sheetFloats),
      sheetCount,
      sheetBasisData: new Float32Array(this.basisFloats),
      ...(includeReveal && this.revealFloats.length === sheetCount * SHEET_REVEAL_FLOATS
        ? { sheetRevealData: new Float32Array(this.revealFloats) }
        : {}),
      solidData: new Float32Array(this.solidFloats),
      solidCount: this.solidFloats.length / SOLID_INSTANCE_FLOATS,
      lineData: new Float32Array(this.lineFloats),
      lineCount: this.lineFloats.length / LINE_INSTANCE_FLOATS,
      ribbonData: new Float32Array(0),
      ribbonCount: 0,
      flowVertices: flowPacked.vertices,
      flowIndices: flowPacked.indices,
    };
  }
}

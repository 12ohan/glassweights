/**
 * Geometry Packing Builders, Non-Overlapping RG32F Atlas Allocator, and
 * Strict Scene Validation (`src/tt209m/scene/provenance.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

import type { AABB, CameraPose } from '../../render/camera';
import {
  LINE_INSTANCE_FLOATS,
  LINE_STYLE_GUIDE,
  LINE_STYLE_NEUTRAL,
  pushFreeGuideLine,
} from '../../render/linePacking';
import type { PickBox } from '../../render/pick';
import {
  RIBBON_INSTANCE_FLOATS,
  SOLID_INSTANCE_FLOATS,
  type DimensionCaliper,
  type LandmarkAnchor,
  type Vec3,
} from '../../render/primitives';
import { FlowRibbonBuilder } from '../../render/ribbons';
import {
  FRAME_XZ_AXES,
  makeSheetFrame3D,
  type SheetBasisAxes,
} from '../../render/sheetFrame';
import {
  SHEET_BASIS_FLOATS,
  SHEET_HL_NORMAL,
  SHEET_INSTANCE_FLOATS,
  SHEET_KIND_STANDARD,
  SHEET_REVEAL_FLOATS,
  SHEET_REVEAL_NONE,
  SHEET_ROLE_NEUTRAL,
} from '../../render/sheets';
import {
  computeMaxAbs,
  createRg32fAtlas,
  type Rg32fAtlasWriter,
  type TexRect,
} from '../../scene/atlasPacker';
import { findForbiddenTt209mString, type Tt209mEpistemicBadge } from '../types';
import {
  TT209M_RG32F_MAX_BYTES,
  type Tt209mSceneAtlasRect,
  type Tt209mSceneMetricLine,
  type Tt209mSceneValidationResult,
  type Tt209mSpatial3DViewId,
  type Tt209mSpatialScene,
} from './types';

export interface Tt209mSceneBuilder {
  readonly solids: number[];
  readonly lines: number[];
  readonly ribbons: number[];
  readonly sheets: number[];
  readonly sheetBasis: number[];
  readonly sheetReveal: number[];
  readonly flow: FlowRibbonBuilder;
  readonly atlasWriter: Rg32fAtlasWriter;
  readonly atlasRects: Tt209mSceneAtlasRect[];
  readonly pickBoxes: PickBox[];
  readonly landmarks: LandmarkAnchor[];
  readonly calipers: DimensionCaliper[];
  readonly summaryMetrics: Tt209mSceneMetricLine[];
  includePoint(p: Vec3): void;
  includeBox(center: Vec3, extent: Vec3): void;
  addSolid(opts: {
    readonly center: Vec3;
    readonly extent: Vec3;
    readonly cellFamily: number;
    readonly fp8?: number;
    readonly phase?: number;
    readonly bayId?: number;
    readonly cellScale?: number;
    readonly highlight?: number;
    readonly withWireframe?: boolean;
    readonly wireAlpha?: number;
  }): void;
  addRibbon(opts: {
    readonly center: Vec3;
    readonly extent: Vec3;
    readonly kind: number;
    readonly colorId: number;
    readonly alpha?: number;
  }): void;
  addSheet(opts: {
    readonly center: Vec3;
    readonly extent: Vec3;
    readonly cols: number;
    readonly rows: number;
    readonly axes?: SheetBasisAxes;
    readonly sheetKind?: number;
    readonly role?: number;
    readonly fp8?: number;
    readonly highlight?: number;
    readonly seed?: number;
    readonly texRect?: TexRect;
    readonly valueScale?: number;
    readonly paletteMode?: 0 | 1;
    readonly revealMode?: number;
    readonly colFrontier?: number;
    readonly rowFrontier?: number;
  }): void;
  packMatrixToAtlas(opts: {
    readonly id: string;
    readonly x0: number;
    readonly y0: number;
    readonly cols: number;
    readonly rows: number;
    readonly values: Float32Array | readonly number[];
    readonly mode: 0 | 1;
    readonly minScaleFloor?: number;
  }): { readonly texRect: TexRect; readonly scale: number };
  build(meta: {
    readonly viewId: Tt209mSpatial3DViewId;
    readonly title: string;
    readonly subtitle: string;
    readonly epistemicBadge: Tt209mEpistemicBadge;
    readonly atlasKey: string;
    readonly defaultCameraPose: CameraPose;
  }): Tt209mSpatialScene;
}

export function createTt209mSceneBuilder(
  atlasWidth: number,
  atlasHeight: number,
): Tt209mSceneBuilder {
  const solids: number[] = [];
  const lines: number[] = [];
  const ribbons: number[] = [];
  const sheets: number[] = [];
  const sheetBasis: number[] = [];
  const sheetReveal: number[] = [];
  const flow = new FlowRibbonBuilder();
  const atlasWriter = createRg32fAtlas(atlasWidth, atlasHeight);
  const atlasRects: Tt209mSceneAtlasRect[] = [];
  const pickBoxes: PickBox[] = [];
  const landmarks: LandmarkAnchor[] = [];
  const calipers: DimensionCaliper[] = [];
  const summaryMetrics: Tt209mSceneMetricLine[] = [];

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  const includePoint = (p: Vec3): void => {
    if (!Number.isFinite(p[0]) || !Number.isFinite(p[1]) || !Number.isFinite(p[2])) return;
    if (p[0] < minX) minX = p[0];
    if (p[1] < minY) minY = p[1];
    if (p[2] < minZ) minZ = p[2];
    if (p[0] > maxX) maxX = p[0];
    if (p[1] > maxY) maxY = p[1];
    if (p[2] > maxZ) maxZ = p[2];
  };

  const includeBox = (center: Vec3, extent: Vec3): void => {
    const hx = Math.abs(extent[0]) * 0.5;
    const hy = Math.abs(extent[1]) * 0.5;
    const hz = Math.abs(extent[2]) * 0.5;
    includePoint([center[0] - hx, center[1] - hy, center[2] - hz]);
    includePoint([center[0] + hx, center[1] + hy, center[2] + hz]);
  };

  const addBoxEdges = (
    c: Vec3,
    e: Vec3,
    cssWidth: number,
    style: number,
    alpha: number,
  ): void => {
    const hx = e[0] * 0.5;
    const hy = e[1] * 0.5;
    const hz = e[2] * 0.5;
    const x0 = c[0] - hx;
    const x1 = c[0] + hx;
    const y0 = c[1] - hy;
    const y1 = c[1] + hy;
    const z0 = c[2] - hz;
    const z1 = c[2] + hz;
    const segs: readonly [Vec3, Vec3][] = [
      [[x0, y0, z0], [x1, y0, z0]],
      [[x1, y0, z0], [x1, y0, z1]],
      [[x1, y0, z1], [x0, y0, z1]],
      [[x0, y0, z1], [x0, y0, z0]],
      [[x0, y1, z0], [x1, y1, z0]],
      [[x1, y1, z0], [x1, y1, z1]],
      [[x1, y1, z1], [x0, y1, z1]],
      [[x0, y1, z1], [x0, y1, z0]],
      [[x0, y0, z0], [x0, y1, z0]],
      [[x1, y0, z0], [x1, y1, z0]],
      [[x1, y0, z1], [x1, y1, z1]],
      [[x0, y0, z1], [x0, y1, z1]],
    ];
    for (const [a, b] of segs) {
      pushFreeGuideLine(lines, a[0], a[1], a[2], b[0], b[1], b[2], cssWidth, style, alpha);
    }
  };

  return {
    solids,
    lines,
    ribbons,
    sheets,
    sheetBasis,
    sheetReveal,
    flow,
    atlasWriter,
    atlasRects,
    pickBoxes,
    landmarks,
    calipers,
    summaryMetrics,
    includePoint,
    includeBox,
    addSolid(opts) {
      const {
        center,
        extent,
        cellFamily,
        fp8 = 0,
        phase = 0,
        bayId = 0,
        cellScale = 1,
        highlight = 0,
        withWireframe = true,
        wireAlpha = highlight === 1 ? 0.92 : 0.48,
      } = opts;
      solids.push(
        center[0],
        center[1],
        center[2],
        extent[0],
        extent[1],
        extent[2],
        cellFamily,
        fp8,
        phase,
        bayId,
        cellScale,
        highlight,
      );
      includeBox(center, extent);
      if (withWireframe) {
        addBoxEdges(
          center,
          extent,
          highlight === 1 ? 1.8 : 0.95,
          highlight === 1 ? 1 : LINE_STYLE_NEUTRAL,
          wireAlpha,
        );
      }
    },
    addRibbon(opts) {
      const { center, extent, kind, colorId, alpha = 0.72 } = opts;
      ribbons.push(
        center[0],
        center[1],
        center[2],
        extent[0],
        extent[1],
        extent[2],
        kind,
        colorId,
        alpha,
        0,
        0,
        0,
      );
      includeBox(center, extent);
    },
    addSheet(opts) {
      const {
        center,
        extent,
        cols,
        rows,
        axes = FRAME_XZ_AXES,
        sheetKind = SHEET_KIND_STANDARD,
        role = SHEET_ROLE_NEUTRAL,
        fp8 = 0,
        highlight = SHEET_HL_NORMAL,
        seed = 0.25,
        texRect = [0, 0, 0, 0],
        valueScale = 1.0,
        paletteMode = 0,
        revealMode = SHEET_REVEAL_NONE,
        colFrontier = 0,
        rowFrontier = 0,
      } = opts;
      const frame = makeSheetFrame3D(center, extent, axes.axisU, axes.axisN);
      sheets.push(
        frame.center[0],
        frame.center[1],
        frame.center[2],
        frame.extent[0],
        frame.extent[1],
        frame.extent[2],
        cols,
        rows,
        sheetKind,
        role,
        fp8,
        highlight,
        seed,
        texRect[0],
        texRect[1],
        texRect[2],
        texRect[3],
        valueScale,
        paletteMode,
        0,
      );
      sheetBasis.push(
        frame.axisU[0],
        frame.axisU[1],
        frame.axisU[2],
        frame.axisN[0],
        frame.axisN[1],
        frame.axisN[2],
      );
      sheetReveal.push(revealMode, colFrontier, rowFrontier, 0);
      includeBox(frame.center, [
        Math.abs(frame.axisU[0]) * frame.extent[0] +
          Math.abs(frame.axisN[0]) * frame.extent[1] +
          Math.abs(frame.axisV[0]) * frame.extent[2],
        Math.abs(frame.axisU[1]) * frame.extent[0] +
          Math.abs(frame.axisN[1]) * frame.extent[1] +
          Math.abs(frame.axisV[1]) * frame.extent[2],
        Math.abs(frame.axisU[2]) * frame.extent[0] +
          Math.abs(frame.axisN[2]) * frame.extent[1] +
          Math.abs(frame.axisV[2]) * frame.extent[2],
      ]);
      pushFreeGuideLine(
        lines,
        frame.center[0] - frame.extent[0] * 0.5 * frame.axisU[0] - frame.extent[2] * 0.5 * frame.axisV[0],
        frame.center[1] - frame.extent[0] * 0.5 * frame.axisU[1] - frame.extent[2] * 0.5 * frame.axisV[1],
        frame.center[2] - frame.extent[0] * 0.5 * frame.axisU[2] - frame.extent[2] * 0.5 * frame.axisV[2],
        frame.center[0] + frame.extent[0] * 0.5 * frame.axisU[0] - frame.extent[2] * 0.5 * frame.axisV[0],
        frame.center[1] + frame.extent[0] * 0.5 * frame.axisU[1] - frame.extent[2] * 0.5 * frame.axisV[1],
        frame.center[2] + frame.extent[0] * 0.5 * frame.axisU[2] - frame.extent[2] * 0.5 * frame.axisV[2],
        0.9,
        LINE_STYLE_GUIDE,
        0.55,
      );
    },
    packMatrixToAtlas(opts) {
      const { id, x0, y0, cols, rows, values, mode, minScaleFloor = 0.05 } = opts;
      if (x0 < 0 || y0 < 0 || x0 + cols > atlasWidth || y0 + rows > atlasHeight) {
        throw new RangeError(
          `Atlas rect "${id}" (${x0},${y0} + ${cols}x${rows}) out of bounds for ${atlasWidth}x${atlasHeight}`,
        );
      }
      for (const existing of atlasRects) {
        const overlapX = x0 < existing.x0 + existing.cols && x0 + cols > existing.x0;
        const overlapY = y0 < existing.y0 + existing.rows && y0 + rows > existing.y0;
        if (overlapX && overlapY) {
          throw new Error(`Atlas rect "${id}" overlaps existing "${existing.id}"`);
        }
      }
      const arr = values instanceof Float32Array ? values : Float32Array.from(values);
      const maxAbs = computeMaxAbs(arr, minScaleFloor);
      const scale = mode === 1 ? Math.min(1.0 / maxAbs, 1.0 / minScaleFloor) : 1.0 / maxAbs;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const val = arr[r * cols + c] ?? 0;
          atlasWriter.setTexel(x0 + c, y0 + r, Number.isFinite(val) ? val : 0, false);
        }
      }
      const texRect = atlasWriter.makeRect(x0, y0, cols, rows);
      atlasRects.push({ id, x0, y0, cols, rows, texRect });
      return { texRect, scale };
    },
    build(meta) {
      const packedFlow = flow.pack();
      const bounds: AABB = Number.isFinite(minX)
        ? { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] }
        : { min: [-6, -1, -6], max: [6, 8, 6] };
      return {
        viewId: meta.viewId,
        title: meta.title,
        subtitle: meta.subtitle,
        epistemicBadge: meta.epistemicBadge,
        solids: Float32Array.from(solids),
        solidCount: solids.length / SOLID_INSTANCE_FLOATS,
        lines: Float32Array.from(lines),
        lineCount: lines.length / LINE_INSTANCE_FLOATS,
        ribbons: Float32Array.from(ribbons),
        ribbonCount: ribbons.length / RIBBON_INSTANCE_FLOATS,
        flatFlowVertices: packedFlow.vertices,
        flatFlowIndices: packedFlow.indices,
        sheets: Float32Array.from(sheets),
        sheetBasis: Float32Array.from(sheetBasis),
        sheetReveal: Float32Array.from(sheetReveal),
        sheetCount: sheets.length / SHEET_INSTANCE_FLOATS,
        atlas: {
          width: atlasWriter.width,
          height: atlasWriter.height,
          data: atlasWriter.data,
        },
        atlasKey: meta.atlasKey,
        atlasRects,
        bounds,
        defaultCameraPose: meta.defaultCameraPose,
        pickBoxes,
        landmarks,
        calipers,
        summaryMetrics,
      };
    },
  };
}

function checkFiniteBuffer(name: string, buf: Float32Array, errors: string[]): void {
  for (let i = 0; i < buf.length; i++) {
    if (!Number.isFinite(buf[i]!)) {
      errors.push(`${name}[${i}] is non-finite (${buf[i]})`);
      return;
    }
  }
}

export function validateTt209mSceneGeometry(scene: Tt209mSpatialScene): Tt209mSceneValidationResult {
  const errors: string[] = [];

  if (scene.solids.length !== scene.solidCount * SOLID_INSTANCE_FLOATS) {
    errors.push(`solids buffer length mismatch: ${scene.solids.length} vs ${scene.solidCount} * ${SOLID_INSTANCE_FLOATS}`);
  }
  if (scene.lines.length !== scene.lineCount * LINE_INSTANCE_FLOATS) {
    errors.push(`lines buffer length mismatch: ${scene.lines.length} vs ${scene.lineCount} * ${LINE_INSTANCE_FLOATS}`);
  }
  if (scene.ribbons.length !== scene.ribbonCount * RIBBON_INSTANCE_FLOATS) {
    errors.push(`ribbons buffer length mismatch`);
  }
  if (scene.sheets.length !== scene.sheetCount * SHEET_INSTANCE_FLOATS) {
    errors.push(`sheets buffer length mismatch`);
  }
  if (scene.sheetBasis.length !== scene.sheetCount * SHEET_BASIS_FLOATS) {
    errors.push(`sheetBasis buffer length mismatch`);
  }
  if (scene.sheetReveal.length !== scene.sheetCount * SHEET_REVEAL_FLOATS) {
    errors.push(`sheetReveal buffer length mismatch`);
  }

  checkFiniteBuffer('solids', scene.solids, errors);
  checkFiniteBuffer('lines', scene.lines, errors);
  checkFiniteBuffer('ribbons', scene.ribbons, errors);
  checkFiniteBuffer('flatFlowVertices', scene.flatFlowVertices, errors);
  checkFiniteBuffer('sheets', scene.sheets, errors);
  checkFiniteBuffer('sheetBasis', scene.sheetBasis, errors);
  checkFiniteBuffer('sheetReveal', scene.sheetReveal, errors);
  checkFiniteBuffer('atlas.data', scene.atlas.data, errors);

  const atlasBytes = scene.atlas.data.byteLength;
  if (atlasBytes > TT209M_RG32F_MAX_BYTES) {
    errors.push(`Atlas byteLength ${atlasBytes} exceeds ${TT209M_RG32F_MAX_BYTES}`);
  }
  for (let i = 1; i < scene.atlas.data.length; i += 2) {
    const g = scene.atlas.data[i]!;
    if (g !== 0.0 && g !== 1.0) {
      errors.push(`Atlas G-channel texel at ${(i - 1) / 2} not binary: ${g}`);
      break;
    }
  }

  // Zero overlaps among atlasRects
  for (let i = 0; i < scene.atlasRects.length; i++) {
    const a = scene.atlasRects[i]!;
    for (let j = i + 1; j < scene.atlasRects.length; j++) {
      const b = scene.atlasRects[j]!;
      const overlapX = a.x0 < b.x0 + b.cols && a.x0 + a.cols > b.x0;
      const overlapY = a.y0 < b.y0 + b.rows && a.y0 + a.rows > b.y0;
      if (overlapX && overlapY) {
        errors.push(`Atlas rect overlap between ${a.id} and ${b.id}`);
      }
    }
  }

  const checkText = (label: string, text: string | undefined): void => {
    if (!text) return;
    const hit = findForbiddenTt209mString(text);
    if (hit) errors.push(`${label} contains forbidden UI token "${hit}": ${text}`);
  };
  checkText('title', scene.title);
  checkText('subtitle', scene.subtitle);
  for (const lm of scene.landmarks) {
    checkText(`landmark(${lm.id}).label`, lm.label);
    checkText(`landmark(${lm.id}).sublabel`, lm.sublabel);
  }
  for (const cal of scene.calipers) {
    checkText(`caliper(${cal.id}).label`, cal.label);
  }
  for (const m of scene.summaryMetrics) {
    checkText(`metric(${m.label}).label`, m.label);
    checkText(`metric(${m.label}).value`, m.value);
  }

  return { ok: errors.length === 0, errors };
}

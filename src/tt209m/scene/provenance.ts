/**
 * Geometry Packing Builders, Non-Overlapping RG32F Atlas Allocator, and
 * Strict Scene Validation (`src/tt209m/scene/provenance.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins, zero `Math.random()`.
 */

import { sha256Hex, utf8Bytes } from '../prng';
import type { AABB, CameraPose } from '../../render/camera';
import type { GlassSlab, GlassTube, StudioFloor } from '../../render/glassPasses';
import type { PickBox } from '../../render/pick';
import type { DimensionCaliper, LandmarkAnchor, Vec3 } from '../../render/primitives';
import { makeSheetFrame3D, sheetFrameWorldAabb } from '../../render/sheetFrame';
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

export function meanRow(data: ArrayLike<number>, row: number, width: number): number {
  let sum = 0;
  for (let i = 0; i < width; i++) sum += Math.abs(data[row * width + i]);
  return sum / width;
}

type PickInfo = Pick<PickBox, 'bayId' | 'partId' | 'semanticTag' | 'towerRole'>;
export interface Tt209mSceneBuilder {
  readonly atlasWriter: Rg32fAtlasWriter;
  readonly atlasRects: Tt209mSceneAtlasRect[];
  readonly pickBoxes: PickBox[];
  readonly landmarks: LandmarkAnchor[];
  readonly calipers: DimensionCaliper[];
  readonly summaryMetrics: Tt209mSceneMetricLine[];
  readonly paths: GlassTube[];
  readonly contacts: StudioFloor['contacts'][number][];
  addSolid(slab: GlassSlab, pick?: PickInfo): void;
  addSheet(slab: GlassSlab & { texRect: TexRect }): void;
  packMatrixToAtlas(opts: {
    readonly id: string;
    readonly x0: number;
    readonly y0: number;
    readonly cols: number;
    readonly rows: number;
    readonly values: Float32Array | readonly number[];
    readonly mode: 0 | 1;
    readonly minScaleFloor?: number;
    readonly unitScale?: boolean;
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
  const solids: GlassSlab[] = [], sheets: GlassSlab[] = [];
  const paths: GlassTube[] = [];
  const contacts: StudioFloor['contacts'][number][] = [];
  const atlasWriter = createRg32fAtlas(atlasWidth, atlasHeight);
  // Include only actual packed inputs and coordinates, not the unused atlas padding.
  const inputs: Uint8Array[] = [];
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

  function includeSlab(slab: GlassSlab, pick?: PickInfo) {
    const frame = makeSheetFrame3D(slab.center, slab.extent, slab.axes?.[0], slab.axes?.[1]);
    const { min, max } = sheetFrameWorldAabb(frame);
    includePoint(min);
    includePoint(max);
    if (pick) pickBoxes.push({ ...pick, frame, min, max });
  }

  return {
    atlasWriter, atlasRects, pickBoxes, landmarks, calipers, summaryMetrics, paths, contacts,
    addSolid(slab, pick) {
      includeSlab(slab, pick);
      solids.push(slab);
    },
    addSheet(slab) {
      includeSlab(slab);
      sheets.push(slab);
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
      if (arr.length !== cols * rows || !arr.every(Number.isFinite)) throw Error(`Invalid atlas payload: ${id}`);
      inputs.push(utf8Bytes(`${x0},${y0},${cols},${rows}\n`), new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
      const maxAbs = computeMaxAbs(arr, minScaleFloor);
      const scale = opts.unitScale ? 1 : mode === 1 ? Math.min(1.0 / maxAbs, 1.0 / minScaleFloor) : 1.0 / maxAbs;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          atlasWriter.setTexel(x0 + c, y0 + r, arr[r * cols + c], false);
        }
      }
      const texRect = atlasWriter.makeRect(x0, y0, cols, rows);
      atlasRects.push({ id, x0, y0, cols, rows, texRect });
      return { texRect, scale };
    },
    build(meta) {
      for (const path of paths) {
        const r = path.radius;
        for (const [x, y, z] of path.points) {
          includePoint([x - r, y - r, z - r]);
          includePoint([x + r, y + r, z + r]);
        }
      }
      const bounds: AABB = Number.isFinite(minX)
        ? { min: [minX, minY, minZ], max: [maxX, maxY, maxZ] }
        : { min: [-6, -1, -6], max: [6, 8, 6] };
      return {
        viewId: meta.viewId,
        title: meta.title,
        subtitle: meta.subtitle,
        epistemicBadge: meta.epistemicBadge,
        solids, solidCount: solids.length,
        sheets, sheetCount: sheets.length,
        paths, floor: { y: 0, contacts },
        atlas: {
          width: atlasWriter.width,
          height: atlasWriter.height,
          data: atlasWriter.data,
        },
        atlasKey: `${meta.atlasKey}:${sha256Hex(inputs)}`,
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

  if (scene.solids.length !== scene.solidCount || scene.sheets.length !== scene.sheetCount) {
    errors.push('Glass instance count mismatch');
  }
  for (const slab of [...scene.solids, ...scene.sheets]) {
    const values = [...slab.center, ...slab.extent, ...slab.tint, slab.signal, slab.opacity ?? 1,
      ...slab.axes?.flat() ?? [], ...slab.texRect ?? [], slab.valueScale ?? 1];
    if (!values.every(Number.isFinite) || slab.extent.some(x => x <= 0)) errors.push('Invalid slab');
  }
  for (const path of scene.paths) {
    if (![...path.points.flat(), path.radius, path.signal, ...path.tint].every(Number.isFinite)) {
      errors.push('Invalid path');
    }
  }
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

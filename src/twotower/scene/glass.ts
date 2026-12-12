import { GLASS, type GlassSlab, type StudioFloor } from '../../render/glassPasses';
import type { Vec3 } from '../../render/primitives';
import {
  SHEET_BASIS_FLOATS, SHEET_INSTANCE_FLOATS, SHEET_REVEAL_FLOATS,
  SHEET_HL_ACTIVE, SHEET_HL_BF16_GOLD, SHEET_HL_DIMMED, SHEET_HL_OPERAND_A,
  SHEET_HL_OPERAND_B, SHEET_HL_PATHWAY, SHEET_KIND_GHOST_RAIL,
  SHEET_REVEAL_COL_MAJOR, SHEET_REVEAL_ROW_MAJOR, SHEET_REVEAL_UNCOMPUTED,
  SHEET_ROLE_ACTIVATION, SHEET_ROLE_KV_K, SHEET_ROLE_KV_V, SHEET_ROLE_NORM,
  SHEET_ROLE_RESIDUAL, SHEET_ROLE_SCORES, SHEET_ROLE_SOFTMAX, SHEET_ROLE_WEIGHT,
} from '../../render/sheets';
import type { Rg32fValueAtlas, TexRect } from '../../scene/atlasPacker';
import type { TwoTowerSpatialScene } from './provenance';

const roleTint: Record<number, Vec3> = {
  [SHEET_ROLE_WEIGHT]: GLASS.sapphire,
  [SHEET_ROLE_ACTIVATION]: GLASS.cyan,
  [SHEET_ROLE_NORM]: GLASS.amber,
  [SHEET_ROLE_KV_K]: GLASS.teal,
  [SHEET_ROLE_KV_V]: GLASS.sapphire,
  [SHEET_ROLE_SCORES]: GLASS.violet,
  [SHEET_ROLE_SOFTMAX]: GLASS.teal,
  [SHEET_ROLE_RESIDUAL]: GLASS.ice,
};
const focusTint: Record<number, Vec3> = {
  [SHEET_HL_ACTIVE]: GLASS.coral,
  [SHEET_HL_BF16_GOLD]: GLASS.amber,
  [SHEET_HL_OPERAND_A]: GLASS.violet,
  [SHEET_HL_OPERAND_B]: GLASS.teal,
  [SHEET_HL_PATHWAY]: GLASS.ice,
};

// The faces read the individual RG32F texels. Light through the edge of the
// same plate uses their normalized RMS, excluding masked and unrevealed cells.
function edgeSignal(atlas: Rg32fValueAtlas, rect: TexRect, scale: number, reveal?: GlassSlab['reveal']): number {
  const [mode, col, row] = reveal ?? [0, 0, 0];
  if (mode === SHEET_REVEAL_UNCOMPUTED) return 0;
  const x = Math.round(rect[0] * atlas.width), y = Math.round(rect[1] * atlas.height);
  const cols = Math.round(rect[2] * atlas.width), rows = Math.round(rect[3] * atlas.height);
  let energy = 0, count = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (mode === SHEET_REVEAL_ROW_MAJOR && (r > row || (r === row && c > col))) continue;
      if (mode === SHEET_REVEAL_COL_MAJOR && (c > col || (c === col && r > row))) continue;
      const i = 2 * ((y + r) * atlas.width + x + c);
      if (atlas.data[i + 1] > 0.5) continue;
      energy += atlas.data[i] ** 2;
      count++;
    }
  }
  return count ? Math.min(1, Math.sqrt(energy / count) * scale) : 0;
}

type PackedSheets = Pick<TwoTowerSpatialScene, 'sheetCount' | 'sheetData' | 'sheetBasisData' | 'sheetRevealData'>;

/** Keep the oriented cell grid, CPU ray picks and glass faces in one coordinate system. */
export function makeCutawayGlass(
  { sheetCount = 0, sheetData: data, sheetBasisData: basis, sheetRevealData: progress }: PackedSheets,
  atlas: Rg32fValueAtlas | undefined,
  floor: StudioFloor,
): NonNullable<TwoTowerSpatialScene['glass']> {
  const slabs: GlassSlab[] = [];
  if (!data) return { slabs, floor };
  for (let i = 0; i < sheetCount; i++) {
    const s = i * SHEET_INSTANCE_FLOATS, b = i * SHEET_BASIS_FLOATS, p = i * SHEET_REVEAL_FLOATS;
    const ghost = data[s + 8] === SHEET_KIND_GHOST_RAIL;
    const role = data[s + 9], focus = data[s + 11];
    const reveal: GlassSlab['reveal'] = progress
      ? [progress[p], progress[p + 1], progress[p + 2], progress[p + 3]] : undefined;
    const texRect: TexRect | undefined = atlas && data[s + 15] > 0 && data[s + 16] > 0
      ? [data[s + 13], data[s + 14], data[s + 15], data[s + 16]] : undefined;
    const valueScale = data[s + 17];
    const pending = ghost || reveal?.[0] === SHEET_REVEAL_UNCOMPUTED;
    slabs.push({
      center: [data[s], data[s + 1], data[s + 2]],
      // Match the minimum thickness of the cutaway's pick frame. Background
      // capacity rails keep their thin profile beneath the live K/V slices.
      extent: [data[s + 3], ghost ? data[s + 4] : Math.max(data[s + 4], 0.085), data[s + 5]],
      axes: basis ? [[basis[b], basis[b + 1], basis[b + 2]], [basis[b + 3], basis[b + 4], basis[b + 5]]] : undefined,
      texRect, valueScale, reveal,
      signal: atlas && texRect && !pending ? edgeSignal(atlas, texRect, valueScale, reveal) : 0,
      tint: pending ? GLASS.slate : focusTint[focus] ?? roleTint[role] ?? GLASS.slate,
      opacity: pending ? 0.16 : focus === SHEET_HL_DIMMED ? 0.48 : focus === SHEET_HL_ACTIVE ? 1 : 0.88,
      frost: data[s + 10] || pending ? 0.54 : 0.16,
    });
  }
  return { slabs, floor };
}

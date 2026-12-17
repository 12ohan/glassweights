import type { LayerFormulaReadout } from '../../math/formulaFormat';
import type { PickBox } from '../../render/pick';
import type { FlowRibbonBuilder } from '../../render/ribbons';
import type { CellPopoverSpec } from '../../shared/overlayLayout';
import { CELL_TARGET_FILL, CELL_TARGET_FRAME, drawCellHighlight3D, spanFromSheetGrid } from '../../scene/sheetInspector';
import type { DiffusionAtlasRegionBox, DiffusionPickIdentity } from './types';

// The packed region is the physical-axis descriptor. Inspect its actual R/G
// texel, not a nearby activation selected by the current stepper or head.
export function inspectSheet(
  cell: DiffusionPickIdentity | null, boxes: readonly PickBox[],
  regions: readonly DiffusionAtlasRegionBox[], data: Float32Array, width: number,
  flow: FlowRibbonBuilder, note: string, detail?: string,
): { formula: LayerFormulaReadout; popover: CellPopoverSpec } | null {
  if (!cell?.tensorKey || cell.row === null || cell.col === null) return null;
  const key = cell.tensorKey;
  const box = boxes.find(b => b.partId === cell.partId && b.tensorKey === key);
  if (!box?.frame) return null;
  const grouped = key === 'scores' || key === 'softmax';
  const regionId = grouped ? key + '_g' + box.groupIndex : key;
  const region = regions.find(r => r.id === regionId || r.id === box.partId);
  if (!region) return null;
  const { rows, cols, x0, y0 } = region;
  const r = cell.row, c = cell.col;
  if (r < 0 || c < 0 || r >= rows || c >= cols) return null;
  const idx = ((y0 + r) * width + x0 + c) * 2;
  const isMasked = data[idx + 1] === 1;
  const value = isMasked && key === 'scores' ? -Infinity : data[idx];
  const frame = box.frame;
  const [cx,cy,cz] = frame.center, [ex,ey,ez] = frame.extent;
  const span = spanFromSheetGrid({ cx, cy, cz, ex, ey, ez, gridCols:cols, gridRows:rows, frame }, r,r,c,c);
  drawCellHighlight3D(flow, span, CELL_TARGET_FILL, CELL_TARGET_FRAME, 0.022, true);

  const transposed = ['w_q','w_k','w_v','w_gate','w_up','w_down'].includes(key);
  const position = cell.absPosition === null ? '' : ` · p=${cell.absPosition}`;
  const coords = grouped ? `q=${r}, k=${c}` : `${r},${c}`;
  const coordLabel = `[${coords}]${position}`;
  const headBadge = [
    cell.qHeadIndex === null ? '' : 'Q'+cell.qHeadIndex,
    cell.kvHeadIndex === null ? '' : 'KV'+cell.kvHeadIndex,
    cell.rotaryPlane === null ? '' : 'plane '+cell.rotaryPlane,
  ].filter(Boolean).join(' · ') || note;
  const source = transposed ? `${key}ᵀ[${r},${c}] = ${key}[${c},${r}]`
    : key === 'special_embeddings' ? `embed_tokens[${32+r},${c}]`
    : key === 'active_embeddings' ? `h₀[${r},${c}]`
    : key === 'kv_slot_norms' ? `‖${r===0?'K':'V'}[${c}]‖₂`
    : `${regionId}[${coords}]`;
  const valueText = isMasked ? (key==='scores' ? '−∞ (masked)' : '0 (masked)') : value.toPrecision(6);
  const equation = `${source} = ${valueText}`;
  const formula: LayerFormulaReadout = {
    tensorLabel: key, coordLabel, headBadge, value, valueText, equation, isMasked,
    subEquation: detail ?? note,
  };
  return { formula, popover: { world:span.frontPoint, tensorLabel:key, coordLabel, badge:headBadge, equation, valueText } };
}

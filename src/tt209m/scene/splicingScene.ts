/**
 * View 2: Real-Checkpoint NIAH Splicing, Reordering & 26× Sink Suppression Scene
 * (`src/tt209m/scene/splicingScene.ts`).
 *
 * 128×128 RG32F Atlas (131,072 B = 128 KiB).
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import {
  CELL_ACTIVATION_GREEN,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_WEIGHT_BLUE,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_CYAN,
  RIBBON_KIND_ARROW_POS_X,
} from '../../render/primitives';
import { FRAME_XY_AXES, FRAME_XZ_AXES } from '../../render/sheetFrame';
import {
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_NORMAL,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
} from '../../render/sheets';
import { unpackFlatTensor2D, unpackFlatTensor3D } from '../dataLoader';
import type { Tt209mSessionState } from '../session';
import {
  formatSafeFixed,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
} from '../types';
import { createTt209mSceneBuilder } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

function meanFlat(data: Float32Array): number {
  if (data.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i]!;
  return sum / data.length;
}

export function buildTt209mSplicingScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
): Tt209mSpatialScene {
  const desc = getTt209mViewDescriptor('splicing');
  const b = createTt209mSceneBuilder(desc.atlasWidth, desc.atlasHeight);

  const primaryArm = spec.architectureSpec.arms[state.activeArmId];
  const compareArm = spec.architectureSpec.arms[state.compareArmId];

  const condTrace = traces?.niahTrace.conditions[state.niahCondition];
  const pTrace = condTrace?.byArm[state.activeArmId];
  const cTrace = condTrace?.byArm[state.compareArmId];

  const pMatData = pTrace
    ? unpackFlatTensor2D(
        state.niahCondition === 'contiguous' ? pTrace.sinkMassPos0 : pTrace.chunkStartMass,
      ).data
    : new Float32Array(24 * 12).fill(
        spec.stageDScoreboard.arms[state.activeArmId].phase3.e1b_spliced_4x256
          .e2b_tower_b_f_attn_chunk_sum3 ?? 0.012,
      );

  const cMatData = cTrace
    ? unpackFlatTensor2D(
        state.niahCondition === 'contiguous' ? cTrace.sinkMassPos0 : cTrace.chunkStartMass,
      ).data
    : new Float32Array(24 * 12).fill(
        spec.stageDScoreboard.arms[state.compareArmId].phase3.e1b_spliced_4x256
          .e2b_tower_b_f_attn_chunk_sum3 ?? 0.06,
      );

  const pNeedleData = pTrace
    ? unpackFlatTensor2D(pTrace.needleAttnMass).data
    : new Float32Array(24 * 12).fill(0.025);

  const pPack = b.packMatrixToAtlas({
    id: 'primary_sink_24x12',
    x0: 0,
    y0: 0,
    cols: 12,
    rows: 24,
    values: pMatData,
    mode: 1,
    minScaleFloor: 0.02,
  });
  const cPack = b.packMatrixToAtlas({
    id: 'compare_sink_24x12',
    x0: 16,
    y0: 0,
    cols: 12,
    rows: 24,
    values: cMatData,
    mode: 1,
    minScaleFloor: 0.02,
  });
  const needlePack = b.packMatrixToAtlas({
    id: 'primary_needle_24x12',
    x0: 32,
    y0: 0,
    cols: 12,
    rows: 24,
    values: pNeedleData,
    mode: 1,
    minScaleFloor: 0.02,
  });

  // 4 Landmark layer slices (each 12 rows x 8 cols) packed cleanly at y0 = 32
  const landmarkLayerIndices = pTrace?.keyLandmarkAttnSlices.layerIndices ?? [0, 7, 15, 23];
  const landmarkRects: { readonly texRect: readonly [number, number, number, number]; readonly scale: number }[] = [];
  if (pTrace) {
    const lm3d = unpackFlatTensor3D(pTrace.keyLandmarkAttnSlices.attnMass);
    const sliceLen = lm3d.d1 * lm3d.d2; // 12 * 8 = 96
    for (let li = 0; li < Math.min(4, lm3d.d0); li++) {
      const sub = lm3d.data.subarray(li * sliceLen, (li + 1) * sliceLen);
      landmarkRects.push(
        b.packMatrixToAtlas({
          id: `landmark_L${landmarkLayerIndices[li] ?? li}`,
          x0: li * 16,
          y0: 32,
          cols: lm3d.d2,
          rows: lm3d.d1,
          values: sub,
          mode: 1,
          minScaleFloor: 0.02,
        }),
      );
    }
  } else {
    const fallback = new Float32Array(12 * 8).fill(0.125);
    for (let li = 0; li < 4; li++) {
      landmarkRects.push(
        b.packMatrixToAtlas({
          id: `landmark_fallback_${li}`,
          x0: li * 16,
          y0: 32,
          cols: 8,
          rows: 12,
          values: fallback,
          mode: 1,
          minScaleFloor: 0.05,
        }),
      );
    }
  }

  // E1b 4x256 companion c_blk curve (4 x 16) packed at y0 = 56 if enabled
  const e1b = traces?.niahTrace.e1b4x256Companion.byArm[state.activeArmId];
  const cBlkVals = e1b?.cBlkPos0ByBlock_spliced_4x256?.values
    ? unpackFlatTensor2D(e1b.cBlkPos0ByBlock_spliced_4x256.values).data
    : new Float32Array(4 * 16).fill(0.25);
  const cBlkPack = b.packMatrixToAtlas({
    id: 'e1b_cblk_4x16',
    x0: 0,
    y0: 56,
    cols: 16,
    rows: 4,
    values: cBlkVals,
    mode: 1,
    minScaleFloor: 1.0,
  });

  // Stage Floor
  b.addSolid({
    center: [0, -0.25, 0],
    extent: [15.5, 0.22, 9.0],
    cellFamily: CELL_NEUTRAL,
    bayId: -1,
    wireAlpha: 0.24,
  });

  // 4 Prefix Chunks along X-axis
  const chunkOrder = condTrace?.chunkOrder ?? [0, 1, 2, 3];
  const needleChunk = condTrace?.needleChunkIndex ?? 0;
  const chunkXs = [-5.4, -2.4, 0.6, 3.6];
  const queryX = 6.4;

  for (let i = 0; i < 4; i++) {
    const cx = chunkXs[i]!;
    const origIdx = chunkOrder[i] ?? i;
    const isNeedle = origIdx === needleChunk;
    b.addSolid({
      center: [cx, 0.25, -2.2],
      extent: [2.2, isNeedle ? 0.56 : 0.36, 1.5],
      cellFamily: isNeedle ? CELL_ACTIVATION_GREEN : CELL_WEIGHT_BLUE,
      bayId: i,
      highlight: isNeedle ? 1 : 0,
    });
    b.pickBoxes.push({
      bayId: i,
      partId: `chunk_${i}`,
      semanticTag: `Chunk Slot ${i} (Orig C${origIdx}${isNeedle ? ' · NEEDLE' : ''})`,
      min: [cx - 1.1, 0, -2.95],
      max: [cx + 1.1, 0.6, -1.45],
    });

    // Flow arc from chunk to Denoiser Query block
    b.flow.addCubicXZ(
      { x: cx, z: -1.4 },
      { x: cx + 1.2, z: 0.4 },
      { x: queryX - 1.4, z: 0.4 },
      { x: queryX, z: -1.4 },
      0.58 + (isNeedle ? 0.14 : 0),
      isNeedle ? 0.22 : 0.12,
      isNeedle
        ? { r: 0.29, g: 0.87, b: 0.5, a: 0.88 }
        : { r: 0.39, g: 0.48, b: 0.96, a: 0.56 },
      true,
    );
  }

  // Denoiser Query Block
  b.addSolid({
    center: [queryX, 0.32, -2.2],
    extent: [1.9, 0.52, 1.5],
    cellFamily: CELL_MOE_AMBER,
    bayId: 10,
    highlight: 2,
  });

  // Side-by-side 24x12 RG32F Heat Plates: Primary vs Compare
  b.addSheet({
    center: [-3.8, 2.5, 1.1],
    extent: [2.6, 0.07, 4.0],
    cols: 12,
    rows: 24,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_SOFTMAX,
    texRect: pPack.texRect,
    valueScale: pPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_BF16_GOLD,
  });

  b.addSheet({
    center: [0.0, 2.5, 1.1],
    extent: [2.6, 0.07, 4.0],
    cols: 12,
    rows: 24,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_SCORES,
    texRect: cPack.texRect,
    valueScale: cPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_ACTIVE,
  });

  b.addSheet({
    center: [3.8, 2.5, 1.1],
    extent: [2.6, 0.07, 4.0],
    cols: 12,
    rows: 24,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_ACTIVATION,
    texRect: needlePack.texRect,
    valueScale: needlePack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_NORMAL,
  });

  // 4 Landmark Layer Plates along front table edge
  for (let li = 0; li < landmarkRects.length; li++) {
    const lx = -4.5 + li * 3.0;
    const rect = landmarkRects[li]!;
    b.addSheet({
      center: [lx, 0.0, 3.1],
      extent: [2.2, 0.06, 1.4],
      cols: 8,
      rows: 12,
      axes: FRAME_XZ_AXES,
      role: SHEET_ROLE_SOFTMAX,
      texRect: rect.texRect,
      valueScale: rect.scale,
      paletteMode: 1,
      highlight: li === 2 ? SHEET_HL_ACTIVE : SHEET_HL_NORMAL,
    });
  }

  // E1b 4x256 c_blk companion ribbon strip if enabled
  if (state.showE1bCompanion) {
    b.addSheet({
      center: [0, 0.06, -3.7],
      extent: [11.0, 0.07, 1.1],
      cols: 16,
      rows: 4,
      axes: FRAME_XZ_AXES,
      role: SHEET_ROLE_ACTIVATION,
      texRect: cBlkPack.texRect,
      valueScale: cBlkPack.scale,
      paletteMode: 1,
      highlight: SHEET_HL_BF16_GOLD,
    });
  }

  b.addRibbon({
    center: [-1.9, 2.5, 1.2],
    extent: [1.0, 0.2, 0.2],
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_CYAN,
    alpha: 0.78,
  });
  b.addRibbon({
    center: [1.9, 2.5, 1.2],
    extent: [1.0, 0.2, 0.2],
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_AMBER,
    alpha: 0.78,
  });

  // Compute exact headline sink percentages for landmarks & telemetry
  const pSinkPct = meanFlat(pMatData) * 100;
  const cSinkPct = meanFlat(cMatData) * 100;
  const pNeedlePct = meanFlat(pNeedleData) * 100;
  const sinkRatio = pSinkPct > 1e-6 ? cSinkPct / pSinkPct : 1.0;

  b.landmarks.push(
    {
      id: 'primary-sink',
      label: `${primaryArm.shortLabel}: ${pSinkPct.toFixed(2)}%`,
      sublabel: `${state.niahCondition === 'contiguous' ? 'Tok-0 Sink' : 'Chunk-Start Hijack'} (24×12)`,
      world: [-3.8, 4.75, 1.1],
      tone: 'cyan',
      align: 'center',
      tier: 'primary',
    },
    {
      id: 'compare-sink',
      label: `${compareArm.shortLabel}: ${cSinkPct.toFixed(2)}%`,
      sublabel: `${sinkRatio.toFixed(1)}× vs Primary`,
      world: [0.0, 4.75, 1.1],
      tone: 'gold',
      align: 'center',
      tier: 'primary',
    },
    {
      id: 'needle-mass',
      label: `Needle Attn: ${pNeedlePct.toFixed(2)}%`,
      sublabel: pTrace ? `Margin ${formatSafeFixed(pTrace.logitMarginNats, 2)} nats` : 'Stage D NIAH',
      world: [3.8, 4.75, 1.1],
      tone: 'default',
      align: 'center',
      tier: 'primary',
    },
  );

  const stageDP3 = spec.stageDScoreboard.arms[state.activeArmId].phase3;
  const e1bSpliced = e1b ? meanFlat(unpackFlatTensor2D(e1b.towerBChunkStartSum_spliced_4x256).data) * 100 : null;

  b.summaryMetrics.push(
    { label: 'Condition', value: `${state.niahCondition} (chunkLen=240 × 4)` },
    {
      label: `${primaryArm.shortLabel} Sink/CS`,
      value: `${pSinkPct.toFixed(2)}% (vs ${compareArm.shortLabel} ${cSinkPct.toFixed(2)}%)`,
      tone: pSinkPct < cSinkPct ? 'good' : 'warn',
    },
    {
      label: 'Needle Mass & Margin',
      value: `${pNeedlePct.toFixed(2)}% · ${formatSafeFixed(
        pTrace?.logitMarginNats ?? stageDP3.e2a_single_needle[state.niahCondition].margin_mean_nats,
        2,
      )} nats`,
      tone: 'accent',
    },
    {
      label: 'E2a 200-Prompt Acc',
      value: `${(stageDP3.e2a_single_needle[state.niahCondition].acc_4way * 100).toFixed(1)}% (4-way)`,
    },
  );
  if (e1bSpliced !== null) {
    b.summaryMetrics.push({
      label: 'E1b 4×256 CS Sum',
      value: `${e1bSpliced.toFixed(2)}% (Stage D companion)`,
    });
  }

  return b.build({
    viewId: 'splicing',
    title: 'NIAH Splicing, Reordering & 26× Sink Suppression',
    subtitle: `${primaryArm.shortLabel} vs ${compareArm.shortLabel} · ${state.niahCondition}`,
    epistemicBadge: traces ? 'T4' : 'T2',
    atlasKey: `splicing:${state.activeArmId}:${state.compareArmId}:${state.niahCondition}:${state.showE1bCompanion ? 1 : 0}:${traces ? 'T' : 'S'}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

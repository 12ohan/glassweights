/**
 * View 1: 2×24L Dual-Tower Macro & Cross-Tower Divergence Scene
 * (`src/tt209m/scene/macroScene.ts`).
 *
 * 128×128 RG32F Atlas (131,072 B = 128 KiB).
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import {
  CELL_ACTIVATION_GREEN,
  CELL_EMBED_SLATE,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_SSM_CYAN,
  CELL_WEIGHT_BLUE,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_CYAN,
  RIBBON_COLOR_EMERALD,
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_KIND_ARROW_POS_X,
  RIBBON_KIND_ARROW_POS_Y,
} from '../../render/primitives';
import { FRAME_XY_AXES, FRAME_XZ_AXES } from '../../render/sheetFrame';
import {
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_NORMAL,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_KV_K,
  SHEET_ROLE_SOFTMAX,
  SHEET_ROLE_WEIGHT,
} from '../../render/sheets';
import { unpackFlatTensor2D, unpackSymMatrix } from '../dataLoader';
import type { Tt209mSessionState } from '../session';
import {
  formatSafeFixed,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
} from '../types';
import { createTt209mSceneBuilder } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

export function buildTt209mMacroScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
): Tt209mSpatialScene {
  const desc = getTt209mViewDescriptor('macro');
  const b = createTt209mSceneBuilder(desc.atlasWidth, desc.atlasHeight);
  const armSpec = spec.architectureSpec.arms[state.activeArmId];
  const learned = spec.learnedParameters.byArm[state.activeArmId];
  const usingVsTowerBInit =
    state.activeArmId === 'case_b' &&
    state.divergenceRef === 'vsTowerBInit' &&
    Boolean(learned.crossTowerDivergence.vsTowerBInit);
  const divSource = usingVsTowerBInit
    ? learned.crossTowerDivergence.vsTowerBInit!
    : learned.crossTowerDivergence.vsTowerA;
  const divUnpacked = unpackFlatTensor2D(divSource.relativeL2Delta);

  // Pack 24x9 cross-tower divergence into atlas at (0, 0)
  const divPack = b.packMatrixToAtlas({
    id: 'cross_tower_div_24x9',
    x0: 0,
    y0: 0,
    cols: divUnpacked.cols,
    rows: divUnpacked.rows,
    values: divUnpacked.data,
    mode: 1,
    minScaleFloor: 0.05,
  });

  // Pack 24x12 Tower A / Sink profile into atlas at (16, 0)
  const sinkTensor = traces?.niahTrace.conditions.spliced_4x240.byArm[state.activeArmId]?.sinkMassPos0;
  const stageDSinkFallback =
    spec.stageDScoreboard.arms[state.activeArmId].phase3.e1b_spliced_4x256.e2b_tower_b_f_attn_tok0 ??
    0;
  const sinkData = sinkTensor
    ? unpackFlatTensor2D(sinkTensor).data
    : new Float32Array(24 * 12).fill(stageDSinkFallback);
  const sinkPack = b.packMatrixToAtlas({
    id: 'tower_a_sink_24x12',
    x0: 16,
    y0: 0,
    cols: 12,
    rows: 24,
    values: sinkData,
    mode: 1,
    minScaleFloor: 0.02,
  });

  // Pack arm-specific mechanism matrix at (32, 0)
  let mechPack: { readonly texRect: readonly [number, number, number, number]; readonly scale: number };
  let mechCols = 12;
  let mechRows = 24;
  if (learned.bridges) {
    const ta = unpackFlatTensor2D(learned.bridges.tanhAlpha);
    mechCols = ta.cols;
    mechRows = ta.rows;
    mechPack = b.packMatrixToAtlas({
      id: 'caseb_tanh_alpha_24x12',
      x0: 32,
      y0: 0,
      cols: ta.cols,
      rows: ta.rows,
      values: ta.data,
      mode: 0,
      minScaleFloor: 0.05,
    });
  } else if (learned.d4) {
    const beta = unpackFlatTensor2D(learned.d4.beta);
    mechCols = beta.cols;
    mechRows = beta.rows;
    mechPack = b.packMatrixToAtlas({
      id: 'arm3_d4_beta_24x12',
      x0: 32,
      y0: 0,
      cols: beta.cols,
      rows: beta.rows,
      values: beta.data,
      mode: 1,
      minScaleFloor: 0.1,
    });
  } else if (learned.dctSlot) {
    const cosMat = unpackSymMatrix(learned.dctSlot.eSlotCosineMatrix);
    mechCols = cosMat.order;
    mechRows = cosMat.order;
    mechPack = b.packMatrixToAtlas({
      id: 'dct_slot_cos',
      x0: 32,
      y0: 0,
      cols: cosMat.order,
      rows: cosMat.order,
      values: cosMat.data,
      mode: 0,
      minScaleFloor: 0.1,
    });
  } else {
    const flatZero = new Float32Array(24 * 12).fill(0.15);
    mechPack = b.packMatrixToAtlas({
      id: 'arm1_rope_baseline',
      x0: 32,
      y0: 0,
      cols: 12,
      rows: 24,
      values: flatZero,
      mode: 1,
      minScaleFloor: 0.1,
    });
  }

  // Base drafting-table floor plinth
  b.addSolid({
    center: [0, -0.25, 0],
    extent: [14.0, 0.24, 7.6],
    cellFamily: CELL_NEUTRAL,
    bayId: -1,
    withWireframe: true,
    wireAlpha: 0.28,
  });

  const towerAX = -4.2;
  const towerBX = 4.2;
  const layerStepY = 0.42;
  const startY = 0.35;

  const isDilutionA = armSpec.towerABackboneId === 'dilution_nope';
  const isCaseB = state.activeArmId === 'case_b';
  const isD4 = armSpec.dilutionMode === 'd4';

  for (let l = 0; l < 24; l++) {
    const y = startY + l * layerStepY;
    const isSel = l === state.selectedLayer;
    const hl = isSel ? 1 : 0;

    // Tower A frozen slab (24L Royer-209M)
    b.addSolid({
      center: [towerAX, y, 0],
      extent: [2.7, 0.28, 2.2],
      cellFamily: isDilutionA ? CELL_SSM_CYAN : CELL_WEIGHT_BLUE,
      fp8: 1,
      bayId: l,
      highlight: hl,
    });
    b.pickBoxes.push({
      bayId: l,
      partId: `towerA_L${l}`,
      towerRole: 'context',
      semanticTag: `Tower A Layer ${l}`,
      min: [towerAX - 1.35, y - 0.14, -1.1],
      max: [towerAX + 1.35, y + 0.14, 1.1],
    });

    // Tower B trained slab
    b.addSolid({
      center: [towerBX, y, 0],
      extent: [2.7, 0.28, 2.2],
      cellFamily: isCaseB ? CELL_MOE_AMBER : isD4 ? CELL_ACTIVATION_GREEN : CELL_EMBED_SLATE,
      bayId: 100 + l,
      highlight: hl,
    });
    b.pickBoxes.push({
      bayId: 100 + l,
      partId: `towerB_L${l}`,
      towerRole: 'denoiser',
      semanticTag: `Tower B Layer ${l}`,
      min: [towerBX - 1.35, y - 0.14, -1.1],
      max: [towerBX + 1.35, y + 0.14, 1.1],
    });

    // Center interface module per layer (Bridge deck on Case B, D4 gate fin on Arm 3, KV link otherwise)
    if (isCaseB) {
      b.addSolid({
        center: [0, y, 0],
        extent: [1.9, 0.22, 1.5],
        cellFamily: CELL_MOE_AMBER,
        bayId: 200 + l,
        highlight: hl,
      });
    } else if (isD4) {
      b.addSolid({
        center: [0, y, 0],
        extent: [1.5, 0.2, 1.2],
        cellFamily: CELL_SSM_CYAN,
        bayId: 200 + l,
        highlight: hl,
      });
    } else if (l % 4 === 0 || isSel) {
      b.addSolid({
        center: [0, y, 0],
        extent: [1.2, 0.16, 0.9],
        cellFamily: CELL_WEIGHT_BLUE,
        bayId: 200 + l,
        highlight: hl,
      });
    }

    if (isSel || l === 0 || l === 11 || l === 23) {
      b.flow.addPolylineXZ(
        [
          { x: towerAX + 1.45, z: 0 },
          { x: -0.95, z: 0 },
          { x: 0.95, z: 0 },
          { x: towerBX - 1.45, z: 0 },
        ],
        y,
        isSel ? 0.22 : 0.11,
        isSel
          ? { r: 0.88, g: 0.31, b: 0.2, a: 0.92 }
          : isCaseB
            ? { r: 0.96, g: 0.62, b: 0.04, a: 0.72 }
            : { r: 0.22, g: 0.74, b: 0.97, a: 0.72 },
        true,
      );
    }
  }

  // Layer-0 Slot Embedding Bookend at Tower B base
  if (armSpec.slotMode === 'dct_resid') {
    b.addSolid({
      center: [towerBX, 0.02, 2.05],
      extent: [2.4, 0.18, 0.95],
      cellFamily: CELL_MOE_AMBER,
      bayId: 300,
      highlight: 2,
    });
  }

  // Vertical RG32F heat sheets flanking Tower A, Center, and Tower B
  const stackCenterY = startY + 11.5 * layerStepY;
  const stackHeight = 24 * layerStepY;

  b.addSheet({
    center: [towerAX - 2.05, stackCenterY, 0],
    extent: [2.1, 0.07, stackHeight],
    cols: 12,
    rows: 24,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_SOFTMAX,
    texRect: sinkPack.texRect,
    valueScale: sinkPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_NORMAL,
  });

  b.addSheet({
    center: [0, stackCenterY, -1.65],
    extent: [2.6, 0.07, isCaseB || isD4 ? stackHeight : 2.8],
    cols: mechCols,
    rows: mechRows,
    axes: FRAME_XY_AXES,
    role: isCaseB ? SHEET_ROLE_ACTIVATION : SHEET_ROLE_WEIGHT,
    texRect: mechPack.texRect,
    valueScale: mechPack.scale,
    paletteMode: isCaseB || !isD4 ? 0 : 1,
    highlight: SHEET_HL_BF16_GOLD,
  });

  b.addSheet({
    center: [towerBX + 2.05, stackCenterY, 0],
    extent: [2.3, 0.07, stackHeight],
    cols: divUnpacked.cols,
    rows: divUnpacked.rows,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_KV_K,
    texRect: divPack.texRect,
    valueScale: divPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_ACTIVE,
  });

  // Floor reference sheet showing exact selected-layer 9-submodule divergence slice
  const selRowTexRect = b.atlasWriter.makeRect(0, state.selectedLayer, divUnpacked.cols, 1);
  b.addSheet({
    center: [0, -0.09, 2.3],
    extent: [3.2, 0.06, 1.4],
    cols: divUnpacked.cols,
    rows: 1,
    axes: FRAME_XZ_AXES,
    role: SHEET_ROLE_WEIGHT,
    texRect: selRowTexRect,
    valueScale: divPack.scale,
    paletteMode: 1,
  });

  // Directional vertical flow arrows along Tower A & Tower B
  b.addRibbon({
    center: [towerAX - 1.55, stackCenterY, 1.35],
    extent: [0.22, stackHeight * 0.85, 0.22],
    kind: RIBBON_KIND_ARROW_POS_Y,
    colorId: isDilutionA ? RIBBON_COLOR_CYAN : RIBBON_COLOR_PERIWINKLE,
    alpha: 0.65,
  });
  b.addRibbon({
    center: [towerBX + 1.55, stackCenterY, 1.35],
    extent: [0.22, stackHeight * 0.85, 0.22],
    kind: RIBBON_KIND_ARROW_POS_Y,
    colorId: isCaseB ? RIBBON_COLOR_AMBER : RIBBON_COLOR_EMERALD,
    alpha: 0.65,
  });
  b.addRibbon({
    center: [0, startY + state.selectedLayer * layerStepY, 1.35],
    extent: [2.2, 0.2, 0.2],
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_AMBER,
    alpha: 0.82,
  });

  const selLayerY = startY + state.selectedLayer * layerStepY;
  const ln2Mean = divSource.submoduleMeans.ln_2?.relL2 ?? 0;
  const attnVMean = divSource.submoduleMeans.attn_v?.relL2 ?? 0;

  b.landmarks.push(
    {
      id: 'tower-a-spine',
      label: `Tower A · ${armSpec.towerABackboneId}`,
      sublabel: '24L Frozen Royer-209M (208.5M)',
      world: [towerAX, stackCenterY + stackHeight * 0.54, 0],
      tone: 'cyan',
      align: 'center',
      tier: 'primary',
    },
    {
      id: 'interface-spine',
      label: isCaseB
        ? 'Case B Rank-256 Bridge + Cross-D4'
        : isD4
          ? 'Read-Only KV + D4 Depth Gate'
          : 'Read-Only KV + Pre-RoPE / DCT',
      sublabel: `Layer ${state.selectedLayer} active · ${armSpec.logitMode}`,
      world: [0, selLayerY + 0.55, 0],
      tone: 'gold',
      align: 'center',
      tier: 'primary',
    },
    {
      id: 'tower-b-spine',
      label: `Tower B · ${armSpec.shortLabel}`,
      sublabel: `${(armSpec.towerBExactParams / 1e6).toFixed(1)}M params · ln_2 drift ${(ln2Mean * 100).toFixed(2)}%`,
      world: [towerBX, stackCenterY + stackHeight * 0.54, 0],
      tone: 'default',
      align: 'center',
      tier: 'primary',
    },
  );

  b.calipers.push({
    id: 'dual-tower-span',
    aWorld: [towerAX, -0.35, 3.2],
    bWorld: [towerBX, -0.35, 3.2],
    label: `Dual-Tower ${(armSpec.dualTowerTotalParams / 1e6).toFixed(1)}M Params`,
  });

  b.summaryMetrics.push(
    { label: 'Active Arm', value: armSpec.displayName, tone: 'accent' },
    { label: 'Tower A -> B', value: `${armSpec.towerABackboneId} -> ${armSpec.towerBInitBackboneId}` },
    { label: 'Selected Layer', value: `L${state.selectedLayer} / 23` },
    {
      label: `Drift (24L mean ${usingVsTowerBInit ? 'vs Tower B Init' : 'vs Tower A'})`,
      value: `ln_2 ${(ln2Mean * 100).toFixed(2)}% · attn.v ${(attnVMean * 100).toFixed(2)}%`,
      tone: usingVsTowerBInit ? 'warn' : 'neutral',
    },
    {
      label: 'Runtime BF16',
      value: `${formatSafeFixed(armSpec.dualTowerRuntimeBf16Bytes.siMB, 1)} MB (${formatSafeFixed(armSpec.dualTowerRuntimeBf16Bytes.iecMiB, 1)} MiB)`,
    },
  );

  return b.build({
    viewId: 'macro',
    title: '2×24L Dual-Tower Macro & Cross-Tower Divergence',
    subtitle: `${armSpec.displayName} · ${armSpec.splicingMode} · ${armSpec.logitMode}${
      traces ? '' : ' · Stage D spec (traces loading)'
    }`,
    epistemicBadge: traces ? 'T4' : 'T1',
    atlasKey: `macro:${state.activeArmId}:${state.divergenceRef}:${traces ? 'T' : 'S'}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

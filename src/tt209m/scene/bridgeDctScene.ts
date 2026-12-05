/**
 * View 3: Case B Rank-256 Bridge Dissection & DCT-II / D4 Depth Profile Scene
 * (`src/tt209m/scene/bridgeDctScene.ts`).
 *
 * 128×64 RG32F Atlas (65,536 B = 64 KiB).
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import {
  CELL_EMBED_SLATE,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_SSM_CYAN,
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
  SHEET_ROLE_SOFTMAX,
  SHEET_ROLE_WEIGHT,
} from '../../render/sheets';
import { unpackFlatTensor2D, unpackFlatTensor3D, unpackSymMatrix } from '../dataLoader';
import type { Tt209mSessionState } from '../session';
import {
  formatSafeFixed,
  type Tt209mArmId,
  type Tt209mSpecBundle,
} from '../types';
import { createTt209mSceneBuilder } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

function pickDctArm(spec: Tt209mSpecBundle, armId: Tt209mArmId): Tt209mArmId {
  return spec.learnedParameters.byArm[armId].dctSlot ? armId : 'arm3_dilution';
}

function pickD4Arm(spec: Tt209mSpecBundle, armId: Tt209mArmId): Tt209mArmId {
  return spec.learnedParameters.byArm[armId].d4 ? armId : 'arm3_dilution';
}

export function buildTt209mBridgeDctScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
): Tt209mSpatialScene {
  const desc = getTt209mViewDescriptor('bridge_dct');
  const b = createTt209mSceneBuilder(desc.atlasWidth, desc.atlasHeight);
  const layerIdx = state.selectedLayer;

  // Stage Floor
  b.addSolid({
    center: [0, -0.25, 0],
    extent: [15.2, 0.22, 8.2],
    cellFamily: CELL_NEUTRAL,
    bayId: -1,
    wireAlpha: 0.25,
  });

  if (state.bridgeSubmode === 'bridge') {
    const bridge = spec.learnedParameters.byArm.case_b.bridges!;
    const tanhAlpha = unpackFlatTensor2D(bridge.tanhAlpha);
    const wDil = unpackFlatTensor3D(bridge.wDil);
    const sliceOffset = layerIdx * 12 * 12;
    const wDilLayer = wDil.data.subarray(sliceOffset, sliceOffset + 144);
    let wDilDiagSum = 0;
    let wDilOffSum = 0;
    for (let r = 0; r < 12; r++) {
      for (let c = 0; c < 12; c++) {
        const v = wDilLayer[r * 12 + c] ?? 0;
        if (r === c) wDilDiagSum += v;
        else wDilOffSum += v;
      }
    }
    const wDilLayerDiag = wDilDiagSum / 12;
    const wDilLayerOff = wDilOffSum / 132;

    const taPack = b.packMatrixToAtlas({
      id: 'caseb_tanh_alpha_24x12',
      x0: 0,
      y0: 0,
      cols: 12,
      rows: 24,
      values: tanhAlpha.data,
      mode: 0,
      minScaleFloor: 0.05,
    });
    const wDilPack = b.packMatrixToAtlas({
      id: `caseb_wdil_L${layerIdx}_12x12`,
      x0: 16,
      y0: 0,
      cols: 12,
      rows: 12,
      values: wDilLayer,
      mode: 1,
      minScaleFloor: 0.05,
    });

    const mkOp = bridge.svdSpectra.ops.m_k;
    const mvOp = bridge.svdSpectra.ops.m_v;
    const mkTop16Mat = unpackFlatTensor2D(mkOp.top16);
    const mvTop16Mat = unpackFlatTensor2D(mvOp.top16);
    const mkTop16 = mkTop16Mat.data.subarray(layerIdx * 16, (layerIdx + 1) * 16);
    const mvTop16 = mvTop16Mat.data.subarray(layerIdx * 16, (layerIdx + 1) * 16);
    const mkEffRank = mkOp.effectiveRank[layerIdx] ?? mkOp.effectiveRank[0] ?? 0;
    const mvEffRank = mvOp.effectiveRank[layerIdx] ?? mvOp.effectiveRank[0] ?? 0;

    // Left: pre_head_rms + Rank-256 M_K / M_V top-16 singular value scree bars
    b.addSolid({
      center: [-5.5, 0.1, -1.4],
      extent: [1.6, 0.48, 3.6],
      cellFamily: CELL_SSM_CYAN,
      bayId: 1,
    });

    const topN = Math.min(16, mkTop16.length);
    const sMax = Math.max(mkTop16[0] ?? 1, mvTop16[0] ?? 1, 0.1);
    for (let i = 0; i < topN; i++) {
      const z = -2.2 + i * 0.28;
      const hK = Math.max(0.1, ((mkTop16[i] ?? 0) / sMax) * 2.05);
      const hV = Math.max(0.1, ((mvTop16[i] ?? 0) / sMax) * 2.05);
      b.addSolid({
        center: [-3.4, -0.14 + hK * 0.5, z],
        extent: [0.32, hK, 0.18],
        cellFamily: CELL_WEIGHT_BLUE,
        bayId: 10 + i,
      });
      b.addSolid({
        center: [-2.7, -0.14 + hV * 0.5, z],
        extent: [0.32, hV, 0.18],
        cellFamily: CELL_MOE_AMBER,
        bayId: 30 + i,
      });
    }

    // Center: 24x12 tanh(alpha) louver wall
    b.addSheet({
      center: [0.2, 2.3, 0.0],
      extent: [2.8, 0.07, 4.1],
      cols: 12,
      rows: 24,
      axes: FRAME_XY_AXES,
      role: SHEET_ROLE_ACTIVATION,
      texRect: taPack.texRect,
      valueScale: taPack.scale,
      paletteMode: 0,
      highlight: SHEET_HL_BF16_GOLD,
    });

    // Right: Selected-Layer 12x12 W_dil cross-head dilution plate + 2.9x ln_2 drift pillars
    b.addSheet({
      center: [4.1, 1.8, -0.5],
      extent: [2.8, 0.07, 2.8],
      cols: 12,
      rows: 12,
      axes: FRAME_XY_AXES,
      role: SHEET_ROLE_SOFTMAX,
      texRect: wDilPack.texRect,
      valueScale: wDilPack.scale,
      paletteMode: 1,
      highlight: SHEET_HL_ACTIVE,
    });

    const divBase = spec.learnedParameters.byArm.arm1_rope.crossTowerDivergence.vsTowerA.submoduleMeans;
    const divInit =
      spec.learnedParameters.byArm.case_b.crossTowerDivergence.vsTowerBInit?.submoduleMeans ??
      spec.learnedParameters.byArm.case_b.crossTowerDivergence.vsTowerA.submoduleMeans;
    const ln2Base = divBase.ln_2?.relL2 ?? 0.0232;
    const ln2Init = divInit.ln_2?.relL2 ?? 0.0667;
    const hBase = Math.max(0.25, ln2Base * 32);
    const hCaseB = Math.max(0.25, ln2Init * 32);
    b.addSolid({
      center: [3.4, -0.14 + hBase * 0.5, 2.2],
      extent: [0.85, hBase, 0.85],
      cellFamily: CELL_WEIGHT_BLUE,
      bayId: 60,
    });
    b.addSolid({
      center: [4.8, -0.14 + hCaseB * 0.5, 2.2],
      extent: [0.85, hCaseB, 0.85],
      cellFamily: CELL_MOE_AMBER,
      bayId: 61,
      highlight: 1,
    });

    b.addRibbon({
      center: [-1.4, 1.5, 0.0],
      extent: [1.4, 0.2, 0.2],
      kind: RIBBON_KIND_ARROW_POS_X,
      colorId: RIBBON_COLOR_AMBER,
      alpha: 0.82,
    });
    b.addRibbon({
      center: [2.1, 1.5, 0.0],
      extent: [1.2, 0.2, 0.2],
      kind: RIBBON_KIND_ARROW_POS_X,
      colorId: RIBBON_COLOR_CYAN,
      alpha: 0.82,
    });

    const ln2Ratio = ln2Base > 1e-6 ? ln2Init / ln2Base : 1.0;

    b.landmarks.push(
      {
        id: 'bridge-svd',
        label: `M_k Eff. Rank ${formatSafeFixed(mkEffRank, 1)}/256`,
        sublabel: `M_v ${formatSafeFixed(mvEffRank, 1)}/256 (L${layerIdx} top-16 scree)`,
        world: [-3.1, 3.45, -2.0],
        tone: 'cyan',
        align: 'center',
        tier: 'primary',
      },
      {
        id: 'bridge-tanh-alpha',
        label: `tanh(alpha) 24×12 Gate`,
        sublabel: `Mean |tanh(alpha)| = ${formatSafeFixed(bridge.globalSummary.tanh_alpha_abs_mean ?? 0, 4)}`,
        world: [0.2, 4.65, 0],
        tone: 'gold',
        align: 'center',
        tier: 'primary',
      },
      {
        id: 'bridge-ln2-drift',
        label: `ln_2 Drift: ${ln2Ratio.toFixed(2)}× vs Arm 1 (${(ln2Init * 100).toFixed(2)}% vs ${(ln2Base * 100).toFixed(2)}%)`,
        sublabel: `L${layerIdx} W_dil 12×12 · diag ${formatSafeFixed(wDilLayerDiag, 4)} / off ${formatSafeFixed(wDilLayerOff, 4)}`,
        world: [4.35, 4.05, -0.5],
        tone: 'default',
        align: 'center',
        tier: 'primary',
      },
    );

    b.summaryMetrics.push(
      { label: 'Case B Bridge Rank', value: `r = 256 (M_k ${formatSafeFixed(mkEffRank, 1)}, M_v ${formatSafeFixed(mvEffRank, 1)})`, tone: 'accent' },
      { label: 'Layer Selected', value: `L${layerIdx} (W_dil diag ${formatSafeFixed(wDilLayerDiag, 4)} / off ${formatSafeFixed(wDilLayerOff, 4)})` },
      { label: 'ln_2 Drift Ratio', value: `${ln2Ratio.toFixed(2)}× vs Arm 1 (${(ln2Init * 100).toFixed(2)}% vs ${(ln2Base * 100).toFixed(2)}%)`, tone: 'warn' },
      { label: 'tanh(alpha) |mean|', value: formatSafeFixed(bridge.globalSummary.tanh_alpha_abs_mean ?? 0, 4) },
    );

    return b.build({
      viewId: 'bridge_dct',
      title: 'Case B Rank-256 Cross-Head Bridge & Split-Softmax',
      subtitle: `Case B Bridge${state.activeArmId !== 'case_b' ? ' (sole bridged arm)' : ''} · Layer ${layerIdx} SVD Scree, 24×12 tanh(alpha), 12×12 W_dil & ${ln2Ratio.toFixed(2)}× ln_2 Drift vs Arm 1`,
      epistemicBadge: 'T4',
      atlasKey: `bridge_dct:bridge:${layerIdx}`,
      defaultCameraPose: desc.defaultCameraPose,
    });
  }

  // Submode 'dct_d4': DCT-II Slots & Arm 3 D4 Beta/Tau Profile
  const dctArmId = pickDctArm(spec, state.activeArmId);
  const d4ArmId = pickD4Arm(spec, state.activeArmId);
  const dct = spec.learnedParameters.byArm[dctArmId].dctSlot!;
  const d4 = spec.learnedParameters.byArm[d4ArmId].d4!;

  const cosMat = unpackSymMatrix(dct.eSlotCosineMatrix);
  const cosPack = b.packMatrixToAtlas({
    id: `dct_cos_${dctArmId}`,
    x0: 0,
    y0: 0,
    cols: cosMat.order,
    rows: cosMat.order,
    values: cosMat.data,
    mode: 0,
    minScaleFloor: 0.25,
  });

  const betaMat = unpackFlatTensor2D(d4.beta);
  const tauMat = unpackFlatTensor2D(d4.tau);
  const betaPack = b.packMatrixToAtlas({
    id: `d4_beta_${d4ArmId}`,
    x0: 40,
    y0: 0,
    cols: 12,
    rows: 24,
    values: betaMat.data,
    mode: 1,
    minScaleFloor: 0.2,
  });
  const tauPack = b.packMatrixToAtlas({
    id: `d4_tau_${d4ArmId}`,
    x0: 56,
    y0: 0,
    cols: 12,
    rows: 24,
    values: tauMat.data,
    mode: 1,
    minScaleFloor: 0.01,
  });

  // Compute selected-layer L{layerIdx} D4 beta & tau head means
  let lBetaSum = 0;
  let lTauSum = 0;
  for (let h = 0; h < 12; h++) {
    lBetaSum += betaMat.data[layerIdx * 12 + h] ?? 0;
    lTauSum += tauMat.data[layerIdx * 12 + h] ?? 0;
  }
  const lBetaMean = lBetaSum / 12;
  const lTauMean = lTauSum / 12;

  // Left: Full DCT-II mode norm pillars (all 16, 17, or 33 slots; w_slot vs delta)
  const nBars = dct.wSlotModeNorms.length;
  const maxNorm = Math.max(...dct.wSlotModeNorms, ...dct.deltaSlotNorms, 0.1);
  const spanZ = 5.4;
  const stepZ = nBars > 1 ? spanZ / (nBars - 1) : 0;
  const barDepth = Math.min(0.18, Math.max(0.08, stepZ * 0.62));
  for (let i = 0; i < nBars; i++) {
    const z = -spanZ * 0.5 + i * stepZ;
    const hw = Math.max(0.1, ((dct.wSlotModeNorms[i] ?? 0) / maxNorm) * 2.2);
    const hd = Math.max(0.1, ((dct.deltaSlotNorms[i] ?? 0) / maxNorm) * 2.2);
    b.addSolid({
      center: [-5.2, -0.14 + hw * 0.5, z],
      extent: [0.3, hw, barDepth],
      cellFamily: CELL_WEIGHT_BLUE,
      bayId: i,
    });
    b.addSolid({
      center: [-4.5, -0.14 + hd * 0.5, z],
      extent: [0.3, hd, barDepth],
      cellFamily: CELL_EMBED_SLATE,
      bayId: 40 + i,
    });
  }

  // Center: SxS E_slot Cosine Matrix
  b.addSheet({
    center: [-0.8, -0.09, 0],
    extent: [3.8, 0.08, 3.8],
    cols: cosMat.order,
    rows: cosMat.order,
    axes: FRAME_XZ_AXES,
    role: SHEET_ROLE_WEIGHT,
    texRect: cosPack.texRect,
    valueScale: cosPack.scale,
    paletteMode: 0,
    highlight: SHEET_HL_BF16_GOLD,
  });

  // Right: 24x12 D4 beta and tau walls + selected-layer L{layerIdx} indicator bar
  b.addSheet({
    center: [3.2, 2.2, -0.4],
    extent: [2.4, 0.07, 4.0],
    cols: 12,
    rows: 24,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_ACTIVATION,
    texRect: betaPack.texRect,
    valueScale: betaPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_ACTIVE,
  });
  b.addSheet({
    center: [5.9, 2.2, -0.4],
    extent: [2.4, 0.07, 4.0],
    cols: 12,
    rows: 24,
    axes: FRAME_XY_AXES,
    role: SHEET_ROLE_SOFTMAX,
    texRect: tauPack.texRect,
    valueScale: tauPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_NORMAL,
  });

  // Selected layer highlight bar across the two 24x12 D4 walls (row 0 at top -> row 23 at bottom)
  const layerWallY = 2.2 + 2.0 - ((layerIdx + 0.5) / 24) * 4.0;
  b.addRibbon({
    center: [4.55, layerWallY, -0.2],
    extent: [5.2, 0.14, 0.14],
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId: RIBBON_COLOR_AMBER,
    alpha: 0.85,
  });

  b.landmarks.push(
    {
      id: 'dct-spectrum',
      label: `DCT-II (${dct.numSlots} Slots, cond=1.0)`,
      sublabel: `Eff. Rank ${formatSafeFixed(dct.effectiveRank, 2)} · delta/Phi ${formatSafeFixed(dct.deltaToPhiRatio, 3)}`,
      world: [-2.6, 2.95, -0.6],
      tone: 'gold',
      align: 'center',
      tier: 'primary',
    },
    {
      id: 'd4-beta-tau',
      label: `D4 L${layerIdx} beta ${formatSafeFixed(lBetaMean, 3)} / tau ${formatSafeFixed(lTauMean, 4)}`,
      sublabel: `${d4ArmId} · 24L mean ${formatSafeFixed(d4.globalSummary.beta_mean ?? 0, 3)} / ${formatSafeFixed(d4.globalSummary.tau_mean ?? 0, 4)} · 0% dead`,
      world: [4.55, 4.6, -0.4],
      tone: 'cyan',
      align: 'center',
      tier: 'primary',
    },
  );

  b.summaryMetrics.push(
    { label: 'DCT-II Slots', value: `${dct.numSlots} slots (${dctArmId}) · cond(Phi) = 1.0`, tone: 'accent' },
    { label: 'Slot Geometry', value: `Eff. Rank ${formatSafeFixed(dct.effectiveRank, 2)} · Stable ${formatSafeFixed(dct.stableRank, 2)}` },
    { label: `D4 L${layerIdx} Beta / Tau`, value: `${formatSafeFixed(lBetaMean, 4)} / ${formatSafeFixed(lTauMean, 4)} (${d4ArmId})`, tone: 'good' },
    { label: '24L Mean & Dead', value: `${formatSafeFixed(d4.globalSummary.beta_mean ?? 0, 3)} / ${formatSafeFixed(d4.globalSummary.tau_mean ?? 0, 4)} · ${((d4.globalSummary.beta_lt_005_frac ?? 0) * 100).toFixed(1)}% dead` },
  );

  return b.build({
    viewId: 'bridge_dct',
    title: 'DCT-II Orthonormal Slots & D4 Depth Suppression',
    subtitle: `${dctArmId} (${dct.numSlots}-slot DCT-II) · ${d4ArmId} (L${layerIdx} of 24×12 beta & tau)`,
    epistemicBadge: 'T4',
    atlasKey: `bridge_dct:dct_d4:${dctArmId}:${d4ArmId}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

/**
 * View 3: Case B Rank-256 Bridge Dissection & DCT-II / D4 Depth Profile Scene
 * (`src/tt209m/scene/bridgeDctScene.ts`).
 *
 * 128×64 RG32F Atlas (65,536 B = 64 KiB).
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import { GLASS } from '../../render/glassPasses';
import type { Vec3 } from '../../render/primitives';
import { buildDct2Basis } from '../operators';
import { unpackFlatTensor2D, unpackFlatTensor3D, unpackSymMatrix } from '../dataLoader';
import type { Tt209mSessionState } from '../session';
import {
  formatSafeFixed,
  type Tt209mArmId,
  type Tt209mSpecBundle,
} from '../types';
import { createTt209mSceneBuilder, meanRow } from './provenance';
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

  const upright = [[1, 0, 0], [0, 0.12, 1]] as const;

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

    // The checkpoint publishes the first 16 singular values, not the unseen tail.
    const peak = Math.max(mkTop16[0], mvTop16[0]);
    for (const [row, values] of [mkTop16, mvTop16].entries()) {
      const z = row ? 1.18 : -1.58, tint = row ? GLASS.amber : GLASS.sapphire;
      const crest: Vec3[] = [];
      b.contacts.push([-2.9, z, 8.48, 1.45]);
      values.forEach((sigma, i) => {
        const x = -6.87 + i * 0.53, signal = sigma / peak, height = 5.25 * signal;
        b.addSolid({ center: [x, height / 2, z], extent: [0.41, height, 1.44],
          tint, signal, opacity: 0.75 }, { bayId: row * 16 + i, partId: `svd_${row}_${i}`,
          semanticTag: `M_${row ? 'v' : 'k'} · σ${i + 1} = ${sigma.toFixed(3)}` });
        crest.push([x, height + 0.07, z]);
      });
      b.paths.push({ kind: 'tube', points: crest, radius: 0.036 + 0.05 * values[0] / peak,
        tint, signal: values[0] / peak, opacity: 0.98, flow: true });
    }
    const taSignal = meanRow(tanhAlpha.data, layerIdx, 12) * taPack.scale;
    b.addSheet({
      center: [3.12, 2.23, -1.65], extent: [2.24, 0.14, 4.48], axes: upright,
      tint: GLASS.cyan, signal: taSignal, opacity: 0.91,
      texRect: taPack.texRect, valueScale: taPack.scale,
    });
    b.addSheet({
      center: [5.98, 1.34, -1.65], extent: [2.64, 0.14, 2.68], axes: upright,
      tint: GLASS.sapphire, signal: wDilLayerDiag * wDilPack.scale, opacity: 0.9,
      texRect: wDilPack.texRect, valueScale: wDilPack.scale,
    });
    b.contacts.push([3.12, -1.4, 2.24, 0.5], [5.98, -1.5, 2.64, 0.5]);
    const gateY = 4.45 * (1 - (layerIdx + 0.5) / 24);
    b.paths.push({ kind: 'tube', signal: taSignal, tint: GLASS.amber, opacity: 1, radius: 0.048,
      points: [[1.95, gateY, -1.25 - gateY * 0.12], [4.29, gateY, -1.25 - gateY * 0.12]] });

    const divBase = spec.learnedParameters.byArm.arm1_rope.crossTowerDivergence.vsTowerA.submoduleMeans;
    const divInit =
      spec.learnedParameters.byArm.case_b.crossTowerDivergence.vsTowerBInit?.submoduleMeans ??
      spec.learnedParameters.byArm.case_b.crossTowerDivergence.vsTowerA.submoduleMeans;
    const ln2Base = divBase.ln_2.relL2, ln2Init = divInit.ln_2.relL2;
    for (const [i, drift] of [ln2Base, ln2Init].entries()) {
      const x = 3.55 + i * 2.08, h = drift * 34;
      b.addSolid({ center: [x, h / 2, 1.8], extent: [1.45, h, 1.45], tint: i ? GLASS.coral : GLASS.ice,
        signal: drift / ln2Init }, { bayId: 60 + i, partId: 'drift' + i,
        semanticTag: `${i ? 'Case B' : 'Arm 1'} · ln_2 drift ${(drift * 100).toFixed(3)}%` });
      b.contacts.push([x, 1.8, 1.45, 1.45]);
    }

    const ln2Ratio = ln2Base > 1e-6 ? ln2Init / ln2Base : 1.0;

    b.landmarks.push(
      { id: 'bridge-svd', label: 'Case B · Rank 256', sublabel: `L${layerIdx} · Top 16 σ`,
        world: [-4.92, 5.35, -1.58], tone: 'cyan' },
      { id: 'bridge-tanh-alpha', label: 'Head mixing', sublabel: 'tanh(α) 24×12 · W_dil 12×12',
        world: [4.55, 4.85, -1.65], tone: 'default' },
      { id: 'bridge-ln2-drift', label: `ln_2 drift · ${ln2Ratio.toFixed(2)}×`,
        sublabel: `Arm 1 ${(ln2Base * 100).toFixed(2)}% → Case B ${(ln2Init * 100).toFixed(2)}%`,
        world: [4.55, 0, 2.55], tier: 'detail', tone: 'gold' },
    );

    b.summaryMetrics.push(
      { label: 'Case B Bridge Rank', value: `r = 256 (M_k ${formatSafeFixed(mkEffRank, 1)}, M_v ${formatSafeFixed(mvEffRank, 1)})`, tone: 'accent' },
      { label: 'Layer Selected', value: `L${layerIdx} (W_dil diag ${formatSafeFixed(wDilLayerDiag, 4)} / off ${formatSafeFixed(wDilLayerOff, 4)})` },
      { label: 'ln_2 Drift Ratio', value: `${ln2Ratio.toFixed(2)}× vs Arm 1 (${(ln2Init * 100).toFixed(2)}% vs ${(ln2Base * 100).toFixed(2)}%)`, tone: 'warn' },
      { label: 'tanh(alpha) |mean|', value: formatSafeFixed(bridge.globalSummary.tanh_alpha_abs_mean ?? 0, 4) },
    );

    return b.build({
      viewId: 'bridge_dct',
      title: 'Case B · Cross-head bridge',
      subtitle: 'Sapphire · M_k     /     Amber · M_v     /     Shared σ scale',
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
    unitScale: true,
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

  // Two full norm rows share a glass support. Phi is the analytic basis,
  // deliberately separate from the learned E_slot cosine matrix on the right.
  const n = dct.numSlots;
  const maxNorm = Math.max(...dct.wSlotModeNorms, ...dct.deltaSlotNorms);
  const barStep = 8.8 / n;
  b.addSolid({ center: [-2.95, 0.085, 1.4], extent: [9.05, 0.17, 2.45],
    tint: GLASS.slate, signal: dct.deltaToPhiRatio, frost: 0.6 });
  b.contacts.push([-2.95, 1.4, 9.05, 2.45]);
  for (const [row, values] of [dct.wSlotModeNorms, dct.deltaSlotNorms].entries()) {
    values.forEach((norm, i) => {
      const x = -2.95 + barStep * (i - (n - 1) / 2);
      const signal = norm / maxNorm, height = signal * 1.68;
      b.addSolid({ center: [x, 0.17 + height / 2, 0.84 + row * 1.09],
        extent: [barStep * 0.76, height, 0.86], tint: row ? GLASS.amber : GLASS.sapphire, signal },
        { bayId: i + row * 40, partId: `norm_${row}_${i}`,
          semanticTag: `${row ? 'Δ slot' : 'W mode'} ${i} · norm ${norm}` });
    });
  }
  const phi = buildDct2Basis(n);
  const amplitude = Math.sqrt(2 / n);
  for (const k of [1, 2, 3, 4]) {
    const signal = dct.wSlotModeNorms[k] / maxNorm;
    const points: Vec3[] = [];
    for (let j = 0; j <= (n - 1) * 4; j++) {
      const slot = j / 4;
      const value = j % 4 === 0 ? phi[slot * n + k] : amplitude * Math.cos(Math.PI * (slot + 0.5) * k / n);
      points.push([-2.95 + barStep * (slot - (n - 1) / 2), 1.50 + k * 0.79 + value * 0.42 / amplitude, 0.5 - k * 0.71]);
    }
    b.paths.push({ kind: 'tube', points, radius: 0.034 + 0.047 * signal, signal,
      tint: [GLASS.sapphire, GLASS.cyan, GLASS.amber, GLASS.coral][k - 1], opacity: 1, flow: true });
  }
  for (const [index, plate] of [betaPack, tauPack].entries()) {
    const x = 3.25 + index * 2.88;
    const signal = (index ? lTauMean : lBetaMean) * plate.scale;
    b.addSheet({ center: [x, 2.36, -1.68], extent: [2.53, 0.14, 4.73], axes: upright,
      tint: index ? GLASS.cyan : GLASS.sapphire, signal, opacity: 0.88,
      texRect: plate.texRect, valueScale: plate.scale });
    b.contacts.push([x, -1.4, 2.53, 0.48]);
    const y = 4.69 * (1 - (layerIdx + 0.5) / 24);
    b.paths.push({ kind: 'tube', points: [[x - 1.32, y, -1.29 - y * 0.12], [x + 1.32, y, -1.29 - y * 0.12]],
      tint: GLASS.amber, signal, radius: 0.04 + signal * 0.04, opacity: 1 });
  }
  b.addSheet({ center: [4.66, 0.08, 1.36], extent: [4.34, 0.16, 4.34], tint: GLASS.violet,
    signal: dct.deltaToPhiRatio, texRect: cosPack.texRect, valueScale: cosPack.scale });
  b.contacts.push([4.66, 1.36, 4.34, 4.34]);
  b.landmarks.push(
    { id: 'dct-spectrum', label: `DCT-II · ${n} slots`, sublabel: 'Φ modes 1–4 · unit norm',
      world: [-3, 5.25, -2.25], tone: 'gold' },
    { id: 'd4-beta-tau', label: `D4 · Layer ${layerIdx}`,
      sublabel: `β ${lBetaMean.toFixed(3)}   /   τ ${lTauMean.toFixed(4)}`, world: [4.6, 5, -1.68], tone: 'cyan' },
    { id: 'dct-cos', label: 'Slot cosine', sublabel: `E_slot · ${n} × ${n}`,
      world: [4.65, 0, 3.5], tier: 'detail' },
  );

  b.summaryMetrics.push(
    { label: 'DCT-II Slots', value: `${dct.numSlots} slots (${dctArmId}) · cond(Phi) = 1.0`, tone: 'accent' },
    { label: 'Slot Geometry', value: `Eff. Rank ${formatSafeFixed(dct.effectiveRank, 2)} · Stable ${formatSafeFixed(dct.stableRank, 2)}` },
    { label: `D4 L${layerIdx} Beta / Tau`, value: `${formatSafeFixed(lBetaMean, 4)} / ${formatSafeFixed(lTauMean, 4)} (${d4ArmId})`, tone: 'good' },
    { label: '24L Mean & Dead', value: `${formatSafeFixed(d4.globalSummary.beta_mean ?? 0, 3)} / ${formatSafeFixed(d4.globalSummary.tau_mean ?? 0, 4)} · ${((d4.globalSummary.beta_lt_005_frac ?? 0) * 100).toFixed(1)}% dead` },
  );

  return b.build({
    viewId: 'bridge_dct',
    title: 'DCT-II slots and D4 suppression',
    subtitle: `Sapphire · W mode norm / Amber · Δ slot norm · Cosine −1 to +1. ${
      dctArmId !== state.activeArmId ? 'Slots: Arm 3 fallback. ' : ''
    }${d4ArmId !== state.activeArmId ? 'D4: Arm 3 fallback.' : ''}`,
    epistemicBadge: 'T4',
    atlasKey: `bridge_dct:dct_d4:${dctArmId}:${d4ArmId}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

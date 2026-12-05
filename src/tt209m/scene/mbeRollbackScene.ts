/**
 * View 4: Cross-Block K=2 MBE Boundary Repair, Slot Collision & Rollback Scene
 * (`src/tt209m/scene/mbeRollbackScene.ts`).
 *
 * 128×64 RG32F Atlas (65,536 B = 64 KiB).
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import {
  CELL_ACTIVATION_GREEN,
  CELL_MOE_AMBER,
  CELL_NEUTRAL,
  CELL_SSM_CYAN,
  CELL_WEIGHT_BLUE,
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_EMERALD,
  RIBBON_KIND_ARROW_POS_X,
} from '../../render/primitives';
import { FRAME_XZ_AXES } from '../../render/sheetFrame';
import {
  SHEET_HL_ACTIVE,
  SHEET_HL_BF16_GOLD,
  SHEET_HL_NORMAL,
  SHEET_ROLE_ACTIVATION,
  SHEET_ROLE_SCORES,
  SHEET_ROLE_SOFTMAX,
} from '../../render/sheets';
import type { MiniMbeRollbackCheckResult } from '../miniEngine';
import type { Tt209mSessionState } from '../session';
import {
  formatRollbackDrift,
  formatSafeFixed,
  type Tt209mArmId,
  type Tt209mCoreArmId,
  type Tt209mMbeArmTrace,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
} from '../types';
import { createTt209mSceneBuilder } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

function toCoreArmId(armId: Tt209mArmId): Tt209mCoreArmId {
  if (armId === 'arm2_nope_option2c') return 'arm2_nope';
  if (armId === 'arm3_b32_mbe') return 'arm3_dilution';
  return armId;
}

function resolveMbeTraceForState(
  traces: Tt209mTracesBundle | null,
  state: Tt209mSessionState,
): Tt209mMbeArmTrace | null {
  if (!traces) return null;
  const wantZeroRight = state.mbePolicy === 'zero_right_slot';
  const primary = traces.mbeBoundaryTrace.byArm[state.activeArmId];
  const alt = traces.mbeBoundaryTrace.alternateSlotPolicyByArm[state.activeArmId];
  const candidates = [primary, alt].filter((c): c is Tt209mMbeArmTrace => Boolean(c));
  const matched = candidates.find((c) => c.nopeZeroRightSlot === wantZeroRight);
  return matched ?? primary ?? null;
}

export function buildTt209mMbeRollbackScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  liveMiniRollback?: MiniMbeRollbackCheckResult | null,
): Tt209mSpatialScene {
  const desc = getTt209mViewDescriptor('mbe_rollback');
  const b = createTt209mSceneBuilder(desc.atlasWidth, desc.atlasHeight);
  const armSpec = spec.architectureSpec.arms[state.activeArmId];
  const mbe = resolveMbeTraceForState(traces, state);

  const cosArr = mbe?.slotCollisionCosine
    ? Float32Array.from(mbe.slotCollisionCosine)
    : new Float32Array(16);
  const confArr = mbe ? Float32Array.from(mbe.k2SlotConfidence) : new Float32Array(32);
  const entArr = mbe ? Float32Array.from(mbe.k2SlotEntropy) : new Float32Array(32);
  const slotCols = Math.min(32, Math.max(16, confArr.length));

  const cosPack = b.packMatrixToAtlas({
    id: 'mbe_slot_collision_1x16',
    x0: 0,
    y0: 0,
    cols: 16,
    rows: 1,
    values: cosArr,
    mode: 0,
    minScaleFloor: 0.2,
  });
  const confPack = b.packMatrixToAtlas({
    id: 'mbe_slot_conf_1x32',
    x0: 0,
    y0: 8,
    cols: slotCols,
    rows: 1,
    values: confArr,
    mode: 1,
    minScaleFloor: 0.1,
  });
  const entPack = b.packMatrixToAtlas({
    id: 'mbe_slot_ent_1x32',
    x0: 0,
    y0: 16,
    cols: slotCols,
    rows: 1,
    values: entArr,
    mode: 1,
    minScaleFloor: 0.25,
  });

  // Stage Floor (top surface at y = -0.14)
  b.addSolid({
    center: [0, -0.25, 0],
    extent: [15.4, 0.22, 8.2],
    cellFamily: CELL_NEUTRAL,
    bayId: -1,
    wireAlpha: 0.25,
  });

  // Left Block x_prev [0..15] and Right Block x_curr [16..31] driven by all 32 slots of k2SlotConfidence
  const corruptSlot = traces?.mbeBoundaryTrace.corruptSlotIndex ?? 13;
  for (let i = 0; i < 32; i++) {
    const isLeft = i < 16;
    const x = -5.8 + i * 0.36 + (isLeft ? 0 : 0.45);
    const isCorrupt = i === corruptSlot;
    const isBoundary = i === 15 || i === 16;
    const conf = confArr[i] ?? 0.5;
    const h = 0.22 + conf * 0.72;
    b.addSolid({
      center: [x, -0.14 + h * 0.5, -1.6],
      extent: [0.28, h, 0.72],
      cellFamily: isCorrupt
        ? CELL_MOE_AMBER
        : isLeft
          ? CELL_WEIGHT_BLUE
          : CELL_ACTIVATION_GREEN,
      bayId: i,
      highlight: isCorrupt ? 1 : isBoundary ? 2 : 0,
    });
    b.pickBoxes.push({
      bayId: i,
      partId: `mbe_slot_${i}`,
      semanticTag: isCorrupt
        ? `Corrupt Boundary Slot ${i}`
        : `Window Slot ${i} (conf ${(conf * 100).toFixed(0)}%)`,
      min: [x - 0.14, -0.14, -1.96],
      max: [x + 0.14, -0.14 + h, -1.24],
    });
  }

  // RG32F Strips: Slot Collision Cosine (16 pairs), K=2 Confidence (all 32 slots), K=2 Entropy (all 32 slots)
  b.addSheet({
    center: [-2.1, -0.09, 0.1],
    extent: [7.2, 0.07, 0.85],
    cols: 16,
    rows: 1,
    axes: FRAME_XZ_AXES,
    role: SHEET_ROLE_SCORES,
    texRect: cosPack.texRect,
    valueScale: cosPack.scale,
    paletteMode: 0,
    highlight: SHEET_HL_ACTIVE,
  });
  b.addSheet({
    center: [-2.1, -0.09, 1.25],
    extent: [7.2, 0.07, 0.85],
    cols: slotCols,
    rows: 1,
    axes: FRAME_XZ_AXES,
    role: SHEET_ROLE_ACTIVATION,
    texRect: confPack.texRect,
    valueScale: confPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_NORMAL,
  });
  b.addSheet({
    center: [-2.1, -0.09, 2.4],
    extent: [7.2, 0.07, 0.85],
    cols: slotCols,
    rows: 1,
    axes: FRAME_XZ_AXES,
    role: SHEET_ROLE_SOFTMAX,
    texRect: entPack.texRect,
    valueScale: entPack.scale,
    paletteMode: 1,
    highlight: SHEET_HL_BF16_GOLD,
  });

  // Right Side: Grounded Tower A Cache Firewall Vault & Exact vs Naive Rollback Pillars
  const expectedCoreArm = toCoreArmId(state.activeArmId);
  const useLiveMini =
    state.mbeLiveSimMode &&
    liveMiniRollback != null &&
    liveMiniRollback.armId === expectedCoreArm;
  const isDilutionArm = armSpec.towerABackboneId === 'dilution_nope';
  const fallbackRefErr =
    spec.stageDScoreboard.arms[state.activeArmId].phase3.cache_firewall
      ?.mbe_rollback_max_committed_err ?? 0;
  const exactErr = useLiveMini
    ? liveMiniRollback.maxCommittedErr
    : (mbe?.maxRollbackCommittedErr ?? fallbackRefErr);
  const naiveErrKnown = useLiveMini || mbe != null || !isDilutionArm;
  const naiveErr = useLiveMini
    ? liveMiniRollback.naiveTruncationCommittedErr
    : mbe != null
      ? mbe.naiveTruncationCommittedErr
      : 0;
  const firewallPass = useLiveMini
    ? liveMiniRollback.firewallSha1Invariant
    : (mbe?.cacheRollbackExact ?? true);

  // Vault base rests directly on floor (y = -0.14 .. +0.58), z in [-0.8, +1.6]
  const vaultTopY = 0.58;
  b.addSolid({
    center: [4.35, 0.22, 0.4],
    extent: [3.4, 0.72, 2.4],
    cellFamily: CELL_SSM_CYAN,
    bayId: 50,
    highlight: 2,
  });

  // Exact prev_block_delta_c rollback pillar & Naive truncation pillar seated flush on vault deck
  const exactH = Math.max(0.14, Math.min(0.35, exactErr * 10000));
  const naiveH = Math.max(0.3, Math.min(3.2, (naiveErr / 16.0) * 3.0));

  b.addSolid({
    center: [3.5, vaultTopY + exactH * 0.5, 0.4],
    extent: [0.95, exactH, 0.95],
    cellFamily: CELL_ACTIVATION_GREEN,
    bayId: 51,
    highlight: state.mbeRollbackMode === 'exact' ? 1 : 0,
  });
  b.addSolid({
    center: [5.2, vaultTopY + naiveH * 0.5, 0.4],
    extent: [0.95, naiveH, 0.95],
    cellFamily: CELL_MOE_AMBER,
    bayId: 52,
    highlight: state.mbeRollbackMode === 'naive' ? 1 : 0,
  });

  b.addRibbon({
    center: [2.0, 0.45, 0.4],
    extent: [0.9, 0.22, 0.22],
    kind: RIBBON_KIND_ARROW_POS_X,
    colorId:
      state.mbeRollbackMode === 'exact' ? RIBBON_COLOR_EMERALD : RIBBON_COLOR_AMBER,
    alpha: 0.85,
  });

  const maxCos = Math.max(...Array.from(cosArr).map((v) => Math.abs(v)));
  const boundaryPp = mbe?.boundaryDeltaPp ?? 0;
  const regCount = mbe ? mbe.cleanSlotRegressions.length : 0;
  const naiveLabel = naiveErrKnown ? formatSafeFixed(naiveErr, 3) : 'traces loading';

  b.landmarks.push(
    {
      id: 'mbe-window',
      label: mbe
        ? `2B=32 Window · Boundary Delta ${boundaryPp >= 0 ? '+' : ''}${boundaryPp.toFixed(1)} pp`
        : '2B=32 Window · Stage D Spec (traces loading)',
      sublabel: mbe
        ? `Slot policy: ${mbe.slotPolicy} · max |cos| = ${formatSafeFixed(maxCos, 3)}`
        : `Arm: ${armSpec.shortLabel} · awaiting traces.json`,
      world: [-2.4, 1.9, -1.6],
      tone: boundaryPp >= 0 ? 'cyan' : 'gold',
      align: 'center',
      tier: 'primary',
    },
    {
      id: 'mbe-rollback-vault',
      label: `Exact Rollback: ${formatRollbackDrift(exactErr)} vs Naive ${naiveLabel}`,
      sublabel: useLiveMini
        ? `T3 LIVE MINI (${liveMiniRollback.armId}) · SHA-1 ${firewallPass ? 'PASS' : 'FAIL'}`
        : traces
          ? `SHA-1 Firewall Exact · ${firewallPass ? 'PASS' : 'FAIL'}`
          : 'Stage D Firewall Spec · traces loading',
      world: [4.35, vaultTopY + Math.max(exactH, naiveH) + 0.55, 0.4],
      tone: 'gold',
      align: 'center',
      tier: 'primary',
    },
  );

  b.summaryMetrics.push(
    { label: 'Arm & Policy', value: `${armSpec.shortLabel} (${mbe?.slotPolicy ?? state.mbePolicy})`, tone: 'accent' },
    {
      label: 'Boundary Repair',
      value: mbe
        ? `${boundaryPp >= 0 ? '+' : ''}${boundaryPp.toFixed(1)} pp (${regCount} ${regCount === 1 ? 'regression' : 'regressions'})`
        : 'traces loading',
      tone: boundaryPp >= 0 ? 'good' : 'warn',
    },
    { label: 'Exact prev_block_delta_c', value: formatRollbackDrift(exactErr), tone: 'good' },
    { label: 'Naive Truncation Gap', value: naiveLabel, tone: naiveErr > 0 ? 'warn' : 'good' },
    {
      label: 'Cache SHA-1 Firewall',
      value: firewallPass ? 'Invariant PASS' : 'Diverged',
      tone: firewallPass ? 'good' : 'warn',
    },
  );

  return b.build({
    viewId: 'mbe_rollback',
    title: 'K=2 MBE 2B Boundary Repair & Cache Rollback',
    subtitle: `${armSpec.displayName} · ${mbe?.slotPolicy ?? state.mbePolicy} · ${
      useLiveMini
        ? `T3 Live Sim (${liveMiniRollback.armId})`
        : traces
          ? 'T4 Real Trace'
          : 'Stage D Spec (traces loading)'
    }`,
    epistemicBadge: useLiveMini ? 'T3' : traces ? 'T4' : 'T1',
    atlasKey: `mbe_rollback:${state.activeArmId}:${state.mbePolicy}:${state.mbeRollbackMode}:${
      useLiveMini ? `L:${liveMiniRollback.armId}` : 'T'
    }:${traces ? '1' : '0'}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

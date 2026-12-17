/**
 * View 4: Cross-Block K=2 MBE Boundary Repair, Slot Collision & Rollback Scene
 * (`src/tt209m/scene/mbeRollbackScene.ts`).
 *
 * 128×64 RG32F Atlas (65,536 B = 64 KiB).
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import { arcPoints, GLASS } from '../../render/glassPasses';
import type { MiniMbeRollbackCheckResult } from '../miniEngine';
import { liveRollbackMatches, type Tt209mSessionState } from '../session';
import {
  formatRollbackDrift,
  formatSafeFixed,
  type Tt209mMbeArmTrace,
  type Tt209mSpecBundle,
  type Tt209mTracesBundle,
} from '../types';
import { createTt209mSceneBuilder, meanRow } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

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
  // RoPE and native 33-slot arms have a single policy. All other arms
  // must match exactly; in particular Case B's primary is zero-right.
  return state.activeArmId === 'arm1_rope' || state.activeArmId === 'arm3_b32_mbe'
    ? primary ?? null : matched ?? null;
}

export function buildTt209mMbeRollbackScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  liveMiniRollback?: MiniMbeRollbackCheckResult | null,
  tracesError?: string | null,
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
    unitScale: true,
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

  const useLiveMini = liveMiniRollback != null && liveRollbackMatches(state, liveMiniRollback);
  const unavailable = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'traces loading';
  const exactErr = useLiveMini ? liveMiniRollback.maxCommittedErr : mbe?.maxRollbackCommittedErr;
  const naiveErr = useLiveMini ? liveMiniRollback.naiveTruncationCommittedErr : mbe?.naiveTruncationCommittedErr;
  const firewallPass = useLiveMini
    ? liveMiniRollback.firewallSha1Invariant
    : traces?.gate0ParityProof.byArm[state.activeArmId]?.firewall_sha1_invariant;

  const kvErr = useLiveMini ? liveMiniRollback.maxKvErr : mbe?.maxRollbackKvErr;
  const policy = state.activeArmId === 'arm3_b32_mbe' ? 'native33'
    : mbe?.nopeZeroRightSlot || (!mbe && state.mbePolicy === 'zero_right_slot' && state.activeArmId !== 'arm1_rope')
      ? 'zero_right' : 'tiled';
  const stage = spec.stageDScoreboard.arms[state.activeArmId].phase25.e3c_mbe_boundary_repair[`mbe_${policy}_slot_tau050`];
  const sign = (x: number) => (x > 0 ? '+' : '') + x.toFixed(1) + ' pp';
  const regCount = mbe?.cleanSlotRegressions.length;
  const naiveLabel = naiveErr != null ? formatSafeFixed(naiveErr, 3) : unavailable;
  const corrupt = traces?.mbeBoundaryTrace.corruptSlotIndex;
  const xSlot = (i: number) => (i - 15.5) * 0.425 + (i < 16 ? -0.38 : 0.38);
  const z = -1.53;
  if (mbe) {
    for (const [i, confidence] of mbe.k2SlotConfidence.entries()) {
      const h = 0.16 + 2.48 * confidence;
      const regression = mbe.cleanSlotRegressions.includes(i);
      const tint = i === corrupt ? GLASS.amber : regression ? GLASS.coral : i < 16 ? GLASS.sapphire : GLASS.cyan;
      const token = mbe.k2PredTokenIds[i];
      b.addSolid({ center: [xSlot(i), h / 2, z], extent: [0.348, h, 1.38], tint,
        signal: confidence, opacity: 0.79 }, { bayId: i, partId: 'mbe_slot_' + i,
        semanticTag: `s${i} · ${mbe.tokenTextVocab[token] ?? token} · p ${confidence} · H ${mbe.k2SlotEntropy[i]}${regression ? ' · regression' : ''}` });
    }
    b.contacts.push([-3.78, z, 6.8, 1.38], [3.78, z, 6.8, 1.38]);
    // Corpus rates determine the weight of the two directional channels.
    // The slot columns above belong to the single replay, not to this aggregate.
    for (const [back, rate] of [stage.fix_rate, stage.block_regression_rate].entries()) {
      const offset = back ? 0.65 : -0.65;
      const path = arcPoints([-5.7, 2.71, z + offset], [0, 4.85 + 3.25 * rate, z + offset * 2.5],
        [5.7, 2.71, z + offset], 52);
      if (back) path.reverse();
      if (rate > 0) b.paths.push({ kind: 'tube', points: path, radius: 0.043 + rate * 0.103,
        tint: back ? GLASS.coral : GLASS.teal, signal: rate, opacity: 1, arrow: true, flow: true });
    }
    b.addSheet({ center: [-2.32, 0.08, 0.48], extent: [9.55, 0.16, 0.84], tint: GLASS.sapphire,
      signal: meanRow(confArr, 0, slotCols), texRect: confPack.texRect, valueScale: confPack.scale });
    b.addSheet({ center: [-2.32, 0.08, 1.57], extent: [9.55, 0.16, 0.84], tint: GLASS.cyan,
      signal: meanRow(entArr, 0, slotCols) * entPack.scale, texRect: entPack.texRect, valueScale: entPack.scale });
    if (mbe.slotCollisionCosine) b.addSheet({
      center: [-2.32, 0.08, 2.66], extent: [9.55, 0.16, 0.84], tint: GLASS.amber,
      signal: meanRow(cosArr, 0, 16), texRect: cosPack.texRect, valueScale: cosPack.scale });
    b.contacts.push([-2.32, 1.57, 9.55, 3.02]);
  }

  const naive = state.mbeRollbackMode === 'naive';
  const errorScale = (v: number) => Math.log1p(v) / Math.log(17);
  const activeError = naive ? naiveErr : exactErr;
  for (const [i, err] of [exactErr, naiveErr].entries()) {
    if (err == null) continue;
    const signal = errorScale(err), h = 0.12 + signal * 2.1, x = 3.9 + i * 2.08;
    b.addSolid({ center: [x, h / 2, 1.57], extent: [1.55, h, 2.65],
      tint: i ? GLASS.amber : GLASS.teal, signal, opacity: !!i === naive ? 0.95 : 0.55 },
      { bayId: 50 + i, partId: 'error' + i, semanticTag: `${i ? 'Naive' : 'Exact'} · ${formatRollbackDrift(err)}` });
    b.contacts.push([x, 1.57, 1.55, 2.65]);
  }
  if (activeError != null) b.paths.push({
    kind: 'tube', points: arcPoints([naive ? 5.98 : 3.9, 0.13 + errorScale(activeError) * 2.1, 2.73],
      [3, 1.3 + errorScale(activeError), 4.3], [1.75, 0.34, 2.63]),
    tint: naive ? GLASS.amber : GLASS.teal, signal: naive ? errorScale(activeError) : Number(firewallPass === true),
    radius: 0.06 + errorScale(activeError) * 0.044, arrow: true, flow: true, opacity: 1,
  });

  b.landmarks.push(
    { id: 'mbe-window', label: `Stage D · ${sign(stage.net_repair_pp)}`,
      sublabel: `Fix ${(100 * stage.fix_rate).toFixed(0)}% →   /   ← Regress ${(100 * stage.block_regression_rate).toFixed(0)}%`,
      world: [-0.3, 4.1 + 1.62 * Math.max(stage.fix_rate, stage.block_regression_rate), z], tone: stage.net_repair_pp < 0 ? 'gold' : 'cyan' },
    { id: 'mbe-rollback-vault', label: `${naive ? 'Naive' : 'Exact'} · ${activeError == null ? unavailable : formatRollbackDrift(activeError)}`,
      sublabel: `${useLiveMini ? 'T3 mini' : 'KV drift'} · ${kvErr === undefined ? unavailable : formatRollbackDrift(kvErr)}`,
      world: [5, 0, 3.08], tier: 'detail', tone: 'cyan' },
    { id: 'mbe-strips', label: mbe ? 'K=2 · 32 slots' : unavailable, sublabel: mbe?.slotCollisionCosine ? 'Confidence / H / cosine' : 'Confidence / H',
      world: [-2.1, 0, 3.08], tier: 'detail' },
  );

  b.summaryMetrics.push(
    { label: 'Cosine', value: !mbe ? unavailable : mbe.slotCollisionCosine ? 'Fixed −1 to +1' : 'RoPE · not applicable' },
    { label: 'Active arm', value: armSpec.shortLabel, tone: 'accent' },
    {
      label: 'Boundary Repair',
      value: mbe
        ? `${sign(mbe.boundaryDeltaPp)} (${regCount} ${regCount === 1 ? 'regression' : 'regressions'})`
        : unavailable,
      tone: !mbe ? 'neutral' : mbe.boundaryDeltaPp >= 0 ? 'good' : 'warn',
    },
    { label: 'Stage D · τ_cdlm = 0.50', value: sign(stage.net_repair_pp), tone: stage.net_repair_pp < 0 ? 'warn' : 'good' },
    { label: 'Exact prev_block_delta_c', value: exactErr == null ? unavailable : formatRollbackDrift(exactErr), tone: exactErr == null ? 'neutral' : 'good' },
    { label: 'Naive Truncation Gap', value: naiveLabel, tone: naiveErr == null ? 'neutral' : naiveErr > 0 ? 'warn' : 'good' },
    {
      label: 'Read-only SHA-1',
      value: firewallPass == null ? 'Unknown' : firewallPass ? 'Invariant PASS' : 'Diverged',
      tone: firewallPass == null ? 'accent' : firewallPass ? 'good' : 'warn',
    },
    { label: 'Rollback tolerance', value: useLiveMini
      ? (Math.max(liveMiniRollback.maxKvErr, liveMiniRollback.maxCommittedErr) < 1e-5 ? 'PASS' : 'FAIL')
      : mbe?.cacheRollbackExact == null ? 'Unknown' : mbe.cacheRollbackExact ? 'PASS' : 'FAIL' },
    { label: 'Rollback SHA-1', value: useLiveMini || !mbe?.cacheSha1BeforeRollback || !mbe.cacheSha1AfterRollback
      ? 'Unknown' : mbe.cacheSha1BeforeRollback === mbe.cacheSha1AfterRollback ? 'Equal' : 'Changed' },
  );

  return b.build({
    viewId: 'mbe_rollback',
    title: 'K=2 · Boundary repair and rollback',
    subtitle: `${mbe?.slotPolicy ?? state.mbePolicy} · ${
      useLiveMini
        ? `T3 Live Sim (${liveMiniRollback.armId}) · Stage D T4 · Boundary ${mbe ? 'T4' : unavailable}`
        : mbe ? 'T4 Real Trace' : `Stage D Spec (${unavailable})`
    }`,
    epistemicBadge: useLiveMini ? 'T3' : mbe ? 'T4' : 'T1',
    atlasKey: `mbe_rollback:${state.activeArmId}:${mbe?.slotPolicy ?? 'absent'}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

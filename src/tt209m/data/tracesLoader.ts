import tracesRaw from './traces.json';
import { ALL_ARM_IDS, type Tt209mSpecBundle, type Tt209mTracesBundle } from '../types';

function vector(values: readonly number[], size: number) {
  return Array.isArray(values) && values.length === size && values.every(Number.isFinite);
}

// Check the presentation contracts at the lazy boundary. Exhaustive tensor and
// file audits remain test-only; never attach these bytes to the entry graph.
export function readTraces(raw: unknown, spec: Tt209mSpecBundle): Tt209mTracesBundle {
  const t = raw as Tt209mTracesBundle;
  const items = t.diffusionRepairTrace.e3a.items;
  const candidates = t.niahTrace.candidateTokenIds;
  if (t.schemaVersion !== 'tt209m-glassweights-traces-v1' || candidates.length !== 4 ||
      !candidates.every(v => vector(v, 2)) || items.length !== 2 ||
      items[0].itemIndex !== 0 || items[1].itemIndex !== 100) throw Error('Invalid replay inventory');
  for (const id of ALL_ARM_IDS) {
    // Missing display rows stay missing. A malformed row, in contrast, must
    // not produce a misleading PASS badge, axes, or zero-filled texture.
    const crb = t.diffusionRepairTrace.e3b.byArm[id];
    if (crb && (crb.armId !== id || !vector(crb.pass1SlotConf, 16) || !vector(crb.pass1SlotEntropy, 16)))
      throw Error(`Invalid repair confidence: ${id}`);
    for (const condition of Object.values(t.niahTrace.conditions)) {
      const trace = condition.byArm[id];
      if (!trace) continue;
      if (trace.armId !== id || ![trace.sinkMassPos0, trace.needleAttnMass, trace.chunkStartMass].every(
        ft => ft.shape.length === 2 && ft.shape[0] === 24 && ft.shape[1] === 12 && vector(ft.values, 24 * 12),
      )) throw Error(`Invalid NIAH bank: ${id}`);
    }
    for (const row of [t.mbeBoundaryTrace.byArm[id], t.mbeBoundaryTrace.alternateSlotPolicyByArm[id]]) {
      if (!row) continue;
      if (row.armId !== id || !vector(row.k2SlotConfidence, 32) || !vector(row.k2SlotEntropy, 32) ||
          !vector(row.k2PredTokenIds, 32) || (row.slotCollisionCosine != null && !vector(row.slotCollisionCosine, 16)) ||
          ![row.maxRollbackCommittedErr, row.maxRollbackKvErr, row.naiveTruncationCommittedErr,
            row.boundaryDeltaPp].every(Number.isFinite)) throw Error(`Invalid boundary replay: ${id}`);
    }
    const runs = t.samplerTrace.byArm[id]?.samplers;
    for (const kind of ['static_t16', 's2d2_reject_only', 'edlm_k8'] as const) {
      const run = runs?.[kind];
      if (!run) continue;
      if (run.blockSummaries.length !== 16 || !vector(run.generatedTokenIds, 256) ||
          ![run.minTokenEntropyH, run.totalNfe, run.distinct4gram].every(Number.isFinite) ||
          run.blockSummaries.some((b, i) => b.blockIndex !== i ||
            ![b.nfeCount, b.acceptedCount, b.rejectedCount, b.meanEntropy, b.minEntropy].every(Number.isFinite) ||
            (b.ess !== null && !Number.isFinite(b.ess)))) throw Error(`Invalid replay: ${id} / ${kind}`);
    }
    const slots = spec.architectureSpec.arms[id].logitMode === 'option2c' ? 17 : 16;
    for (const item of items) {
      const row = item.byArm[id];
      const steps = row.iterativeUnmasking?.steps;
      if (row.armId !== id || row.itemIndex !== item.itemIndex || !vector(item.candidateTokenIds, 4) ||
          !vector(row.inBlockSuffixAttn, slots) || row.top5Predictions.length !== 5 ||
          !row.top5Predictions.every(p => Number.isInteger(p.tokenId) && typeof p.text === 'string' &&
            Number.isFinite(p.logProb) && Number.isFinite(p.prob)) ||
          (item.itemIndex === 100 ? steps != null : steps?.length !== 16) ||
          steps?.some((step, i) => step.stepIndex !== i || !vector(step.slotTokenIds, 16) ||
            !vector(step.slotTop1Prob, 16) || !vector(step.slotEntropy, 16) ||
            !vector(step.unmaskedSlots, 1) || !vector(step.pickedTop3TokenIds, 3) ||
            !vector(step.pickedTop3Probs, 3) ||
            step.pickedTop3Probs[0] !== step.slotTop1Prob[step.unmaskedSlots[0]]))
        throw Error(`Invalid reversal trace: ${id} / ${item.itemIndex}`);
    }
  }
  return t;
}

export const loadBundle = (spec: Tt209mSpecBundle) => readTraces(tracesRaw, spec);

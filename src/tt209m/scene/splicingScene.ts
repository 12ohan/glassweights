/** Paired layer profiles on one scale, with the observed 960-token prefix below. */
import { arcPoints, GLASS } from '../../render/glassPasses';
import { unpackFlatTensor2D } from '../dataLoader';
import type { Tt209mSessionState } from '../session';
import { formatSafeFixed, type Tt209mSpecBundle, type Tt209mTracesBundle } from '../types';
import { createTt209mSceneBuilder, meanRow } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

export function buildTt209mSplicingScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  tracesError?: string | null,
): Tt209mSpatialScene {
  const desc = getTt209mViewDescriptor('splicing');
  const b = createTt209mSceneBuilder(desc.atlasWidth, desc.atlasHeight);
  const niah = traces?.niahTrace, condition = niah?.conditions[state.niahCondition];
  const contiguous = state.niahCondition === 'contiguous';
  const arms = [state.activeArmId, state.compareArmId];
  const banks = arms.map((id, i) => {
    const trace = condition?.byArm[id];
    const tensor = trace && (contiguous ? trace.sinkMassPos0 : trace.chunkStartMass);
    const data = tensor && unpackFlatTensor2D(tensor).data;
    const means = data ? Array.from({ length: 24 }, (_, l) => meanRow(data, l, 12)) : [];
    const needle = trace && meanRow(trace.needleAttnMass.values, 0, 24 * 12);
    return { id, trace, data, means, needle, label: spec.architectureSpec.arms[id].shortLabel,
      x: i ? 3.55 : -3.55, pct: data ? meanRow(means, 0, 24) * 100 : 0 };
  });
  const [primary, compare] = banks;
  const available = !!(condition && primary.trace && compare.trace);
  const status = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending';
  const peak = Math.max(...banks.flatMap(bank => bank.means), 1e-6);
  const ratio = compare.pct / Math.max(primary.pct, 1e-8);
  const comparison = !available ? status : ratio === 0 ? 'No measured sink' : ratio < 0.995
    ? `${(1 / ratio).toFixed(1)}× lower vs Primary` : `${ratio.toFixed(1)}× vs Primary`;
  const peakHead = Math.max(...banks.flatMap(bank => Array.from(bank.data ?? [])), 1e-6);
  for (const [i, bank] of banks.entries()) {
    const { x, data, pct, means, trace, needle, label } = bank;
    const tint = available && pct > banks[1 - i].pct ? GLASS.coral : GLASS.cyan;
    if (!trace || !data || needle === undefined) continue;
    b.contacts.push([x, -1.7, 6.35, 1.54]);
    const x0 = 16 * i;
    b.packMatrixToAtlas({
      id: i ? 'compare_sink_24x12' : 'primary_sink_24x12',
      x0, y0: 0, cols: 12, rows: 24, values: data, mode: 1,
    });
    for (const [layer, value] of means.entries()) {
      const signal = value / peak, height = 0.055 + signal * 4.5;
      b.addSolid({
        center: [x + (layer - 11.5) * 0.264, height / 2, -1.7],
        extent: [0.215, height, 1.42], signal, tint, opacity: 0.76,
        texRect: b.atlasWriter.makeRect(x0, layer, 12, 1), valueScale: 1 / peakHead,
      }, { bayId: i * 100 + layer, partId: `bank${i}_L${layer}`,
        semanticTag: `${label} · L${layer} · ${(value * 100).toFixed(4)}% across 12 heads` });
    }
    const plate = b.packMatrixToAtlas({ id: `needle_${i}`, x0: i * 24, y0: 32,
      cols: 24, rows: 12, mode: 1,
      values: Array.from({ length: 288 }, (_, j) => trace.needleAttnMass.values[(j % 24) * 12 + Math.floor(j / 24)]) });
    b.addSheet({
      center: [x, 0.064, -0.28], extent: [6.3, 0.128, 1.06], tint: GLASS.sapphire,
      signal: needle / Math.max(primary.needle ?? 0, compare.needle ?? 0, 1e-8), texRect: plate.texRect, valueScale: plate.scale,
    });
    b.landmarks.push({
      id: i ? 'compare-sink' : 'primary-sink', label: `${label.replace('Dilution+D4', 'D4')} · ${pct.toFixed(2)}%`,
      sublabel: i ? comparison : contiguous ? 'Token 0 · 24 × 12 heads' : 'Chunk starts · 24L × 12',
      world: [x, 0.95 + 4.5 * Math.max(...means) / peak, -1.65], tone: tint === GLASS.coral ? 'gold' : 'default',
    });
  }

  if (condition && niah && primary.trace && compare.trace) {
    const needleIndex = Math.floor(condition.needleSpan[0] / niah.chunkLength);
    const order = state.niahCondition === 'reordered_0to2' ? [1, 2, 0, 3] : [0, 1, 2, 3];
    // These are the four exported layer slices. Aggregate each observed bin
    // across the four slices and twelve heads, without inventing intermediate layers.
    const binMass = (i: number, label: string) => {
      const slices = banks[i].trace!.keyLandmarkAttnSlices;
      const k = slices.binLabels.indexOf(label), stride = slices.binLabels.length;
      if (k < 0) throw new Error('Missing landmark bin ' + label);
      const values = slices.attnMass.values;
      let sum = 0;
      for (let j = k; j < values.length; j += stride) sum += values[j];
      return sum * stride / values.length;
    };
    const queryX = 6.1, z = 2.56;
    const mass = banks.map((_, j) => [
      ...Array.from({ length: niah.nChunks }, (_, i) => binMass(j, i === 0 ? 'bos' : 'cs' + i)),
      binMass(j, 'needle'),
    ]);
    const maxMass = Math.max(...mass.flat(), 1e-7);
    for (let i = 0; i < niah.nChunks; i++) {
      const x = -5.5 + 2.87 * i, isNeedle = i === needleIndex;
      const signal = Math.sqrt(mass[0][isNeedle ? niah.nChunks : i] / maxMass);
      const h = 0.18 + signal * 0.59;
      b.contacts.push([x, z, 2.6, 1.25]);
      b.addSolid({
        center: [x, h / 2, z], extent: [2.6, h, 1.25],
        tint: isNeedle ? GLASS.amber : GLASS.sapphire, signal,
      }, { bayId: 200 + i, partId: 'chunk_' + i,
        semanticTag: `C${order[i]} · ${niah.chunkBoundaries[i]}–${niah.chunkBoundaries[i + 1] - 1}${isNeedle ? ' · Needle' : ''}` });
      for (const bin of isNeedle ? [i, niah.nChunks] : [i]) {
        const toNeedle = bin === niah.nChunks;
        for (const j of [0, 1]) {
          const weight = Math.sqrt(mass[j][bin] / maxMass);
          if (!weight) continue;
          const offset = j === 0 ? 0.32 : -0.32;
          b.paths.push({ kind: 'tube', signal: weight, opacity: 0.92,
            radius: 0.014 + 0.082 * weight, flow: true, arrow: toNeedle,
            tint: toNeedle ? GLASS.amber : banks[j].pct > banks[1 - j].pct ? GLASS.coral : GLASS.cyan,
            points: arcPoints([x - (toNeedle ? 0 : 1.16), h, z + offset],
              [(queryX + x) / 2, 1.04 + weight * 4.35, z + 3 * offset], [queryX, 0.65, z + offset]) });
        }
      }
    }
    b.addSolid({ center: [queryX, 0.35, z], extent: [1.25, 0.7, 1.25], tint: GLASS.teal,
      signal: primary.trace.targetSlot0Prob });
    b.contacts.push([queryX, z, 1.25, 1.25]);
    b.landmarks.push({ id: 'needle-mass',
      label: `Needle · tokens ${condition.needleSpan[0]}–${condition.needleSpan[1] - 1}`,
      sublabel: `${(primary.needle! * 100).toFixed(2)}% · ${formatSafeFixed(primary.trace.logitMarginNats, 2)} nats`,
      world: [-5.5 + 2.87 * needleIndex, 0, 3.3], tier: 'detail', tone: 'gold' });
  }

  const task = spec.stageDScoreboard.arms[state.activeArmId].phase3.e2a_single_needle[state.niahCondition];
  b.summaryMetrics.push(
    { label: 'Condition', value: contiguous ? 'Contiguous · 960 tokens' : state.niahCondition === 'reordered_0to2' ? '4×240 · C0 → slot 2' : '4×240 · 960 tokens' },
    { label: contiguous ? 'Token 0' : 'Chunk starts', value: available ? `${primary.pct.toFixed(2)}% vs ${compare.pct.toFixed(2)}%` : status, tone: !available ? 'neutral' : primary.pct < compare.pct ? 'good' : 'warn' },
    { label: 'Needle mass', value: available ? banks.map(bank => `${(bank.needle! * 100).toFixed(2)}%`).join(' vs ') : status, tone: 'accent' },
    { label: '200-prompt accuracy', value: `${(task.acc_4way * 100).toFixed(1)}% (4-way)` },
  );
  const e1b = niah?.e1b4x256Companion.byArm[state.activeArmId];
  if (state.showE1bCompanion && e1b) {
    const values = contiguous ? e1b.towerBSinkPos0_contiguous : e1b.towerBChunkStartSum_spliced_4x256;
    const byBlock = contiguous ? e1b.cBlkPos0ByBlock_contiguous : e1b.cBlkPos0ByBlock_spliced_4x256;
    const tensor = byBlock?.values ?? values;
    const plate = b.packMatrixToAtlas({ id: 'e1b_companion', x0: 0, y0: 56,
      cols: tensor.shape[1], rows: tensor.shape[0], values: tensor.values, mode: 1 });
    const value = meanRow(values.values, 0, values.values.length);
    b.addSheet({ center: [0, 0.08, 0.95], extent: [13, 0.16, 0.85], signal: Math.sqrt(value),
      tint: GLASS.violet, texRect: plate.texRect, valueScale: plate.scale });
    b.summaryMetrics.push({ label: contiguous ? 'E1b 4×256 Contig Tok0' : 'E1b 4×256 CS Sum',
      value: `${(value * 100).toFixed(2)}% (${byBlock ? 'c_blk active' : 'Stage D companion'})` });
  }
  return b.build({
    viewId: 'splicing', title: 'Needle retrieval and attention sinks',
    subtitle: `${primary.label} vs ${compare.label} · ${available ? 'Columns show head means by layer' : status}`,
    epistemicBadge: available ? 'T4' : 'T2',
    atlasKey: `splicing:${arms.join(':')}:${state.niahCondition}:${state.showE1bCompanion && !!e1b}:${available}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

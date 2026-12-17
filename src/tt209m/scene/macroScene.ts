/** The two stacks share layer indices. Frozen Tower A carries its exported 24L summary; Tower B carries denoiser drift and KV-read sink. */
import { arcPoints, GLASS } from '../../render/glassPasses';
import { unpackFlatTensor2D } from '../dataLoader';
import type { Tt209mSessionState } from '../session';
import { formatSafeFixed, type Tt209mSpecBundle, type Tt209mTracesBundle } from '../types';
import { createTt209mSceneBuilder, meanRow } from './provenance';
import { getTt209mViewDescriptor, type Tt209mSpatialScene } from './types';

export function buildTt209mMacroScene(
  spec: Tt209mSpecBundle,
  state: Tt209mSessionState,
  traces: Tt209mTracesBundle | null,
  tracesError?: string | null,
): Tt209mSpatialScene {
  const desc = getTt209mViewDescriptor('macro');
  const b = createTt209mSceneBuilder(desc.atlasWidth, desc.atlasHeight);
  const armSpec = spec.architectureSpec.arms[state.activeArmId];
  const learned = spec.learnedParameters.byArm[state.activeArmId];
  const usingVsTowerBInit = state.divergenceRef === 'vsTowerBInit' && !!learned.crossTowerDivergence.vsTowerBInit;
  const divSource = usingVsTowerBInit ? learned.crossTowerDivergence.vsTowerBInit! : learned.crossTowerDivergence.vsTowerA;
  const drift = unpackFlatTensor2D(divSource.relativeL2Delta);
  const trace = traces?.niahTrace.conditions.spliced_4x240.byArm[state.activeArmId];
  // Tower A exports only a 24-layer scalar sink summary (unchanged across arms sharing
  // the same frozen Tower A). The 24x12 sinkMassPos0 grid belongs to Tower B's denoiser read.
  const status = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending';
  const towerASinkSummary = trace?.towerASinkPos0Summary ?? null;
  const sink = trace && unpackFlatTensor2D(trace.sinkMassPos0);
  const needle = trace && unpackFlatTensor2D(trace.needleAttnMass);
  const mechanism = learned.bridges?.tanhAlpha ?? learned.d4?.beta;
  const gate = mechanism && unpackFlatTensor2D(mechanism);
  const pack = (id: string, x0: number, matrix: typeof drift) => b.packMatrixToAtlas({
    id, x0, y0: 0, ...matrix, values: matrix.data, mode: 1, minScaleFloor: 0.001,
  });
  const divPack = pack('cross_tower_div_24x9', 0, drift);
  const sinkPack = sink && pack('denoiser_kv_read_sink_24x12', 16, sink);
  const gatePack = gate && pack(learned.bridges ? 'caseb_tanh_alpha_24x12' : 'arm3_d4_beta_24x12', 32, gate);
  const rows = (m: typeof drift) => Array.from({ length: m.rows }, (_, i) => meanRow(m.data, i, m.cols));
  const norm = (data: number[]) => {
    const max = Math.max(...data, 1e-8);
    return data.map(x => Math.sqrt(x / max));
  };
  const deltas = rows(drift), denoiserSink = sink ? rows(sink) : null;
  // Frozen Tower A uses uniform slab geometry derived only from its own exported summary (no invented per-cell grid).
  const frozenASignal = towerASinkSummary ? Math.min(1, Math.sqrt(towerASinkSummary.mean / 0.25)) : 0.45;
  const hA = 0.18 + frozenASignal * 0.135;
  const right = norm(deltas), transfer = norm(needle ? rows(needle) : deltas);
  const gates = gate ? norm(rows(gate)) : transfer;
  const x = 4.65, pitch = 0.435, width = 3.92, depth = 3.15;
  const warm = learned.bridges ? GLASS.amber : GLASS.cyan;
  b.contacts.push([-x, 0, width, depth], [x, 0, width, depth]);
  for (let l = 0; l < drift.rows; l++) {
    const y = 0.17 + l * pitch, active = l === state.selectedLayer;
    const d = right[l], flow = transfer[l];
    const hB = 0.145 + d * 0.16;
    b.addSolid({
      center: [-x, y, 0], extent: [width, hA, depth],
      tint: active ? GLASS.coral : GLASS.sapphire, signal: 0.34 + frozenASignal * 0.66, opacity: active ? 0.98 : 0.72,
      frost: 0.22,
    }, {
      bayId: l, partId: `towerA_L${l}`, towerRole: 'context',
      semanticTag: `Tower A (${armSpec.towerABackboneId}) · L${l}${towerASinkSummary ? ' · frozen sink mean ' + (towerASinkSummary.mean * 100).toFixed(2) + '% (24L summary)' : ' · ' + status}`,
    });
    b.addSolid({
      center: [x, y, 0], extent: [width, hB, depth],
      tint: active ? GLASS.coral : warm, signal: d, opacity: active ? 0.94 : 0.56,
      texRect: b.atlasWriter.makeRect(0, l, drift.cols, 1), valueScale: divPack.scale,
    }, {
      bayId: 100 + l, partId: `towerB_L${l}`, towerRole: 'denoiser',
      semanticTag: `Tower B · L${l} · mean relative L2 ${(deltas[l] * 100).toFixed(3)}%${denoiserSink ? ' · denoiser KV-read sink ' + (denoiserSink[l] * 100).toFixed(4) + '%' : ''}`,
    });

    const bulge = 0.45 + flow * 2.65;
    b.paths.push({
      kind: 'tube', radius: (active ? 0.086 : 0.041) * (0.42 + flow),
      points: arcPoints([-x + width / 2, y, 0], [0, y + flow * 0.25, bulge], [x - width / 2, y, 0], 18),
      signal: flow, tint: active ? GLASS.coral : learned.bridges ? GLASS.amber : GLASS.sapphire,
      opacity: active ? 1 : 0.79, flow: true, arrow: active,
    });
    if (gatePack) {
      b.addSheet({
        center: [0, y + flow * 0.125, bulge * 0.5], extent: [1.08, 0.09 + gates[l] * 0.09, 0.78],
        tint: active ? GLASS.coral : GLASS.amber, signal: gates[l],
        texRect: b.atlasWriter.makeRect(32, l, 12, 1), valueScale: gatePack.scale,
      });
    }
  }

  const l = state.selectedLayer;
  b.addSheet({
    center: [0, 0.055, 2.02], extent: [4.15, 0.11, 1.02], tint: warm, signal: right[l],
    texRect: b.atlasWriter.makeRect(0, l, drift.cols, 1), valueScale: divPack.scale,
  });
  if (sinkPack && denoiserSink) {
    const sinkMax = Math.max(...denoiserSink, 1e-8);
    b.addSheet({
      center: [x, 0.055, 2.24], extent: [width, 0.11, 0.72], tint: GLASS.cyan,
      signal: Math.sqrt(denoiserSink[l] / sinkMax),
      texRect: b.atlasWriter.makeRect(16, l, 12, 1), valueScale: sinkPack.scale,
    });
  }
  const ln2Mean = divSource.submoduleMeans.ln_2.relL2;
  const attnVMean = divSource.submoduleMeans.attn_v.relL2;
  const gateLabel = learned.bridges ? 'Rank-256 bridge' : learned.d4 ? 'D4 depth gate' : 'Read-only KV';
  b.landmarks.push(
    { id: 'tower-a-spine', label: 'Tower A · Causal AR',
      sublabel: towerASinkSummary ? `Frozen · sink ${(towerASinkSummary.mean * 100).toFixed(2)}% (24L summary)` : `Frozen · ${status}`,
      world: [-x, 10.5, 0], tone: 'cyan' },
    { id: 'tower-b-spine', label: 'Tower B · Denoiser', sublabel: 'Bidirectional · L2 drift', world: [x, 10.5, 0], tone: 'default' },
    { id: 'interface-spine', label: `${gateLabel} · L${l}`,
      sublabel: `Mean drift ${(deltas[l] * 100).toFixed(2)}%`, world: [0, 0.15, 2.6], tone: 'gold', tier: 'detail' },
  );
  b.summaryMetrics.push(
    { label: 'Active Arm', value: armSpec.displayName, tone: 'accent' },
    { label: 'Tower A → B', value: `${armSpec.towerABackboneId} → ${armSpec.towerBInitBackboneId}` },
    { label: 'Tower A Frozen Sink', value: towerASinkSummary ? `${(towerASinkSummary.mean * 100).toFixed(2)}% mean (24L summary)` : status },
    { label: `Tower B L${l} · Denoiser sink / needle`, value: denoiserSink && needle ? `${(denoiserSink[l] * 100).toFixed(3)}% / ${(meanRow(needle.data, l, 12) * 100).toFixed(3)}%` : status },
    { label: `Drift (24L mean ${usingVsTowerBInit ? 'vs Tower B Init' : 'vs Tower A'})`,
      value: `ln_2 ${(ln2Mean * 100).toFixed(2)}% · attn.v ${(attnVMean * 100).toFixed(2)}%`,
      tone: usingVsTowerBInit ? 'warn' : 'neutral' },
    { label: 'Runtime BF16', value: `${formatSafeFixed(armSpec.dualTowerRuntimeBf16Bytes.siMB, 1)} MB` },
  );
  return b.build({
    viewId: 'macro', title: 'Cross-tower divergence',
    subtitle: trace ? '24 layers per tower · Link width shows needle mass' : `Checkpoint drift · ${status}`,
    epistemicBadge: trace ? 'T4' : 'T1',
    atlasKey: `macro:${state.activeArmId}:${usingVsTowerBInit ? 'vsTowerBInit' : 'vsTowerA'}:${trace ? 'T' : 'S'}`,
    defaultCameraPose: desc.defaultCameraPose,
  });
}

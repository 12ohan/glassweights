/** The two stacks share layer indices. Each plate carries its own measured tensor row. */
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
  // Attention is the denoiser's read from frozen KV. The checkpoint only
  // exports a summary (not individual head values) for Tower A's own sink.
  const status = tracesError ? 'Replay unavailable' : traces ? 'Missing replay' : 'Replay pending';
  const sink = trace && unpackFlatTensor2D(trace.sinkMassPos0);
  const needle = trace && unpackFlatTensor2D(trace.needleAttnMass);
  const mechanism = learned.bridges?.tanhAlpha ?? learned.d4?.beta;
  const gate = mechanism && unpackFlatTensor2D(mechanism);
  const pack = (id: string, x0: number, matrix: typeof drift) => b.packMatrixToAtlas({
    id, x0, y0: 0, ...matrix, values: matrix.data, mode: 1, minScaleFloor: 0.001,
  });
  const divPack = pack('cross_tower_div_24x9', 0, drift);
  const sinkPack = sink && pack('kv_read_sink_24x12', 16, sink);
  const gatePack = gate && pack(learned.bridges ? 'caseb_tanh_alpha_24x12' : 'arm3_d4_beta_24x12', 32, gate);
  const rows = (m: typeof drift) => Array.from({ length: m.rows }, (_, i) => meanRow(m.data, i, m.cols));
  const norm = (data: number[]) => {
    const max = Math.max(...data, 1e-8);
    return data.map(x => Math.sqrt(x / max));
  };
  const deltas = rows(drift), read = sink ? rows(sink) : deltas;
  const left = norm(read), right = norm(deltas), transfer = norm(needle ? rows(needle) : deltas);
  const gates = gate ? norm(rows(gate)) : transfer;
  const x = 4.65, pitch = 0.435, width = 3.92, depth = 3.15;
  const warm = learned.bridges ? GLASS.amber : GLASS.cyan;
  b.contacts.push([-x, 0, width, depth], [x, 0, width, depth]);
  for (let l = 0; l < drift.rows; l++) {
    const y = 0.17 + l * pitch, active = l === state.selectedLayer;
    const a = left[l], d = right[l], flow = transfer[l];
    const hA = 0.18 + a * 0.135, hB = 0.145 + d * 0.16;
    b.addSolid({
      center: [-x, y, 0], extent: [width, hA, depth],
      tint: active ? GLASS.coral : GLASS.sapphire, signal: 0.34 + a * 0.66, opacity: active ? 0.98 : 0.72,
      frost: 0.22, texRect: sinkPack && b.atlasWriter.makeRect(16, l, 12, 1), valueScale: sinkPack?.scale,
    }, {
      bayId: l, partId: `towerA_L${l}`, towerRole: 'context',
      semanticTag: `Tower A · L${l}${sink ? ' · KV read sink ' + (read[l] * 100).toFixed(4) + '%' : ' · ' + status}`,
    });
    b.addSolid({
      center: [x, y, 0], extent: [width, hB, depth],
      tint: active ? GLASS.coral : warm, signal: d, opacity: active ? 0.94 : 0.56,
      texRect: b.atlasWriter.makeRect(0, l, drift.cols, 1), valueScale: divPack.scale,
    }, {
      bayId: 100 + l, partId: `towerB_L${l}`, towerRole: 'denoiser',
      semanticTag: `Tower B · L${l} · mean relative L2 ${(deltas[l] * 100).toFixed(3)}%`,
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
  const ln2Mean = divSource.submoduleMeans.ln_2.relL2;
  const attnVMean = divSource.submoduleMeans.attn_v.relL2;
  const gateLabel = learned.bridges ? 'Rank-256 bridge' : learned.d4 ? 'D4 depth gate' : 'Read-only KV';
  b.landmarks.push(
    { id: 'tower-a-spine', label: 'Tower A · Causal AR', sublabel: trace ? 'Frozen · KV sink' : status, world: [-x, 10.5, 0], tone: 'cyan' },
    { id: 'tower-b-spine', label: 'Tower B · Denoiser', sublabel: 'Bidirectional · L2 drift', world: [x, 10.5, 0], tone: 'default' },
    { id: 'interface-spine', label: `${gateLabel} · L${l}`,
      sublabel: `Mean drift ${(deltas[l] * 100).toFixed(2)}%`, world: [0, 0.15, 2.6], tone: 'gold', tier: 'detail' },
  );
  b.summaryMetrics.push(
    { label: 'Active Arm', value: armSpec.displayName, tone: 'accent' },
    { label: 'Tower A → B', value: `${armSpec.towerABackboneId} → ${armSpec.towerBInitBackboneId}` },
    { label: `L${l} · KV sink / needle`, value: needle ? `${(read[l] * 100).toFixed(3)}% / ${(meanRow(needle.data, l, 12) * 100).toFixed(3)}%` : status },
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

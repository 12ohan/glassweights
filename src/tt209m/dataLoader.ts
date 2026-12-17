/**
 * Static ES Import of `spec_and_telemetry.json`, Lazy Dynamic `import()` of
 * `traces.json`, and FlatTensor / SymMatrix Unpackers (`src/tt209m/dataLoader.ts`).
 *
 * Respects `vite.config.ts` `publicDir: false` — zero `fetch('/data/...')` calls.
 */

import specRaw from './data/spec_and_telemetry.json';
import type {
  FlatTensor2D,
  FlatTensor3D,
  SymMatrixPacked,
  Tt209mSpecBundle,
  Tt209mTracesBundle,
} from './types';

import { ALL_ARM_IDS } from './types';

function readSpec(value: unknown): Tt209mSpecBundle {
  const spec = value as Tt209mSpecBundle;
  if (spec?.schemaVersion !== 'tt209m-glassweights-spec-v1' ||
      spec.checkpoints.towerBArms.length !== 6 || spec.checkpoints.towerABackbones.length !== 3 ||
      !ALL_ARM_IDS.every(id => spec.architectureSpec.arms[id]?.armId === id &&
        spec.learnedParameters.byArm[id]?.crossTowerDivergence.vsTowerA &&
        spec.stageDScoreboard.arms[id]?.phase25.decoders &&
        spec.checkpoints.towerBArms.some(cp => cp.armId === id))) throw Error('Invalid TT209M spec');
  return spec;
}

const SPEC_BUNDLE = readSpec(specRaw);

export function gateErrors(spec: Tt209mSpecBundle, bundle: Tt209mTracesBundle): string[] {
  const proof = bundle.gate0ParityProof;
  const coversAll = (ids: readonly string[]) =>
    ids.length === ALL_ARM_IDS.length && ALL_ARM_IDS.every(id => ids.includes(id));
  if (!coversAll(proof?.armsVerified ?? []) || !coversAll(Object.keys(proof?.byArm ?? {})) ||
      !coversAll(Object.keys(bundle.checkpointSha256ByArm ?? {}))) return ['Invalid Gate 0 arm coverage'];
  const errors: string[] = [];
  if (proof.allArmsPassed !== true || proof.cacheImmutabilitySha1Verified !== true ||
      proof.verifiedMaxAbsLogitDiff !== 0 || proof.verifiedMaxAbsKvDiff !== 0 ||
      proof.verifiedMaxRepeatDiff !== 0) errors.push('Gate 0 aggregate failed');
  if (bundle.parityFixtureSha256 !== spec.provenance.companionFiles.parityFixtureSha256)
    errors.push('Companion parityFixtureSha256 mismatch.');
  for (const cp of spec.checkpoints.towerBArms) {
    const id = cp.armId!;
    const row = proof.byArm[id];
    if (cp.safetensorsSha256 !== bundle.checkpointSha256ByArm[id] ||
        row?.arm_id !== id || row.passed !== true || row.firewall_sha1_invariant !== true ||
        ![row.static_tok_match, row.s2d2_tok_match, row.edlm_tok_match, row.mbe_tok_match].every(v => v === true) ||
        row.max_kv_diff !== 0 || row.max_logit_diff !== 0 || row.repeat_diff !== 0 ||
        ![row.max_hidden_diff, row.max_row_sum_err, row.max_y_shadow_diff, row.max_y_shadow_sum_diff,
          row.mbe_rollback_max_kv_err, row.mbe_rollback_max_committed_err, row.edlm_ess_diff]
          .every(n => Number.isFinite(n) && n >= 0)) errors.push(`Invalid Gate 0 row or checkpoint: ${id}`);
  }
  return errors;
}

let cachedTraces: Tt209mTracesBundle | null = null;
let inflightTraces: Promise<Tt209mTracesBundle> | null = null;

export function getTt209mSpec(): Tt209mSpecBundle {
  if (SPEC_BUNDLE.schemaVersion !== 'tt209m-glassweights-spec-v1') {
    throw new Error(`Unexpected spec schemaVersion: ${String(SPEC_BUNDLE.schemaVersion)}`);
  }
  return SPEC_BUNDLE;
}

export function getLoadedTt209mTraces(): Tt209mTracesBundle | null {
  return cachedTraces;
}

export function resetTracesCacheForTest(): void {
  cachedTraces = null;
  inflightTraces = null;
}

export async function loadTt209mTraces(): Promise<Tt209mTracesBundle> {
  if (cachedTraces) {
    return cachedTraces;
  }
  if (inflightTraces) {
    return inflightTraces;
  }
  inflightTraces = import('./data/tracesLoader')
    .then((mod) => {
      const bundle = mod.loadBundle(SPEC_BUNDLE);
      if (bundle.schemaVersion !== 'tt209m-glassweights-traces-v1') {
        throw new Error(`Unexpected traces schemaVersion: ${String(bundle.schemaVersion)}`);
      }
      const errors = gateErrors(SPEC_BUNDLE, bundle);
      if (errors.length) throw Error(errors.join('; '));
      cachedTraces = bundle;
      return bundle;
    })
    .finally(() => {
      inflightTraces = null;
    });
  return inflightTraces;
}

function checkedValues(values: readonly number[], shape: readonly number[], rank: number): Float32Array {
  if (shape.length !== rank || !shape.every(d => Number.isSafeInteger(d) && d > 0) ||
      shape.reduce((n, d) => n * d, 1) !== values.length || !values.every(Number.isFinite))
    throw Error('Invalid packed tensor');
  const data = Float32Array.from(values);
  if (!data.every(Number.isFinite)) throw Error('Tensor exceeds FP32 range');
  return data;
}

export function unpackFlatTensor2D(ft: FlatTensor2D): {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float32Array;
} {
  const [rows, cols] = ft.shape;
  const data = checkedValues(ft.values, ft.shape, 2);
  return { rows, cols, data };
}

export function unpackFlatTensor3D(ft: FlatTensor3D): {
  readonly d0: number;
  readonly d1: number;
  readonly d2: number;
  readonly data: Float32Array;
} {
  const [d0, d1, d2] = ft.shape;
  const data = checkedValues(ft.values, ft.shape, 3);
  return { d0, d1, d2, data };
}

export function unpackSymMatrix(sym: SymMatrixPacked): {
  readonly order: number;
  readonly data: Float32Array;
} {
  const n = sym.order;
  const strict = sym.values.length === n * (n - 1) / 2;
  if (!Number.isSafeInteger(n) || n <= 0 || (!strict && sym.values.length !== n * (n + 1) / 2) ||
      !sym.values.every(v => Number.isFinite(v) && Number.isFinite(Math.fround(v))) ||
      (strict && (typeof sym.diagonal === 'number' ? !Number.isFinite(Math.fround(sym.diagonal))
        : sym.diagonal.length !== n || !sym.diagonal.every(d => Number.isFinite(Math.fround(d))))))
    throw Error('Invalid symmetric matrix');
  const data = new Float32Array(n * n);
  let k = 0;
  const vals = sym.values;
  // Upper-triangle row-major packing (i <= j)
  if (vals.length === (n * (n + 1)) / 2) {
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const v = vals[k++]!;
        data[i * n + j] = v;
        data[j * n + i] = v;
      }
    }
  } else {
    // Strictly upper-triangle (i < j) + diagonal (scalar or per-index array)
    for (let i = 0; i < n; i++) {
      const d = Array.isArray(sym.diagonal) ? sym.diagonal[i] : Number(sym.diagonal);
      data[i * n + i] = d;
      for (let j = i + 1; j < n; j++) {
        const v = vals[k++]!;
        data[i * n + j] = v;
        data[j * n + i] = v;
      }
    }
  }
  return { order: n, data };
}

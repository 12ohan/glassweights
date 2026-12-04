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

const SPEC_BUNDLE = specRaw as unknown as Tt209mSpecBundle;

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
      const bundle = mod.TRACES_BUNDLE;
      if (bundle.schemaVersion !== 'tt209m-glassweights-traces-v1') {
        throw new Error(`Unexpected traces schemaVersion: ${String(bundle.schemaVersion)}`);
      }
      const specParitySha = SPEC_BUNDLE.provenance.companionFiles.parityFixtureSha256;
      if (bundle.parityFixtureSha256 !== specParitySha) {
        throw new Error(
          `DAG parity SHA-256 mismatch between spec (${specParitySha}) and traces (${bundle.parityFixtureSha256})`,
        );
      }
      cachedTraces = bundle;
      return bundle;
    })
    .finally(() => {
      inflightTraces = null;
    });
  return inflightTraces;
}

export function unpackFlatTensor2D(ft: FlatTensor2D): {
  readonly rows: number;
  readonly cols: number;
  readonly data: Float32Array;
} {
  const [rows, cols] = ft.shape;
  const expected = rows * cols;
  const data = new Float32Array(expected);
  const src = ft.values;
  const n = Math.min(expected, src.length);
  for (let i = 0; i < n; i++) {
    const v = src[i]!;
    data[i] = Number.isFinite(v) ? v : 0;
  }
  return { rows, cols, data };
}

export function unpackFlatTensor3D(ft: FlatTensor3D): {
  readonly d0: number;
  readonly d1: number;
  readonly d2: number;
  readonly data: Float32Array;
} {
  const [d0, d1, d2] = ft.shape;
  const expected = d0 * d1 * d2;
  const data = new Float32Array(expected);
  const src = ft.values;
  const n = Math.min(expected, src.length);
  for (let i = 0; i < n; i++) {
    const v = src[i]!;
    data[i] = Number.isFinite(v) ? v : 0;
  }
  return { d0, d1, d2, data };
}

export function unpackSymMatrix(sym: SymMatrixPacked): {
  readonly order: number;
  readonly data: Float32Array;
} {
  const n = sym.order;
  const data = new Float32Array(n * n);
  let k = 0;
  const vals = sym.values;
  // Upper-triangle row-major packing (i <= j)
  if (vals.length === (n * (n + 1)) / 2) {
    for (let i = 0; i < n; i++) {
      for (let j = i; j < n; j++) {
        const v = vals[k++]!;
        const safe = Number.isFinite(v) ? v : 0;
        data[i * n + j] = safe;
        data[j * n + i] = safe;
      }
    }
  } else {
    // Strictly upper-triangle (i < j) + diagonal (scalar or per-index array)
    for (let i = 0; i < n; i++) {
      const d = Array.isArray(sym.diagonal) ? (sym.diagonal[i] ?? 1.0) : Number(sym.diagonal);
      data[i * n + i] = Number.isFinite(d) ? d : 1.0;
      for (let j = i + 1; j < n; j++) {
        const v = vals[k++] ?? 0;
        const safe = Number.isFinite(v) ? v : 0;
        data[i * n + j] = safe;
        data[j * n + i] = safe;
      }
    }
  }
  return { order: n, data };
}

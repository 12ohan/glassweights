import type { TwoTowerSessionConfig } from '../session';

// UI controls share the same domain. Headless sampling also supports T > 2.
const fields = {
  stepsPerBlock: { min: 1, max: 16, integer: true },
  temperature: { min: 0, max: 2, integer: false },
  confidenceThreshold: { min: 0, max: 1, integer: false },
  samplingSeed: { min: Number.MIN_SAFE_INTEGER, max: Number.MAX_SAFE_INTEGER, integer: true },
};
type Field = keyof typeof fields;

export function parseSamplerField(key: Field, raw: string): number | null {
  const value = Number(raw);
  const field = fields[key];
  if (!raw.trim() || !Number.isFinite(value) || (field.integer && !Number.isSafeInteger(value))) return null;
  return Math.max(field.min, Math.min(field.max, value));
}

export function bindSamplerField(
  input: HTMLInputElement, key: Field, current: () => TwoTowerSessionConfig,
  commit: (value: number) => void,
): void {
  const field = fields[key];
  input.min = String(field.min);
  input.max = String(field.max);
  input.step = field.integer ? '1' : input.type === 'range' ? '0.01' : 'any';
  input.addEventListener('change', () => {
    const value = parseSamplerField(key, input.value);
    const previous = current()[key];
    input.value = String(value ?? previous);
    if (value !== null && value !== previous) commit(value);
    input.value = String(current()[key]);
  });
}

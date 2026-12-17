import type { DiffusionSessionRecord } from '../types';

// A checkpoint is created once per execution, including after reset. Cache
// eviction can replace the record object but not the underlying checkpoint.
const ids = new WeakMap<object, number>();
let next = 1;
export function recordKey(record: DiffusionSessionRecord): string {
  const cp = record.primaryPassCheckpoint;
  if (!ids.has(cp)) ids.set(cp, next++);
  return `${ids.get(cp)}:${record.recordId}:${record.kvSnapshot.snapshotDigest}`;
}

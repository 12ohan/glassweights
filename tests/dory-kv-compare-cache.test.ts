import { describe, expect, it, vi } from 'vitest';

const forwardCalls = vi.hoisted(() => ({ count: 0 }));

vi.mock('../src/dory/forward', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../src/dory/forward')>();
  return {
    ...actual,
    runDoryForwardChunk: (...args: Parameters<typeof actual.runDoryForwardChunk>) => {
      forwardCalls.count += 1;
      return actual.runDoryForwardChunk(...args);
    },
  };
});

import { DORY_PROMPT_PRESETS } from '../src/dory/app/types';
import { createDorySession } from '../src/dory/session';
import { buildDoryKvCompareScene } from '../src/dory/scene/kvCompareScene';

describe('Issue #61 — View 5 kv_compare caches immutable comparison across layer-only changes', () => {
  it('runs zero repeated runDoryForwardChunk calls when only physicalLayerIdx or loopIteration changes across all 3 schedules, and invalidates on changed inputs', () => {
    const session = createDorySession({
      initialBranch: {
        promptTokens: DORY_PROMPT_PRESETS[0]!.tokens,
        kLoops: 2,
        kvCacheMode: 'per_loop',
        sampling: { temperature: 0 },
      },
    });
    session.step(); // 13 tokens (Reasoning 12 + 1 committed decode step)

    for (const partitionMode of ['single_shot', 'chunked', 'one_by_one'] as const) {
      forwardCalls.count = 0;
      const p16 = buildDoryKvCompareScene(session, {
        partitionMode,
        physicalLayerIdx: 16,
        loopIteration: 1,
      });
      const initialCalls = forwardCalls.count;
      expect(initialCalls, `${partitionMode} initial build must execute forward chunks`).toBeGreaterThan(0);

      // Switching inspected physical layer & loop pass MUST reuse cached comparison (0 forward calls)
      forwardCalls.count = 0;
      const p22 = buildDoryKvCompareScene(session, {
        partitionMode,
        physicalLayerIdx: 22,
        loopIteration: 1,
      });
      const p0 = buildDoryKvCompareScene(session, {
        partitionMode,
        physicalLayerIdx: 0,
        loopIteration: 1,
      });
      const p56 = buildDoryKvCompareScene(session, {
        partitionMode,
        physicalLayerIdx: 56,
        loopIteration: 1,
      });
      const p16L2 = buildDoryKvCompareScene(session, {
        partitionMode,
        physicalLayerIdx: 16,
        loopIteration: 2,
      });
      const p16Again = buildDoryKvCompareScene(session, {
        partitionMode,
        physicalLayerIdx: 16,
        loopIteration: 1,
      });
      expect(forwardCalls.count, `${partitionMode} layer/loop-only switches must invoke 0 forward calls`).toBe(0);

      // Plates genuinely switch physical layer & loop while preserving exact comparison metrics
      expect(p22.kvCompareMetadata!.selectedPhysicalLayerIdx).toBe(22);
      expect(p0.kvCompareMetadata!.selectedPhysicalLayerIdx).toBe(0);
      expect(p56.kvCompareMetadata!.selectedPhysicalLayerIdx).toBe(56);
      expect(p16L2.kvCompareMetadata!.selectedLoopIteration).toBe(2);
      expect(p22.kvCompareMetadata!.theorem1SingleShotMaxAbsDiff).toBe(
        p16.kvCompareMetadata!.theorem1SingleShotMaxAbsDiff,
      );
      expect(p22.kvCompareMetadata!.theorem3ChunkedVsPerLoopMaxAbsDiff).toBe(
        p16.kvCompareMetadata!.theorem3ChunkedVsPerLoopMaxAbsDiff,
      );
      expect(p22.kvCompareMetadata!.perPositionDivergence).toEqual(
        p16.kvCompareMetadata!.perPositionDivergence,
      );
      // Revisiting P16 Loop-1 reproduces bit-exact atlas data and metadata
      expect(p16Again.valueAtlas!.data).toEqual(p16.valueAtlas!.data);
      expect(p16Again.kvCompareMetadata).toEqual(p16.kvCompareMetadata);
    }

    // Invalidation: changing kLoopsOverride must re-run forward chunks
    forwardCalls.count = 0;
    const k4 = buildDoryKvCompareScene(session, {
      partitionMode: 'chunked',
      physicalLayerIdx: 16,
      kLoopsOverride: 4,
    });
    expect(forwardCalls.count).toBeGreaterThan(0);
    expect(k4.kvCompareMetadata!.kLoops).toBe(4);

    // Invalidation: changing explicit chunkPartition must re-run forward chunks
    forwardCalls.count = 0;
    const customPart = buildDoryKvCompareScene(session, {
      partitionMode: 'chunked',
      chunkPartition: [5, 8],
      physicalLayerIdx: 16,
    });
    expect(forwardCalls.count).toBeGreaterThan(0);
    expect(customPart.kvCompareMetadata!.chunkPartition).toEqual([5, 8]);

    // Invalidation: advancing tokens in session must re-run forward chunks
    session.step(); // 14 tokens
    forwardCalls.count = 0;
    const stepped = buildDoryKvCompareScene(session, {
      partitionMode: 'single_shot',
      physicalLayerIdx: 16,
    });
    expect(forwardCalls.count).toBeGreaterThan(0);
    expect(stepped.kvCompareMetadata!.perPositionDivergence.length).toBe(14);
  });
});

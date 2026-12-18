import { describe, expect, it } from 'vitest';
import { createDefaultHybridModel, createHybridModelParameters, runHybridExecution } from '../src/math/hybridFlow';
import { createExternalDecodeCacheState, runIncrementalDecodeStep } from '../src/math/incrementalDecode';
import { readMambaConvTapValue, runMambaSim } from '../src/math/mambaSim';
import { describeMoeCellFormula, describeRouterPrecision, MOE_STEPPER_STEPS, moeStepperCellForState, moeStepperSteps, runMoeSim } from '../src/math/moeSim';
import { NEMOTRON_SPEC } from '../src/model/spec';
import { pickMacroBay } from '../src/render/pick';
import { SOLID_INSTANCE_FLOATS } from '../src/render/primitives';
import {
  SHEET_HL_BF16_GOLD, SHEET_HL_DIMMED, SHEET_INSTANCE_FLOATS, SHEET_KIND_GHOST_RAIL,
  SHEET_REVEAL_NONE, SHEET_REVEAL_ROW_MAJOR, SHEET_REVEAL_UNCOMPUTED,
} from '../src/render/sheets';
import { buildGqaCutaway, buildMambaCutaway, buildMoECutaway } from '../src/scene/cutaways';
import { pickHitToMoeCell } from '../src/scene/hybridPick';
import { buildMoeValueAtlas } from '../src/scene/moeAtlas';
import { computeMoeSheetReveal } from '../src/scene/moeSpatial';
import { buildOutputCutaway, describeOutputCellFormula, outputStepperSteps } from '../src/scene/outputCutaway';
import { buildMacroSpine, macroWeightPrecision } from '../src/scene/spine';

const options = { tokens: 2, hoveredPart: null, selectedPart: null,
  precision: 'fp8_selective', viewAngle: 'three_quarter' } as const;
const model = createDefaultHybridModel();

describe('Packed hybrid scenes', () => {
  it('reserves a pick slot per ghost sheet but never returns that hit, even on a KV rail', () => {
    const scenes = [
      buildGqaCutaway({ ...options, bayId: 6 }),
      buildGqaCutaway({ ...options, bayId: 6, viewAngle: 'near_plan' }),
      buildMambaCutaway({ ...options, bayId: 1 }),
      buildMoECutaway(options),
    ];
    const counts = scenes.map(scene => {
      expect(scene.solidPickBoxes).toHaveLength(scene.sheetCount!);
      let rails = 0;
      scene.solidPickBoxes.forEach((box, i) => {
        const ghost = scene.sheetData![i * SHEET_INSTANCE_FLOATS + 8] === SHEET_KIND_GHOST_RAIL;
        expect(Boolean(box.nonInteractive)).toBe(ghost);
        if (!ghost) return;
        rails++;
        const [x, y, z] = box.frame
          ? box.frame.center
          : [
              (box.min[0] + box.max[0]) * 0.5,
              (box.min[1] + box.max[1]) * 0.5,
              (box.min[2] + box.max[2]) * 0.5,
            ];
        const ray = { origin: [x, y + 1, z], direction: [0, -1, 0] } as const;
        expect(pickMacroBay(ray, [box], [])).toBeNull();
        expect(pickMacroBay(ray, [{ ...box, nonInteractive: false }], [])).not.toBeNull();
      });
      return rails;
    });
    expect(counts).toEqual([4, 4, 10, 6]);
  });

  it('keeps pre-norm BF16 and separates selective FP32 gate from FP8 expert bodies', () => {
    for (const precision of ['bf16', 'fp8_selective'] as const) {
      const spec = NEMOTRON_SPEC;
      const scene = buildMacroSpine({ spec, precision, tokens: 2, hoveredBay: null, selectedBay: null });
      const selective = precision === 'fp8_selective';
      expect(macroWeightPrecision(spec.bays[1], precision)).toEqual({
        preNorm: 'bf16', body: selective ? 'fp8' : 'bf16', router: selective ? 'fp32' : 'bf16',
      });
      let normCount = 0, gateCount = 0;
      for (let i = 0; i < scene.solidData.length; i += SOLID_INSTANCE_FLOATS) {
        const x = scene.solidData[i];
        const norm = x === 3.25;
        const gate = x === Math.fround(-0.05);
        if (!norm && !gate) continue;
        if (norm) normCount++; else gateCount++;
        expect(scene.solidData[i + 7]).toBe(0);
        expect(scene.solidData[i + 11]).toBe(norm && selective ? 2 : 0);
      }
      expect([normCount, gateCount]).toEqual([52, 23]);
    }
  });

  it.each([0, 1, 2, 8])('classifies taps by prefix P=%i, not their sample values', P => {
    const prev = P === 0 ? null : runIncrementalDecodeStep(model,
      { newTokenIds: Array.from({ length: P }, (_, i) => i), prevState: null }).nextState;
    const sim = runIncrementalDecodeStep(model, { prevState: prev, newTokenIds: [3] }).getMambaTrace(1);
    const scene = buildMambaCutaway({ ...options, bayId: 1, simOverride: sim });
    for (let slot = 0; slot < 4; slot++) {
      const idx = scene.solidPickBoxes.findIndex(b => b.tapIndex === slot);
      const tap = readMambaConvTapValue(sim, 0, 0, slot);
      const valid = P + slot >= 3;
      expect(tap.sourceKind).toBe(slot === 3 ? 'current_step' : valid ? 'seeded_state' : 'zero_pad');
      expect(scene.sheetData![idx * SHEET_INSTANCE_FLOATS + 11]).toBe(valid ? SHEET_HL_BF16_GOLD : SHEET_HL_DIMMED);
    }
    if (prev) {
      const external = createExternalDecodeCacheState(model, prev);
      external.mambaStates.get(1)!.convState.fill(0);
      const zeroSeed = createExternalDecodeCacheState(model, external);
      const zero = runIncrementalDecodeStep(model, { prevState: zeroSeed, newTokenIds: [3] }).getMambaTrace(1);
      expect(readMambaConvTapValue(zero, 0, 0, 2)).toMatchObject({ sourceKind: 'seeded_state', value: 0 });
    }
  });
});

describe('Post-norm modulation and gated residual', () => {
  const postNormMod = { scale: new Float32Array(8).fill(-0.5), shift: new Float32Array(8).fill(0.25) };
  const residualGate = Float32Array.from({ length: 8 }, (_, i) => 0.25 * i);
  const sim = runMoeSim(16, { postNormMod, residualGate });
  it('packs both operands without overlap, leaving default Nano slices unchanged', () => {
    const atlas = buildMoeValueAtlas(sim, 1, 0);
    const nano = buildMoeValueAtlas(runMoeSim(16), 1, 0);
    expect(nano.U_mod).toBeUndefined();
    expect(atlas.rmsnorm).toEqual(nano.rmsnorm);
    const [x, y, w, h] = atlas.U_mod!.rect;
    for (const slice of Object.values(nano).flat()) {
      if (typeof slice !== 'object' || !('rect' in slice)) continue;
      const [a, b, c, e] = slice.rect;
      expect(x >= a + c || a >= x + w || y >= b + e || b >= y + h).toBe(true);
    }
    for (const [slice, values] of [[atlas.rmsnorm, sim.U], [atlas.U_mod!, sim.U_mod!]] as const) {
      for (let t = 0; t < 16; t++) for (let ch = 0; ch < 8; ch++) {
        const texel = (slice.rect[1] * atlas.height + t) * atlas.width + slice.rect[0] * atlas.width + ch;
        expect(atlas.data[2 * texel]).toBe(values[ch * 16 + t]);
      }
    }
  });

  it.each(['near_plan', 'three_quarter'] as const)('inspects U_mod, router and expert operands in %s', viewAngle => {
    const activeCell = pickHitToMoeCell({
      bayId: 2, tensorKey: 'u_mod', hitRow: 7, hitCol: 3, point: [0, 0, 0], t: 1, isFascia: false,
    }, 1, 0)!;
    expect(activeCell.tokenIndex).toBe(7);
    const scene = buildMoECutaway({ ...options, viewAngle, simOverride: sim, activeCell });
    expect(scene.activeFormula!.value).toBe(sim.U_mod![3 * 16 + 7]);
    expect(scene.cellPopover!.equation).toContain('U_mod');
    expect(scene.activeCellGrids![0].values[3]).toBe(sim.U_mod![3 * 16 + 7]);
    const [u, mod] = ['rmsnorm', 'u_mod'].map(k => scene.solidPickBoxes.find(b => b.tensorKey === k)!);
    expect(u.min[0] > mod.max[0] || mod.min[0] > u.max[0]).toBe(true);
    for (const tensor of ['router_bank', 'w_router', 'routed_pre', 'routed_w_up', 'shared_w_up', 'shared_act'] as const) {
      const f = describeMoeCellFormula(sim, { tensor, row: 0, col: 0 }, 7, 2);
      expect(f.upstreamSpans.some(s => s.tensor === 'u_mod')).toBe(true);
      expect(f.equation + f.subEquation).toContain('U_mod');
    }
  });

  it('reports a per-channel gate only when present, applied exactly once to y_moe', () => {
    const activeCell = { tensor: 'residual', row: 1, col: 2 } as const;
    for (const post of [undefined, postNormMod]) for (const gate of [undefined, residualGate]) {
      const trace = runMoeSim(2, { postNormMod: post, residualGate: gate });
      const scene = buildMoECutaway({ ...options, simOverride: trace, activeCell });
      const f = describeMoeCellFormula(trace, activeCell, 1, 0);
      expect(f.residualGate).toEqual(gate && { channel: 2, value: gate[2] });
      expect(scene.cellPopover!.equation.includes('gate[2]')).toBe(Boolean(gate));
      expect(f.value).toBe(Math.fround(trace.X[5] + Math.fround((gate?.[2] ?? 1) * trace.y_moe[5])));
      expect(scene.solidPickBoxes.some(b => b.tensorKey === 'u_mod')).toBe(Boolean(post));
    }
  });

  it('keeps merge and residual frontiers separate on both sides of .60', () => {
    for (const p of [0, 0.2, 0.59999, 0.6, 0.60001, 0.999]) {
      const activeCell = moeStepperCellForState(sim, 5, p, 7, 1);
      const ctx = { enabled: true, step: 5, focusToken: 7, focusExpert: 1,
        activeRankMap: new Map(), sim, activeCell, pulsePhase: 0 };
      const merge = computeMoeSheetReveal(ctx, 'moe_out');
      const residual = computeMoeSheetReveal(ctx, 'residual');
      const moving = [SHEET_REVEAL_ROW_MAJOR, activeCell.col, 7, 0];
      expect(merge).toEqual(p < 0.6 ? moving : [SHEET_REVEAL_NONE, 0, 0, 0]);
      expect(residual).toEqual(p < 0.6 ? [SHEET_REVEAL_UNCOMPUTED, 0, 0, 0] : moving);
    }
  });
});

describe('Vocabulary axes and prediction provenance', () => {
  const tower = createHybridModelParameters({ vocab: [...model.vocab, '<mask>', '<eos>'] });
  const e = runHybridExecution(tower, { tokenIds: [32, 1, 2, 3, 4, 5, 6, 33] });
  const metadata = { V: 34, d: 8, role: 'Denoiser', modelCount: '63.19B', predictionAlignment: 'unshifted' } as const;
  const opts = {
    ...options, model: tower, residualIn: e.residualStreams[52], finalNorm: e.finalNorm,
    tokenLabels: e.tokenLabels, lmHead: e.lmHead, startTokenOffset: 8, focusToken: 7, isArDecode: true,
  };

  it('preserves both extra vocabulary rows and residuals, and does not imply an AR loop', () => {
    const scene = buildOutputCutaway({ ...opts, metadata });
    const atlas = scene.valueAtlas!;
    for (const vid of [32, 33]) {
      for (let ch = 0; ch < 8; ch++) {
        expect(atlas.data[2 * (vid * atlas.width + ch)]).toBe(e.lmHead.W_lm_head[vid * 8 + ch]);
        expect(atlas.data[2 * ((34 + vid - 32) * atlas.width + ch)]).toBe(opts.residualIn[ch * 8 + vid - 32]);
      }
      const f = describeOutputCellFormula({ ...opts, metadata }, { tensor: 'w_lm_head', row: vid, col: 1 });
      expect(f.subEquation).toContain('V=34');
      expect(f.tensorLabel).toContain('Denoiser');
    }
    expect(scene.landmarks.some(l => l.id === 'out-ar-loop')).toBe(false);
    expect(scene.partCatalog.probs.title).toContain('Same-Position');
    expect(JSON.stringify([scene.partCatalog, outputStepperSteps(metadata)])).not.toMatch(/V=32|31\.6B|next-token/i);
    expect(() => buildOutputCutaway({ ...opts, metadata: { V: 32 } })).toThrow();
    expect(() => buildOutputCutaway({ ...opts, metadata: { d: 4 } })).toThrow();
  });

  it('follows a t0 probability even when focus=t7, keeping rank/max and the atlas aligned', () => {
    const vid = e.lmHead.topKByToken[0][0].tokenId;
    const activeCell = { tensor: 'probs', row: vid, col: 0, tokenIndex: 0 } as const;
    const scene = buildOutputCutaway({ ...opts, activeCell });
    const sm = scene.outputFormula!.softmax!;
    expect(sm.ranks[vid]).toBe(1);
    expect(sm.maxLogit).toBe(e.lmHead.logits[vid * 8]);
    expect(scene.cellPopover!.badge).toBe('Rank #1');
    expect(scene.cellPopover!.equation).toContain(sm.sumExp.toFixed(3));
    expect(scene.outputFormula!.value).toBe(e.lmHead.probs[vid * 8]);
    expect(scene.valueAtlas!.data[2 * (vid * scene.valueAtlas!.width + 9)]).toBe(scene.outputFormula!.value);
    expect(scene.landmarks.some(l => l.id === 'out-ar-loop')).toBe(false);
    expect(scene.partCatalog.probs.specs.join(' ')).toContain('Historical');
  });
});

describe('Phase 0B polish regressions (MoE Step-6/Step-0 reveal, L-01 precision, u_mod fallback, Mamba P=0, Output NaN)', () => {
  it('preserves settled and partial Step-6 moe_out/residual reveals when hovering another sheet or activeCell is null', () => {
    const sim = runMoeSim(8);
    const base = { enabled: true, step: 5, focusToken: 3, focusExpert: 1, activeRankMap: new Map(), sim, pulsePhase: 0 };
    expect(computeMoeSheetReveal({ ...base, activeCell: null }, 'moe_out')[0]).toBe(SHEET_REVEAL_NONE);
    expect(computeMoeSheetReveal({ ...base, activeCell: null }, 'residual')[0]).toBe(SHEET_REVEAL_NONE);
    const hoverShared = { tensor: 'shared_out' as const, row: 0, col: 0, tokenIndex: 3 };
    expect(computeMoeSheetReveal({ ...base, activeCell: hoverShared, subProgress: 0.9999 }, 'moe_out')[0]).toBe(SHEET_REVEAL_NONE);
    expect(computeMoeSheetReveal({ ...base, activeCell: hoverShared, subProgress: 0.9999 }, 'residual')[0]).toBe(SHEET_REVEAL_NONE);
    expect(computeMoeSheetReveal({ ...base, activeCell: hoverShared, subProgress: 0.3 }, 'moe_out')).toEqual([SHEET_REVEAL_ROW_MAJOR, 4, 3, 0]);
    expect(computeMoeSheetReveal({ ...base, activeCell: hoverShared, subProgress: 0.3 }, 'residual')[0]).toBe(SHEET_REVEAL_UNCOMPUTED);
    expect(computeMoeSheetReveal({ ...base, activeCell: hoverShared, subProgress: 0.8 }, 'moe_out')[0]).toBe(SHEET_REVEAL_NONE);
    expect(computeMoeSheetReveal({ ...base, activeCell: hoverShared, subProgress: 0.8 }, 'residual')).toEqual([SHEET_REVEAL_ROW_MAJOR, 4, 3, 0]);
  });

  it('reveals u_mod progressively during Step 0 when post-norm modulation is active', () => {
    const sim = runMoeSim(8, { postNormMod: { scale: new Float32Array(8).fill(-0.2), shift: new Float32Array(8).fill(0.1) } });
    const cell = moeStepperCellForState(sim, 0, 0.5, 3, 1);
    const rev = computeMoeSheetReveal(
      { enabled: true, step: 0, activeCell: cell, focusToken: 3, focusExpert: 1, activeRankMap: new Map(), sim, pulsePhase: 0, subProgress: 0.5 },
      'u_mod',
    );
    expect(rev).toEqual([SHEET_REVEAL_ROW_MAJOR, 4, 3, 0]);
    const settled = computeMoeSheetReveal(
      { enabled: true, step: 0, activeCell: cell, focusToken: 3, focusExpert: 1, activeRankMap: new Map(), sim, pulsePhase: 0, subProgress: 0.9995 },
      'u_mod',
    );
    expect(settled[0]).toBe(SHEET_REVEAL_NONE);
  });

  it('propagates L-01 float64_reference router precision without altering Nano default', () => {
    expect(describeRouterPrecision('float64_reference')).toEqual({ storage: 'BF16', arithmetic: 'FP64', miniature: 'FP32→FP64' });
    expect(moeStepperSteps('float32_nano')).toBe(MOE_STEPPER_STEPS);
    expect(moeStepperSteps('float64_reference')[1].title).toContain('BF16');
    expect(moeStepperSteps('float64_reference')[1].title).toContain('FP64');
    const f64Sim = runMoeSim(4, { routerPrecisionPolicy: 'float64_reference' });
    const f = describeMoeCellFormula(f64Sim, { tensor: 'w_router', row: 0, col: 0 }, 0, 0);
    expect(f.tensorLabel).toContain('BF16');
    expect(f.tensorLabel).toContain('FP64');
    expect(f.headBadge).toContain('FP64');
    const scene = buildMoECutaway({ ...options, simOverride: f64Sim, activeCell: { tensor: 'w_router', row: 0, col: 0 } });
    expect(scene.partCatalog['w-router'].badge).toContain('FP64');
    expect(scene.partCatalog['w-router'].specs[0]).toContain('BF16');
    expect(scene.partCatalog['router-unbiased'].badge).toContain('FP64');
    expect(scene.partCatalog['router'].badge).toContain('FP64');
    expect(scene.partCatalog['router'].badge).toContain('Σw = 2.500');
    expect(scene.cellPopover!.badge).toContain('BF16/FP64');

    const nanoScene = buildMoECutaway({ ...options, simOverride: runMoeSim(4) });
    expect(nanoScene.partCatalog['router'].badge).toBe('Always FP32 · Σw = 2.500');
    expect(nanoScene.partCatalog['router-unbiased'].badge).toBe('Always FP32 · All 6 in Denom');
  });

  it('degrades stale u_mod cells to rmsnorm on unmodulated sims and omits duplicate = val in popovers', () => {
    const unmod = runMoeSim(4);
    const f = describeMoeCellFormula(unmod, { tensor: 'u_mod', row: 1, col: 2 }, 1, 0);
    expect(f.cell.tensor).toBe('rmsnorm');
    const sceneUnmod = buildMoECutaway({ ...options, simOverride: unmod, activeCell: { tensor: 'u_mod', row: 1, col: 2 } });
    expect((sceneUnmod.activeFormula as { cell?: { tensor: string } }).cell?.tensor).toBe('rmsnorm');

    const mod = runMoeSim(4, {
      postNormMod: { scale: new Float32Array(8).fill(-0.25), shift: new Float32Array(8).fill(0.1) },
      residualGate: new Float32Array(8).fill(0.5),
    });
    const modScene = buildMoECutaway({ ...options, simOverride: mod, activeCell: { tensor: 'u_mod', row: 1, col: 2 } });
    expect(modScene.cellPopover!.equation).not.toContain(modScene.cellPopover!.valueText.replace(/^=\s*/, ''));
    const resScene = buildMoECutaway({ ...options, simOverride: mod, activeCell: { tensor: 'residual', row: 1, col: 2 } });
    expect(resScene.cellPopover!.equation).not.toContain(resScene.cellPopover!.valueText.replace(/^=\s*/, ''));
  });

  it('keeps standalone runMambaSim conv_out consistent with zero_pad taps when startTokenOffset is 0', () => {
    const base = runMambaSim(1, { startTokenOffset: 0 });
    const seededAtZero = runMambaSim(1, { initialConvState: new Float32Array(base.convDim * base.convKernel).fill(1.5), startTokenOffset: 0 });
    expect(seededAtZero.initialConvHistory).toBe(0);
    expect(seededAtZero.conv_out[0]).toBe(base.conv_out[0]);
    expect(readMambaConvTapValue(seededAtZero, 0, 0, 2)).toMatchObject({ value: 0, sourceKind: 'zero_pad' });
  });

  it('rejects non-finite focusToken or startTokenOffset cleanly in buildOutputCutaway', () => {
    const e = runHybridExecution(model, { tokenIds: [0, 1] });
    const baseOpts = {
      ...options, model, residualIn: e.residualStreams[52], finalNorm: e.finalNorm,
      tokenLabels: e.tokenLabels, lmHead: e.lmHead,
    };
    expect(() => buildOutputCutaway({ ...baseOpts, focusToken: NaN })).toThrow(RangeError);
    expect(() => buildOutputCutaway({ ...baseOpts, startTokenOffset: NaN })).toThrow(RangeError);
    expect(() => describeOutputCellFormula({ ...baseOpts, focusToken: NaN }, { tensor: 'probs', row: 0, col: 0 })).toThrow(RangeError);
  });
});

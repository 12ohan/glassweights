import { describe, expect, it } from 'vitest';
import { createDefaultDiffusionModel, createDiffusionSession } from '../src/diffusion';
import {
  buildDiffusionSpatialScene, DEFAULT_DIFFUSION_FOCUS_STATE, resolveDiffusionSessionContext,
} from '../src/diffusion/scene';
import { sub3 } from '../src/render/camera';
import { manifoldInstances, slabInstance, type GlassManifold, type GlassSlab, type StudioFloor } from '../src/render/glassPasses';
import {
  SHEET_INSTANCE_FLOATS, SHEET_REVEAL_COL_MAJOR, SHEET_REVEAL_ROW_MAJOR, SHEET_REVEAL_UNCOMPUTED,
} from '../src/render/sheets';
import { createRg32fAtlas } from '../src/scene/atlasPacker';
import {
  createDefaultTwoTowerModel, createTwoTowerSession, initTwoTowerDiffusionBlock,
  runTwoTowerDiffusionRefinement,
} from '../src/twotower';
import { buildTwoTowerMacroScene } from '../src/twotower/scene/dualMacroScene';
import { makeCutawayGlass } from '../src/twotower/scene/glass';
import { buildTwoTowerPairedGqaScene } from '../src/twotower/scene/pairedGqaCutaway';
import { buildTwoTowerTimestepScene } from '../src/twotower/scene/timestepCutaway';
import { createDefaultUniRuntimeBundle } from '../src/uni/imageSampler';
import { buildUniBallTreeScene } from '../src/uni/scene/ballTreeScene';
import { buildUniMacroScene, UNI_MACRO_LAYOUT } from '../src/uni/scene/macroScene';
import { getTreeBallMembership } from '../src/uni/tree';

function checkGlass(scene: { glass?: {
  slabs: readonly GlassSlab[]; manifolds?: readonly GlassManifold[]; floor: StudioFloor;
} }) {
  const { slabs, manifolds = [], floor } = scene.glass!;
  expect(floor.contacts.length).toBeGreaterThan(0);
  expect([floor.y, ...floor.contacts.flat()].every(Number.isFinite)).toBe(true);
  expect(slabs.length).toBeGreaterThan(0);
  expect(slabs.every(s => s.extent.every(x => x > 0))).toBe(true);
  const instances = [...slabs.map(slabInstance), ...manifolds.flatMap(manifoldInstances)];
  expect(instances.every(instance => instance.data.every(Number.isFinite))).toBe(true);
  return { slabs, manifolds };
}

describe('Glass scene measurements', () => {
  it('keeps the projected members inside each scheduled shell and ends the arc at the selected code', () => {
    const { tree, vqvae } = createDefaultUniRuntimeBundle();
    const selectedCodeId = 99;
    const norms = Array.from({ length: 256 }, (_, i) => Math.hypot(...vqvae.codebook.subarray(i * 8, i * 8 + 8)));
    for (const refinementSteps of [1, 2, 4, 8] as const) {
      const scene = buildUniBallTreeScene(null, { selectedCodeId, refinementSteps });
      const { slabs, manifolds } = checkGlass(scene);
      const spheres = manifolds.filter(m => m.kind === 'sphere');
      const nodes = spheres.filter(m => m.glow);
      const shells = spheres.filter(m => m.radial);
      expect(slabs.filter(s => s.texRect)).toHaveLength(5);
      expect(nodes).toHaveLength(256);
      expect(nodes[selectedCodeId].signal).toBeCloseTo(norms[selectedCodeId] / Math.max(...norms), 6);
      expect(shells).toHaveLength(refinementSteps + 1);
      for (const [i, shell] of shells.entries()) {
        const members = getTreeBallMembership(tree, selectedCodeId, 8 * i / refinementSteps);
        for (const id of members.memberTokenIds) {
          const node = nodes[id];
          expect(Math.hypot(...sub3(node.center, shell.center)) + node.radius).toBeLessThanOrEqual(shell.radius);
        }
        if (i > 0) {
          const parent = shells[i - 1];
          expect(Math.hypot(...sub3(shell.center, parent.center)) + shell.radius).toBeLessThan(parent.radius);
        }
      }
      const arc = manifolds.find(m => m.kind === 'tube')!;
      expect(arc.points.length).toBeGreaterThan(refinementSteps + 1);
      expect(arc.points.at(-1)).toEqual(nodes[selectedCodeId].center);
    }
  });

  it('uses the two branch projections for all 34 Uni layers, including the split', () => {
    const { slabs } = checkGlass(buildUniMacroScene(null));
    const layers = slabs.filter(s => s.extent.every((x, i) => x === UNI_MACRO_LAYOUT.bayExtent[i]));
    expect(layers).toHaveLength(68);
    for (const side of [-1, 1]) {
      const signals = layers.filter(s => Math.sign(s.center[0]) === side).map(s => s.signal);
      expect(signals).toHaveLength(34);
      expect(new Set(signals).size).toBeGreaterThan(1);
    }
  });

  it('excludes masked and pending cells from the edge light of an upright sheet', () => {
    const atlas = createRg32fAtlas(4, 2);
    for (const [i, x] of [3, 5, 4, 8].entries()) atlas.setTexel(2 + i % 2, i >> 1, x, i === 1);
    const sheetData = new Float32Array(SHEET_INSTANCE_FLOATS);
    sheetData.set([1, 2, 3, 2, 0.06, 2, 2, 2]);
    sheetData.set([...atlas.makeRect(2, 0, 2, 2), 0.1], 13);
    const sheetBasisData = new Float32Array([0, 0, -1, 1, 0, 0]);
    const plate = (mode: number) => makeCutawayGlass({
      sheetData, sheetCount: 1, sheetBasisData, sheetRevealData: new Float32Array([mode, 1, 0, 0]),
    }, atlas, { y: 0, contacts: [] }).slabs[0];
    const row = plate(SHEET_REVEAL_ROW_MAJOR);
    expect(row.axes).toEqual([[0, 0, -1], [1, 0, 0]]);
    expect(row.signal).toBeCloseTo(0.3);
    expect(plate(SHEET_REVEAL_COL_MAJOR).signal).toBeCloseTo(Math.sqrt((9 + 16) / 2) / 10);
    expect(plate(SHEET_REVEAL_UNCOMPUTED).signal).toBe(0);
  });

  it('shows TwoTower prefix data before a pass and changes denoiser light on refinement', () => {
    const session = createTwoTowerSession(createDefaultTwoTowerModel(), { mode: 'mask_diffusion', blockSize: 4 });
    const preview = buildTwoTowerPairedGqaScene(session);
    const { slabs } = checkGlass(preview);
    expect(slabs.some(s => s.texRect && s.signal > 0)).toBe(true);
    const live = runTwoTowerDiffusionRefinement(initTwoTowerDiffusionBlock(session));
    const gqa = buildTwoTowerPairedGqaScene(live, { stepperStep: 1, stepProgress: 0.4 });
    expect(checkGlass(gqa).slabs.some(s => s.reveal?.[0] === SHEET_REVEAL_UNCOMPUTED)).toBe(true);
    expect(checkGlass(buildTwoTowerTimestepScene(live)).slabs.some(s => s.texRect && s.signal > 0)).toBe(true);
    const before = buildTwoTowerMacroScene(session, { studioLayout: true });
    const after = buildTwoTowerMacroScene(live, { studioLayout: true });
    expect(checkGlass(after).manifolds.some(m => m.kind === 'tube' && m.signal > 0)).toBe(true);
    expect(after.valueAtlas!.height).toBe(104);
    expect(after.valueAtlas!.data).not.toEqual(before.valueAtlas!.data);
  });

  it('binds the Diffusion spine to channel RMS and the verification table to its live slices', () => {
    const session = createDiffusionSession(createDefaultDiffusionModel(), {
      promptTokenIds: [0, 1, 2, 3, 4, 5, 6, 7],
      config: { mode: 'linear_spec_lora', blockLength: 4, maxNewTokens: 8, temperature: 0 },
    });
    session.step();
    const ctx = resolveDiffusionSessionContext(session);
    const macro = buildDiffusionSpatialScene(ctx, { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'macro' });
    const { slabs } = checkGlass(macro);
    const atlas = macro.valueAtlas!;
    expect(slabs.filter(s => s.texRect?.[3] === 1 / 40)).toHaveLength(80);
    for (const l of [0, 19, 39]) {
      const trace = session.reconstructLayerTrace(ctx.record.recordId, l);
      for (const [side, values] of [trace.attention.output, trace.swiglu.output].entries()) {
        const d = ctx.model.config.hiddenSize;
        const channel = values.filter((_, j) => j % d === 0);
        const expected = Math.hypot(...channel) / Math.sqrt(channel.length);
        expect(atlas.data[2 * (l * atlas.width + side * d)]).toBeCloseTo(expected, 6);
      }
    }
    session.step();
    const spec = buildDiffusionSpatialScene(resolveDiffusionSessionContext(session),
      { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'spec_verify' });
    const plates = checkGlass(spec).slabs;
    for (const id of ['draft_lora_delta', 'verify_causal_mask']) {
      const frame = spec.solidPickBoxes.find(b => b.partId === id)!.frame!;
      const plate = plates.find(s => s.center.every((v, i) => v === frame.center[i]))!;
      expect(plate.texRect).toBeDefined();
      expect(plate.signal).toBeGreaterThan(0);
    }
  });
});

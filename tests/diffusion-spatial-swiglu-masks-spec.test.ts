import { afterAll, describe, expect, it } from 'vitest';
import {
  createDefaultDiffusionModel,
  createDiffusionSession,
  DIFFUSION_MINI_MASK_TOKEN_ID,
  type DiffusionExplorerMaskMode,
} from '../src/diffusion';
import {
  buildDiffusionSpatialScene,
  DEFAULT_DIFFUSION_FOCUS_STATE,
  DIFFUSION_BOOKEND_ATLAS_SIZE,
  DIFFUSION_MASK_ATLAS_SIZE,
  DIFFUSION_SPATIAL_VIEW_MODES,
  DIFFUSION_SPEC_ATLAS_SIZE,
  DIFFUSION_SWIGLU_ATLAS_SIZE,
  pickHitToDiffusionCell,
  resolveDiffusionSessionContext,
  validateSceneGeometryFinite,
  type DiffusionFocusState,
  type DiffusionSpatialScene,
  type DiffusionSpatialViewMode,
} from '../src/diffusion/scene';
import type { Vec3 } from '../src/model/spec';
import { normalize3, sub3 } from '../src/render/camera';
import { pickMacroBay, type PickBox, type Ray } from '../src/render/pick';
import { localToWorldOnFrame } from '../src/render/sheetFrame';
import {
  SHEET_INSTANCE_FLOATS,
  SHEET_KIND_CAUSAL_SCORES,
  SHEET_KIND_CAUSAL_SOFTMAX,
  SHEET_REVEAL_UNCOMPUTED,
  SHEET_REVEAL_NONE,
  SHEET_REVEAL_FLOATS,
  SHEET_REVEAL_ROW_MAJOR,
} from '../src/render/sheets';

function readAtlasTexel(
  data: Float32Array,
  width: number,
  x: number,
  y: number,
): readonly [number, number] {
  const idx = (y * width + x) * 2;
  return [data[idx]!, data[idx + 1]!];
}

function makeDirectRayAtBoxCell(
  box: PickBox,
  row: number,
  col: number,
  distance = 3.5,
): Ray {
  const frame = box.frame!;
  const cols = Math.max(1, box.gridCols ?? 1);
  const rows = Math.max(1, box.gridRows ?? 1);
  const lx = -0.5 + (col + 0.5) / cols;
  const lz = -0.5 + (row + 0.5) / rows;
  const target = localToWorldOnFrame(frame, lx, 0.5, lz);
  const origin: Vec3 = [
    target[0] + frame.axisN[0] * distance,
    target[1] + frame.axisN[1] * distance,
    target[2] + frame.axisN[2] * distance,
  ];
  return {
    origin,
    direction: normalize3(sub3(target, origin)),
  };
}

describe('DF3 Spatial Views: SwiGLU, 5-Tab Mask Explorer, Spec Verify, Bookends & 7-View Router', () => {
  const model = createDefaultDiffusionModel();
  const prompt = [0, 1, 2, 3, 4, 5, 6, 7];

  const sweptAtlasStats = new Map<
    DiffusionSpatialViewMode,
    { width: number; height: number; utilizationPct: number } | null
  >();

  afterAll(() => {
    const summary: string[] = [];
    for (const desc of DIFFUSION_SPATIAL_VIEW_MODES) {
      const stat = sweptAtlasStats.get(desc.id);
      if (stat) {
        summary.push(`${desc.id}=${stat.width}x${stat.height}(${stat.utilizationPct.toFixed(2)}%)`);
      } else {
        summary.push(`${desc.id}=no-atlas`);
      }
    }
    console.info('[DF3-All-7-Views-Atlas-Summary]', summary.join(' | '));
  });

  describe('1. Dense SwiGLU Cutaway (`swiglu`)', () => {
    it('matches shader and inspector at zero, one cell, half and full, including static weights', () => {
      const s = createDiffusionSession(model, { promptTokenIds: prompt });
      s.step();
      const ctx = resolveDiffusionSessionContext(s);
      function at(fraction: number, partId = 'gated', col = 0) {
        const base = { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'swiglu' as const };
        const scene = buildDiffusionSpatialScene(ctx, base);
        const box = scene.solidPickBoxes.find(b => b.partId === partId)!;
        const hit = pickMacroBay(makeDirectRayAtBoxCell(box, 0, col), [box], []);
        return buildDiffusionSpatialScene(ctx, {
          ...base, swigluAccumReveal: fraction, hoveredCell: pickHitToDiffusionCell(hit, 'swiglu'),
        });
      }
      const grid = at(1).activeCellGrids!.find(g => g.activeCol === 0)!;
      const n = grid.rows * grid.cols;
      for (const count of [0, 1, n / 2, n]) {
        const scene = at(count / n);
        const g = scene.activeCellGrids!.find(g => g.activeCol === 0)!;
        expect.soft(g.revealMode).toBe(count === 0 ? SHEET_REVEAL_UNCOMPUTED :
          count === n ? SHEET_REVEAL_NONE : SHEET_REVEAL_ROW_MAJOR);
        if (count > 0) expect.soft(g.revealRowFrontier! * g.cols + g.revealColFrontier!).toBe(count - 1);
        expect.soft(scene.cellPopover!.valueText.includes('uncomputed')).toBe(!count);
        expect.soft(scene.activeFormula!.valueText).toBe(scene.cellPopover!.valueText);
      }
      expect.soft(at(1 / n, 'gated', 1).activeFormula!.equation).toMatch(/uncomputed/i);
      expect.soft(at(0, 'w_gate').cellPopover!.isAccumulating).toBe(false);
    });

    it('verifies 64×64 non-overlapping atlas, live cell-hover formula, progressive accumulation reveal, OBB picking round-trip, and finite geometry', () => {
      const session = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: { mode: 'ar', blockLength: 4, maxNewTokens: 4, temperature: 0 },
      });
      session.step();
      const ctx = resolveDiffusionSessionContext(session);

      // Baseline full-reveal scene
      const baseScene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'swiglu',
        selectedLayerIndex: 14,
      });

      expect(baseScene.viewMode).toBe('swiglu');
      expect(baseScene.valueAtlas?.width).toBe(DIFFUSION_SWIGLU_ATLAS_SIZE);
      expect(baseScene.valueAtlas?.height).toBe(DIFFUSION_SWIGLU_ATLAS_SIZE);
      expect(baseScene.valueAtlas?.data.length).toBe(64 * 64 * 2);
      expect(baseScene.atlasAudit?.hasOverlap).toBe(false);
      expect(baseScene.atlasAudit?.outOfBoundsIds.length).toBe(0);
      expect(validateSceneGeometryFinite(baseScene).valid).toBe(true);

      // OBB picking round-trip on `gated`, `gate_silu`, and `layer_out`
      const targets: Array<{ partId: string; row: number; col: number }> = [
        { partId: 'gated', row: 3, col: 11 },
        { partId: 'gate_silu', row: 2, col: 5 },
        { partId: 'layer_out', row: 4, col: 6 },
      ];
      for (const t of targets) {
        const box = baseScene.solidPickBoxes.find((b) => b.partId === t.partId);
        expect(box, `SwiGLU PickBox ${t.partId}`).toBeDefined();
        const ray = makeDirectRayAtBoxCell(box!, t.row, t.col);
        const hit = pickMacroBay(ray, baseScene.solidPickBoxes, baseScene.fasciaPickBoxes);
        expect(hit?.partId).toBe(t.partId);
        const identity = pickHitToDiffusionCell(hit, 'swiglu');
        expect(identity).not.toBeNull();
        expect(identity!.layerIndex).toBe(14);
        expect(identity!.tensorKey).toBe(t.partId);
        expect(identity!.row).toBe(t.row);
        expect(identity!.col).toBe(t.col);

        // Feeding picked identity into hoveredCell drives live formula + cellPopover
        const hoveredScene = buildDiffusionSpatialScene(ctx, {
          ...DEFAULT_DIFFUSION_FOCUS_STATE,
          viewMode: 'swiglu',
          selectedLayerIndex: 14,
          hoveredCell: identity,
        });
        expect(hoveredScene.activeFormula).toBeTruthy();
        expect(hoveredScene.activeFormula!.equation.length).toBeGreaterThan(0);
        expect(hoveredScene.cellPopover).not.toBeNull();
        expect(hoveredScene.cellPopover!.equation).toBe(
          hoveredScene.activeFormula!.equation,
        );
        expect(validateSceneGeometryFinite(hoveredScene).valid).toBe(true);
      }

      // Progressive accumulation reveal at swigluAccumReveal = 0.5
      const revealScene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'swiglu',
        selectedLayerIndex: 14,
        swigluAccumReveal: 0.5,
        hoveredCell: {
          viewMode: 'swiglu',
          layerIndex: 14,
          partId: 'gated',
          tensorKey: 'gated',
          qHeadIndex: null,
          kvHeadIndex: null,
          rotaryPlane: null,
          tokenIndex: 2,
          absPosition: 2,
          row: 2,
          col: 7,
          semanticTag: 'gated',
        },
      });

      const sheetCount = revealScene.sheetCount ?? 0;
      expect(sheetCount).toBeGreaterThan(0);
      expect(revealScene.sheetRevealData).toBeDefined();
      let rowMajorCount = 0;
      for (let i = 0; i < sheetCount; i++) {
        const mode = Math.round(revealScene.sheetRevealData![i * SHEET_REVEAL_FLOATS]!);
        if (mode === SHEET_REVEAL_ROW_MAJOR) rowMajorCount++;
      }
      // 5 progressive sheets: gate_pre, gate_silu, up_val, gated, swiglu_out
      expect(rowMajorCount).toBe(5);
      expect(revealScene.cellPopover?.isAccumulating).toBe(true);
      expect(validateSceneGeometryFinite(revealScene).valid).toBe(true);
    });
  });

  describe('2. 5-Tab Mask Explorer (`mask_explorer`)', () => {
    it('iterates all 5 tabs verifying 64×64 non-overlap, D24 live RG32F G-channel mask predicates, and joint_training OBB + 3-coordinate readout', () => {
      const session = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: { mode: 'ar', blockLength: 4, maxNewTokens: 4 },
      });
      session.step();
      const ctx = resolveDiffusionSessionContext(session);

      const expectedStats: Record<
        DiffusionExplorerMaskMode,
        { readonly visible: number; readonly masked: number; readonly plates: number }
      > = {
        joint_training: { visible: 45, masked: 99, plates: 1 },
        ar_causal: { visible: 15, masked: 6, plates: 2 },
        block_bidir: { visible: 32, masked: 0, plates: 1 },
        causal_commit_verify: { visible: 26, masked: 6, plates: 1 },
        vlm_quadratic_ss: { visible: 29, masked: 19, plates: 1 },
      };

      const tabs: readonly DiffusionExplorerMaskMode[] = [
        'joint_training',
        'ar_causal',
        'block_bidir',
        'causal_commit_verify',
        'vlm_quadratic_ss',
      ];

      for (const tab of tabs) {
        const scene = buildDiffusionSpatialScene(ctx, {
          ...DEFAULT_DIFFUSION_FOCUS_STATE,
          viewMode: 'mask_explorer',
          selectedMaskTab: tab,
        });

        expect(scene.viewMode).toBe('mask_explorer');
        expect(scene.valueAtlas?.width).toBe(DIFFUSION_MASK_ATLAS_SIZE);
        expect(scene.valueAtlas?.height).toBe(DIFFUSION_MASK_ATLAS_SIZE);
        expect(scene.atlasAudit?.hasOverlap, `${tab}.overlap`).toBe(false);
        expect(scene.atlasAudit?.outOfBoundsIds.length, `${tab}.oob`).toBe(0);
        expect(validateSceneGeometryFinite(scene).valid, `${tab}.finite`).toBe(true);

        // Verify every SHEET_KIND_CAUSAL_SCORES sheet binds a live RG32F slice and count G=0 vs G=1
        const sheetCount = scene.sheetCount ?? 0;
        const sheetData = scene.sheetData!;
        const atlas = scene.valueAtlas!;
        let causalScoreSheets = 0;
        let gZeroCount = 0;
        let gOneCount = 0;

        for (let i = 0; i < sheetCount; i++) {
          const base = i * SHEET_INSTANCE_FLOATS;
          const cols = Math.round(sheetData[base + 6]!);
          const rows = Math.round(sheetData[base + 7]!);
          const kind = Math.round(sheetData[base + 8]!);
          const u0 = sheetData[base + 13]!;
          const v0 = sheetData[base + 14]!;
          const uW = sheetData[base + 15]!;
          const vH = sheetData[base + 16]!;
          expect(kind).not.toBe(SHEET_KIND_CAUSAL_SOFTMAX);

          if (kind === SHEET_KIND_CAUSAL_SCORES) {
            causalScoreSheets++;
            expect(uW, `${tab}.sheet[${i}].uWidth`).toBeGreaterThan(0);
            expect(vH, `${tab}.sheet[${i}].vHeight`).toBeGreaterThan(0);

            const x0 = Math.round(u0 * atlas.width);
            const y0 = Math.round(v0 * atlas.height);
            for (let r = 0; r < rows; r++) {
              for (let c = 0; c < cols; c++) {
                const [, g] = readAtlasTexel(atlas.data, atlas.width, x0 + c, y0 + r);
                expect(g === 0.0 || g === 1.0, `${tab} G in {0,1}`).toBe(true);
                if (g === 0.0) gZeroCount++;
                else gOneCount++;
              }
            }
          }
        }

        const exp = expectedStats[tab];
        expect(causalScoreSheets, `${tab}.plates`).toBe(exp.plates);
        expect(gZeroCount, `${tab}.visibleCount`).toBe(exp.visible);
        expect(gOneCount, `${tab}.maskedCount`).toBe(exp.masked);

        if (tab === 'joint_training') {
          const mobc = scene.diagnostics?.mobcCheck as
            | { valid: boolean; minDeltaP: number | null; zeroTwinViolations: number }
            | undefined;
          expect(mobc?.valid).toBe(true);
          expect(mobc?.minDeltaP).toBeGreaterThanOrEqual(1);
          expect(mobc?.zeroTwinViolations).toBe(0);
        }

        if (tab === 'vlm_quadratic_ss') {
          expect(
            scene.provenanceBadges.some((b) =>
              b.label.includes('Quadratic SS · VLM/Paper Ref'),
            ),
          ).toBe(true);
          expect(scene.diagnostics?.isReadOnlyReference).toBe(true);
        }
      }

      // OBB cell picking on joint_training + 3-coordinate formula readout
      const jtScene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'mask_explorer',
        selectedMaskTab: 'joint_training',
      });
      const jtBox = jtScene.solidPickBoxes.find((b) => b.partId === 'mask_joint_training');
      expect(jtBox).toBeDefined();

      // Row 3 (noisy x_t, p=3, block=1) x Col 6 (clean x_0, p=0, block=0) -> M_OBC visible
      const ray = makeDirectRayAtBoxCell(jtBox!, 3, 6);
      const hit = pickMacroBay(ray, jtScene.solidPickBoxes, jtScene.fasciaPickBoxes);
      expect(hit?.partId).toBe('mask_joint_training');
      const identity = pickHitToDiffusionCell(hit, 'mask_explorer');
      expect(identity?.row).toBe(3);
      expect(identity?.col).toBe(6);

      const inspectedScene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'mask_explorer',
        selectedMaskTab: 'joint_training',
        hoveredCell: identity,
      });
      expect(inspectedScene.activeFormula?.equation).toContain('M_OBC');
      expect(inspectedScene.activeFormula?.subEquation).toContain('seq_idx=');
      expect(inspectedScene.activeFormula?.subEquation).toContain('RoPE pos');
      expect(inspectedScene.activeFormula?.subEquation).toContain('cache_pos');
      expect(inspectedScene.cellPopover).not.toBeNull();
    });
  });

  describe('3. Speculative Verify & 0..31 KV Lifecycle Strip (`spec_verify`)', () => {
    it('inspects live & historical linear_spec_lora spec_cycle records (with lazy cropped suffix KV reconstruction) and dlm(causalContext=false)', () => {
      // Advance linear_spec_lora until we have at least one spec_cycle with cropped suffix slabs
      // followed by another step so the first spec_cycle becomes historical & evicted.
      const specSession = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: {
          mode: 'linear_spec_lora',
          blockLength: 4,
          maxNewTokens: 20,
          temperature: 0.7,
          samplerBThreshold: 0.0,
        },
      });
      specSession.step(); // prefill

      let targetSpecRecId: string | null = null;
      let targetExpectedCropCount = 0;
      for (let i = 0; i < 6; i++) {
        const rec = specSession.step();
        if (rec.kind === 'spec_cycle' && rec.cropProvenance && rec.cropProvenance.croppedSuffixLen > 0) {
          if (targetSpecRecId === null) {
            targetSpecRecId = rec.recordId;
            targetExpectedCropCount = rec.cropProvenance.croppedSuffixLen;
          } else {
            // Subsequent step evicts activeCroppedSuffixSlabs on earlier records
            break;
          }
        }
      }

      // Live tip spec_cycle scene
      const liveTipRec = specSession.getActiveRecord()!;
      expect(liveTipRec.kind).toBe('spec_cycle');
      const liveScene = buildDiffusionSpatialScene(
        resolveDiffusionSessionContext(specSession, liveTipRec.recordId),
        { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'spec_verify' },
      );
      expect(liveScene.viewMode).toBe('spec_verify');
      expect(liveScene.valueAtlas?.width).toBe(DIFFUSION_SPEC_ATLAS_SIZE);
      expect(liveScene.valueAtlas?.height).toBe(DIFFUSION_SPEC_ATLAS_SIZE);
      expect(liveScene.atlasAudit?.hasOverlap).toBe(false);
      expect(liveScene.atlasAudit?.outOfBoundsIds.length).toBe(0);
      expect(liveScene.flowIndices?.length).toBeGreaterThan(0);
      expect(Number(liveScene.diagnostics?.shiftedConnectorsCount)).toBeGreaterThan(0);
      expect(Number(liveScene.diagnostics?.loraDeltaMaxAbs)).toBeGreaterThan(1e-4);
      expect(liveScene.diagnostics?.kvMaskProvenance).toBe('token_causal');
      expect(validateSceneGeometryFinite(liveScene).valid).toBe(true);

      // Historical spec_cycle with evicted activeCroppedSuffixSlabs -> lazy reconstructSpecCroppedSuffixKvs
      expect(targetSpecRecId).not.toBeNull();
      const evictedRec = specSession.getRecord(targetSpecRecId!)!;
      expect(evictedRec.activeCroppedSuffixSlabs).toBeNull();
      const historicalCtx = resolveDiffusionSessionContext(specSession, targetSpecRecId!);
      const reconstructedSlabs = historicalCtx.resolveSpecCroppedSuffixSlabs();
      expect(reconstructedSlabs.length).toBe(targetExpectedCropCount);

      const histScene = buildDiffusionSpatialScene(historicalCtx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'spec_verify',
      });
      expect(histScene.diagnostics?.croppedSuffixCount).toBe(targetExpectedCropCount);
      expect(histScene.diagnostics?.isLiveSpecRecord).toBe(true);
      expect(histScene.atlasAudit?.hasOverlap).toBe(false);
      expect(validateSceneGeometryFinite(histScene).valid).toBe(true);

      // Also test hovering a cell in `draft_lora_delta` to verify live LoRA ON vs OFF delta formula
      const deltaBox = histScene.solidPickBoxes.find((b) => b.partId === 'draft_lora_delta');
      expect(deltaBox).toBeDefined();
      const deltaRay = makeDirectRayAtBoxCell(deltaBox!, 0, 5);
      const deltaHit = pickMacroBay(deltaRay, histScene.solidPickBoxes, histScene.fasciaPickBoxes);
      expect(deltaHit?.partId).toBe('draft_lora_delta');
      const deltaCell = pickHitToDiffusionCell(deltaHit, 'spec_verify');
      const deltaHoverScene = buildDiffusionSpatialScene(historicalCtx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'spec_verify',
        hoveredCell: deltaCell,
      });
      expect(deltaHoverScene.activeFormula?.equation).toContain('LoRA_ON');
      expect(deltaHoverScene.activeFormula?.equation).toContain('LoRA_OFF');
      expect(deltaHoverScene.cellPopover).not.toBeNull();

      // Verify linear_spec (LoRA OFF) vs linear_spec_lora (LoRA ON) both produce valid 64x64 scenes
      const specNoLora = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: { mode: 'linear_spec', blockLength: 4, maxNewTokens: 8, temperature: 0 },
      });
      specNoLora.step();
      specNoLora.step();
      const noLoraScene = buildDiffusionSpatialScene(
        resolveDiffusionSessionContext(specNoLora),
        { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'spec_verify' },
      );
      expect(noLoraScene.atlasAudit?.hasOverlap).toBe(false);
      expect(noLoraScene.activeFormula?.headBadge).toBe('LoRA OFF');
      expect(validateSceneGeometryFinite(noLoraScene).valid).toBe(true);

      // DLM causalContext=false ('block_bidirectional') record
      const dlmBidirSession = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: {
          mode: 'dlm',
          causalContext: false,
          blockLength: 4,
          maxNewTokens: 8,
          temperature: 0,
        },
      });
      dlmBidirSession.step(); // prefill
      const dlmRec = dlmBidirSession.step(); // dlm block
      expect(dlmRec.kvMaskProvenance).toBe('block_bidirectional');
      const dlmScene = buildDiffusionSpatialScene(
        resolveDiffusionSessionContext(dlmBidirSession, dlmRec.recordId),
        { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'spec_verify' },
      );
      expect(dlmScene.atlasAudit?.hasOverlap).toBe(false);
      expect(dlmScene.diagnostics?.kvMaskProvenance).toBe('block_bidirectional');
      expect(dlmScene.diagnostics?.croppedSuffixCount).toBe(0);
      expect(dlmScene.warningBanner).toContain('Bidir KV');
      expect(validateSceneGeometryFinite(dlmScene).valid).toBe(true);
    });
  });

  describe('4. Bookend Cutaways (`embedding` & `output`)', () => {
    it('verifies `embedding` 64×64 atlas, special tokens 32..35 highlight, RoPE per-layer disclosure, and finite geometry', () => {
      const session = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: { mode: 'ar', blockLength: 4, maxNewTokens: 4 },
      });
      session.step();
      const ctx = resolveDiffusionSessionContext(session);
      const scene = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode: 'embedding',
      });

      expect(scene.viewMode).toBe('embedding');
      expect(scene.valueAtlas?.width).toBe(DIFFUSION_BOOKEND_ATLAS_SIZE);
      expect(scene.valueAtlas?.height).toBe(DIFFUSION_BOOKEND_ATLAS_SIZE);
      expect(scene.atlasAudit?.hasOverlap).toBe(false);
      expect(scene.atlasAudit?.outOfBoundsIds.length).toBe(0);
      expect(scene.diagnostics?.specialTokenIds).toEqual([32, 33, 34, 35]);
      expect(scene.partCatalog.special_embeddings).toBeDefined();
      expect(
        scene.landmarks.some((l) => l.id === 'embed-lm-specials' && l.label.includes('[MASK]')),
      ).toBe(true);
      expect(
        scene.provenanceBadges.some((b) => b.label.includes('Zero Learned Pos Emb')),
      ).toBe(true);
      expect(scene.activeFormula?.subEquation).toContain('YaRN RoPE');
      expect(validateSceneGeometryFinite(scene).valid).toBe(true);
    });

    it('verifies `output` 64×64 atlas, +1 vs +0 alignment contrast, un-suppressed [MASK] softmax, and Sampler A vs B threshold planes', () => {
      // Causal (+1) vs DLM Same-Pos (+0)
      const arSession = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: { mode: 'ar', blockLength: 4, maxNewTokens: 4, temperature: 0 },
      });
      arSession.step();
      const arScene = buildDiffusionSpatialScene(
        resolveDiffusionSessionContext(arSession),
        { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'output' },
      );

      expect(arScene.viewMode).toBe('output');
      expect(arScene.valueAtlas?.width).toBe(DIFFUSION_BOOKEND_ATLAS_SIZE);
      expect(arScene.valueAtlas?.height).toBe(DIFFUSION_BOOKEND_ATLAS_SIZE);
      expect(arScene.atlasAudit?.hasOverlap).toBe(false);
      expect(arScene.atlasAudit?.outOfBoundsIds.length).toBe(0);
      expect(arScene.diagnostics?.alignmentMode).toBe('causal_shifted_plus_1');
      expect(Number(arScene.diagnostics?.maskTokenLiveProb)).toBeGreaterThan(0);

      // Verify raw un-suppressed [MASK] (col 32) in the `probs` sheet slice inside the 64×64 atlas
      const [maskProbInAtlas] = readAtlasTexel(
        arScene.valueAtlas!.data,
        arScene.valueAtlas!.width,
        20 + DIFFUSION_MINI_MASK_TOKEN_ID,
        20,
      );
      expect(maskProbInAtlas).toBeGreaterThan(0);

      // Shared diffusion_head +1 vs +0 contrast + Sampler A vs B threshold planes
      expect(arScene.partCatalog.diffusion_head?.badge).toContain('(+1) & DLM (+0)');
      expect(
        arScene.landmarks.some((l) => l.label.includes('Sampler A:')),
      ).toBe(true);
      expect(
        arScene.landmarks.some((l) => l.label.includes('Sampler B:')),
      ).toBe(true);
      expect(
        arScene.landmarks.some((l) => l.id === 'out-lm-thr-planes'),
      ).toBe(true);
      expect(validateSceneGeometryFinite(arScene).valid).toBe(true);

      // DLM Same-Position (+0) alignment on bidirectional block pass (`causalContext: false`)
      const dlmSession = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: { mode: 'dlm', causalContext: false, blockLength: 4, maxNewTokens: 8, temperature: 0 },
      });
      dlmSession.step(); // prefill
      dlmSession.step(); // dlm block
      const dlmOutScene = buildDiffusionSpatialScene(
        resolveDiffusionSessionContext(dlmSession),
        { ...DEFAULT_DIFFUSION_FOCUS_STATE, viewMode: 'output' },
      );
      expect(dlmOutScene.diagnostics?.alignmentMode).toBe('diffusion_same_pos_plus_0');
      expect(dlmOutScene.provenanceBadges.some((b) => b.label.includes('(+0)'))).toBe(true);
      expect(dlmOutScene.atlasAudit?.hasOverlap).toBe(false);
      expect(validateSceneGeometryFinite(dlmOutScene).valid).toBe(true);
    });
  });

  describe('5. Unified Router & All-7-View Sweep', () => {
    it('sweeps buildDiffusionSpatialScene across ALL 7 DIFFUSION_SPATIAL_VIEW_MODES and records atlas dimensions & utilization', () => {
      const session = createDiffusionSession(model, {
        promptTokenIds: prompt,
        config: {
          mode: 'linear_spec_lora',
          blockLength: 4,
          maxNewTokens: 12,
          temperature: 0.7,
        },
      });
      session.step(); // prefill
      const specRec = session.step(); // spec_cycle
      const ctx = resolveDiffusionSessionContext(session, specRec.recordId);

      const scenes: DiffusionSpatialScene[] = [];
      for (const viewDesc of DIFFUSION_SPATIAL_VIEW_MODES) {
        const focus: DiffusionFocusState = {
          ...DEFAULT_DIFFUSION_FOCUS_STATE,
          viewMode: viewDesc.id,
          selectedLayerIndex: 7,
          selectedQHead: 4,
          selectedKvHead: 1,
          selectedRotaryPlane: 2,
          selectedMaskTab: 'joint_training',
        };
        const scene = buildDiffusionSpatialScene(ctx, focus);
        scenes.push(scene);

        expect(scene.viewMode).toBe(viewDesc.id);
        expect(validateSceneGeometryFinite(scene).valid, `${viewDesc.id}.finite`).toBe(true);
        if (scene.atlasAudit) {
          expect(scene.atlasAudit.hasOverlap, `${viewDesc.id}.overlap`).toBe(false);
          expect(scene.atlasAudit.outOfBoundsIds.length, `${viewDesc.id}.oob`).toBe(0);
          sweptAtlasStats.set(viewDesc.id, {
            width: scene.atlasAudit.width,
            height: scene.atlasAudit.height,
            utilizationPct: scene.atlasAudit.utilizationPct,
          });
        } else {
          sweptAtlasStats.set(viewDesc.id, null);
        }
      }

      expect(scenes.length).toBe(7);
      expect(sweptAtlasStats.size).toBe(7);
    });
  });
});

describe('projection and atlas identity', () => {
  const m = createDefaultDiffusionModel();
  function build(s:ReturnType<typeof createDiffusionSession>, viewMode:typeof DEFAULT_DIFFUSION_FOCUS_STATE.viewMode='spec_verify') {
    return buildDiffusionSpatialScene(resolveDiffusionSessionContext(s),{...DEFAULT_DIFFUSION_FOCUS_STATE,viewMode});
  }
  it('projects without consuming seed 101; terminal replay is not a prediction', () => {
    const s=createDiffusionSession(m,{config:{mode:'linear_spec',samplingSeed:101,temperature:1,maxNewTokens:2}});
    const root=s.step();
    const preview=build(s);
    expect(preview.diagnostics?.kvSeqLen).toBe(8);
    expect(preview.landmarks.find(l=>l.id==='spec-lm-kv-strip')!.label).toMatch(/8\/32 live.*projected/i);
    expect(s.getActiveRecord()).toBe(root);
    const next=s.step();
    expect(preview.diagnostics?.draftIds).toEqual([...next.specMeta!.draftedBlockTokens]);
    expect(preview.diagnostics?.verifyIds).toEqual([...next.specMeta!.verifyArTokens]);
    expect(build(s).diagnostics?.isLiveSpecRecord).toBe(true);
    s.reset(undefined,{mode:'ar',maxNewTokens:1});
    s.step();
    expect(build(s).diagnostics?.hasPreviewCycle).toBe(false);
  });
  it('tracks only executed draft passes; pins zero-based current KV at both views', () => {
    const s=createDiffusionSession(m,{bounds:{kvCapacity:9},config:{mode:'linear_spec_lora'}});
    s.step();s.step();
    expect(resolveDiffusionSessionContext(s).loraActiveOnDraft).toBe(false);
    const t=createDiffusionSession(m,{config:{maxNewTokens:64}});
    for(let i=8;i<=32;i++) {
      t.step();
      if(![8,16,17,32].includes(i)) continue;
      for(const view of ['macro','spec_verify'] as const) {
        const ticks=build(t,view).kvDepthTicks.map(t=>t.token);
        expect(ticks).toContain(i-1);
        expect(ticks).toContain(16);
        expect([...new Set(ticks)].sort((a,b)=>a-b)).toEqual(ticks);
      }
    }
  });
  it('distinguishes equal record IDs, reset and each warm/cold V10 pair', () => {
    const s=createDiffusionSession(m);
    for (const view of ['gqa_rope','swiglu','embedding','output','spec_verify'] as const) {
      function run(id:number) {
        if(view==='embedding'||view==='output') {
          s.reset(undefined,{mode:'dlm',causalContext:id===0,temperature:0,blockLength:4});
          s.step();s.step();
        } else if(view==='spec_verify'){
          s.reset(undefined,{mode:'linear_spec',blockLength:8,samplerBThreshold:.99,maxDraftPassesPerCycle:id?8:1});
          s.step();
        } else {
          s.reset(undefined,{mode:'ar',temperature:0,blockLength:4,samplingSeed:91});
          s.step();s.updateConfig({mode:'linear_spec',temperature:.9,samplingSeed:101+id});s.step();
        }
        const warm=build(s,view);
        expect(build(s,view).atlasKey).toBe(warm.atlasKey);
        return warm;
      }
      const a=run(0),b=run(1),cold=run(0);
      expect(a.atlasKey,view).not.toBe(b.atlasKey);
      expect(a.valueAtlas!.data.some((v,i)=>v!==b.valueAtlas!.data[i]),view).toBe(true);
      expect(a.valueAtlas!.data.every((v,i)=>v===cold.valueAtlas!.data[i]),view).toBe(true);
    }
  });
});

describe('pass-accurate inspection', () => {
  const m=createDefaultDiffusionModel();
  for(const [viewMode,n] of [['gqa_rope',41],['embedding',3],['output',5],['swiglu',11],['spec_verify',3],['mask_explorer',9]] as const) {
    it('decodes physical corners and interior of every '+viewMode+' sheet', () => {
      const s=createDiffusionSession(m,{config:{mode:'linear_spec_lora'}});
      s.step();s.step();
      const ctx=resolveDiffusionSessionContext(s);
      const t=ctx.resolveLayerTrace(0), a=t.attention, w=m.layers[0], cp=ctx.record.primaryPassCheckpoint;
      const raw:Record<string,Float32Array>={
        input_x:cp.residualCheckpoints[0],rmsnorm_u:t.inputNorm, q_pre:a.qPre,q_rot:a.qRot,q_scaled:a.qScaled,
        k_pre:a.kPre,k_rot:a.kRot,k_full:a.kFull,v_full:a.vFull,attn_concat:a.attnConcat,
        w_q:w.selfAttn.qProj,w_k:w.selfAttn.kProj,w_v:w.selfAttn.vProj,w_o:w.selfAttn.oProj,
        o_proj_base:a.oProjBase,lora_a:w.lora.loraA,lora_b:w.lora.loraB,attn_out:a.output,post_attn_resid:t.postAttentionResidual,
        norm2:t.postAttentionNorm,w_gate:w.mlp.gateProj,w_up:w.mlp.upProj,w_down:w.mlp.downProj,
        gate_pre:t.swiglu.gatePre,gate_silu:t.swiglu.gateSilu,up_val:t.swiglu.upVal,gated:t.swiglu.gated,
        swiglu_out:t.swiglu.output,layer_out:t.output, final_norm:cp.finalNorm,logits:cp.logits,probs:cp.probs,
        diffusion_head:m.diffusionHead,embed_tokens:m.embedTokens,active_embeddings:cp.residualCheckpoints[0],
        special_embeddings:m.embedTokens.subarray(32*8),
      };
      const tabs:DiffusionExplorerMaskMode[]=viewMode==='mask_explorer'
        ? ['joint_training','ar_causal','block_bidir','causal_commit_verify','vlm_quadratic_ss'] : ['joint_training'];
      let checks=0;
      for(const selectedMaskTab of tabs) {
        const focus={...DEFAULT_DIFFUSION_FOCUS_STATE,viewMode,selectedMaskTab,selectedQHead:31,selectedKvHead:7};
        const scene=buildDiffusionSpatialScene(ctx,focus);
        expect(scene.atlasAudit?.hasOverlap).toBe(false);
        expect(scene.atlasAudit?.outOfBoundsIds).toEqual([]);
        for(const b of scene.solidPickBoxes) {
          if (!b.frame || !b.gridRows || !b.gridCols) continue;
          if (viewMode==='mask_explorer' && !b.tensorKey?.startsWith('coord_')) continue;
          checks++;
          const id=b.tensorKey==='scores'||b.tensorKey==='softmax'?b.tensorKey+'_g'+b.groupIndex:b.tensorKey;
          const region=scene.atlasAudit!.regions.find(v=>v.id===id||v.id===b.partId)!;
          expect(region,b.tensorKey).toBeDefined();
          expect(scene.partCatalog[b.partId!],b.tensorKey).toBeDefined();
          for (const [r,c] of [[0,0],[b.gridRows-1,b.gridCols-1],[Math.min(2,b.gridRows-1),Math.min(b.gridCols>120?122:7,b.gridCols-1)]]) {
            const hit=pickMacroBay(makeDirectRayAtBoxCell(b,r,c),[b],[]);
            const cell=pickHitToDiffusionCell(hit,viewMode)!;
            if(id==='q_pre') {
              expect(cell.qHeadIndex).toBe(Math.floor(c/8));
              expect(cell.kvHeadIndex).toBe(Math.floor(c/32));
              expect(cell.rotaryPlane).toBe(c%4);
            }
            if(id?.startsWith('w_')) expect(cell.absPosition).toBeNull();
            const picked=buildDiffusionSpatialScene(ctx,{...focus,hoveredCell:cell});
            const [v,g]=readAtlasTexel(scene.valueAtlas!.data,scene.valueAtlas!.width,region.x0+c,region.y0+r);
            const key=b.tensorKey+' '+r+','+c;
            if (id && raw[id]) {
              const transposed = ['w_q','w_k','w_v','w_gate','w_up','w_down'].includes(id);
              expect(v,key).toBe(raw[id][transposed ? c*b.gridRows+r : r*b.gridCols+c]);
            }
            if (b.tensorKey==='scores'||b.tensorKey==='softmax') {
              const idx=(b.headIndex!*a.seqLen+r)*a.kvLen+c;
              expect(g,key).toBe(Number(!Number.isFinite(a.scores[idx])));
              if (!g) expect(v,key).toBe((b.tensorKey==='scores'?a.scores:a.probs)[idx]);
            }
            if(g===1)expect(picked.activeFormula?.isMasked,key).toBe(true);
            else expect(picked.activeFormula?.value,key).toBeCloseTo(v,6);
            expect(picked.cellPopover,key).toBeTruthy();
            const expected=localToWorldOnFrame(b.frame,(c+.5)/b.gridCols-.5,.5,(r+.5)/b.gridRows-.5);
            for(const axis of [0,2])expect(picked.cellPopover!.world[axis],key).toBeCloseTo(expected[axis],5);
          }
        }
      }
      expect(checks).toBe(n);
    },30000);
  }

  for(const len of [17,24,32]) it('shows final query page while keeping full K at '+len, () => {
    const s=createDiffusionSession(m,{promptTokenIds:Array.from({length:len},(_,i)=>i%8)});
    const rec=s.step(),ctx=resolveDiffusionSessionContext(s);
    const trace=ctx.resolveLayerTrace(0);
    for(const [viewMode,key,source,width] of [
      ['gqa_rope','q_pre',trace.attention.qPre,256],['swiglu','gate_pre',trace.swiglu.gatePre,24],
      ['embedding','active_embeddings',rec.primaryPassCheckpoint.residualCheckpoints[0],8],
      ['output','logits',rec.primaryPassCheckpoint.logits,36],
    ] as const) {
      const focus={...DEFAULT_DIFFUSION_FOCUS_STATE,viewMode,selectedLayerIndex:0,selectedTokenRow:len-1};
      const scene=buildDiffusionSpatialScene(ctx,focus);
      expect(scene.atlasKey).not.toBe(buildDiffusionSpatialScene(ctx,{...focus,selectedTokenRow:0}).atlasKey);
      expect(scene.atlasAudit?.hasOverlap).toBe(false);
      expect(scene.atlasAudit?.outOfBoundsIds).toEqual([]);
      if(viewMode==='gqa_rope') expect(scene.solidPickBoxes.find(b=>b.tensorKey==='k_full')!.gridRows).toBe(len);
      const b=scene.solidPickBoxes.find(b=>b.tensorKey===key)!;
      expect(b.gridRows).toBe(len-16);
      const cell=pickHitToDiffusionCell(pickMacroBay(makeDirectRayAtBoxCell(b,len-17,1),[b],[]),viewMode)!;
      expect(cell.absPosition).toBe(len-1);
      const clicked=buildDiffusionSpatialScene(ctx,{...focus,pinnedCell:cell});
      expect(clicked.activeFormula!.value).toBeCloseTo(source[(len-1)*width+1],6);
    }
  });

  it('updates scene highlights, formula, and subtitle across operation steps in embedding, output, and spec_verify (#47)', () => {
    const s = createDiffusionSession(m, { config: { mode: 'linear_spec_lora', blockLength: 4, maxNewTokens: 8, temperature: 0 } });
    s.step();
    s.step();
    const ctx = resolveDiffusionSessionContext(s);

    for (const viewMode of ['embedding', 'output', 'spec_verify'] as const) {
      const first = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode,
        activeStepperStep: 0,
      });
      const stepCount = first.stepperSteps?.length ?? 0;
      expect(stepCount, `${viewMode} stepperSteps`).toBeGreaterThanOrEqual(3);

      const last = buildDiffusionSpatialScene(ctx, {
        ...DEFAULT_DIFFUSION_FOCUS_STATE,
        viewMode,
        activeStepperStep: stepCount - 1,
      });

      // Scene geometry/emphasis must visibly differ between first and last step
      if (first.glass && last.glass) {
        const opacitiesDiff = first.glass.slabs.some((sl, idx) => sl.opacity !== last.glass!.slabs[idx]?.opacity);
        expect(opacitiesDiff, `${viewMode} glass slab opacities must change with stepper`).toBe(true);
      } else {
        const sheetsDiff = first.sheetData!.some((v, idx) => v !== last.sheetData![idx]);
        expect(sheetsDiff, `${viewMode} sheet highlights must change with stepper`).toBe(true);
      }
      expect(last.subtitle, `${viewMode} subtitle must reflect active step`).not.toBe(first.subtitle);
      expect(last.activeFormula?.tensorLabel, `${viewMode} activeFormula tensorLabel must reflect active step`).not.toBe(
        first.activeFormula?.tensorLabel,
      );
      expect(last.activeFormula?.equation, `${viewMode} activeFormula equation must reflect active step`).not.toBe(
        first.activeFormula?.equation,
      );
      expect(validateSceneGeometryFinite(first).valid).toBe(true);
      expect(validateSceneGeometryFinite(last).valid).toBe(true);
    }
  });
});

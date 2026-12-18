/**
 * 40-Layer Backbone Macro Spatial Scene (`src/diffusion/scene/macroScene.ts`)
 *
 * Single physical 40-layer homogeneous dense Ministral-3 decoder spine
 * (`Layers 01..40` descending along `-Y`, paired [RoPE GQA | SwiGLU] glass).
 * Slabs show the current pass's per-channel RMS across token rows, with a
 * common scale per branch. LoRA shows adapter weights, even when detached.
 * The untied embedding and output head bracket the stack. A 32-slot KV rail
 * distinguishes causal and block-bidirectional records. The detachable
 * `o_proj` rail bridges all 40 layers only during `linear_spec_lora` drafts.
 *
 * Pure headless TypeScript — zero DOM, WebGL execution, `Math.random()`,
 * or `src/twotower/` / `src/math/gqaSim` / `src/math/moeSim` imports.
 */

import type { AABB } from '../../render/camera';
import { GLASS, type GlassSlab } from '../../render/glassPasses';
import { LINE_STYLE_BF16_GOLD, LINE_STYLE_GUIDE } from '../../render/linePacking';
import type { PickBox } from '../../render/pick';
import {
  RIBBON_COLOR_AMBER,
  RIBBON_COLOR_CYAN,
  RIBBON_COLOR_EMERALD,
  RIBBON_COLOR_PERIWINKLE,
  RIBBON_KIND_ARROW_NEG_Y,
  RIBBON_KIND_ARROW_POS_X,
  RIBBON_KIND_ARROW_POS_Z,
  RIBBON_KIND_BOX,
  type DimensionCaliper,
  type KvDepthTickAnchor,
  type LandmarkAnchor,
} from '../../render/primitives';
import { createRg32fAtlas } from '../../scene/atlasPacker';
import type { CutawayPartInfo } from '../../scene/cutaways';
import type { DiffusionPassCheckpointData } from '../types';
import {
  DIFFUSION_EPISTEMIC_NOTE,
  DIFFUSION_LORA_RAIL_BADGE,
  DIFFUSION_PROJECTION_REVERSAL_BADGE,
  LineBufferBuilder,
  RibbonBufferBuilder,
  auditAtlasRegions,
} from './provenance';
import type {
  DiffusionFocusState,
  DiffusionProvenanceBadge,
  DiffusionResolvedSessionContext,
  DiffusionSpatialScene,
} from './types';

// ============================================================================
// MACRO GEOMETRY CONSTANTS (40-Layer Homogeneous Dense Spine)
// ============================================================================

const NUM_LAYERS = 40;
const LAYER_PITCH_Y = 0.47;
const DECADE_GAP_Y = 0.24;

const SWIGLU_X = 2.70;
const GQA_X = -SWIGLU_X;
const SUBBLOCK_EX = 4.84;
const SUBBLOCK_EY = 0.325;
const SUBBLOCK_EZ = 1.72;
const FACE_XY = [[1, 0, 0], [0, 0, 1]] as const;
const BOOKEND_EX = 2 * SWIGLU_X + SUBBLOCK_EX;
const BOOKEND_EY = 0.42;
const BOOKEND_EZ = 2.36;

const RESIDUAL_RAIL_X = 5.88;
const LORA_RAIL_BRIDGED_X = -6.04;
const LORA_RAIL_DETACHED_X = -7.73;
const LORA_RAIL_EX = 0.64;
const LORA_RAIL_EZ = 1.02;

const KV_RAIL_X = GQA_X;
const KV_START_Z = 1.68;
const KV_SLOT_PITCH_Z = 0.31;
const KV_SLOT_DEPTH_Z = 0.22;
const KV_SLAB_EX = 2.53;
const KV_SLAB_EY = 0.25;

function rms(values: Float32Array): number {
  let ss = 0;
  for (const value of values) ss += value * value;
  return Math.sqrt(ss / Math.max(1, values.length));
}

// Keep only compact measurements for the lifetime of each immutable checkpoint.
// Reconstructing directly lets the other layers' full transient traces be released.
const measurements = new WeakMap<DiffusionPassCheckpointData, ReturnType<typeof measureLayers>>();

function measureLayers(ctx: DiffusionResolvedSessionContext) {
  const d = ctx.model.config.hiddenSize;
  const atlas = createRg32fAtlas(2 * d + 1, NUM_LAYERS);
  const gqa: number[] = [], mlp: number[] = [], adapter: number[] = [];
  let gqaPeak = 0, mlpPeak = 0;
  function packChannels(x: number, layer: number, values: Float32Array) {
    let peak = 0;
    for (let c = 0; c < d; c++) {
      let ss = 0;
      for (let i = c; i < values.length; i += d) ss += values[i] ** 2;
      const value = Math.sqrt(ss * d / values.length);
      atlas.setTexel(x + c, layer, value);
      peak = Math.max(peak, value);
    }
    return peak;
  }
  for (let l = 0; l < NUM_LAYERS; l++) {
    const { attention, swiglu } = ctx.session.reconstructLayerTrace(ctx.record.recordId, l);
    gqa.push(rms(attention.output));
    mlp.push(rms(swiglu.output));
    gqaPeak = Math.max(gqaPeak, packChannels(0, l, attention.output));
    mlpPeak = Math.max(mlpPeak, packChannels(d, l, swiglu.output));
    const b = rms(ctx.model.layers[l].lora.loraB);
    adapter.push(b);
    atlas.setTexel(2 * d, l, b);
  }
  const normalized = (values: number[]) => {
    const peak = Math.max(...values, 1e-8);
    return values.map(value => value / peak);
  };
  return {
    atlas, gqa, mlp, gqaSignal: normalized(gqa), mlpSignal: normalized(mlp),
    gqaScale: 1 / Math.max(1e-8, gqaPeak), mlpScale: 1 / Math.max(1e-8, mlpPeak),
    adapterSignal: normalized(adapter), adapterScale: 1 / Math.max(1e-8, ...adapter),
  };
}

function layerCenterY(layerIndex0: number): number {
  const decadesCompleted = Math.floor(layerIndex0 / 10);
  return -layerIndex0 * LAYER_PITCH_Y - decadesCompleted * DECADE_GAP_Y;
}

function formatLayerPartId(layerIndex0: number): string {
  return `layer-${String(layerIndex0 + 1).padStart(2, '0')}`;
}

function clampLayer(layerIndex0: number): number {
  return Math.max(0, Math.min(NUM_LAYERS - 1, Math.trunc(layerIndex0)));
}

// ============================================================================
// MAIN BUILDER
// ============================================================================

export function buildDiffusionMacroScene(
  ctx: DiffusionResolvedSessionContext,
  focus: DiffusionFocusState,
): DiffusionSpatialScene {
  const cfg = ctx.model.config;
  const selectedLayer = clampLayer(focus.selectedLayerIndex);
  const selectedPartId = focus.selectedPartId;
  const hoveredPartId = focus.hoveredPartId;
  const loraBridged = ctx.loraActiveOnDraft;
  const kvSeqLen = ctx.kvSnapshot.seqLen;
  const kvCapacity = ctx.kvSnapshot.capacity;
  const kvProvenance = ctx.kvSnapshot.kvMaskProvenance;

  const slabs: GlassSlab[] = [];
  const checkpoint = ctx.record.primaryPassCheckpoint;
  let signals = measurements.get(checkpoint);
  if (!signals) {
    signals = measureLayers(ctx);
    measurements.set(checkpoint, signals);
  }
  const { atlas } = signals;
  const d = cfg.hiddenSize;
  const bookendSignal = (values: Float32Array) => {
    const level = rms(values);
    return level / (level + 0.5);
  };
  const lines = new LineBufferBuilder();
  const ribbons = new RibbonBufferBuilder();
  const solidPickBoxes: PickBox[] = [];
  const fasciaPickBoxes: PickBox[] = [];
  const landmarks: LandmarkAnchor[] = [];
  const kvDepthTicks: KvDepthTickAnchor[] = [];
  const calipers: DimensionCaliper[] = [];
  const partCatalog: Record<string, CutawayPartInfo> = {};

  const topLayerY = layerCenterY(0);
  const bottomLayerY = layerCenterY(NUM_LAYERS - 1);
  const embedY = topLayerY + 1.13;
  const finalNormY = bottomLayerY - 0.75;
  const diffHeadY = bottomLayerY - 1.42;
  const floorY = diffHeadY - BOOKEND_EY / 2;

  // --------------------------------------------------------------------------
  // 1. TOP BOOKEND: `encoder.embed_tokens [V=36, d=8]`
  // --------------------------------------------------------------------------
  const embedActive =
    selectedPartId === 'embed_tokens' || hoveredPartId === 'embed_tokens';
  slabs.push({
    center: [0, embedY, 0], extent: [BOOKEND_EX, BOOKEND_EY, BOOKEND_EZ],
    tint: embedActive ? GLASS.amber : GLASS.violet,
    signal: bookendSignal(checkpoint.residualCheckpoints[0]), opacity: embedActive ? 0.97 : 0.74,
  });
  solidPickBoxes.push({
    bayId: 0,
    partId: 'embed_tokens',
    semanticTag: 'embed_tokens',
    min: [-BOOKEND_EX / 2, embedY - BOOKEND_EY / 2, -BOOKEND_EZ / 2],
    max: [BOOKEND_EX / 2, embedY + BOOKEND_EY / 2, BOOKEND_EZ / 2],
  });
  landmarks.push({
    id: 'lm-embed-tokens',
    label: 'encoder.embed_tokens [36, 8]',
    sublabel: 'Untied V=36 (32 [MASK], 33 <|im_end|>, 34 <s>, 35 </think>)',
    world: [BOOKEND_EX / 2, embedY, 0],
    bayId: 0,
    partId: 'embed_tokens',
    align: 'left',
    tier: 'primary',
  });
  partCatalog['embed_tokens'] = {
    id: 'embed_tokens',
    title: 'encoder.embed_tokens',
    badge: 'Untied V=36 · d=8',
    summary:
      'Untied token embedding lookup table. Positional information is injected per layer via YaRN RoPE inside attention (no learned positional embeddings).',
    specs: [
      `Mini shape: [${cfg.vocabSize}, ${cfg.hiddenSize}] (${cfg.vocabSize * cfg.hiddenSize} floats)`,
      'Prod 14B shape: [131,072, 5,120] (671,088,640 params · 1.25 GiB BF16)',
      'Special IDs: [MASK]=32, <|im_end|>=33, <s>=34, </think>=35',
    ],
  };

  // Residual drop from embed_tokens into Layer 01
  ribbons.push({
    cx: 0,
    cy: (embedY - BOOKEND_EY / 2 + (topLayerY + SUBBLOCK_EY * 0.5)) * 0.5,
    cz: 0,
    ex: 0.42,
    ey: Math.max(0.4, embedY - BOOKEND_EY / 2 - (topLayerY + SUBBLOCK_EY * 0.5) - 0.14),
    ez: 0.28,
    kind: RIBBON_KIND_ARROW_NEG_Y,
    colorId: RIBBON_COLOR_EMERALD,
    alpha: 0.46,
  });

  // --------------------------------------------------------------------------
  // 2. SINGLE PHYSICAL 40-LAYER SPINE (`Layers 01..40`, paired [RoPE GQA | SwiGLU])
  // --------------------------------------------------------------------------
  const height = (level: number) => SUBBLOCK_EY * (0.73 + level * 0.27);
  for (let l = 0; l < NUM_LAYERS; l++) {
    const y = layerCenterY(l);
    const bayId = l + 1;
    const partId = formatLayerPartId(l);
    const isFocusedLayer =
      l === selectedLayer ||
      selectedPartId === partId ||
      hoveredPartId === partId;

    const left = signals.gqaSignal[l], right = signals.mlpSignal[l];
    slabs.push({
      center: [GQA_X, y, 0], extent: [SUBBLOCK_EX, SUBBLOCK_EZ, height(left)], axes: FACE_XY,
      signal: left, tint: isFocusedLayer ? GLASS.amber : GLASS.sapphire,
      opacity: isFocusedLayer ? 0.98 : 0.87,
      texRect: atlas.makeRect(0, l, d, 1), valueScale: signals.gqaScale,
    }, {
      center: [SWIGLU_X, y, 0], extent: [SUBBLOCK_EX, SUBBLOCK_EZ, height(right)], axes: FACE_XY,
      signal: right, tint: isFocusedLayer ? GLASS.amber : GLASS.teal,
      opacity: isFocusedLayer ? 0.98 : 0.87,
      texRect: atlas.makeRect(d, l, d, 1), valueScale: signals.mlpScale,
    });

    // Intra-layer coupler ribbon: RoPE GQA -> SwiGLU
    ribbons.push({
      cx: 0,
      cy: y,
      cz: 0,
      ex: 2 * SWIGLU_X - SUBBLOCK_EX,
      ey: 0.13,
      ez: 0.24,
      kind: RIBBON_KIND_ARROW_POS_X,
      colorId: RIBBON_COLOR_PERIWINKLE,
      alpha: isFocusedLayer ? 0.68 : 0.32,
    });

    // Residual highway tap into +X spine
    ribbons.push({
      cx: (SWIGLU_X + SUBBLOCK_EX * 0.5 + RESIDUAL_RAIL_X) * 0.5,
      cy: y,
      cz: 0,
      ex: RESIDUAL_RAIL_X - (SWIGLU_X + SUBBLOCK_EX * 0.5),
      ey: 0.12,
      ez: 0.16,
      kind: RIBBON_KIND_BOX,
      colorId: RIBBON_COLOR_EMERALD,
      alpha: isFocusedLayer ? 0.62 : 0.24,
    });

    // Inter-layer downward spine arrow
    if (l < NUM_LAYERS - 1) {
      const nextY = layerCenterY(l + 1);
      const midY = (y - SUBBLOCK_EY * 0.5 + (nextY + SUBBLOCK_EY * 0.5)) * 0.5;
      const gap = Math.max(0.18, y - SUBBLOCK_EY * 0.5 - (nextY + SUBBLOCK_EY * 0.5));
      ribbons.push({
        cx: RESIDUAL_RAIL_X,
        cy: midY,
        cz: 0,
        ex: 0.10,
        ey: gap * 0.88,
        ez: 0.22,
        kind: RIBBON_KIND_ARROW_NEG_Y,
        colorId: RIBBON_COLOR_EMERALD,
        alpha: 0.34,
      });
    }

    // Clickable PickBox covering the paired [RoPE GQA | SwiGLU] layer block
    solidPickBoxes.push({
      bayId,
      partId,
      semanticTag: 'layer_block',
      min: [GQA_X - SUBBLOCK_EX * 0.5, y - SUBBLOCK_EY * 0.5, -SUBBLOCK_EZ * 0.5],
      max: [SWIGLU_X + SUBBLOCK_EX * 0.5, y + SUBBLOCK_EY * 0.5, SUBBLOCK_EZ * 0.5],
    });

    // Decade & selected landmarks
    if (l === 0 || l === 9 || l === 19 || l === 29 || l === 39 || l === selectedLayer) {
      landmarks.push({
        id: `lm-${partId}`,
        label: `Layer ${String(bayId).padStart(2, '0')} · [RoPE GQA | SwiGLU]`,
        sublabel:
          l === selectedLayer
            ? `Active focus · ${ctx.modeAtRecord} · ${kvProvenance}`
            : '32Q/8KV YaRN RoPE + Dense SwiGLU (d=8→24→8)',
        world: [RESIDUAL_RAIL_X + 0.55, y, 0],
        bayId,
        partId,
        tone: l === selectedLayer ? 'gold' : 'default',
        align: 'left',
        tier: l === 0 || l === 39 || l === selectedLayer ? 'primary' : 'detail',
      });
    }

    partCatalog[partId] = {
      id: partId,
      title: `Layer ${String(bayId).padStart(2, '0')} / 40 (Homogeneous Dense)`,
      badge: loraBridged ? 'GQA + SwiGLU · LoRA Draft ON' : 'GQA + SwiGLU · Backbone Only',
      summary:
        'Single physical Ministral-3 decoder layer reused across AR, Block-Diffusion, and Linear Speculation via attention mask switching (zero duplicated towers).',
      specs: [
        'Attn: Pre-RMSNorm -> 32Q/8KV (4:1) GQA + Dyadic YaRN RoPE + Llama-4 Q-scale',
        DIFFUSION_PROJECTION_REVERSAL_BADGE,
        `Output RMS across tokens and channels · GQA ${signals.gqa[l].toFixed(4)} · SwiGLU ${signals.mlp[l].toFixed(4)}`,
        'MLP: Post-Attn RMSNorm -> Dense SwiGLU (mini 8→24→8 · prod 5120→16384→5120)',
        loraBridged
          ? 'o_proj LoRA: BRIDGED (+4.0·B(A·a) on draft pass; OFF on causal verify)'
          : 'o_proj LoRA: DETACHED (pure backbone W_O·a)',
      ],
    };
  }

  // Continuous vertical residual spine beam on +X
  const spineTopY = embedY - BOOKEND_EY / 2;
  const spineBotY = finalNormY + 0.10;
  ribbons.push({
    cx: RESIDUAL_RAIL_X,
    cy: (spineTopY + spineBotY) * 0.5,
    cz: 0,
    ex: 0.093,
    ey: Math.abs(spineTopY - spineBotY),
    ez: 0.20,
    kind: RIBBON_KIND_BOX,
    colorId: RIBBON_COLOR_EMERALD,
    alpha: 0.30,
  });

  // --------------------------------------------------------------------------
  // 3. BOTTOM BOOKEND: `encoder.norm` + `diffusion_head [36, 8]`
  // --------------------------------------------------------------------------
  const headActive =
    selectedPartId === 'diffusion_head' || hoveredPartId === 'diffusion_head';

  slabs.push({
    center: [0, finalNormY, 0], extent: [BOOKEND_EX * 0.92, 0.20, BOOKEND_EZ * 0.94],
    tint: headActive ? GLASS.amber : GLASS.ice, signal: bookendSignal(checkpoint.finalNorm),
  }, {
    center: [0, diffHeadY, 0], extent: [BOOKEND_EX, BOOKEND_EY, BOOKEND_EZ],
    tint: headActive ? GLASS.amber : GLASS.violet, signal: bookendSignal(checkpoint.logits),
    opacity: headActive ? 0.98 : 0.82,
  });

  // Flow arrows Layer 40 -> encoder.norm -> diffusion_head
  ribbons.push({
    cx: 0,
    cy: (bottomLayerY - SUBBLOCK_EY * 0.5 + (finalNormY + 0.10)) * 0.5,
    cz: 0,
    ex: 0.40,
    ey: Math.max(0.3, bottomLayerY - SUBBLOCK_EY * 0.5 - (finalNormY + 0.10) - 0.10),
    ez: 0.26,
    kind: RIBBON_KIND_ARROW_NEG_Y,
    colorId: RIBBON_COLOR_EMERALD,
    alpha: 0.44,
  });
  ribbons.push({
    cx: 0,
    cy: (finalNormY - 0.10 + (diffHeadY + BOOKEND_EY / 2)) * 0.5,
    cz: 0,
    ex: 0.40,
    ey: Math.max(0.3, finalNormY - 0.10 - (diffHeadY + BOOKEND_EY / 2) - 0.10),
    ez: 0.26,
    kind: RIBBON_KIND_ARROW_NEG_Y,
    colorId: RIBBON_COLOR_PERIWINKLE,
    alpha: 0.48,
  });

  solidPickBoxes.push({
    bayId: 41,
    partId: 'diffusion_head',
    semanticTag: 'diffusion_head',
    min: [-BOOKEND_EX / 2, floorY, -BOOKEND_EZ / 2],
    max: [BOOKEND_EX / 2, finalNormY + 0.10, BOOKEND_EZ / 2],
  });
  landmarks.push({
    id: 'lm-diffusion-head',
    label: 'encoder.norm + diffusion_head [36, 8]',
    sublabel: 'Shared untied output head · causal (+1) & diffusion (+0)',
    world: [BOOKEND_EX / 2, diffHeadY, 0],
    bayId: 41,
    partId: 'diffusion_head',
    align: 'left',
    tier: 'primary',
  });
  partCatalog['diffusion_head'] = {
    id: 'diffusion_head',
    title: 'encoder.norm + diffusion_head',
    badge: 'Untied V=36 · Raw Logits',
    summary:
      'Final Ministral-3 RMSNorm followed by a single untied diffusion_head [36, 8] used for AR next-token (+1), Block-Diffusion same-position (+0), and Speculative Verify logits. [MASK] logits are never suppressed.',
    specs: [
      `Final norm: [${cfg.hiddenSize}] (eps=${cfg.rmsNormEps})`,
      `Mini head: [${cfg.vocabSize}, ${cfg.hiddenSize}]`,
      'Prod 14B head: [131,072, 5,120] (671,088,640 params · 1.25 GiB BF16)',
    ],
  };

  // --------------------------------------------------------------------------
  // 4. 0..(kvCapacity-1) KV CACHE RAIL ALONG `+Z`
  // --------------------------------------------------------------------------
  const kvRailY = layerCenterY(selectedLayer);
  const kvActive = selectedPartId === 'kv_rail' || hoveredPartId === 'kv_rail';
  const kvPitchZ = kvCapacity > 32 ? (32 * KV_SLOT_PITCH_Z) / kvCapacity : KV_SLOT_PITCH_Z;
  const kvDepthZ = kvCapacity > 32 ? kvPitchZ * (KV_SLOT_DEPTH_Z / KV_SLOT_PITCH_Z) : KV_SLOT_DEPTH_Z;
  const slotCenterZ = (pos0: number) => KV_START_Z + pos0 * kvPitchZ + kvDepthZ * 0.5;

  // Vertical collector bus on front of GQA stack showing all 40 layers write/read KV
  ribbons.push({
    cx: KV_RAIL_X,
    cy: (topLayerY + bottomLayerY) * 0.5,
    cz: SUBBLOCK_EZ * 0.5 + 0.22,
    ex: 0.10,
    ey: Math.abs(topLayerY - bottomLayerY) + SUBBLOCK_EY,
    ez: 0.14,
    kind: RIBBON_KIND_BOX,
    colorId: kvProvenance === 'token_causal' ? RIBBON_COLOR_EMERALD : RIBBON_COLOR_CYAN,
    alpha: 0.26,
  });

  // Outward arrow from selected layer GQA to KV rail
  ribbons.push({
    cx: KV_RAIL_X,
    cy: kvRailY,
    cz: (SUBBLOCK_EZ * 0.5 + KV_START_Z) * 0.5,
    ex: 0.42,
    ey: 0.24,
    ez: KV_START_Z - SUBBLOCK_EZ * 0.5 - 0.08,
    kind: RIBBON_KIND_ARROW_POS_Z,
    colorId: kvProvenance === 'token_causal' ? RIBBON_COLOR_EMERALD : RIBBON_COLOR_CYAN,
    alpha: 0.58,
  });

  // Render committed slabs 0..kvSeqLen-1 and empty ghost ticks kvSeqLen..kvCapacity-1
  for (let pos = 0; pos < kvCapacity; pos++) {
    const cz = slotCenterZ(pos);
    const z0 = cz - kvDepthZ * 0.5;
    const z1 = cz + kvDepthZ * 0.5;

    if (pos < kvSeqLen) {
      const slab = ctx.kvSnapshot.slabs[pos];
      const isCausalSlab = slab.maskProvenance === 'token_causal';
      const isLlama4Extended = pos >= cfg.rope.originalMaxPositionEmbeddings;

      const offset = selectedLayer * cfg.kvProjOutDim;
      const end = offset + cfg.kvProjOutDim;
      const level = Math.hypot(rms(slab.k.subarray(offset, end)), rms(slab.v.subarray(offset, end)));
      slabs.push({
        center: [KV_RAIL_X, kvRailY, cz], extent: [KV_SLAB_EX, KV_SLAB_EY, kvDepthZ],
        signal: level / (level + 0.35), opacity: kvActive ? 1 : 0.79,
        tint: kvActive || isLlama4Extended ? GLASS.amber : isCausalSlab ? GLASS.teal : GLASS.cyan,
      });
    } else {
      // Ghost capacity slot outline
      lines.addBoxFrameXZ(
        KV_RAIL_X - KV_SLAB_EX * 0.5,
        z0,
        KV_RAIL_X + KV_SLAB_EX * 0.5,
        z1,
        kvRailY - KV_SLAB_EY * 0.5,
        0.8,
        LINE_STYLE_GUIDE,
        0.34,
      );
      lines.addSegment(
        KV_RAIL_X - KV_SLAB_EX * 0.5,
        kvRailY - KV_SLAB_EY * 0.5,
        cz,
        KV_RAIL_X - KV_SLAB_EX * 0.5,
        kvRailY + KV_SLAB_EY * 0.25,
        cz,
        0.75,
        LINE_STYLE_GUIDE,
        0.28,
      );
    }
  }

  // Full 0..(kvCapacity-1) rail perimeter guide & Llama-4 pos=16 threshold line
  const kvMaxZ = slotCenterZ(kvCapacity - 1) + kvDepthZ * 0.5;
  lines.addDashedFrameXZ(
    KV_RAIL_X - KV_SLAB_EX * 0.5 - 0.12,
    KV_START_Z - 0.10,
    KV_RAIL_X + KV_SLAB_EX * 0.5 + 0.12,
    kvMaxZ + 0.10,
    kvRailY - KV_SLAB_EY * 0.5 - 0.04,
    LINE_STYLE_GUIDE,
    0.45,
  );
  if (cfg.rope.originalMaxPositionEmbeddings < kvCapacity) {
    const l4Z =
      slotCenterZ(cfg.rope.originalMaxPositionEmbeddings) - kvPitchZ * 0.5;
    lines.addSegment(
      KV_RAIL_X - KV_SLAB_EX * 0.5 - 0.35,
      kvRailY - KV_SLAB_EY * 0.5,
      l4Z,
      KV_RAIL_X + KV_SLAB_EX * 0.5 + 0.35,
      kvRailY - KV_SLAB_EY * 0.5,
      l4Z,
      1.35,
      LINE_STYLE_BF16_GOLD,
      0.85,
    );
  }

  const tickSet = new Set([0, 7, 15, 16, 23, 31, 32, 47, kvCapacity - 1, kvSeqLen - 1]);
  for (const tok of [...tickSet].filter(t => t >= 0 && t < kvCapacity).sort((a,b) => a-b)) {
    kvDepthTicks.push({
      token: tok,
      world: [KV_RAIL_X + KV_SLAB_EX * 0.5 + 0.32, kvRailY, slotCenterZ(tok)],
    });
  }

  solidPickBoxes.push({
    bayId: 42,
    partId: 'kv_rail',
    semanticTag: 'kv_rail',
    min: [
      KV_RAIL_X - KV_SLAB_EX * 0.5,
      kvRailY - KV_SLAB_EY * 0.5,
      KV_START_Z - 0.08,
    ],
    max: [
      KV_RAIL_X + KV_SLAB_EX * 0.5,
      kvRailY + KV_SLAB_EY * 0.5,
      kvMaxZ + 0.08,
    ],
  });
  landmarks.push({
    id: 'lm-kv-rail',
    label: `KV Cache Rail (${kvSeqLen}/${kvCapacity})`,
    sublabel:
      kvProvenance === 'token_causal'
        ? 'token_causal · 40L × 8KV × dHead=8 (20 KiB/tok)'
        : 'block_bidirectional · 40L × 8KV × dHead=8 (20 KiB/tok)',
    world: [KV_RAIL_X, kvRailY + KV_SLAB_EY * 0.5 + 0.45, slotCenterZ(Math.min(kvCapacity - 1, Math.max(0, kvSeqLen - 1)))],
    bayId: 42,
    partId: 'kv_rail',
    tone: kvProvenance === 'token_causal' ? 'default' : 'cyan',
    align: 'bottom',
    tier: 'primary',
  });
  partCatalog['kv_rail'] = {
    id: 'kv_rail',
    title: `0..${kvCapacity - 1} Persistent KV Cache Rail`,
    badge: `${kvSeqLen}/${kvCapacity} slots · ${kvProvenance}`,
    summary:
      'Immutable per-position shared KV slab pool across all 40 layers (8 KV heads × 8 headDim × K/V = 20.00 KiB/tok). Active slabs distinguish token_causal vs block_bidirectional provenance; pos >= 16 triggers live Llama-4 query temperature scaling.',
    specs: [
      `Committed slabs: ${kvSeqLen} / ${kvCapacity} (${(kvSeqLen * 20).toFixed(0)} KiB)`,
      `KV provenance: ${kvProvenance}`,
      'Llama-4 threshold: pos 0..15 -> ×1.000 · pos 16..31 -> ×1.0693',
    ],
  };

  // --------------------------------------------------------------------------
  // 5. ONE DETACHABLE `o_proj` LoRA RAIL (Bridged ONLY on `linear_spec_lora` draft)
  // --------------------------------------------------------------------------
  const loraX = loraBridged ? LORA_RAIL_BRIDGED_X : LORA_RAIL_DETACHED_X;
  const loraSpanY = topLayerY + SUBBLOCK_EY / 2 - floorY;
  const loraMidY = floorY + loraSpanY / 2;
  const loraActive = selectedPartId === 'lora_rail' || hoveredPartId === 'lora_rail';

  slabs.push({
    center: [loraX, loraMidY, 0], extent: [LORA_RAIL_EX, LORA_RAIL_EZ, loraSpanY],
    axes: FACE_XY,
    tint: loraActive || loraBridged ? GLASS.amber : GLASS.slate,
    opacity: loraActive || loraBridged ? 0.95 : 0.48, signal: signals.adapterSignal[selectedLayer],
    texRect: atlas.makeRect(d * 2, 0, 1, NUM_LAYERS), valueScale: signals.adapterScale,
  });

  const gqaLeftEdgeX = GQA_X - SUBBLOCK_EX * 0.5;
  const loraRightEdgeX = loraX + LORA_RAIL_EX * 0.5;

  if (loraBridged) {
    // Glowing amber bridge ribbons onto ALL 40 layers' o_proj nodes
    const bridgeCx = (loraRightEdgeX + gqaLeftEdgeX) * 0.5;
    const bridgeEx = Math.max(0.25, gqaLeftEdgeX - loraRightEdgeX - 0.08);
    for (let l = 0; l < NUM_LAYERS; l++) {
      const y = layerCenterY(l);
      ribbons.push({
        cx: bridgeCx,
        cy: y,
        cz: 0,
        ex: bridgeEx,
        ey: 0.13,
        ez: 0.26,
        kind: RIBBON_KIND_ARROW_POS_X,
        colorId: RIBBON_COLOR_AMBER,
        alpha: l === selectedLayer ? 0.88 : 0.64,
      });
    }
  } else {
    // Physically detached: subtle retraction guide ticks at decade layers (zero active bridges)
    for (const l of [0, 10, 20, 30, 39]) {
      const y = layerCenterY(l);
      lines.addSegment(
        loraRightEdgeX + 0.15,
        y,
        0,
        gqaLeftEdgeX - 0.35,
        y,
        0,
        0.85,
        LINE_STYLE_GUIDE,
        0.30,
      );
    }
  }

  solidPickBoxes.push({
    bayId: 43,
    partId: 'lora_rail',
    semanticTag: 'lora_rail',
    min: [
      loraX - LORA_RAIL_EX * 0.5,
      loraMidY - loraSpanY * 0.5,
      -LORA_RAIL_EZ * 0.5,
    ],
    max: [
      loraX + LORA_RAIL_EX * 0.5,
      loraMidY + loraSpanY * 0.5,
      LORA_RAIL_EZ * 0.5,
    ],
  });
  landmarks.push({
    id: 'lm-lora-rail',
    label: loraBridged ? 'o_proj LoRA: BRIDGED (draft only)' : 'o_proj LoRA: DETACHED',
    sublabel: DIFFUSION_LORA_RAIL_BADGE,
    world: [loraX - LORA_RAIL_EX * 0.5 - 0.45, topLayerY - 2.0, 0],
    bayId: 43,
    partId: 'lora_rail',
    tone: loraBridged ? 'gold' : 'muted',
    align: 'right',
    tier: 'primary',
  });
  partCatalog['lora_rail'] = {
    id: 'lora_rail',
    title: loraBridged ? 'o_proj LoRA Rail: BRIDGED' : 'o_proj LoRA Rail: DETACHED',
    badge: DIFFUSION_LORA_RAIL_BADGE,
    summary: loraBridged
      ? 'Draft-only o_proj LoRA rail is actively bridged onto all 40 layers (+4.0·B(A·a)) during linear_spec_lora draft passes, and strictly detached (0 ULP invariance) on causal verify.'
      : 'o_proj LoRA: DETACHED — retracted outward along -X. Pure backbone weights run with 0 ULP LoRA-OFF invariance across AR, DLM, linear_spec, and verify passes.',
    specs: [
      `Status: ${loraBridged ? 'BRIDGED onto all 40 layers (draft pass)' : 'DETACHED (retracted along -X)'}`,
      `Mini adapter: 80 tensors (40 × lora_A [4,256] + lora_B [8,4], r=${cfg.loraRank}, α=${cfg.loraAlpha}, scale=${cfg.loraScale.toFixed(1)})`,
      'Prod 14B adapter: +0.35% params (47,185,920 F32 params, r=128, α=512, scale=4.0)',
    ],
  };

  // Projection-width reversal caliper along Layer 01
  calipers.push({
    id: 'cal-macro-reversal',
    aWorld: [GQA_X - SUBBLOCK_EX * 0.5, topLayerY + 0.55, 0],
    bWorld: [SWIGLU_X + SUBBLOCK_EX * 0.5, topLayerY + 0.55, 0],
    label: DIFFUSION_PROJECTION_REVERSAL_BADGE,
    partIds: ['layer-01'],
  });

  // --------------------------------------------------------------------------
  // 6. PACK BUFFERS, PROVENANCE BADGES & FIT BOUNDS
  // --------------------------------------------------------------------------
  const packedLines = lines.pack();
  const packedRibbons = ribbons.pack();

  const provenanceBadges: DiffusionProvenanceBadge[] = [
    ...ctx.provenanceBadges,
    { label: DIFFUSION_PROJECTION_REVERSAL_BADGE, tone: 'muted' },
    {
      label: DIFFUSION_LORA_RAIL_BADGE,
      tone: loraBridged ? 'lora' : 'muted',
    },
  ];

  const fitBounds: AABB = {
    min: [LORA_RAIL_DETACHED_X - 0.65, floorY - 0.65, -BOOKEND_EZ / 2],
    max: [RESIDUAL_RAIL_X + 0.55, embedY + 0.45, kvMaxZ + 0.1],
  };

  return {
    viewMode: 'macro',
    title: '40-Layer Homogeneous Dense Backbone',
    subtitle: `Single 40L Ministral-3 spine · KV ${kvSeqLen}/${kvCapacity} (${kvProvenance}) · LoRA ${loraBridged ? 'BRIDGED (draft)' : 'DETACHED'}`,
    layerIndex: selectedLayer,
    glass: {
      slabs,
      floor: {
        y: floorY, radius: 38, spacing: 1,
        contacts: [[0, 0, BOOKEND_EX, BOOKEND_EZ], [loraX, 0, LORA_RAIL_EX, LORA_RAIL_EZ]],
      },
    },
    valueAtlas: { width: atlas.width, height: atlas.height, data: atlas.data },
    atlasKey: `macro|${ctx.model.combinedFingerprint}|${ctx.record.recordId}|${ctx.kvSnapshot.snapshotDigest}`,
    atlasAudit: auditAtlasRegions(atlas.width, atlas.height, [
      { id: 'gqa_rms', x0: 0, y0: 0, cols: d, rows: NUM_LAYERS, mode: 1, isMaskOrScore: false },
      { id: 'swiglu_rms', x0: d, y0: 0, cols: d, rows: NUM_LAYERS, mode: 1, isMaskOrScore: false },
      { id: 'lora_b_rms', x0: d * 2, y0: 0, cols: 1, rows: NUM_LAYERS, mode: 1, isMaskOrScore: false },
    ]),
    solidData: new Float32Array(0),
    solidCount: 0,
    lineData: packedLines.data,
    lineCount: packedLines.count,
    ribbonData: packedRibbons.data,
    ribbonCount: packedRibbons.count,
    fitBounds,
    defaultCameraAzimuthDeg: 21,
    defaultCameraElevationDeg: 15,
    landmarks: Object.freeze(landmarks),
    kvDepthTicks: Object.freeze(kvDepthTicks),
    calipers: Object.freeze(calipers),
    solidPickBoxes: Object.freeze(solidPickBoxes),
    fasciaPickBoxes: Object.freeze(fasciaPickBoxes),
    partCatalog: Object.freeze(partCatalog),
    provenanceBadges: Object.freeze(provenanceBadges),
    epistemicNote: DIFFUSION_EPISTEMIC_NOTE,
    warningBanner: ctx.warningBanner,
    diagnostics: Object.freeze({
      layerCount: NUM_LAYERS,
      loraBridged,
      kvSeqLen,
      kvCapacity,
      loraRailX: loraX,
      kvMaskProvenance: kvProvenance,
    }),
  };
}

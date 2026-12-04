/**
 * Isolated 4-Act / 16-Beat Guided Tour Script & Free-Explore Restore Controller
 * (`src/tt209m/story/guidedTour.ts`).
 *
 * Strictly zero DOM, zero WebGL, zero Node built-ins.
 */

import { cloneCameraPose } from '../../render/camera';
import type {
  Tt209mFreeExploreRestoreSnapshot,
  Tt209mGuidedTourController,
  Tt209mTourAct,
  Tt209mTourBeat,
  Tt209mTourRuntimeState,
} from './types';

export const TT209M_TOUR_ACTS: readonly Tt209mTourAct[] = Object.freeze([
  { id: 'act1', number: 1, title: 'Act I · Dual-Tower Anatomy & Splicing' },
  { id: 'act2', number: 2, title: 'Act II · Bridges, DCT-II & D4' },
  { id: 'act3', number: 3, title: 'Act III · Repair, MBE & Rollback' },
  { id: 'act4', number: 4, title: 'Act IV · Samplers, WSD & T1 Audits' },
]);

export const TT209M_TOUR_BEATS: readonly Tt209mTourBeat[] = Object.freeze([
  {
    index: 0,
    id: 'beat-01-macro-overview',
    actId: 'act1',
    title: '2×24L Dual-Tower Comparator (4 Core + 2 Bonus)',
    narration:
      'Every arm pairs a frozen 24-layer Royer-209M Tower A context encoder with a trained 24-layer Tower B block denoiser across 500M tokens.',
    badge: 'T1',
    viewId: 'macro',
    activeArmId: 'arm1_rope',
    statePatch: { selectedLayer: 15, divergenceRef: 'vsTowerA', showBonusArms: true },
    openDrawerTab: null,
  },
  {
    index: 1,
    id: 'beat-02-arm1-rope-sink',
    actId: 'act1',
    title: 'Arm 1 RoPE Spliced NIAH: 11.54% Chunk-Start Hijack',
    narration:
      'Under 4×240 chunk splicing, Arm 1 (Softmax + RoPE + Pre-RoPE reindexing) hits 11.54% mean chunk-start sink mass with 1.14% needle attention.',
    badge: 'T4',
    viewId: 'splicing',
    activeArmId: 'arm1_rope',
    compareArmId: 'arm3_dilution',
    statePatch: { niahCondition: 'spliced_4x240', showE1bCompanion: false },
    openDrawerTab: null,
  },
  {
    index: 2,
    id: 'beat-03-arm3-26x-suppression',
    actId: 'act1',
    title: 'Arm 3 Dilution + D4 Cuts Chunk-Start Sinks 26×',
    narration:
      'Arm 3 (Dilution Tower A + D4 + Option 2C) drops chunk-start sink hijack to 0.44% (26× lower than Arm 1) while more than doubling needle attention to 2.59%.',
    badge: 'T4',
    viewId: 'splicing',
    activeArmId: 'arm3_dilution',
    compareArmId: 'arm1_rope',
    statePatch: { niahCondition: 'spliced_4x240', showE1bCompanion: false },
    openDrawerTab: null,
  },
  {
    index: 3,
    id: 'beat-04-option2c-2x2-factorization',
    actId: 'act1',
    title: 'Bonus Arm 2 + Option 2C Completes the 2×2 Factorization',
    narration:
      'Comparing arm2_nope_option2c against arm2_nope shows Option 2C alone cuts half the NoPE splicing penalty independently of Dilution.',
    badge: 'T4',
    viewId: 'splicing',
    activeArmId: 'arm2_nope_option2c',
    compareArmId: 'arm2_nope',
    statePatch: { niahCondition: 'spliced_4x240', showE1bCompanion: true },
    openDrawerTab: null,
  },
  {
    index: 4,
    id: 'beat-05-e1b-4x256-caseb-sinks',
    actId: 'act1',
    title: 'Newly Measured Case B 4×256 Cross-Attention Sinks',
    narration:
      'Shadow-observer hooks fill Stage D’s missing E1b sink cells on Case B (1.04% contig / 0.89% spliced tok0; 0.87% chunk-start sum) while holding 3.78% NIAH needle mass.',
    badge: 'T4',
    viewId: 'splicing',
    activeArmId: 'case_b',
    compareArmId: 'arm1_rope',
    statePatch: { niahCondition: 'spliced_4x240', showE1bCompanion: true },
    openDrawerTab: null,
  },
  {
    index: 5,
    id: 'beat-06-caseb-bridge-svd',
    actId: 'act2',
    title: 'Case B Rank-256 Bridge Uses Near-Full Capacity',
    narration:
      'Layer-15 thin-QR SVD reveals effective ranks of 222.3/256 (M_k) and 224.4/256 (M_v), yet the cross-head projection still creates a splicing NLL bottleneck.',
    badge: 'T4',
    viewId: 'bridge_dct',
    activeArmId: 'case_b',
    statePatch: { bridgeSubmode: 'bridge', selectedLayer: 15 },
    openDrawerTab: null,
  },
  {
    index: 6,
    id: 'beat-07-caseb-ln2-drift',
    actId: 'act2',
    title: 'Case B ln_2 Drifts 2.9× More to Absorb Split-Softmax',
    narration:
      'Measured against its own softmax_rope Tower B init, Case B drifts less in attn.v (13.4% vs 19.1%) while ln_2 drifts 2.9× more (6.67% vs 2.32%).',
    badge: 'T4',
    viewId: 'macro',
    activeArmId: 'case_b',
    statePatch: { divergenceRef: 'vsTowerBInit', selectedLayer: 15 },
    openDrawerTab: null,
  },
  {
    index: 7,
    id: 'beat-08-dct-and-d4',
    actId: 'act2',
    title: 'Orthonormal DCT-II Slots (cond=1.0) & Active D4 (0% Dead)',
    narration:
      'Arm 3 learns depth-graded D4 suppression across all 24×12 heads (beta mean 1.253, tau mean 0.0338, 0.0% dead heads) atop cond=1.0 DCT-II slot residuals.',
    badge: 'T4',
    viewId: 'bridge_dct',
    activeArmId: 'arm3_dilution',
    statePatch: { bridgeSubmode: 'dct_d4', selectedLayer: 15 },
    openDrawerTab: null,
  },
  {
    index: 8,
    id: 'beat-09-e3a-reversal',
    actId: 'act3',
    title: 'E3a Bidirectional Reversal & T=16 Unmasking Trajectory',
    narration:
      'Bidirectional Tower B outperforms causal Tower A on suffix-forced reversal across all arms (+18.25 pp on Arm 3; +25.00 pp on Arm 1).',
    badge: 'T4',
    viewId: 'repair',
    activeArmId: 'arm3_dilution',
    statePatch: { e3aItemIdx: 0, e3aStep: 8 },
    openDrawerTab: null,
  },
  {
    index: 9,
    id: 'beat-10-e3b-mini-crb',
    actId: 'act3',
    title: 'E3b Mini-CRB: 92% AUROC Corruption Detection & Repair',
    narration:
      'Pass 1 spots the corrupted slot via argmin p_B(z_i|z) (0.9195 AUROC, 70.5% Hit@1 on Arm 3) and Pass 2 remasks to repair it.',
    badge: 'T4',
    viewId: 'repair',
    activeArmId: 'arm3_dilution',
    statePatch: { e3aItemIdx: 1, e3aStep: 15 },
    openDrawerTab: null,
  },
  {
    index: 10,
    id: 'beat-11-mbe-slot-collision',
    actId: 'act3',
    title: 'K=2 MBE 2B Collision: -75 to -89 pp Without Right-Slot Guard',
    narration:
      'Tiling 16/17-slot DCT-II embeddings across 2B=32 tokens creates exact cos=1.000 left/right slot collisions, causing -75.00 to -89.00 pp boundary regressions.',
    badge: 'T4',
    viewId: 'mbe_rollback',
    activeArmId: 'arm3_dilution',
    statePatch: { mbePolicy: 'tiled', mbeRollbackMode: 'exact', mbeLiveSimMode: false },
    openDrawerTab: null,
  },
  {
    index: 11,
    id: 'beat-12-mbe-33slot-rescue',
    actId: 'act3',
    title: '33-Slot DCT-II & zero_right_slot Rescue + >2.09M× Rollback',
    narration:
      'arm3_b32_mbe (+19.00 pp Stage D, 0.00 pp trace regressions) and Case B zero_right_slot eliminate the collision while prev_block_delta_c rollback holds 7.629395e-6 vs 15.972 naive.',
    badge: 'T4',
    viewId: 'mbe_rollback',
    activeArmId: 'arm3_b32_mbe',
    statePatch: { mbePolicy: 'zero_right_slot', mbeRollbackMode: 'exact', mbeLiveSimMode: false },
    openDrawerTab: null,
  },
  {
    index: 12,
    id: 'beat-13-samplers-canary-edlm',
    actId: 'act4',
    title: '256-Tok Samplers: S2D2 Min-H Canary vs EDLM k=8',
    narration:
      'On 256-token FineWeb-Edu generation, S2D2 reject_only trips the min H < 4.0 repetition canary (3.396 bits) while EDLM k=8 preserves diversity (4.321 bits, 2.5× lower GenPPL).',
    badge: 'T4',
    viewId: 'samplers',
    activeArmId: 'arm3_dilution',
    statePatch: { samplerKind: 'edlm_k8', samplerBlockIdx: 0 },
    openDrawerTab: null,
  },
  {
    index: 13,
    id: 'beat-14-exploratory-wsd',
    actId: 'act4',
    title: 'EXPLORATORY Arm 1 WSD 1B–3B Scaling Scout',
    narration:
      'Tag-isolated EXPLORATORY continuation (500M to 3.00B tokens, 38,147 reconciled steps) cuts E1b NLL from 4.02 to 3.63 and boosts E3a iterative accuracy 3.3×.',
    badge: 'EXPLORATORY',
    viewId: 'scoreboard',
    activeArmId: 'arm1_rope',
    statePatch: {},
    openDrawerTab: null,
  },
  {
    index: 14,
    id: 'beat-15-t1-audits',
    actId: 'act4',
    title: 'T1 0 B-Diff Safetensors & Zero-Weight-Redistribution Proof',
    narration:
      'All 9 checkpoints reconcile with 0 B header/payload diff; only 14,815 diagnostic scalars (0.000781% of 1.896B params) are exported with zero weight matrices.',
    badge: 'T1',
    viewId: 'scoreboard',
    activeArmId: 'arm3_dilution',
    statePatch: {},
    openDrawerTab: null,
  },
  {
    index: 15,
    id: 'beat-16-gate0-and-mini-sim',
    actId: 'act4',
    title: 'Gate 0 (0.0 Logit Parity) & T3 Miniature Live Workbench',
    narration:
      'All 6 arms pass bit-exact Gate 0 (max|Δlogit| == 0.0). Open the T3 Mini Sim tab in the Research Drawer to test live miniature 4-arm forward, MBE rollback, and samplers.',
    badge: 'T3',
    viewId: 'macro',
    activeArmId: 'arm3_dilution',
    statePatch: { selectedLayer: 15 },
    openDrawerTab: 'sim',
  },
]);

export function createTt209mGuidedTour(): Tt209mGuidedTourController {
  let active = false;
  let currentIndex = 0;
  let restoreSnapshot: Tt209mFreeExploreRestoreSnapshot | null = null;

  const snapshotState = (): Tt209mTourRuntimeState => ({
    active,
    currentIndex,
    totalBeats: TT209M_TOUR_BEATS.length,
    currentBeat: TT209M_TOUR_BEATS[currentIndex]!,
  });

  return {
    start(snapshot) {
      restoreSnapshot = {
        sessionState: { ...snapshot.sessionState },
        drawerOpen: snapshot.drawerOpen,
        drawerTab: snapshot.drawerTab,
        cameraPose: snapshot.cameraPose ? cloneCameraPose(snapshot.cameraPose) : null,
      };
      active = true;
      currentIndex = 0;
      return snapshotState();
    },
    exit() {
      active = false;
      const snap = restoreSnapshot;
      restoreSnapshot = null;
      return snap;
    },
    next() {
      if (!active) return snapshotState();
      currentIndex = (currentIndex + 1) % TT209M_TOUR_BEATS.length;
      return snapshotState();
    },
    prev() {
      if (!active) return snapshotState();
      currentIndex = (currentIndex - 1 + TT209M_TOUR_BEATS.length) % TT209M_TOUR_BEATS.length;
      return snapshotState();
    },
    goTo(index) {
      if (!active) return snapshotState();
      currentIndex = Math.max(0, Math.min(TT209M_TOUR_BEATS.length - 1, Math.round(index)));
      return snapshotState();
    },
    getState: snapshotState,
    getBeats: () => TT209M_TOUR_BEATS,
  };
}

/**
 * Milestone UNI6 — Slice 6C Headless Contract & Guardrail Test Suite
 * (`tests/uni-app-contracts.test.ts`)
 *
 * Exhaustively verifies in headless Node (no DOM/WebGL required):
 *   1. `pixelCanvas.ts`: `renderRgbDescriptorToRgba` for `16×16` & `16×8` CHW inputs,
 *      `U18` `paddingLockMask` hatching diff on `harbor_panorama_16x8`, and `<LOC_0..16>`
 *      `groundingBoxes` pixel-accurate border drawing.
 *   2. `a11yHelpers.ts`: `handleUniTablistKeydown`, `syncRovingTabindex`,
 *      `shouldDeferGlobalShortcut`, `createUniFocusTrap`, `isUniReducedMotionPreferred`.
 *   3. `spatialOverlay.ts`: `UNI_MAX_OVERLAY_CELL_NUM_NODES === 64`,
 *      `computeOverlayCellNumBudget` strict `<= 64` cap enforcement, and zero per-frame
 *      `createElement` / `createElementNS` inside `UniSpatialOverlay.update`.
 *   4. `timelineDock.ts`: `buildUniTimelineDockState` across all 4 dock tasks, `D5`
 *      prefill telemetry, and `taskChoiceToSessionTaskMode` / `sessionTaskModeToDockChoice`.
 *   5. `spatialApp.ts`: `createIdleRafScheduler` (idle rest `rafActive === false`, zero
 *      continuous spin, continuous reasons & disposal) and `createAtlasUploadTracker`
 *      (`null` / identical `atlasKey` dedup = `0` redundant uploads).
 *   6. Static isolation guardrails: scans ALL `.ts` files under `src/uni/` (stripping
 *      comments) and asserts `0` imports of `src/ui/controls.ts` (`ui/controls`),
 *      `src/twotower/`, or `src/diffusion/`, and `0` `Math.random(` calls!
 */

import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import {
  createUniFocusTrap,
  handleUniTablistKeydown,
  isUniReducedMotionPreferred,
  shouldDeferGlobalShortcut,
  syncRovingTabindex,
  type UniFocusableTabLike,
} from '../src/uni/app/a11yHelpers';
import { createUniPixelCanvasPanel, renderRgbDescriptorToRgba } from '../src/uni/app/pixelCanvas';
import {
  createAtlasUploadTracker,
  createIdleRafScheduler,
  createUniBallTreeStagePlayer,
  createUniSpatialApp,
  createUniTimelinePlaybackController,
  resolveRefinementGridCellFromPick,
} from '../src/uni/app/spatialApp';
import { LOOP_END_DWELL_MS } from '../src/shared/playback';
import {
  computeOverlayCellNumBudget,
  UNI_MAX_OVERLAY_CELL_NUM_NODES,
} from '../src/uni/app/spatialOverlay';
import {
  buildUniTimelineDockState,
  computeBranchOptionsSignature,
  createUniTimelineDock,
  sessionTaskModeToDockChoice,
  taskChoiceToSessionTaskMode,
  UNI_DOCK_TASK_CHOICES,
} from '../src/uni/app/timelineDock';
import type { UniDockTaskChoice } from '../src/uni/app/types';
import { computeSourcePaddingVqMask } from '../src/uni/codec';
import { createDefaultUniRuntimeBundle } from '../src/uni/imageSampler';
import type { UniRgbPreviewDescriptor } from '../src/uni/scene/types';
import { UniSession } from '../src/uni/session';
import { createUniScenePreset, padToSquareAndResize } from '../src/uni/vision';

const SHARED_BUNDLE = createDefaultUniRuntimeBundle();

function makeMockTab(): UniFocusableTabLike & {
  attrs: Record<string, string>;
  focused: number;
} {
  const attrs: Record<string, string> = {};
  const tab = {
    tabIndex: -1,
    attrs,
    focused: 0,
    setAttribute(k: string, v: string) {
      attrs[k] = v;
    },
    focus() {
      tab.focused += 1;
    },
  };
  return tab;
}

function stripTsComments(source: string): string {
  // Remove block comments and single-line comments while preserving newlines
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:\\])\/\/.*$/gm, '$1');
}

function collectTsFilesRecursive(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      out.push(...collectTsFilesRecursive(full));
    } else if (entry.endsWith('.ts')) {
      out.push(full);
    }
  }
  return out;
}

// ============================================================================
// 1. `pixelCanvas.ts` CONTRACTS
// ============================================================================

describe('pixelCanvas.ts contracts (D4, U18 hatching & U27 grounding boxes)', () => {
  it('renders 16x16 and 16x8 CHW descriptors to exact nearest-neighbor RGBA dimensions & byte values', () => {
    const cat = createUniScenePreset('sunlit_cat_16x16');
    const desc16x16: UniRgbPreviewDescriptor = {
      id: 'cat_src',
      kind: 'source',
      label: 'Sunlit Cat',
      caption: '16x16 native RGB',
      width: cat.width,
      height: cat.height,
      rgbChw: cat.data,
      honestyBadge: 'Miniature 16×16 Mechanics Sim',
    };

    const buf16 = renderRgbDescriptorToRgba(desc16x16, { scale: 4 });
    expect(buf16.width).toBe(64);
    expect(buf16.height).toBe(64);
    expect(buf16.rgba.length).toBe(64 * 64 * 4);
    expect(buf16.hatchedPixelCount).toBe(0);
    expect(buf16.boxBorderPixelCount).toBe(0);

    // Check pixel (0, 0) repeated across 4x4 nearest-neighbor block matches CHW plane bytes
    const expR = Math.round(Math.max(0, Math.min(1, cat.data[0]!)) * 255);
    const expG = Math.round(Math.max(0, Math.min(1, cat.data[256]!)) * 255);
    const expB = Math.round(Math.max(0, Math.min(1, cat.data[512]!)) * 255);
    for (let dy = 0; dy < 4; dy++) {
      for (let dx = 0; dx < 4; dx++) {
        const off = (dy * 64 + dx) * 4;
        expect(buf16.rgba[off]).toBe(expR);
        expect(buf16.rgba[off + 1]).toBe(expG);
        expect(buf16.rgba[off + 2]).toBe(expB);
        expect(buf16.rgba[off + 3]).toBe(255);
      }
    }

    const pano = createUniScenePreset('harbor_panorama_16x8');
    const desc16x8: UniRgbPreviewDescriptor = {
      id: 'pano_src',
      kind: 'source',
      label: 'Harbor Panorama',
      caption: '16x8 native RGB',
      width: pano.width,
      height: pano.height,
      rgbChw: pano.data,
      honestyBadge: 'Miniature 16×16 Mechanics Sim',
    };

    const buf8 = renderRgbDescriptorToRgba(desc16x8, { scale: 6 });
    expect(buf8.width).toBe(96);
    expect(buf8.height).toBe(48);
    expect(buf8.rgba.length).toBe(96 * 48 * 4);
    expect(buf8.hatchedPixelCount).toBe(0);
  });

  it('draws U18 paddingLockMask hatching on harbor_panorama_16x8 locked cells and 0 when disabled', () => {
    const pano = createUniScenePreset('harbor_panorama_16x8');
    const letterboxed = padToSquareAndResize(pano, 16);
    const lockMask = computeSourcePaddingVqMask(letterboxed.info, 4);
    expect(lockMask.lockedCellCount).toBe(8);

    const desc: UniRgbPreviewDescriptor = {
      id: 'pano_letterbox',
      kind: 'letterboxed',
      label: 'Letterboxed Panorama',
      caption: '16x8 -> 16x16 with U18 lock',
      width: letterboxed.image.width,
      height: letterboxed.image.height,
      rgbChw: letterboxed.image.data,
      paddingLockMask: lockMask,
      honestyBadge: 'Miniature 16×16 Mechanics Sim',
    };

    const withLock = renderRgbDescriptorToRgba(desc, { scale: 8, showPaddingLock: true });
    const withoutLock = renderRgbDescriptorToRgba(desc, { scale: 8, showPaddingLock: false });

    expect(withLock.hatchedPixelCount).toBeGreaterThan(0);
    expect(withoutLock.hatchedPixelCount).toBe(0);

    // Top row (y in 0..31) is locked -> pixels must differ; middle rows (y in 32..95) are unlocked -> identical
    let lockedDiffPixels = 0;
    let unlockedDiffPixels = 0;
    for (let y = 0; y < withLock.height; y++) {
      for (let x = 0; x < withLock.width; x++) {
        const off = (y * withLock.width + x) * 4;
        const differs =
          withLock.rgba[off] !== withoutLock.rgba[off] ||
          withLock.rgba[off + 1] !== withoutLock.rgba[off + 1] ||
          withLock.rgba[off + 2] !== withoutLock.rgba[off + 2];
        if (differs) {
          if (y < 32 || y >= 96) lockedDiffPixels += 1;
          else unlockedDiffPixels += 1;
        }
      }
    }
    expect(lockedDiffPixels).toBeGreaterThan(0);
    expect(unlockedDiffPixels).toBe(0);
  });

  it('draws pixel-accurate <LOC_0..16> groundingBoxes borders when enabled and 0 when disabled', () => {
    const cat = createUniScenePreset('sunlit_cat_16x16');
    const desc: UniRgbPreviewDescriptor = {
      id: 'cat_grounding',
      kind: 'grounding',
      label: 'Grounded Cat',
      caption: '16x16 with <LOC> box',
      width: 16,
      height: 16,
      rgbChw: cat.data,
      groundingBoxes: [
        {
          tag: 'cat',
          locTokenIds: [45, 46, 55, 56],
          locTokenStrings: ['<LOC_2>', '<LOC_3>', '<LOC_12>', '<LOC_13>'],
          normalizedBins: [2, 3, 12, 13],
          pixelBox: [2, 3, 12, 13],
          rawTop1Ids: [45, 46, 55, 56],
          guardIntervenedCount: 0,
        },
      ],
      honestyBadge: 'Miniature 16×16 Mechanics Sim',
    };

    const scale = 8;
    const drawn = renderRgbDescriptorToRgba(desc, { scale, showGroundingBoxes: true });
    const hidden = renderRgbDescriptorToRgba(desc, { scale, showGroundingBoxes: false });

    expect(drawn.boxBorderPixelCount).toBeGreaterThan(0);
    expect(hidden.boxBorderPixelCount).toBe(0);

    // Top-left corner of box [2*8=16, 3*8=24] must be emerald-500 [16, 185, 129]
    const cornerOffset = (24 * drawn.width + 16) * 4;
    expect(drawn.rgba[cornerOffset]).toBe(16);
    expect(drawn.rgba[cornerOffset + 1]).toBe(185);
    expect(drawn.rgba[cornerOffset + 2]).toBe(129);
    expect(drawn.rgba[cornerOffset + 3]).toBe(255);

    // Interior center pixel [7*8=56, 8*8=64] must remain untouched
    const interiorOffset = (64 * drawn.width + 56) * 4;
    expect(drawn.rgba[interiorOffset]).toBe(hidden.rgba[interiorOffset]);
    expect(drawn.rgba[interiorOffset + 1]).toBe(hidden.rgba[interiorOffset + 1]);
    expect(drawn.rgba[interiorOffset + 2]).toBe(hidden.rgba[interiorOffset + 2]);
  });
});

// ============================================================================
// 2. `a11yHelpers.ts` CONTRACTS
// ============================================================================

describe('a11yHelpers.ts contracts (D4 localized WAI-ARIA helpers)', () => {
  it('syncRovingTabindex assigns tabindex=0 / aria-selected=true strictly to active tab', () => {
    const tabs = [makeMockTab(), makeMockTab(), makeMockTab()];
    syncRovingTabindex(tabs, 1);

    expect(tabs[0]!.tabIndex).toBe(-1);
    expect(tabs[0]!.attrs['aria-selected']).toBe('false');
    expect(tabs[1]!.tabIndex).toBe(0);
    expect(tabs[1]!.attrs['tabindex']).toBe('0');
    expect(tabs[1]!.attrs['aria-selected']).toBe('true');
    expect(tabs[2]!.tabIndex).toBe(-1);
    expect(tabs[2]!.attrs['aria-selected']).toBe('false');

    // Out-of-bounds clamping & empty array safety
    syncRovingTabindex(tabs, 99);
    expect(tabs[2]!.tabIndex).toBe(0);
    expect(() => syncRovingTabindex([], 0)).not.toThrow();
  });

  it('handleUniTablistKeydown handles ArrowRight, ArrowLeft, Home, End with wrap-around, preventDefault & focus', () => {
    const tabs = [makeMockTab(), makeMockTab(), makeMockTab()];
    const selected: number[] = [];

    const fire = (key: string, activeIdx: number) => {
      const preventDefault = vi.fn();
      const handled = handleUniTablistKeydown({ key, preventDefault }, tabs, activeIdx, (idx) => {
        selected.push(idx);
      });
      return { handled, preventDefault };
    };

    // ArrowRight wraps last -> 0
    const r1 = fire('ArrowRight', 2);
    expect(r1.handled).toBe(true);
    expect(r1.preventDefault).toHaveBeenCalledTimes(1);
    expect(selected[selected.length - 1]).toBe(0);
    expect(tabs[0]!.focused).toBe(1);
    expect(tabs[0]!.attrs['aria-selected']).toBe('true');

    // ArrowLeft wraps 0 -> last
    const r2 = fire('ArrowLeft', 0);
    expect(r2.handled).toBe(true);
    expect(r2.preventDefault).toHaveBeenCalledTimes(1);
    expect(selected[selected.length - 1]).toBe(2);
    expect(tabs[2]!.focused).toBe(1);
    expect(tabs[2]!.attrs['aria-selected']).toBe('true');

    // Home -> 0, End -> 2
    const r3 = fire('Home', 2);
    expect(r3.handled).toBe(true);
    expect(selected[selected.length - 1]).toBe(0);

    const r4 = fire('End', 0);
    expect(r4.handled).toBe(true);
    expect(selected[selected.length - 1]).toBe(2);

    // Unrelated key returns false without preventDefault
    const r5 = fire('Enter', 1);
    expect(r5.handled).toBe(false);
    expect(r5.preventDefault).not.toHaveBeenCalled();
  });

  it('shouldDeferGlobalShortcut defers for INPUT, TEXTAREA, SELECT, contentEditable, textbox & combobox', () => {
    expect(shouldDeferGlobalShortcut({ tagName: 'INPUT' })).toBe(true);
    expect(shouldDeferGlobalShortcut({ tagName: 'textarea' })).toBe(true);
    expect(shouldDeferGlobalShortcut({ tagName: 'SELECT' })).toBe(true);
    expect(shouldDeferGlobalShortcut({ tagName: 'DIV', isContentEditable: true })).toBe(true);
    expect(
      shouldDeferGlobalShortcut({
        tagName: 'DIV',
        getAttribute: (k) => (k === 'contenteditable' ? 'true' : null),
      }),
    ).toBe(true);
    expect(
      shouldDeferGlobalShortcut({
        tagName: 'DIV',
        getAttribute: (k) => (k === 'role' ? 'textbox' : null),
      }),
    ).toBe(true);
    expect(
      shouldDeferGlobalShortcut({
        tagName: 'DIV',
        getAttribute: (k) => (k === 'role' ? 'combobox' : null),
      }),
    ).toBe(true);

    expect(shouldDeferGlobalShortcut({ tagName: 'CANVAS' })).toBe(false);
    expect(shouldDeferGlobalShortcut({ tagName: 'BUTTON' })).toBe(false);
    expect(shouldDeferGlobalShortcut(null)).toBe(false);
  });

  it('createUniFocusTrap cycles Tab / Shift+Tab, fires Escape callback, and restores prior focus', () => {
    const prevFocusEl = {
      hidden: false,
      isConnected: true,
      focus: vi.fn(),
    } as unknown as HTMLElement;

    const btnA = {
      hidden: false,
      disabled: false,
      parentElement: null,
      focus: vi.fn(),
    } as unknown as HTMLElement;
    const btnB = {
      hidden: false,
      disabled: false,
      parentElement: null,
      focus: vi.fn(),
    } as unknown as HTMLElement;

    let currentActive: HTMLElement | null = prevFocusEl;
    const origDocument = globalThis.document;
    Object.defineProperty(globalThis, 'document', {
      configurable: true,
      value: {
        get activeElement() {
          return currentActive;
        },
      },
    });

    try {
      const container = {
        focus: vi.fn(),
        querySelectorAll: () => [btnA, btnB],
      } as unknown as HTMLElement;

      const onEscape = vi.fn();
      const trap = createUniFocusTrap(container, onEscape);
      trap.activate();
      expect(btnA.focus).toHaveBeenCalledTimes(1);

      // Tab from last wraps to first
      currentActive = btnB;
      const tabEv = { key: 'Tab', shiftKey: false, preventDefault: vi.fn() } as unknown as KeyboardEvent;
      expect(trap.handleKeydown(tabEv)).toBe(true);
      expect(tabEv.preventDefault).toHaveBeenCalledTimes(1);
      expect(btnA.focus).toHaveBeenCalledTimes(2);

      // Shift+Tab from first wraps to last
      currentActive = btnA;
      const shiftTabEv = { key: 'Tab', shiftKey: true, preventDefault: vi.fn() } as unknown as KeyboardEvent;
      expect(trap.handleKeydown(shiftTabEv)).toBe(true);
      expect(shiftTabEv.preventDefault).toHaveBeenCalledTimes(1);
      expect(btnB.focus).toHaveBeenCalledTimes(1);

      // Escape triggers callback
      const escEv = { key: 'Escape', shiftKey: false, preventDefault: vi.fn() } as unknown as KeyboardEvent;
      expect(trap.handleKeydown(escEv)).toBe(true);
      expect(escEv.preventDefault).toHaveBeenCalledTimes(1);
      expect(onEscape).toHaveBeenCalledTimes(1);

      // Deactivate restores previous focus
      trap.deactivate();
      expect(prevFocusEl.focus).toHaveBeenCalledTimes(1);
    } finally {
      Object.defineProperty(globalThis, 'document', {
        configurable: true,
        value: origDocument,
      });
    }
  });

  it('isUniReducedMotionPreferred respects matchMedia and handles null/throwing safely', () => {
    expect(
      isUniReducedMotionPreferred({
        matchMedia: () => ({ matches: true }) as MediaQueryList,
      }),
    ).toBe(true);
    expect(
      isUniReducedMotionPreferred({
        matchMedia: () => ({ matches: false }) as MediaQueryList,
      }),
    ).toBe(false);
    expect(isUniReducedMotionPreferred(null)).toBe(false);
    expect(
      isUniReducedMotionPreferred({
        matchMedia: () => {
          throw new Error('unsupported');
        },
      }),
    ).toBe(false);
  });
});

// ============================================================================
// 3. `spatialOverlay.ts` CONTRACTS
// ============================================================================

describe('spatialOverlay.ts contracts (<= 64 cell-num cap & zero per-frame createElement)', () => {
  it('enforces UNI_MAX_OVERLAY_CELL_NUM_NODES === 64 and strict <= 64 budget clamping', () => {
    expect(UNI_MAX_OVERLAY_CELL_NUM_NODES).toBe(64);
    expect(computeOverlayCellNumBudget(256)).toBe(64);
    expect(computeOverlayCellNumBudget(256, 128)).toBe(64);
    expect(computeOverlayCellNumBudget(64, 64)).toBe(64);
    expect(computeOverlayCellNumBudget(48, 32)).toBe(32);
    expect(computeOverlayCellNumBudget(12, 64)).toBe(12);
    expect(computeOverlayCellNumBudget(-5)).toBe(0);
    expect(computeOverlayCellNumBudget(Number.NaN)).toBe(0);
  });

  it('performs zero per-frame createElement / createElementNS calls inside UniSpatialOverlay.update()', () => {
    const src = readFileSync(
      resolve(__dirname, '../src/uni/app/spatialOverlay.ts'),
      'utf8',
    );
    const stripped = stripTsComments(src);
    const updateIdx = stripped.indexOf('update(input: UniSpatialOverlayUpdateInput)');
    const disposeIdx = stripped.indexOf('dispose(): void', updateIdx);
    expect(updateIdx).toBeGreaterThan(-1);
    expect(disposeIdx).toBeGreaterThan(updateIdx);
    const updateBody = stripped.slice(updateIdx, disposeIdx);
    expect(updateBody).not.toContain('createElement(');
    expect(updateBody).not.toContain('createElementNS(');
  });
});

// ============================================================================
// 4. `timelineDock.ts` CONTRACTS
// ============================================================================

describe('timelineDock.ts contracts (4 tasks, D5 telemetry & round-trip mapping)', () => {
  it('round-trips taskChoiceToSessionTaskMode and sessionTaskModeToDockChoice across all 4 dock tasks', () => {
    expect(UNI_DOCK_TASK_CHOICES).toHaveLength(4);
    for (const choice of UNI_DOCK_TASK_CHOICES) {
      const mode = taskChoiceToSessionTaskMode(choice.id);
      expect(mode).toBe(choice.taskMode);
      expect(sessionTaskModeToDockChoice(mode)).toBe(choice.id);
    }
    expect(sessionTaskModeToDockChoice('text_understanding')).toBe('understanding');
  });

  it('buildUniTimelineDockState summarizes all 4 tasks and reflects D5 prefill mode telemetry', () => {
    const session = new UniSession(SHARED_BUNDLE);

    const choices: readonly UniDockTaskChoice[] = [
      'understanding',
      'grounding',
      't2i',
      'image_edit',
    ];

    for (const choice of choices) {
      const taskMode = taskChoiceToSessionTaskMode(choice);
      const branch = session.startBranch({
        taskMode,
        prefillMode: 'elastic_pruned',
        ...(taskMode === 'image_edit' ? { scenePresetId: 'harbor_panorama_16x8' } : {}),
      });
      session.stepBranch(branch.branchId);

      const isGenTask = taskMode === 'text_to_image' || taskMode === 'image_edit';
      const state = buildUniTimelineDockState(session, { isPlaying: false, tourActive: false });
      expect(state.taskChoice).toBe(choice);
      expect(state.taskMode).toBe(taskMode);
      expect(state.executionViewId).toBe(taskMode);
      expect(state.prefillMode).toBe(isGenTask ? 'elastic_pruned' : 'hf_faithful');
      expect(state.totalRecordsInBranch).toBeGreaterThanOrEqual(2);
      expect(state.canStepBack).toBe(true);
      expect(state.canStepForward).toBe(false);
      expect(state.memoryAudit.withinBudget).toBe(true);
      if (isGenTask) {
        expect(state.layerSummary).toContain('0 wasted');
      } else {
        expect(state.layerSummary).toContain('34L U');
      }
    }

    // D5 HF-Faithful telemetry contrast on T2I
    const hfBranch = session.startBranch({
      taskMode: 'text_to_image',
      prefillMode: 'hf_faithful',
    });
    session.stepBranch(hfBranch.branchId);
    const hfState = buildUniTimelineDockState(session);
    expect(hfState.prefillMode).toBe('hf_faithful');
    expect(hfState.layerSummary).toContain('split-U waste');
    expect(hfState.layerSummary).toContain('34L U + 34L G');
  });

  it('disables canExecuteStep immediately when an Understanding branch reaches maxNewTokens and locks transport on tourActive', () => {
    const session = new UniSession(SHARED_BUNDLE);
    const branch = session.startBranch({
      taskMode: 'text_understanding',
      blockLength: 4,
      stepsPerBlock: 4,
      maxNewTokens: 8,
    });

    // At prefill, branch can execute next step
    expect(buildUniTimelineDockState(session).canExecuteStep).toBe(true);

    // Run to completion (default maxNewTokens = 8)
    session.runBranchToCompletion(branch.branchId);
    const doneState = buildUniTimelineDockState(session);
    expect(doneState.canExecuteStep).toBe(false);
    expect(doneState.canStepBack).toBe(true);
    expect(doneState.canStepForward).toBe(false);

    // When tourActive === true, dock state reports tourActive and disables stepping & execution
    const tourState = buildUniTimelineDockState(session, { tourActive: true });
    expect(tourState.tourActive).toBe(true);
    expect(tourState.canExecuteStep).toBe(false);
    expect(tourState.canStepBack).toBe(false);
    expect(tourState.canStepForward).toBe(false);

    // Custom lower maxNewTokens passed via opts also disables immediately at 4 generated tokens
    const customSession = new UniSession(SHARED_BUNDLE);
    const customBranch = customSession.startBranch({
      taskMode: 'visual_understanding',
      blockLength: 4,
      stepsPerBlock: 4,
      maxNewTokens: 4,
    });
    customSession.runBranchToCompletion(customBranch.branchId);
    expect(buildUniTimelineDockState(customSession, { maxNewTokens: 4 }).canExecuteStep).toBe(
      false,
    );
  });

  it('createUniTimelineDock disables transport/D5 controls during tourActive and preserves <select> options when branch signature is unchanged', () => {
    type MockNode = {
      tagName: string;
      type?: string;
      className: string;
      textContent: string;
      value: string;
      min: string;
      max: string;
      disabled: boolean;
      tabIndex: number;
      title: string;
      dataset: Record<string, string>;
      attributes: Record<string, string>;
      classes: Set<string>;
      children: MockNode[];
      parentNode: MockNode | null;
      classList: {
        toggle(cls: string, force?: boolean): boolean;
        contains(cls: string): boolean;
      };
      setAttribute(k: string, v: string): void;
      getAttribute(k: string): string | null;
      addEventListener(type: string, fn: (...args: unknown[]) => void): void;
      appendChild(child: MockNode): MockNode;
      append(...nodes: MockNode[]): void;
      removeChild(child: MockNode): MockNode;
      focus(): void;
      innerHTML: string;
    };

    let optionCreations = 0;
    const makeMockNode = (tag: string): MockNode => {
      if (tag.toLowerCase() === 'option') optionCreations += 1;
      const classes = new Set<string>();
      const node: MockNode = {
        tagName: tag.toUpperCase(),
        className: '',
        textContent: '',
        value: '',
        min: '0',
        max: '0',
        disabled: false,
        tabIndex: 0,
        title: '',
        dataset: {},
        attributes: {},
        classes,
        children: [],
        parentNode: null,
        classList: {
          toggle(cls: string, force?: boolean): boolean {
            const next = force !== undefined ? force : !classes.has(cls);
            if (next) classes.add(cls);
            else classes.delete(cls);
            return next;
          },
          contains(cls: string): boolean {
            return classes.has(cls);
          },
        },
        setAttribute(k: string, v: string): void {
          node.attributes[k] = v;
        },
        getAttribute(k: string): string | null {
          return node.attributes[k] ?? null;
        },
        addEventListener(): void {
          // no-op in mock
        },
        appendChild(child: MockNode): MockNode {
          child.parentNode = node;
          node.children.push(child);
          return child;
        },
        append(...nodes: MockNode[]): void {
          for (const c of nodes) node.appendChild(c);
        },
        removeChild(child: MockNode): MockNode {
          const idx = node.children.indexOf(child);
          if (idx >= 0) node.children.splice(idx, 1);
          child.parentNode = null;
          return child;
        },
        focus(): void {
          // no-op
        },
        get innerHTML(): string {
          return '';
        },
        set innerHTML(v: string) {
          if (v === '') {
            for (const c of node.children) c.parentNode = null;
            node.children.length = 0;
          }
        },
      };
      return node;
    };

    const findByTestId = (rootNode: MockNode, id: string): MockNode | null => {
      if (rootNode.dataset.testid === id) return rootNode;
      for (const c of rootNode.children) {
        const hit = findByTestId(c, id);
        if (hit) return hit;
      }
      return null;
    };

    vi.stubGlobal('document', {
      createElement: (tag: string) => makeMockNode(tag),
    });

    try {
      const container = makeMockNode('div');
      const dock = createUniTimelineDock(container as unknown as HTMLElement, {
        onStepBack: () => {},
        onStepForward: () => {},
        onScrubIndex: () => {},
        onTogglePlay: () => {},
        onExecuteNextStep: () => {},
        onSelectTaskChoice: () => {},
        onSelectPrefillMode: () => {},
        onForkBranch: () => {},
        onSwitchBranch: () => {},
      });

      const session = new UniSession(SHARED_BUNDLE);
      const b1 = session.startBranch({ taskMode: 'text_to_image', prefillMode: 'elastic_pruned' });
      session.stepBranch(b1.branchId);
      session.stepBranch(b1.branchId);

      const state1 = buildUniTimelineDockState(session, { isPlaying: false, tourActive: false });
      expect(computeBranchOptionsSignature(state1.branches)).toContain(b1.branchId);
      dock.update(state1);

      const branchSelect = findByTestId(container, 'uni-dock-branch-select')!;
      expect(branchSelect.children).toHaveLength(1);
      const firstOptRef = branchSelect.children[0]!;
      expect(optionCreations).toBe(1);

      // Re-updating with same branch signature (e.g., scrubbing cursor or toggling play) must NOT rebuild <option>s
      const stateScrub = buildUniTimelineDockState(session, {
        isPlaying: true,
        tourActive: false,
        activeRecordId: b1.recordIds[0]!,
      });
      dock.update(stateScrub);
      expect(optionCreations).toBe(1);
      expect(branchSelect.children[0]).toBe(firstOptRef);
      expect(branchSelect.value).toBe(b1.branchId);

      // Entering tourActive === true disables transport, scrubber, play, D5 toggles, execute, fork, branchSelect, and tasks
      const tourState = buildUniTimelineDockState(session, { tourActive: true });
      dock.update(tourState);
      for (const testId of [
        'uni-dock-step-back',
        'uni-dock-step-forward',
        'uni-dock-scrubber',
        'uni-dock-play-pause',
        'uni-dock-execute-step',
        'uni-dock-fork-branch',
        'uni-dock-branch-select',
        'uni-dock-prefill-hf_faithful',
        'uni-dock-prefill-elastic_pruned',
        'uni-dock-task-understanding',
        'uni-dock-task-grounding',
        'uni-dock-task-t2i',
        'uni-dock-task-image_edit',
      ]) {
        expect(findByTestId(container, testId)!.disabled).toBe(true);
      }

      // Adding a new branch changes the signature and rebuilds <option>s cleanly
      const b2 = session.startBranch({ taskMode: 'image_edit', prefillMode: 'hf_faithful' });
      const state2 = buildUniTimelineDockState(session, { tourActive: false });
      dock.update(state2);
      expect(branchSelect.children).toHaveLength(2);
      expect(branchSelect.value).toBe(b2.branchId);
      expect(optionCreations).toBe(3);

      // #28 & #29: Terminal Grounding disables Fork with explanation, disables Elastic-Pruned with 34L explanation,
      // and scrubbing back to an earlier Ground record re-enables navigable non-terminal Fork.
      const groundBranch = session.startBranch({
        taskMode: 'object_grounding',
        prefillMode: 'elastic_pruned',
        groundingSteps: 2,
      });
      session.runBranchToCompletion(groundBranch.branchId, 4);
      const groundTerminalState = buildUniTimelineDockState(session, { tourActive: false });
      expect(groundTerminalState.prefillMode).toBe('hf_faithful');
      expect(groundTerminalState.canFork).toBe(false);
      dock.update(groundTerminalState);

      const forkBtnEl = findByTestId(container, 'uni-dock-fork-branch')!;
      expect(forkBtnEl.disabled).toBe(true);
      expect(forkBtnEl.title).toMatch(/completed|scrub/i);

      const prunedBtnEl = findByTestId(container, 'uni-dock-prefill-elastic_pruned')!;
      expect(prunedBtnEl.disabled).toBe(true);
      expect(prunedBtnEl.title).toMatch(/34/i);

      const branchCountBefore = session.getAllBranches().length;
      expect(() => session.forkBranch(session.getActiveRecordId()!)).toThrow(/completed/i);
      expect(session.getAllBranches().length).toBe(branchCountBefore);

      // Scrubbing back to historical Ground prefill enables Fork and produces a navigable branch
      const groundPrefillState = buildUniTimelineDockState(session, {
        tourActive: false,
        activeRecordId: groundBranch.recordIds[0]!,
      });
      expect(groundPrefillState.canFork).toBe(true);
      dock.update(groundPrefillState);
      expect(forkBtnEl.disabled).toBe(false);
      expect(forkBtnEl.title).toBe('Fork branch at cursor');

      // #53: createUniPixelCanvasPanel strip is keyboard-focusable with region semantics
      const stripHost = makeMockNode('div');
      const panel = createUniPixelCanvasPanel(stripHost as unknown as HTMLElement);
      const stripEl = findByTestId(stripHost, 'uni-pixel-strip')!;
      expect(stripEl.tabIndex).toBe(0);

      // Verify ▶ Replay vs ▶ Play vs ⏸ Pause cue and opt-in Loop toggle (default OFF)
      const playEl = findByTestId(container, 'uni-dock-play-pause')!;
      const loopEl = findByTestId(container, 'uni-dock-loop-toggle')!;
      const streamEl = findByTestId(container, 'uni-dock-stream-run')!;

      // Paused at final step (Step 3/3 on live b1) -> ▶ Replay, Loop OFF
      const b1Live = session.getBranch(b1.branchId)!;
      const endPausedState = buildUniTimelineDockState(session, {
        isPlaying: false,
        isLooping: false,
        tourActive: false,
        activeRecordId: b1Live.recordIds[b1Live.recordIds.length - 1]!,
      });
      expect(endPausedState.playButtonLabel).toBe('▶ Replay');
      expect(endPausedState.isLooping).toBe(false);
      dock.update(endPausedState);
      expect(playEl.textContent).toBe('▶ Replay');
      expect(loopEl.getAttribute('aria-pressed')).toBe('false');
      expect(loopEl.classList.contains('is-active')).toBe(false);

      // Paused mid-timeline (Step 1/3) -> ▶ Play
      const midPausedState = buildUniTimelineDockState(session, {
        isPlaying: false,
        isLooping: true,
        tourActive: false,
        activeRecordId: b1Live.recordIds[0]!,
      });
      expect(midPausedState.playButtonLabel).toBe('▶ Play');
      dock.update(midPausedState);
      expect(playEl.textContent).toBe('▶ Play');
      expect(loopEl.getAttribute('aria-pressed')).toBe('true');
      expect(loopEl.classList.contains('is-active')).toBe(true);

      // Playing -> ⏸ Pause
      const playingState = buildUniTimelineDockState(session, {
        isPlaying: true,
        isLooping: false,
        tourActive: false,
        activeRecordId: b1.recordIds[0]!,
      });
      expect(playingState.playButtonLabel).toBe('⏸ Pause');
      dock.update(playingState);
      expect(playEl.textContent).toBe('⏸ Pause');

      // Streaming state -> ⏹ Stop
      const streamingState = buildUniTimelineDockState(session, {
        isStreaming: true,
        tourActive: false,
        activeRecordId: b1.recordIds[b1.recordIds.length - 1]!,
      });
      dock.update(streamingState);
      expect(streamEl.textContent).toBe('⏹ Stop');
      expect(streamEl.getAttribute('aria-pressed')).toBe('true');

      // Tour locks Loop & Stream buttons too
      dock.update(buildUniTimelineDockState(session, { tourActive: true }));
      expect(loopEl.disabled).toBe(true);
      expect(streamEl.disabled).toBe(true);
      expect(stripEl.getAttribute('role')).toBe('region');
      expect(stripEl.getAttribute('aria-label')).toMatch(/RGB/i);
      panel.dispose();

      dock.dispose();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 5. `spatialApp.ts` PURE STATE MACHINE CONTRACTS (IDLE-RAF & ATLAS DEDUP)
// ============================================================================

describe('spatialApp.ts pure state machines (idle-RAF & RG32F atlas upload dedup)', () => {
  it('createIdleRafScheduler wakes on requestFrame, ticks once, and settles back to rafActive=false with zero spin', () => {
    let nextHandle = 1;
    const queued = new Map<number, (nowMs: number) => void>();
    const cancelled: number[] = [];
    const frames: { nowMs: number; dtMs: number }[] = [];

    const scheduler = createIdleRafScheduler({
      requestFrameFn: (cb) => {
        const h = nextHandle++;
        queued.set(h, cb);
        return h;
      },
      cancelFrameFn: (h) => {
        cancelled.push(h);
        queued.delete(h);
      },
      onFrame: (nowMs, dtMs) => {
        frames.push({ nowMs, dtMs });
      },
    });

    // At rest initially
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);

    // One-shot wake
    scheduler.requestFrame();
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // Execute tick -> must immediately settle back to idle (`rafActive === false`)
    const [h1, cb1] = Array.from(queued.entries())[0]!;
    queued.delete(h1);
    cb1(100);
    expect(frames).toHaveLength(1);
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);

    // Continuous reason keeps ticking until cleared
    scheduler.setContinuousReason('camera_fly', true);
    expect(scheduler.isActive()).toBe(true);
    expect(scheduler.getContinuousReasons()).toEqual(['camera_fly']);

    const [h2, cb2] = Array.from(queued.entries())[0]!;
    queued.delete(h2);
    cb2(116);
    expect(frames).toHaveLength(2);
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // Clearing continuous reason immediately cancels queued RAF & returns to rest
    scheduler.setContinuousReason('camera_fly', false);
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);
    expect(cancelled.length).toBeGreaterThanOrEqual(1);

    // Dispose cancels any pending frame cleanly
    scheduler.requestFrame();
    expect(scheduler.isActive()).toBe(true);
    scheduler.dispose();
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);
  });

  it('createAtlasUploadTracker performs 0 redundant uploads on null or repeated atlasKey and increments only on change', () => {
    const tracker = createAtlasUploadTracker();

    expect(tracker.getLastAtlasKey()).toBeNull();
    expect(tracker.getUploadCount()).toBe(0);

    // Null atlas (e.g. View 1 Macro) causes 0 uploads
    expect(tracker.shouldUpload(null)).toBe(false);
    expect(tracker.getUploadCount()).toBe(0);

    // First real atlas key uploads once
    expect(tracker.shouldUpload('visual_input:128x128:abc')).toBe(true);
    expect(tracker.getUploadCount()).toBe(1);
    expect(tracker.getLastAtlasKey()).toBe('visual_input:128x128:abc');

    // Revisiting identical key -> 0 redundant uploads
    expect(tracker.shouldUpload('visual_input:128x128:abc')).toBe(false);
    expect(tracker.getUploadCount()).toBe(1);

    // Switching to Macro (null) and back to identical key -> still 0 redundant uploads
    expect(tracker.shouldUpload(null)).toBe(false);
    expect(tracker.shouldUpload('visual_input:128x128:abc')).toBe(false);
    expect(tracker.getUploadCount()).toBe(1);

    // New key increments count
    expect(tracker.shouldUpload('joint_attn:256x256:def')).toBe(true);
    expect(tracker.getUploadCount()).toBe(2);
    expect(tracker.getLastAtlasKey()).toBe('joint_attn:256x256:def');

    // Context-lost reset forces re-upload of same key on restore
    tracker.reset();
    expect(tracker.getLastAtlasKey()).toBeNull();
    expect(tracker.shouldUpload('joint_attn:256x256:def')).toBe(true);
    expect(tracker.getUploadCount()).toBe(3);
  });

  it('resolveRefinementGridCellFromPick maps 4x6 plates to row*6+col (0..23) and 24x* row-indexed plates to row', () => {
    const makePick = (
      tensorKey: string,
      row: number | null,
      col: number | null,
      tokenIndex: number | null = row,
    ) => ({
      viewMode: 'refinement' as const,
      layerIndex: null,
      isSplitLayer: null,
      branch: 'g' as const,
      partId: tensorKey,
      tensorKey,
      qHeadIndex: null,
      kvHeadIndex: null,
      cfgBatchRow: null,
      rotaryPlane: null,
      treeDepth: null,
      tokenIndex,
      absPosition: null,
      row,
      col,
      semanticTag: null,
    });

    // Exact (row=2, col=4) -> 16 on vq_code_stage
    expect(resolveRefinementGridCellFromPick(makePick('vq_code_stage', 2, 4, 2))).toBe(16);

    // Exhaustive 0..23 mapping across all 4x6 marked plates
    for (const plate of [
      'vq_code_stage',
      'vq_paper_age',
      'vq_tree_level',
      'vq_mask_noise',
      'vq_stratified_order',
      'vq_unmask_rank',
    ]) {
      for (let r = 0; r < 4; r++) {
        for (let c = 0; c < 6; c++) {
          expect(resolveRefinementGridCellFromPick(makePick(plate, r, c, r))).toBe(r * 6 + c);
        }
      }
      // Out-of-bounds col/row on 4x6 plate returns null
      expect(resolveRefinementGridCellFromPick(makePick(plate, 4, 0, 4))).toBeNull();
      expect(resolveRefinementGridCellFromPick(makePick(plate, 0, 6, 0))).toBeNull();
    }

    // 4x4 stratified_order maps content cell (row, col) -> row*6 + col
    expect(resolveRefinementGridCellFromPick(makePick('stratified_order', 3, 2, 3))).toBe(20);
    expect(resolveRefinementGridCellFromPick(makePick('stratified_order', 0, 4, 0))).toBeNull();

    // 24x* row-indexed plates map directly to row (0..23)
    expect(resolveRefinementGridCellFromPick(makePick('cfg_guided_logits', 19, 12, 19))).toBe(19);
    expect(resolveRefinementGridCellFromPick(makePick('vq_tree_embeddings', 23, 7, 23))).toBe(23);
    expect(resolveRefinementGridCellFromPick(makePick('cfg_branch_2_logits', 24, 0, 24))).toBeNull();
  });

  it('BUG-1: createUniTimelinePlaybackController auto-rewinds Step 5/5 -> Step 1/5, stops on exact final tick without dead tick, and supports opt-in Loop 1500ms dwell wrap', () => {
    let cursor = 4; // Booted at Step 5/5 (0-based index 4 of 5)
    const length = 5;
    const visited: number[] = [];
    let stateChanges = 0;

    const player = createUniTimelinePlaybackController({
      stepIntervalMs: 850,
      endDwellMs: LOOP_END_DWELL_MS,
      getCursor: () => ({ index: cursor, length }),
      onSetIndex: (next) => {
        cursor = next;
        visited.push(next);
      },
      onStateChange: () => {
        stateChanges += 1;
      },
    });

    // Loop defaults OFF
    expect(player.isPlaying()).toBe(false);
    expect(player.isLooping()).toBe(false);

    // Pressing Play at Step 5/5 immediately auto-rewinds to index 0 (Step 1/5) and starts playing
    expect(player.togglePlay()).toBe(true);
    expect(player.isPlaying()).toBe(true);
    expect(cursor).toBe(0);
    expect(visited).toEqual([0]);

    // Advance 0 -> 1 -> 2 -> 3
    expect(player.tick(850)).toBe(true);
    expect(cursor).toBe(1);
    expect(player.isPlaying()).toBe(true);

    expect(player.tick(850)).toBe(true);
    expect(cursor).toBe(2);
    expect(player.isPlaying()).toBe(true);

    expect(player.tick(850)).toBe(true);
    expect(cursor).toBe(3);
    expect(player.isPlaying()).toBe(true);

    // Exact tick landing on final step (index 4) stops immediately — ZERO dead trailing tick!
    expect(player.tick(850)).toBe(true);
    expect(cursor).toBe(4);
    expect(player.isPlaying()).toBe(false);
    expect(visited).toEqual([0, 1, 2, 3, 4]);
    expect(player.tick(850)).toBe(false); // No further advancement once stopped

    // Enable opt-in Loop and press Play from Step 5/5 -> auto-rewinds to 0, dwells 1500 ms at index 4, then wraps to 0
    expect(player.toggleLoop()).toBe(true);
    expect(player.isLooping()).toBe(true);
    expect(player.togglePlay()).toBe(true);
    expect(cursor).toBe(0);

    for (const expected of [1, 2, 3, 4]) {
      expect(player.tick(850)).toBe(true);
      expect(cursor).toBe(expected);
      expect(player.isPlaying()).toBe(true);
    }
    expect(player.getNextDelayMs()).toBe(LOOP_END_DWELL_MS);
    expect(LOOP_END_DWELL_MS).toBe(1500);

    // 850 ms is NOT enough during the 1500 ms end dwell
    expect(player.tick(850)).toBe(false);
    expect(cursor).toBe(4);
    expect(player.isPlaying()).toBe(true);

    // Remaining 650 ms completes dwell and wraps smoothly to index 0
    expect(player.tick(650)).toBe(true);
    expect(cursor).toBe(0);
    expect(player.isPlaying()).toBe(true);
    expect(player.getNextDelayMs()).toBe(850);

    // Turning Loop OFF while dwelling at final step immediately stops playback
    for (let i = 0; i < 4; i++) player.tick(850);
    expect(cursor).toBe(4);
    expect(player.isPlaying()).toBe(true);
    player.setLooping(false);
    expect(player.isPlaying()).toBe(false);
    expect(stateChanges).toBeGreaterThan(0);
  });

  it('Axis B: createUniBallTreeStagePlayer auto-rewinds from final stage -> -1, loops stages with 0 B session RAM, and stops cleanly', () => {
    const session = new UniSession(SHARED_BUNDLE);
    session.startBranch({ taskMode: 'text_to_image', activationSteps: 4, refinementSteps: 4 });
    const bytesBefore = session.auditMemory().totalRetainedBytes;

    let stageIndex = 4; // At final stage N=4
    const maxStage = 4;
    const stagesSeen: number[] = [];

    const stagePlayer = createUniBallTreeStagePlayer({
      stepIntervalMs: 550,
      getState: () => ({ stageIndex, maxStage }),
      onSetStage: (next) => {
        stageIndex = next;
        stagesSeen.push(next);
      },
      onStateChange: () => {},
    });

    // Play at final stage auto-rewinds to -1 immediately
    expect(stagePlayer.toggle()).toBe(true);
    expect(stagePlayer.isPlaying()).toBe(true);
    expect(stageIndex).toBe(-1);

    // Cycle through 0, 1, 2, 3, 4 and wrap back to -1
    for (const expected of [0, 1, 2, 3, 4, -1, 0]) {
      expect(stagePlayer.tick(550)).toBe(true);
      expect(stageIndex).toBe(expected);
    }
    expect(stagesSeen).toEqual([-1, 0, 1, 2, 3, 4, -1, 0]);
    expect(session.auditMemory().totalRetainedBytes).toBe(bytesBefore);

    stagePlayer.stop();
    expect(stagePlayer.isPlaying()).toBe(false);
    expect(stagePlayer.tick(550)).toBe(false);
  });

  it('createUniSpatialApp wires ?view=&step= deep-linking, BUG-1 auto-rewind, auto-pause triggers, and watchDevicePixelRatio cleanup', () => {
    type Listener = (ev: Record<string, unknown>) => void;
    type RichMockNode = {
      tagName: string;
      id: string;
      type: string;
      className: string;
      textContent: string;
      value: string;
      min: string;
      max: string;
      step: string;
      checked: boolean;
      disabled: boolean;
      hidden: boolean;
      open: boolean;
      inert: boolean;
      tabIndex: number;
      title: string;
      width: number;
      height: number;
      clientWidth: number;
      clientHeight: number;
      scrollTop: number;
      dataset: Record<string, string>;
      style: Record<string, string>;
      attributes: Record<string, string>;
      classes: Set<string>;
      listeners: Map<string, Set<Listener>>;
      children: RichMockNode[];
      readonly childNodes: RichMockNode[];
      parentNode: RichMockNode | null;
      classList: {
        add(...cls: string[]): void;
        remove(...cls: string[]): void;
        toggle(cls: string, force?: boolean): boolean;
        contains(cls: string): boolean;
      };
      setAttribute(k: string, v: string): void;
      removeAttribute(k: string): void;
      getAttribute(k: string): string | null;
      addEventListener(type: string, fn: Listener): void;
      removeEventListener(type: string, fn: Listener): void;
      dispatchEvent(type: string, ev?: Record<string, unknown>): void;
      appendChild(child: RichMockNode): RichMockNode;
      append(...nodes: (RichMockNode | string)[]): void;
      removeChild(child: RichMockNode): RichMockNode;
      contains(target: unknown): boolean;
      closest(sel: string): RichMockNode | null;
      querySelector(sel: string): RichMockNode | null;
      getBoundingClientRect(): { left: number; top: number; width: number; height: number; right: number; bottom: number };
      getContext(kind: string): unknown;
      setPointerCapture(id: number): void;
      releasePointerCapture(id: number): void;
      focus(): void;
      innerHTML: string;
    };

    const makeRichNode = (tag: string): RichMockNode => {
      const classes = new Set<string>();
      const listeners = new Map<string, Set<Listener>>();
      const node: RichMockNode = {
        tagName: tag.toUpperCase(),
        id: '',
        type: '',
        className: '',
        textContent: '',
        value: '',
        min: '0',
        max: '0',
        step: '1',
        checked: false,
        disabled: false,
        hidden: false,
        open: false,
        inert: false,
        tabIndex: 0,
        title: '',
        width: 800,
        height: 600,
        clientWidth: 800,
        clientHeight: 600,
        scrollTop: 0,
        dataset: {},
        style: {},
        attributes: {},
        classes,
        listeners,
        children: [],
        get childNodes(): RichMockNode[] {
          return node.children;
        },
        parentNode: null,
        classList: {
          add(...cls: string[]): void {
            for (const c of cls) classes.add(c);
          },
          remove(...cls: string[]): void {
            for (const c of cls) classes.delete(c);
          },
          toggle(cls: string, force?: boolean): boolean {
            const next = force !== undefined ? force : !classes.has(cls);
            if (next) classes.add(cls);
            else classes.delete(cls);
            return next;
          },
          contains(cls: string): boolean {
            return classes.has(cls);
          },
        },
        setAttribute(k: string, v: string): void {
          node.attributes[k] = v;
        },
        removeAttribute(k: string): void {
          delete node.attributes[k];
        },
        getAttribute(k: string): string | null {
          return node.attributes[k] ?? null;
        },
        addEventListener(type: string, fn: Listener): void {
          let set = listeners.get(type);
          if (!set) {
            set = new Set();
            listeners.set(type, set);
          }
          set.add(fn);
        },
        removeEventListener(type: string, fn: Listener): void {
          listeners.get(type)?.delete(fn);
        },
        dispatchEvent(type: string, ev: Record<string, unknown> = {}): void {
          const event = {
            type,
            preventDefault: () => {},
            stopPropagation: () => {},
            target: node,
            ...ev,
          };
          for (const fn of [...(listeners.get(type) ?? [])]) {
            fn(event);
          }
        },
        appendChild(child: RichMockNode): RichMockNode {
          child.parentNode = node;
          node.children.push(child);
          return child;
        },
        append(...nodes: (RichMockNode | string)[]): void {
          for (const c of nodes) {
            if (typeof c === 'string') {
              node.textContent += c;
            } else {
              node.appendChild(c);
            }
          }
        },
        removeChild(child: RichMockNode): RichMockNode {
          const idx = node.children.indexOf(child);
          if (idx >= 0) node.children.splice(idx, 1);
          child.parentNode = null;
          return child;
        },
        contains(target: unknown): boolean {
          if (target === node) return true;
          return node.children.some((c) => c.contains(target));
        },
        closest(): RichMockNode | null {
          return null;
        },
        querySelector(): RichMockNode | null {
          return null;
        },
        getBoundingClientRect() {
          return { left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 };
        },
        getContext(kind: string): unknown {
          if (kind === '2d') {
            return {
              createImageData: (w: number, h: number) => ({
                width: w,
                height: h,
                data: new Uint8ClampedArray(w * h * 4),
              }),
              putImageData: () => {},
            };
          }
          return null;
        },
        setPointerCapture(): void {},
        releasePointerCapture(): void {},
        focus(): void {},
        get innerHTML(): string {
          return '';
        },
        set innerHTML(v: string) {
          if (v === '') {
            for (const c of node.children) c.parentNode = null;
            node.children.length = 0;
          }
        },
      };
      return node;
    };

    const findByTestId = (rootNode: RichMockNode, id: string): RichMockNode | null => {
      if (rootNode.dataset.testid === id) return rootNode;
      for (const c of rootNode.children) {
        const hit = findByTestId(c, id);
        if (hit) return hit;
      }
      return null;
    };

    const replaceStateCalls: string[] = [];
    const dprMqls: {
      readonly query: string;
      readonly listeners: Set<() => void>;
      removedCount: number;
    }[] = [];
    let rafHandleSeq = 1;
    let rafRequestCount = 0;
    const rafQueue = new Map<number, (nowMs: number) => void>();

    const mockLocation = {
      pathname: '/uni/',
      search: '?view=ball_tree&step=2',
      hash: '',
    };

    const mockWindow = {
      devicePixelRatio: 1,
      location: mockLocation,
      history: {
        replaceState(_state: unknown, _unused: string, url: string): void {
          replaceStateCalls.push(url);
          const qIdx = url.indexOf('?');
          mockLocation.search = qIdx >= 0 ? url.slice(qIdx) : '';
        },
      },
      matchMedia(query: string) {
        const listeners = new Set<() => void>();
        const entry = { query, listeners, removedCount: 0 };
        if (query.includes('resolution:')) {
          dprMqls.push(entry);
        }
        return {
          matches: false,
          media: query,
          addEventListener(_ev: string, fn: () => void) {
            listeners.add(fn);
          },
          removeEventListener(_ev: string, fn: () => void) {
            if (listeners.delete(fn)) {
              entry.removedCount += 1;
            }
          },
        };
      },
      requestAnimationFrame(cb: (nowMs: number) => void): number {
        rafRequestCount += 1;
        const id = rafHandleSeq++;
        rafQueue.set(id, cb);
        return id;
      },
      cancelAnimationFrame(id: number): void {
        rafQueue.delete(id);
      },
      addEventListener(): void {},
      removeEventListener(): void {},
    };

    const mockDocument = {
      activeElement: null,
      createElement: (tag: string) => makeRichNode(tag),
      createElementNS: (_ns: string, tag: string) => makeRichNode(tag),
      createTextNode: (text: string) => {
        const n = makeRichNode('#text');
        n.textContent = text;
        return n;
      },
      querySelector: () => null,
      addEventListener: () => {},
      removeEventListener: () => {},
    };

    vi.stubGlobal('window', mockWindow);
    vi.stubGlobal('document', mockDocument);
    vi.stubGlobal('requestAnimationFrame', mockWindow.requestAnimationFrame);
    vi.stubGlobal('cancelAnimationFrame', mockWindow.cancelAnimationFrame);

    try {
      const root = makeRichNode('div');
      const app = createUniSpatialApp(root as unknown as HTMLElement);
      const handle = app.getDebugHandle();

      // 1. Boot deep-link (?view=ball_tree&step=2) honored cleanly!
      expect(handle.viewMode).toBe('ball_tree');
      const stepReadout = findByTestId(root, 'uni-dock-step-readout')!;
      expect(stepReadout.textContent).toBe('Step 3 / 5');
      expect(handle.rafActive).toBe(false);

      // 2. Switching view syncs ?view=joint_attn&step=2 via syncViewQueryParams
      handle.setView('joint_attn');
      expect(handle.viewMode).toBe('joint_attn');
      expect(replaceStateCalls[replaceStateCalls.length - 1]).toContain('view=joint_attn');
      expect(replaceStateCalls[replaceStateCalls.length - 1]).toContain('step=2');

      // 3. Scrub to final step (index 4 -> Step 5/5) -> Play button shows ▶ Replay -> click rewinds to Step 1/5!
      const scrubber = findByTestId(root, 'uni-dock-scrubber')!;
      const playBtn = findByTestId(root, 'uni-dock-play-pause')!;
      scrubber.value = '4';
      scrubber.dispatchEvent('input');
      expect(stepReadout.textContent).toBe('Step 5 / 5');
      expect(playBtn.textContent).toBe('▶ Replay');

      playBtn.dispatchEvent('click');
      expect(stepReadout.textContent).toBe('Step 1 / 5');
      expect(playBtn.textContent).toBe('⏸ Pause');
      expect(handle.rafActive).toBe(true);

      const flushOneRafFrame = (nowMs: number): void => {
        const entries = [...rafQueue.entries()];
        rafQueue.clear();
        for (const [, cb] of entries) cb(nowMs);
      };

      // 4. Auto-pause on manual scrub (and settles to rafActive === false after single render frame)
      scrubber.value = '2';
      scrubber.dispatchEvent('input');
      expect(playBtn.textContent).toBe('▶ Play');
      flushOneRafFrame(100);
      expect(handle.rafActive).toBe(false);

      // 5. Auto-pause on branch switch (activates branch at final Step 5/5 -> ▶ Replay)
      const branchSelect = findByTestId(root, 'uni-dock-branch-select')!;
      playBtn.dispatchEvent('click');
      expect(playBtn.textContent).toBe('⏸ Pause');
      branchSelect.dispatchEvent('change');
      expect(playBtn.textContent).toBe('▶ Replay');
      expect(playBtn.getAttribute('aria-pressed')).toBe('false');
      flushOneRafFrame(120);
      expect(handle.rafActive).toBe(false);

      // 6. Auto-pause on view switch (after rewinding to Step 1/5 -> ▶ Play)
      playBtn.dispatchEvent('click');
      expect(playBtn.textContent).toBe('⏸ Pause');
      expect(stepReadout.textContent).toBe('Step 1 / 5');
      handle.setView('refinement');
      expect(playBtn.textContent).toBe('▶ Play');
      expect(playBtn.getAttribute('aria-pressed')).toBe('false');

      // 7. Auto-pause on tour entry
      playBtn.dispatchEvent('click');
      expect(playBtn.textContent).toBe('⏸ Pause');
      handle.startTour(0);
      expect(handle.tourActive).toBe(true);
      handle.exitTour();
      expect(playBtn.textContent).toBe('▶ Play');

      // 8. Auto-pause on webglcontextlost
      playBtn.dispatchEvent('click');
      expect(playBtn.textContent).toBe('⏸ Pause');
      const canvas = findByTestId(root, 'uni-webgl-canvas')!;
      canvas.dispatchEvent('webglcontextlost');
      expect(playBtn.textContent).toBe('▶ Play');

      // 9. Ball-Tree stage play button toggles smoothly, preserves slider scrub values while playing, and stops on view switch
      handle.setView('ball_tree');
      const stagePlayBtn = findByTestId(root, 'uni-ball-tree-stage-play')!;
      const stageSlider = findByTestId(root, 'uni-stage-slider')!;
      const codeSlider = findByTestId(root, 'uni-code-slider')!;
      expect(stagePlayBtn).not.toBeNull();
      expect(stagePlayBtn.textContent).toBe('▶ Play');
      stagePlayBtn.dispatchEvent('click');
      expect(stagePlayBtn.textContent).toBe('⏸ Pause');
      expect(handle.rafActive).toBe(true);

      // Scrubbing stageSlider while playing (even without activeElement focus) stops play AND keeps scrubbed value
      stageSlider.value = '3';
      stageSlider.dispatchEvent('input');
      expect(stagePlayBtn.textContent).toBe('▶ Play');
      expect(stageSlider.value).toBe('3');

      // Scrubbing codeSlider while playing stops play AND keeps scrubbed code ID
      stagePlayBtn.dispatchEvent('click');
      expect(stagePlayBtn.textContent).toBe('⏸ Pause');
      codeSlider.value = '123';
      codeSlider.dispatchEvent('input');
      expect(stagePlayBtn.textContent).toBe('▶ Play');
      expect(codeSlider.value).toBe('123');

      // Starting stage play again then switching view stops play cleanly
      stagePlayBtn.dispatchEvent('click');
      expect(stagePlayBtn.textContent).toBe('⏸ Pause');
      handle.setView('macro');
      flushOneRafFrame(200);
      expect(handle.rafActive).toBe(false);

      // 10. watchDevicePixelRatio fires frame invalidation on DPR change and unsubscribes cleanly on dispose()
      expect(dprMqls.length).toBeGreaterThanOrEqual(1);
      const activeDprEntry = dprMqls[dprMqls.length - 1]!;
      expect(activeDprEntry.listeners.size).toBe(1);
      const rafBeforeDpr = rafRequestCount;
      mockWindow.devicePixelRatio = 2;
      for (const fn of [...activeDprEntry.listeners]) fn();
      expect(rafRequestCount).toBeGreaterThan(rafBeforeDpr);
      expect(dprMqls.length).toBeGreaterThanOrEqual(2);

      // Dispose unsubscribes active DPR watcher cleanly
      const latestDprEntry = dprMqls[dprMqls.length - 1]!;
      app.dispose();
      expect(latestDprEntry.listeners.size).toBe(0);
      expect(latestDprEntry.removedCount).toBeGreaterThanOrEqual(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 6. STATIC ISOLATION GUARDRAILS ACROSS ALL `src/uni/**/*.ts`
// ============================================================================

describe('Static isolation guardrails across all src/uni/**/*.ts files', () => {
  const uniRoot = resolve(__dirname, '../src/uni');
  const uniFiles = collectTsFilesRecursive(uniRoot);

  it('discovers all src/uni/**/*.ts modules including app & story slices', () => {
    expect(uniFiles.length).toBeGreaterThanOrEqual(20);
  });

  it('contains ZERO imports of src/ui/controls.ts (D4), src/twotower/, or src/diffusion/, and ZERO Math.random(', () => {
    const forbiddenImportPatterns: readonly { readonly label: string; readonly re: RegExp }[] = [
      {
        label: 'ui/controls (Locked Decision D4)',
        re: /\b(?:import|export)\b[^;\n]*['"][^'"]*ui\/controls(?:\.ts)?['"]/,
      },
      {
        label: 'src/twotower/',
        re: /\b(?:import|export)\b[^;\n]*['"][^'"]*twotower\//,
      },
      {
        label: 'src/diffusion/',
        re: /\b(?:import|export)\b[^;\n]*['"][^'"]*diffusion\//,
      },
    ];

    const violations: string[] = [];

    for (const filePath of uniFiles) {
      const raw = readFileSync(filePath, 'utf8');
      const code = stripTsComments(raw);
      const rel = filePath.slice(uniRoot.length + 1);

      for (const rule of forbiddenImportPatterns) {
        if (rule.re.test(code)) {
          violations.push(`${rel}: forbidden import matching ${rule.label}`);
        }
      }
      if (/\bMath\.random\s*\(/.test(code)) {
        violations.push(`${rel}: forbidden Math.random(`);
      }
    }

    expect(violations).toEqual([]);
  });
});

/**
 * Full 7-View Hybrid C+ Browser App Shell for Small TwoTower 209M (4+2 Arms)
 * (`src/tt209m/app/spatialApp.ts`).
 *
 * Uses ONLY the 5 frozen `src/render/*` passes (`RenderDevice`, `SolidsPass`,
 * `LinesPass`, `RibbonsPass`, `FlatFlowRibbonsPass`, `SheetsPass`) on the
 * `#F7F8FA` editorial drafting-table canvas, plus Native-2D SVG instruments
 * for Views 5–7 (`repair`, `samplers`, `scoreboard`).
 *
 * Zero runtime npm deps, zero `Math.random()`, zero sibling-app imports,
 * zero edits to `src/render/*`, `src/scene/*`, or `src/shared/*`.
 */

import { bindCanvasGestures } from '../../shared/pinchZoom';
import {
  buildCameraSnapshot,
  cloneCameraPose,
  fitPerspectiveToBounds,
  makeViewportMetrics,
  MAX_CAMERA_DISTANCE,
  MIN_CAMERA_DISTANCE,
  orbitCameraByCssDelta,
  panCameraByCssDelta,
  zoomPerspectiveDistance,
  type CameraPose,
  type CameraSnapshot,
} from '../../render/camera';
import { RenderDevice } from '../../render/device';
import { LinesPass } from '../../render/lines';
import { clientPointToRay, pickMacroBay, type PickHit } from '../../render/pick';
import { FlatFlowRibbonsPass, RibbonsPass } from '../../render/ribbons';
import { SheetsPass } from '../../render/sheets';
import { SolidsPass } from '../../render/solids';
import {
  handleTablistKeydown,
  isEditableShortcutTarget,
  syncRovingTabindex,
} from '../../shared/a11y';
import { MODEL_REGISTRY, type ModelEntryMeta } from '../../shared/modelRegistry';
import { mountModelSwitcher, type ModelSwitcherHandle } from '../../shared/modelSwitcher';
import { loadTt209mTraces } from '../dataLoader';
import { buildTt209mSpatialScene, isTt209mSpatial3DView, TT209M_VIEW_DESCRIPTORS } from '../scene';
import type { Tt209mSpatialScene } from '../scene/types';
import { createTt209mSession, type TwoTower209mSession } from '../session';
import { createTt209mGuidedTour } from '../story/guidedTour';
import {
  ALL_ARM_IDS,
  CORE_ARM_IDS,
  escapeHtml,
  type Tt209mArmId,
  type Tt209mCoreArmId,
  type Tt209mTracesBundle,
  type Tt209mViewId,
} from '../types';
import { renderTt209mNative2DView } from './charts2d';
import { createTt209mResearchDrawer, type Tt209mResearchDrawerHandle } from './researchDrawer';
import { createTt209mSpatialOverlay, type Tt209mSpatialOverlayHandle } from './spatialOverlay';
import {
  TT209M_APP_THEME,
  TT209M_STANDALONE_MODEL_META,
  type Tt209mAppMountOptions,
  type Tt209mSpatialAppHandle,
  type Tt209mSpatialDebugHandle,
  type Tt209mSpatialDebugSnapshot,
} from './types';

// ============================================================================
// 1. PURE NODE-TESTABLE HELPERS (IDLE-RAF, ATLAS DEDUP, SWITCHER ADAPTER)
// ============================================================================

export interface Tt209mIdleRafScheduler {
  requestOneShot(): void;
  stop(): void;
  dispose(): void;
  isActive(): boolean;
}

export function createTt209mIdleRafScheduler(opts: {
  readonly onFrame: () => void;
  readonly requestFrameFn?: (cb: () => void) => number;
  readonly cancelFrameFn?: (handle: number) => void;
}): Tt209mIdleRafScheduler {
  const req =
    opts.requestFrameFn ??
    ((cb: () => void) =>
      typeof requestAnimationFrame === 'function'
        ? requestAnimationFrame(cb)
        : (setTimeout(cb, 16) as unknown as number));
  const cancel =
    opts.cancelFrameFn ??
    ((h: number) => {
      if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(h);
      else clearTimeout(h);
    });

  let handle: number | null = null;
  let active = false;
  let disposed = false;

  const tick = (): void => {
    handle = null;
    if (disposed) {
      active = false;
      return;
    }
    try {
      opts.onFrame();
    } finally {
      if (handle === null) {
        active = false;
      }
    }
  };

  return {
    requestOneShot() {
      if (disposed || handle !== null) return;
      active = true;
      handle = req(tick);
    },
    stop() {
      if (handle !== null) {
        cancel(handle);
        handle = null;
      }
      active = false;
    },
    dispose() {
      disposed = true;
      if (handle !== null) {
        cancel(handle);
        handle = null;
      }
      active = false;
    },
    isActive: () => active,
  };
}

export interface Tt209mAtlasTracker {
  shouldUpload(nextKey: string): boolean;
  recordUpload(key: string, byteLength: number): void;
  clear(): void;
  getAtlasKey(): string | null;
  getByteLength(): number;
  getUploadCount(): number;
}

export function createTt209mAtlasTracker(): Tt209mAtlasTracker {
  let currentKey: string | null = null;
  let byteLength = 0;
  let uploadCount = 0;

  return {
    shouldUpload: (nextKey) => nextKey !== currentKey,
    recordUpload: (key, bytes) => {
      currentKey = key;
      byteLength = bytes;
      uploadCount += 1;
    },
    clear: () => {
      currentKey = null;
      byteLength = 0;
    },
    getAtlasKey: () => currentKey,
    getByteLength: () => byteLength,
    getUploadCount: () => uploadCount,
  };
}

export function buildTt209mSwitcherEntries(
  registry: readonly ModelEntryMeta[] = MODEL_REGISTRY,
): readonly ModelEntryMeta[] {
  for (let i = 0; i < registry.length; i++) {
    if (registry[i]!.id === 'tt209m') {
      return registry;
    }
  }
  return Object.freeze([...registry, TT209M_STANDALONE_MODEL_META]);
}

// ============================================================================
// 2. FULL 7-VIEW HYBRID C+ BROWSER APP SHELL
// ============================================================================

export function createTt209mSpatialApp(
  host: HTMLElement,
  options: Tt209mAppMountOptions = {},
): Tt209mSpatialAppHandle {
  const session: TwoTower209mSession = createTt209mSession({
    viewId: options.initialView ?? 'macro',
    activeArmId: options.initialArm ?? 'arm3_dilution',
  });
  const spec = session.getSpec();
  const tour = createTt209mGuidedTour();

  let traces: Tt209mTracesBundle | null = null;
  let tracesError: string | null = null;
  let disposed = false;
  let contextLost = false;
  let mobileTelemetryOpen = false;
  let frameCount = 0;
  let glErrorCount = 0;
  let currentScene: Tt209mSpatialScene | null = null;
  let currentSceneKey = '';
  let uploadedSceneKey = '';
  let currentSnapshot: CameraSnapshot | null = null;
  let hoverHit: PickHit | null = null;
  let activePose: CameraPose = cloneCameraPose(
    TT209M_VIEW_DESCRIPTORS.find((d) => d.id === session.getState().viewId)!.defaultCameraPose,
  );

  const toCoreArmId = (armId: Tt209mArmId): Tt209mCoreArmId => {
    if (armId === 'arm2_nope_option2c') return 'arm2_nope';
    if (armId === 'arm3_b32_mbe') return 'arm3_dilution';
    return armId;
  };

  const syncLiveMiniForArmChange = (): void => {
    const st = session.getState();
    if (st.mbeLiveSimMode && session.getActiveBranch().armId !== toCoreArmId(st.activeArmId)) {
      session.runMiniMbeCheck();
    }
  };

  const atlasTracker = createTt209mAtlasTracker();

  // --- Root Shell DOM ---
  host.innerHTML = '';
  const shell = document.createElement('div');
  shell.className = 'tt209m-app-shell';
  shell.dataset.testid = 'tt209m-app-shell';
  host.appendChild(shell);

  // Top Bar
  const topBar = document.createElement('header');
  topBar.className = 'tt209m-topbar';
  topBar.dataset.testid = 'tt209m-topbar';

  const brand = document.createElement('div');
  brand.className = 'tt209m-brand';
  brand.innerHTML = `
    <span class="tt209m-brand-title">Small TwoTower 209M</span>
    <span class="tt209m-brand-sub">4+2 Arms · 500M · T1–T4 Audited</span>
  `;

  const viewTablist = document.createElement('div');
  viewTablist.className = 'tt209m-tablist';
  viewTablist.setAttribute('role', 'tablist');
  viewTablist.setAttribute('aria-label', 'Small TwoTower Views');

  const viewTabButtons: HTMLButtonElement[] = [];
  for (const desc of TT209M_VIEW_DESCRIPTORS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tt209m-view-tab';
    btn.setAttribute('role', 'tab');
    btn.dataset.testid = `tt209m-view-tab-${desc.id}`;
    btn.dataset.viewId = desc.id;
    btn.textContent = desc.shortLabel;
    viewTablist.appendChild(btn);
    viewTabButtons.push(btn);
  }

  const topActions = document.createElement('div');
  topActions.className = 'tt209m-top-actions';

  const bonusToggleBtn = document.createElement('button');
  bonusToggleBtn.type = 'button';
  bonusToggleBtn.className = 'tt209m-top-btn';
  bonusToggleBtn.dataset.testid = 'tt209m-ctrl-bonus-toggle';

  const tourBtn = document.createElement('button');
  tourBtn.type = 'button';
  tourBtn.className = 'tt209m-top-btn';
  tourBtn.dataset.testid = 'tt209m-tour-toggle';
  tourBtn.textContent = 'Guided Tour (16)';

  const drawerToggleBtn = document.createElement('button');
  drawerToggleBtn.type = 'button';
  drawerToggleBtn.className = 'tt209m-top-btn';
  drawerToggleBtn.dataset.testid = 'tt209m-drawer-toggle';
  drawerToggleBtn.textContent = 'Inspector & Ledger';

  const switcherHost = document.createElement('div');
  switcherHost.className = 'tt209m-switcher-host';
  const switcherHandle: ModelSwitcherHandle = mountModelSwitcher(switcherHost, {
    activeId: 'tt209m',
    baseUrl: options.baseUrl,
    theme: TT209M_APP_THEME,
    entries: buildTt209mSwitcherEntries(),
  });

  topActions.append(bonusToggleBtn, tourBtn, drawerToggleBtn, switcherHost);
  topBar.append(brand, viewTablist, topActions);
  shell.appendChild(topBar);

  // Arm Selector Bar
  const armBar = document.createElement('div');
  armBar.className = 'tt209m-armbar';
  armBar.dataset.testid = 'tt209m-armbar';
  // Compact native pickers keep all views and arms reachable in portrait.
  const viewSelect = document.createElement('select');
  viewSelect.dataset.testid = 'tt209m-view-select';
  viewSelect.setAttribute('aria-label', 'Spatial or chart view');
  for (const desc of TT209M_VIEW_DESCRIPTORS) {
    viewSelect.add(new Option(desc.shortLabel, desc.id));
  }
  const armSelect = document.createElement('select');
  armSelect.dataset.testid = 'tt209m-arm-select';
  armSelect.setAttribute('aria-label', 'Active arm');
  armBar.append(viewSelect, armSelect);
  const armButtons = new Map<Tt209mArmId, HTMLButtonElement>();
  for (const id of ALL_ARM_IDS) {
    const meta = spec.architectureSpec.arms[id];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'tt209m-arm-btn';
    btn.dataset.testid = `tt209m-arm-btn-${id}`;
    btn.dataset.armId = id;
    btn.textContent = `${meta.shortLabel}${meta.tier === 'bonus' ? ' +' : ''}`;
    armSelect.add(new Option(btn.textContent, id));
    armBar.appendChild(btn);
    armButtons.set(id, btn);
  }
  shell.appendChild(armBar);

  // Stage Area
  const stageWrap = document.createElement('main');
  stageWrap.className = 'tt209m-stage-wrap';
  shell.appendChild(stageWrap);

  const stage3d = document.createElement('div');
  stage3d.className = 'tt209m-3d-stage';
  stage3d.dataset.testid = 'tt209m-3d-stage';

  const canvas = document.createElement('canvas');
  canvas.className = 'tt209m-webgl-canvas';
  canvas.dataset.testid = 'tt209m-webgl-canvas';
  canvas.setAttribute('aria-label', 'Small TwoTower 3D Architecture Canvas');

  const webglFallback = document.createElement('div');
  webglFallback.className = 'tt209m-webgl-fallback';
  webglFallback.dataset.testid = 'tt209m-webgl-fallback';
  webglFallback.hidden = true;
  webglFallback.textContent = 'WebGL2 context unavailable on this device.';

  stage3d.append(canvas, webglFallback);

  const overlay: Tt209mSpatialOverlayHandle = createTt209mSpatialOverlay(stage3d);

  // Telemetry Card (compact bottom-left, collapsible on mobile <= 900px)
  const mobileTelToggle = document.createElement('button');
  mobileTelToggle.type = 'button';
  mobileTelToggle.className = 'tt209m-mobile-tel-toggle';
  mobileTelToggle.dataset.testid = 'tt209m-mobile-tel-toggle';
  mobileTelToggle.textContent = 'Stats';
  mobileTelToggle.setAttribute('aria-expanded', 'false');
  stage3d.appendChild(mobileTelToggle);

  const telemetryCard = document.createElement('section');
  telemetryCard.className = 'tt209m-telemetry-card';
  telemetryCard.dataset.testid = 'tt209m-telemetry-card';
  stage3d.appendChild(telemetryCard);

  const stage2d = document.createElement('div');
  stage2d.className = 'tt209m-2d-stage';
  stage2d.dataset.testid = 'tt209m-2d-stage';
  stage2d.hidden = true;

  // Stage Viewport holds 3D stage, 2D stage, and the docked Research Drawer strictly between Arm Bar and Bottom Dock/Tour
  const stageViewport = document.createElement('div');
  stageViewport.className = 'tt209m-stage-viewport';
  stageViewport.append(stage3d, stage2d);

  // Tour Banner
  const tourBanner = document.createElement('div');
  tourBanner.className = 'tt209m-tour-banner';
  tourBanner.dataset.testid = 'tt209m-tour-banner';
  tourBanner.hidden = true;

  // Bottom Control Dock
  const controlDock = document.createElement('div');
  controlDock.className = 'tt209m-control-dock';
  controlDock.dataset.testid = 'tt209m-control-dock';

  stageWrap.append(stageViewport, tourBanner, controlDock);

  const drawer: Tt209mResearchDrawerHandle = createTt209mResearchDrawer(stageViewport, session, {
    onStateChanged: () => {
      syncUi();
      scheduleRender();
    },
    onCloseRequested: () => {
      drawer.setOpen(false);
      syncUi();
      scheduleRender();
    },
  });

  // --- WebGL2 Device & 5 Frozen Passes ---
  let device: RenderDevice | null = null;
  let passes: {
    readonly solids: SolidsPass;
    readonly lines: LinesPass;
    readonly ribbons: RibbonsPass;
    readonly flatFlow: FlatFlowRibbonsPass;
    readonly sheets: SheetsPass;
  } | null = null;

  const initWebGl = (): void => {
    try {
      device = new RenderDevice(canvas);
      const gl = device.gl;
      passes = {
        solids: new SolidsPass(gl),
        lines: new LinesPass(gl),
        ribbons: new RibbonsPass(gl),
        flatFlow: new FlatFlowRibbonsPass(gl),
        sheets: new SheetsPass(gl),
      };
      webglFallback.hidden = true;
      uploadedSceneKey = '';
      atlasTracker.clear();
    } catch {
      webglFallback.hidden = false;
      webglFallback.textContent = 'WebGL2 context unavailable on this device.';
      device = null;
      passes = null;
    }
  };
  initWebGl();

  // --- Scene Rebuild & Render Frame ---
  const ensure3DScene = (): Tt209mSpatialScene | null => {
    const state = session.getState();
    if (!isTt209mSpatial3DView(state.viewId)) {
      currentScene = null;
      currentSceneKey = '';
      uploadedSceneKey = '';
      atlasTracker.clear();
      return null;
    }
    const activeBranch = session.getActiveBranch();
    const key = [
      state.viewId,
      state.activeArmId,
      state.compareArmId,
      state.selectedLayer,
      state.divergenceRef,
      state.niahCondition,
      state.showE1bCompanion ? 1 : 0,
      state.bridgeSubmode,
      state.mbePolicy,
      state.mbeRollbackMode,
      state.mbeLiveSimMode ? `1:${activeBranch.id}:${activeBranch.armId}:${activeBranch.stepCount}` : '0',
      traces ? 'T' : 'S',
    ].join('|');

    if (currentScene && currentSceneKey === key) {
      return currentScene;
    }
    currentScene = buildTt209mSpatialScene(
      state.viewId,
      spec,
      state,
      traces,
      activeBranch.mbeRollback,
    );
    currentSceneKey = key;
    return currentScene;
  };

  const renderFrame = (): void => {
    if (disposed || contextLost) return;
    const state = session.getState();

    if (!isTt209mSpatial3DView(state.viewId)) {
      overlay.update({ visible: false, scene: null, snapshot: null, hoverHit: null });
      return;
    }

    const scene = ensure3DScene();
    if (!scene || !device || !passes) {
      return;
    }

    const rect = stage3d.getBoundingClientRect();
    const hostW = Math.max(1, Math.round(rect.width || host.clientWidth || 1280));
    const hostH = Math.max(1, Math.round(rect.height || host.clientHeight || 720));
    const dpr = typeof window !== 'undefined' ? Math.min(2, window.devicePixelRatio || 1) : 1;
    const metrics = makeViewportMetrics(rect.left || 0, rect.top || 0, hostW, hostH, dpr, 0, 0);
    // Keep the user's orbit and relative zoom when switching to a narrow canvas.
    const home = scene.defaultCameraPose;
    const fit = fitPerspectiveToBounds(
      scene.bounds, home.azimuthDeg, home.elevationDeg, hostW, hostH, home.fovDeg, 0.94,
    );
    const snapshot = buildCameraSnapshot(
      { ...activePose, distance: activePose.distance * Math.max(1, fit.distance / home.distance) },
      scene.bounds,
      metrics,
    );
    currentSnapshot = snapshot;

    const fb = device.ensureSize(metrics);
    if (uploadedSceneKey !== currentSceneKey) {
      passes.solids.upload(scene.solids, scene.solidCount);
      passes.lines.upload(scene.lines, scene.lineCount);
      passes.ribbons.upload(scene.ribbons, scene.ribbonCount);
      passes.sheets.upload(scene.sheets, scene.sheetCount, scene.sheetBasis, scene.sheetReveal);
      passes.flatFlow.upload(scene.flatFlowVertices, scene.flatFlowIndices);
      uploadedSceneKey = currentSceneKey;
    }

    if (atlasTracker.shouldUpload(scene.atlasKey)) {
      passes.sheets.uploadValueAtlas(scene.atlas.width, scene.atlas.height, scene.atlas.data);
      atlasTracker.recordUpload(scene.atlasKey, scene.atlas.data.byteLength);
    }

    device.beginFrame(fb);
    passes.solids.draw(snapshot.viewProj);
    passes.sheets.draw(snapshot.viewProj);
    passes.lines.draw(snapshot.viewProj, fb.vpWidth, fb.vpHeight, metrics.dpr, snapshot.eye);
    passes.ribbons.draw(snapshot.viewProj);
    passes.flatFlow.draw(snapshot.viewProj, -1);
    device.endFrame(fb);

    const err = device.gl.getError();
    if (err !== device.gl.NO_ERROR) {
      glErrorCount += 1;
    }
    frameCount += 1;

    overlay.update({
      visible: true,
      scene,
      snapshot,
      hoverHit,
    });
  };

  const rafScheduler = createTt209mIdleRafScheduler({
    onFrame: renderFrame,
  });

  const scheduleRender = (): void => {
    if (disposed) return;
    if (!isTt209mSpatial3DView(session.getState().viewId)) {
      rafScheduler.stop();
      return;
    }
    rafScheduler.requestOneShot();
  };

  // --- UI Synchronization ---
  const renderTelemetryCard = (scene: Tt209mSpatialScene | null): void => {
    if (!scene) {
      telemetryCard.hidden = true;
      mobileTelToggle.hidden = true;
      return;
    }
    telemetryCard.hidden = false;
    mobileTelToggle.hidden = false;
    telemetryCard.classList.toggle('is-mobile-open', mobileTelemetryOpen);
    mobileTelToggle.setAttribute('aria-expanded', String(mobileTelemetryOpen));
    mobileTelToggle.textContent = mobileTelemetryOpen ? 'Hide Stats' : 'Stats';
    const rows = scene.summaryMetrics
      .map(
        (m) =>
          `<div class="tt209m-tel-row" data-tone="${escapeHtml(m.tone ?? 'neutral')}"><span>${escapeHtml(
            m.label,
          )}</span><strong>${escapeHtml(m.value)}</strong></div>`,
      )
      .join('');
    const traceWarnHtml = tracesError
      ? `<div class="tt209m-tel-row" data-tone="warn"><span>Trace Load Warning</span><strong>${escapeHtml(tracesError)}</strong></div>`
      : '';
    telemetryCard.innerHTML = `
      <div class="tt209m-tel-head">
        <strong>${escapeHtml(scene.title)}</strong>
        <span class="tt209m-badge tt209m-badge-${escapeHtml(scene.epistemicBadge.toLowerCase())}">${escapeHtml(scene.epistemicBadge)}</span>
      </div>
      <div class="tt209m-tel-sub">${escapeHtml(scene.subtitle)}</div>
      <div class="tt209m-tel-rows">${rows}${traceWarnHtml}</div>
    `;
  };

  const renderControlDock = (): void => {
    const state = session.getState();
    const visibleArms = session.getVisibleArmIds();
    const activeCoreArm = toCoreArmId(state.activeArmId);

    if (state.viewId === 'macro') {
      controlDock.innerHTML = `
        <label class="tt209m-dock-field">
          <span>Layer <b>L${state.selectedLayer}</b></span>
          <input type="range" min="0" max="23" value="${state.selectedLayer}" data-testid="tt209m-ctrl-layer" data-dock-range="layer" />
        </label>
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.divergenceRef === 'vsTowerA' ? 'is-active' : ''}" data-testid="tt209m-ctrl-div-towera" data-dock-act="div:vsTowerA">vs Tower A</button>
          <button type="button" class="tt209m-dock-btn ${state.divergenceRef === 'vsTowerBInit' ? 'is-active' : ''}" data-testid="tt209m-ctrl-div-init" data-dock-act="div:vsTowerBInit">vs Case B Init (2.88× ln_2 vs Arm 1)</button>
        </div>
      `;
    } else if (state.viewId === 'splicing') {
      const compareOptions = visibleArms
        .map(
          (id) =>
            `<option value="${escapeHtml(id)}" ${id === state.compareArmId ? 'selected' : ''}>Compare: ${escapeHtml(spec.architectureSpec.arms[id].shortLabel)}</option>`,
        )
        .join('');
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.niahCondition === 'contiguous' ? 'is-active' : ''}" data-testid="tt209m-ctrl-cond-contiguous" data-dock-act="cond:contiguous">Contiguous</button>
          <button type="button" class="tt209m-dock-btn ${state.niahCondition === 'spliced_4x240' ? 'is-active' : ''}" data-testid="tt209m-ctrl-cond-spliced" data-dock-act="cond:spliced_4x240">Spliced 4×240</button>
          <button type="button" class="tt209m-dock-btn ${state.niahCondition === 'reordered_0to2' ? 'is-active' : ''}" data-testid="tt209m-ctrl-cond-reordered" data-dock-act="cond:reordered_0to2">Reordered 0→2</button>
        </div>
        <select class="tt209m-dock-select" data-testid="tt209m-ctrl-compare-arm" data-dock-select="compare">${compareOptions}</select>
        <button type="button" class="tt209m-dock-btn ${state.showE1bCompanion ? 'is-active' : ''}" data-testid="tt209m-ctrl-e1b-toggle" data-dock-act="toggle:e1b">E1b 4×256 Companion</button>
      `;
    } else if (state.viewId === 'bridge_dct') {
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.bridgeSubmode === 'bridge' ? 'is-active' : ''}" data-testid="tt209m-ctrl-sub-bridge" data-dock-act="sub:bridge">Case B Rank-256 Bridge</button>
          <button type="button" class="tt209m-dock-btn ${state.bridgeSubmode === 'dct_d4' ? 'is-active' : ''}" data-testid="tt209m-ctrl-sub-dct" data-dock-act="sub:dct_d4">DCT-II Slots &amp; D4 beta/tau</button>
        </div>
        <label class="tt209m-dock-field">
          <span>Layer <b>L${state.selectedLayer}</b></span>
          <input type="range" min="0" max="23" value="${state.selectedLayer}" data-testid="tt209m-ctrl-layer" data-dock-range="layer" />
        </label>
      `;
    } else if (state.viewId === 'mbe_rollback') {
      const hasZeroRight =
        state.activeArmId !== 'arm1_rope' && state.activeArmId !== 'arm3_b32_mbe';
      const tiledLabel =
        state.activeArmId === 'arm3_b32_mbe'
          ? 'Native 33-Slot'
          : state.activeArmId === 'arm1_rope'
            ? 'RoPE 2B'
            : 'Tiled Slots';
      const tiledActive = !hasZeroRight || state.mbePolicy === 'tiled';
      const zeroActive = hasZeroRight && state.mbePolicy === 'zero_right_slot';
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${tiledActive ? 'is-active' : ''}" data-testid="tt209m-ctrl-mbe-tiled" data-dock-act="mbePolicy:tiled">${escapeHtml(tiledLabel)}</button>
          <button type="button" class="tt209m-dock-btn ${zeroActive ? 'is-active' : ''}" data-testid="tt209m-ctrl-mbe-zero" data-dock-act="mbePolicy:zero_right_slot" ${
            hasZeroRight
              ? ''
              : 'disabled title="Not applicable: this arm already uses native RoPE or 33-slot DCT-II without 17-slot collision"'
          }>zero_right_slot Rescue</button>
        </div>
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.mbeRollbackMode === 'exact' ? 'is-active' : ''}" data-testid="tt209m-ctrl-rb-exact" data-dock-act="rb:exact">Exact prev_block_delta_c</button>
          <button type="button" class="tt209m-dock-btn ${state.mbeRollbackMode === 'naive' ? 'is-active' : ''}" data-testid="tt209m-ctrl-rb-naive" data-dock-act="rb:naive">Naive Truncation</button>
        </div>
        <button type="button" class="tt209m-dock-btn ${state.mbeLiveSimMode ? 'is-active' : ''}" data-testid="tt209m-ctrl-mbe-livesim" data-dock-act="toggle:mbeLive">T3 Live Mini Rollback (${escapeHtml(activeCoreArm)})</button>
      `;
    } else if (state.viewId === 'repair') {
      const hasIterTrace = state.e3aItemIdx === 0;
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.e3aItemIdx === 0 ? 'is-active' : ''}" data-testid="tt209m-ctrl-e3a-item0" data-dock-act="e3aItem:0">Fact Reversal (#0)</button>
          <button type="button" class="tt209m-dock-btn ${state.e3aItemIdx === 1 ? 'is-active' : ''}" data-testid="tt209m-ctrl-e3a-item1" data-dock-act="e3aItem:1">Paired Tag (#100)</button>
        </div>
        <label class="tt209m-dock-field ${hasIterTrace ? '' : 'is-disabled'}" ${
          hasIterTrace ? '' : 'title="Item #100 has single-pass logits only — select Fact Reversal (#0) for T=16 replay"'
        }>
          <span>${hasIterTrace ? `T=16 Step <b>${state.e3aStep + 1}</b>` : 'Single-Pass Only'}</span>
          <input type="range" min="0" max="15" value="${state.e3aStep}" data-testid="tt209m-ctrl-e3a-step" data-dock-range="e3aStep" ${
            hasIterTrace ? '' : 'disabled'
          } />
        </label>
      `;
    } else if (state.viewId === 'samplers') {
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.samplerKind === 'static_t16' ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-static" data-dock-act="smp:static_t16">Static T=16</button>
          <button type="button" class="tt209m-dock-btn ${state.samplerKind === 's2d2_reject_only' ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-s2d2" data-dock-act="smp:s2d2_reject_only">S2D2 reject_only</button>
          <button type="button" class="tt209m-dock-btn ${state.samplerKind === 'edlm_k8' ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-edlm" data-dock-act="smp:edlm_k8">EDLM k=8</button>
        </div>
        <label class="tt209m-dock-field">
          <span>Block <b>B${state.samplerBlockIdx}</b></span>
          <input type="range" min="0" max="15" value="${state.samplerBlockIdx}" data-testid="tt209m-ctrl-smp-block" data-dock-range="samplerBlock" />
        </label>
        <button type="button" class="tt209m-dock-btn" data-testid="tt209m-ctrl-smp-run-mini" data-dock-act="runMiniSampler">Run T3 Mini Sampler</button>
      `;
    } else {
      controlDock.innerHTML = `
        <span class="tt209m-dock-note">Stage D 4+2 Arm Matrix · EXPLORATORY Arm 1 WSD 1B–3B · T1 0 B-Diff Safetensors &amp; Zero-Weight Proof${
          tracesError ? ` · Trace warning: ${escapeHtml(tracesError)}` : ''
        }</span>
      `;
    }
  };

  const renderTourBanner = (): void => {
    const tState = tour.getState();
    tourBanner.hidden = !tState.active;
    if (!tState.active) {
      tourBanner.innerHTML = '';
      return;
    }
    const beat = tState.currentBeat;
    tourBanner.innerHTML = `
      <div class="tt209m-tour-meta">
        <span class="tt209m-badge tt209m-badge-${escapeHtml(beat.badge.toLowerCase())}">${escapeHtml(beat.badge)}</span>
        <strong>Beat ${tState.currentIndex + 1} / ${tState.totalBeats} · ${escapeHtml(beat.title)}</strong>
      </div>
      <p class="tt209m-tour-text">${escapeHtml(beat.narration)}</p>
      <div class="tt209m-tour-btns">
        <button type="button" class="tt209m-dock-btn" data-testid="tt209m-tour-prev" data-tour-act="prev">Prev</button>
        <button type="button" class="tt209m-dock-btn is-active" data-testid="tt209m-tour-next" data-tour-act="next">Next</button>
        <button type="button" class="tt209m-dock-btn" data-testid="tt209m-tour-exit" data-tour-act="exit">Exit Tour</button>
      </div>
    `;
  };

  const syncUi = (opts?: { readonly preserveDock?: boolean }): void => {
    const state = session.getState();

    // Tabs & roving tabindex
    const activeTabIdx = TT209M_VIEW_DESCRIPTORS.findIndex((d) => d.id === state.viewId);
    viewTabButtons.forEach((btn, idx) => {
      const selected = idx === activeTabIdx;
      btn.setAttribute('aria-selected', String(selected));
      btn.classList.toggle('is-active', selected);
    });
    syncRovingTabindex(viewTabButtons, Math.max(0, activeTabIdx));
    viewSelect.value = state.viewId;

    // Bonus arms visibility
    bonusToggleBtn.textContent = state.showBonusArms ? '4 Core + 2 Bonus' : '4 Core Only';
    bonusToggleBtn.setAttribute('aria-pressed', String(state.showBonusArms));
    bonusToggleBtn.classList.toggle('is-active', state.showBonusArms);

    tourBtn.setAttribute('aria-pressed', String(tour.getState().active));
    tourBtn.classList.toggle('is-active', tour.getState().active);

    drawerToggleBtn.setAttribute('aria-expanded', String(drawer.isOpen()));
    drawerToggleBtn.classList.toggle('is-active', drawer.isOpen());

    armButtons.forEach((btn, id) => {
      const isBonus = !CORE_ARM_IDS.includes(id as typeof CORE_ARM_IDS[number]);
      btn.hidden = isBonus && !state.showBonusArms;
      const isAct = id === state.activeArmId;
      btn.classList.toggle('is-active', isAct);
      btn.setAttribute('aria-pressed', String(isAct));
    });
    for (const option of armSelect.options) {
      option.disabled = option.hidden = armButtons.get(option.value as Tt209mArmId)!.hidden;
    }
    armSelect.value = state.activeArmId;

    if (isTt209mSpatial3DView(state.viewId)) {
      stage3d.hidden = false;
      stage2d.hidden = true;
      const scene = ensure3DScene();
      renderTelemetryCard(scene);
    } else {
      rafScheduler.stop();
      atlasTracker.clear();
      currentScene = null;
      currentSceneKey = '';
      uploadedSceneKey = '';
      stage3d.hidden = true;
      stage2d.hidden = false;
      telemetryCard.hidden = true;
      mobileTelToggle.hidden = true;
      overlay.update({ visible: false, scene: null, snapshot: null, hoverHit: null });
      renderTt209mNative2DView(
        stage2d,
        state.viewId,
        spec,
        state,
        traces,
        session.getActiveBranch().samplerRun,
        tracesError,
      );
    }

    if (!opts?.preserveDock) {
      renderControlDock();
    }
    renderTourBanner();
    drawer.update(traces, tracesError);
  };

  const applyViewChange = (nextView: Tt209mViewId): void => {
    const prevView = session.getState().viewId;
    session.patchState({ viewId: nextView });
    if (prevView !== nextView) {
      hoverHit = null;
      activePose = cloneCameraPose(
        TT209M_VIEW_DESCRIPTORS.find((d) => d.id === nextView)!.defaultCameraPose,
      );
    }
    syncUi();
    scheduleRender();
  };

  const applyTourBeat = (): void => {
    const beat = tour.getState().currentBeat;
    const prevView = session.getState().viewId;
    session.patchState({
      viewId: beat.viewId,
      activeArmId: beat.activeArmId,
      ...(beat.compareArmId ? { compareArmId: beat.compareArmId } : {}),
      ...beat.statePatch,
    });
    syncLiveMiniForArmChange();
    if (prevView !== beat.viewId) {
      activePose = cloneCameraPose(
        TT209M_VIEW_DESCRIPTORS.find((d) => d.id === beat.viewId)!.defaultCameraPose,
      );
    }
    if (beat.openDrawerTab) {
      drawer.setTab(beat.openDrawerTab);
      drawer.setOpen(true);
    } else {
      drawer.setOpen(false);
    }
    syncUi();
    scheduleRender();
  };

  // --- Event Listeners ---
  const onViewTabClick = (ev: MouseEvent): void => {
    const btn = (ev.target as HTMLElement | null)?.closest<HTMLButtonElement>('[data-view-id]');
    if (!btn || !btn.dataset.viewId) return;
    applyViewChange(btn.dataset.viewId as Tt209mViewId);
  };

  const onViewTabKeydown = (ev: KeyboardEvent): void => {
    handleTablistKeydown(viewTabButtons, ev, (_tab, nextIdx) => {
      const targetView = TT209M_VIEW_DESCRIPTORS[nextIdx]?.id;
      if (targetView) applyViewChange(targetView);
    });
  };

  const applyArmChange = (activeArmId: Tt209mArmId): void => {
    session.patchState({ activeArmId });
    syncLiveMiniForArmChange();
    syncUi();
    scheduleRender();
  };

  const onArmBarClick = (ev: MouseEvent): void => {
    const btn = (ev.target as HTMLElement | null)?.closest<HTMLButtonElement>('[data-arm-id]');
    if (btn?.dataset.armId) applyArmChange(btn.dataset.armId as Tt209mArmId);
  };
  const onViewSelect = (): void => applyViewChange(viewSelect.value as Tt209mViewId);
  const onArmSelect = (): void => applyArmChange(armSelect.value as Tt209mArmId);

  const onBonusToggle = (): void => {
    session.patchState({ showBonusArms: !session.getState().showBonusArms });
    syncLiveMiniForArmChange();
    syncUi();
    scheduleRender();
  };

  const onMobileTelToggle = (): void => {
    mobileTelemetryOpen = !mobileTelemetryOpen;
    syncUi();
  };

  const onDrawerToggle = (): void => {
    drawer.setOpen(!drawer.isOpen());
    syncUi();
    scheduleRender();
  };

  const onTourToggle = (): void => {
    if (tour.getState().active) {
      const restore = tour.exit();
      if (restore) {
        session.patchState(restore.sessionState);
        drawer.setTab(restore.drawerTab);
        drawer.setOpen(restore.drawerOpen);
        if (restore.cameraPose) activePose = cloneCameraPose(restore.cameraPose);
      }
      syncUi();
      scheduleRender();
    } else {
      tour.start({
        sessionState: session.getState(),
        drawerOpen: drawer.isOpen(),
        drawerTab: drawer.getTab(),
        cameraPose: cloneCameraPose(activePose),
      });
      applyTourBeat();
    }
  };

  const onTourBannerClick = (ev: MouseEvent): void => {
    const btn = (ev.target as HTMLElement | null)?.closest<HTMLElement>('[data-tour-act]');
    if (!btn) return;
    const act = btn.dataset.tourAct;
    if (act === 'next') {
      tour.next();
      applyTourBeat();
    } else if (act === 'prev') {
      tour.prev();
      applyTourBeat();
    } else if (act === 'exit') {
      onTourToggle();
    }
  };

  const onControlDockInput = (ev: Event): void => {
    const target = ev.target as HTMLInputElement | HTMLSelectElement | null;
    if (!target) return;
    if (target.dataset.dockRange === 'layer') {
      const nextLayer = Number(target.value);
      session.patchState({ selectedLayer: nextLayer });
      const labelEl = target.closest('.tt209m-dock-field')?.querySelector('b');
      if (labelEl) labelEl.textContent = `L${nextLayer}`;
      syncUi({ preserveDock: true });
      scheduleRender();
    } else if (target.dataset.dockRange === 'e3aStep') {
      const nextStep = Number(target.value);
      session.patchState({ e3aStep: nextStep });
      const labelEl = target.closest('.tt209m-dock-field')?.querySelector('b');
      if (labelEl) labelEl.textContent = String(nextStep + 1);
      syncUi({ preserveDock: true });
    } else if (target.dataset.dockRange === 'samplerBlock') {
      const nextBlk = Number(target.value);
      session.patchState({ samplerBlockIdx: nextBlk });
      const labelEl = target.closest('.tt209m-dock-field')?.querySelector('b');
      if (labelEl) labelEl.textContent = `B${nextBlk}`;
      syncUi({ preserveDock: true });
    } else if (target.dataset.dockSelect === 'compare') {
      session.patchState({ compareArmId: target.value as Tt209mArmId });
      syncUi();
      scheduleRender();
    }
  };

  const onControlDockClick = (ev: MouseEvent): void => {
    const btn = (ev.target as HTMLElement | null)?.closest<HTMLButtonElement>('[data-dock-act]');
    if (!btn || !btn.dataset.dockAct || btn.disabled) return;
    const act = btn.dataset.dockAct;
    if (act === 'div:vsTowerA') session.patchState({ divergenceRef: 'vsTowerA' });
    else if (act === 'div:vsTowerBInit') session.patchState({ divergenceRef: 'vsTowerBInit' });
    else if (act.startsWith('cond:')) {
      session.patchState({ niahCondition: act.slice(5) as 'contiguous' | 'spliced_4x240' | 'reordered_0to2' });
    } else if (act === 'toggle:e1b') {
      session.patchState({ showE1bCompanion: !session.getState().showE1bCompanion });
    } else if (act === 'sub:bridge') {
      session.patchState({ bridgeSubmode: 'bridge' });
    } else if (act === 'sub:dct_d4') {
      session.patchState({ bridgeSubmode: 'dct_d4' });
    } else if (act.startsWith('mbePolicy:')) {
      session.patchState({ mbePolicy: act.slice(10) as 'tiled' | 'zero_right_slot' });
    } else if (act.startsWith('rb:')) {
      session.patchState({ mbeRollbackMode: act.slice(3) as 'exact' | 'naive' });
    } else if (act === 'toggle:mbeLive') {
      const next = !session.getState().mbeLiveSimMode;
      session.patchState({ mbeLiveSimMode: next });
      if (next) session.runMiniMbeCheck();
    } else if (act === 'e3aItem:0') {
      session.patchState({ e3aItemIdx: 0 });
    } else if (act === 'e3aItem:1') {
      session.patchState({ e3aItemIdx: 1 });
    } else if (act.startsWith('smp:')) {
      session.patchState({ samplerKind: act.slice(4) as 'static_t16' | 's2d2_reject_only' | 'edlm_k8' });
    } else if (act === 'runMiniSampler') {
      session.runMiniSampler();
    }
    syncUi();
    scheduleRender();
  };

  // Pointer Orbit / Pan / Wheel / Pick
  let dragMode: 'none' | 'orbit' | 'pan' = 'none';
  let lastX = 0;
  let lastY = 0;
  let downX = 0;
  let downY = 0;

  const onPointerDown = (ev: PointerEvent): void => {
    if (ev.button === 2 || ev.shiftKey) dragMode = 'pan';
    else dragMode = 'orbit';
    lastX = ev.clientX;
    lastY = ev.clientY;
    downX = ev.clientX;
    downY = ev.clientY;
  };

  const onPointerMove = (ev: PointerEvent): void => {
    if (dragMode !== 'none') {
      const dx = ev.clientX - lastX;
      const dy = ev.clientY - lastY;
      lastX = ev.clientX;
      lastY = ev.clientY;
      if (dragMode === 'orbit') {
        activePose = orbitCameraByCssDelta(activePose, dx, dy);
      } else if (currentSnapshot) {
        activePose = panCameraByCssDelta(activePose, currentSnapshot, dx, dy);
      }
      scheduleRender();
      return;
    }

    if (currentScene && currentSnapshot && currentScene.pickBoxes.length > 0) {
      const ray = clientPointToRay(ev.clientX, ev.clientY, currentSnapshot);
      const hit = pickMacroBay(ray, currentScene.pickBoxes, []);
      if (hit?.partId !== hoverHit?.partId) {
        hoverHit = hit;
        overlay.update({
          visible: isTt209mSpatial3DView(session.getState().viewId),
          scene: currentScene,
          snapshot: currentSnapshot,
          hoverHit,
        });
      }
    }
  };

  const onPointerUp = (ev: PointerEvent): void => {
    const moved = Math.hypot(ev.clientX - downX, ev.clientY - downY);
    const wasOrbit = dragMode === 'orbit';
    dragMode = 'none';
    if (
      wasOrbit &&
      moved < 4 &&
      session.getState().viewId === 'macro' &&
      currentScene &&
      currentSnapshot &&
      currentScene.pickBoxes.length > 0
    ) {
      const ray = clientPointToRay(ev.clientX, ev.clientY, currentSnapshot);
      const hit = pickMacroBay(ray, currentScene.pickBoxes, []);
      if (hit && hit.bayId >= 0) {
        const layer = hit.bayId % 100;
        if (layer >= 0 && layer < 24) {
          session.patchState({ selectedLayer: layer });
          syncUi();
          scheduleRender();
        }
      }
    }
  };

  const zoom = (factor: number): void => {
    const nextDist = Math.max(
      MIN_CAMERA_DISTANCE,
      Math.min(MAX_CAMERA_DISTANCE, activePose.distance * factor),
    );
    activePose = zoomPerspectiveDistance(activePose, nextDist / Math.max(1e-4, activePose.distance));
    scheduleRender();
  };

  const onWheel = (ev: WheelEvent): void => {
    ev.preventDefault();
    zoom(Math.exp(ev.deltaY * 0.0012));
  };

  const onContextMenu = (ev: MouseEvent): void => {
    ev.preventDefault();
  };

  const onContextLost = (ev: Event): void => {
    ev.preventDefault();
    contextLost = true;
    rafScheduler.stop();
    // Do NOT invoke gl.delete*() on invalidated lost-context handles; drop references cleanly
    device?.markLost(true);
    device = null;
    passes = null;
    uploadedSceneKey = '';
    atlasTracker.clear();
    webglFallback.hidden = false;
    webglFallback.textContent = 'WebGL2 context lost — waiting to restore...';
  };

  const onContextRestored = (): void => {
    contextLost = false;
    initWebGl();
    syncUi();
    scheduleRender();
  };

  const onWindowKeydown = (ev: KeyboardEvent): void => {
    if (ev.defaultPrevented || ev.metaKey || ev.ctrlKey || ev.altKey) return;
    if (isEditableShortcutTarget(ev.target as HTMLElement | null)) return;

    if (ev.key === 'Escape') {
      if (drawer.isOpen()) {
        ev.preventDefault();
        drawer.setOpen(false);
        syncUi();
        scheduleRender();
      } else if (tour.getState().active) {
        ev.preventDefault();
        onTourToggle();
      }
      return;
    }

    const keyLower = ev.key.toLowerCase();
    if (keyLower === 'i') {
      ev.preventDefault();
      onDrawerToggle();
      return;
    }
    if (keyLower === 't') {
      ev.preventDefault();
      onTourToggle();
      return;
    }
    if (keyLower === 'r') {
      const viewId = session.getState().viewId;
      if (isTt209mSpatial3DView(viewId)) {
        ev.preventDefault();
        activePose = cloneCameraPose(
          TT209M_VIEW_DESCRIPTORS.find((d) => d.id === viewId)!.defaultCameraPose,
        );
        scheduleRender();
      }
      return;
    }

    if (tour.getState().active) {
      if (ev.key === 'ArrowRight') {
        ev.preventDefault();
        tour.next();
        applyTourBeat();
        return;
      }
      if (ev.key === 'ArrowLeft') {
        ev.preventDefault();
        tour.prev();
        applyTourBeat();
        return;
      }
      if (ev.key === 'Home') {
        ev.preventDefault();
        tour.goTo(0);
        applyTourBeat();
        return;
      }
      if (ev.key === 'End') {
        ev.preventDefault();
        tour.goTo(tour.getState().totalBeats - 1);
        applyTourBeat();
        return;
      }
      return;
    }

    if (/^[1-7]$/.test(ev.key)) {
      const targetView = TT209M_VIEW_DESCRIPTORS[Number(ev.key) - 1]?.id;
      if (targetView) {
        ev.preventDefault();
        applyViewChange(targetView);
      }
    }
  };

  const onResize = (): void => {
    scheduleRender();
  };

  viewTablist.addEventListener('click', onViewTabClick);
  viewTablist.addEventListener('keydown', onViewTabKeydown);
  armBar.addEventListener('click', onArmBarClick);
  viewSelect.addEventListener('change', onViewSelect);
  armSelect.addEventListener('change', onArmSelect);
  bonusToggleBtn.addEventListener('click', onBonusToggle);
  mobileTelToggle.addEventListener('click', onMobileTelToggle);
  drawerToggleBtn.addEventListener('click', onDrawerToggle);
  tourBtn.addEventListener('click', onTourToggle);
  tourBanner.addEventListener('click', onTourBannerClick);
  controlDock.addEventListener('input', onControlDockInput);
  controlDock.addEventListener('change', onControlDockInput);
  controlDock.addEventListener('click', onControlDockClick);
  const unbindGestures = bindCanvasGestures(canvas, {
    onPointerDown,
    onPointerMove,
    onPointerUp,
    cancelDrag() {
      dragMode = 'none';
    },
    zoom,
  });
  canvas.addEventListener('wheel', onWheel, { passive: false });
  canvas.addEventListener('contextmenu', onContextMenu);
  canvas.addEventListener('webglcontextlost', onContextLost);
  canvas.addEventListener('webglcontextrestored', onContextRestored);
  if (typeof window !== 'undefined') {
    window.addEventListener('keydown', onWindowKeydown);
    window.addEventListener('resize', onResize);
  }

  // Debug Snapshot Handle
  const getSnapshot = (): Tt209mSpatialDebugSnapshot => {
    const state = session.getState();
    const tState = tour.getState();
    const mem = session.measureMemoryBytes();
    return {
      viewId: state.viewId,
      viewKind: isTt209mSpatial3DView(state.viewId) ? '3d' : '2d',
      activeArmId: state.activeArmId,
      compareArmId: state.compareArmId,
      selectedLayer: state.selectedLayer,
      showBonusArms: state.showBonusArms,
      tracesLoaded: traces !== null,
      glErrorCount,
      rafActive: rafScheduler.isActive(),
      frameCount,
      atlasKey: atlasTracker.getAtlasKey(),
      atlasByteLength: atlasTracker.getByteLength(),
      atlasUploadCount: atlasTracker.getUploadCount(),
      drawerOpen: drawer.isOpen(),
      drawerTab: drawer.getTab(),
      tourActive: tState.active,
      tourBeatIndex: tState.currentIndex,
      memoryTotalBytes: mem,
      memoryWithin12MiB: mem <= 12 * 1024 * 1024,
    };
  };

  const debugHandle: Tt209mSpatialDebugHandle = {
    get rafActive() {
      return rafScheduler.isActive();
    },
    getSnapshot,
  };
  if (typeof window !== 'undefined') {
    window.__tt209mSpatialDebug = debugHandle;
  }

  // Initial sync & render + lazy dynamic import of traces.json
  syncUi();
  scheduleRender();
  void loadTt209mTraces()
    .then((loaded) => {
      if (disposed) return;
      traces = loaded;
      tracesError = null;
      syncUi();
      scheduleRender();
    })
    .catch((err) => {
      if (disposed) return;
      tracesError = err instanceof Error ? err.message : 'Failed to load traces.json';
      syncUi();
    });

  const destroy = (): void => {
    if (disposed) return;
    disposed = true;
    rafScheduler.dispose();
    viewTablist.removeEventListener('click', onViewTabClick);
    viewTablist.removeEventListener('keydown', onViewTabKeydown);
    armBar.removeEventListener('click', onArmBarClick);
    viewSelect.removeEventListener('change', onViewSelect);
    armSelect.removeEventListener('change', onArmSelect);
    bonusToggleBtn.removeEventListener('click', onBonusToggle);
    mobileTelToggle.removeEventListener('click', onMobileTelToggle);
    drawerToggleBtn.removeEventListener('click', onDrawerToggle);
    tourBtn.removeEventListener('click', onTourToggle);
    tourBanner.removeEventListener('click', onTourBannerClick);
    controlDock.removeEventListener('input', onControlDockInput);
    controlDock.removeEventListener('change', onControlDockInput);
    controlDock.removeEventListener('click', onControlDockClick);
    unbindGestures();
    canvas.removeEventListener('wheel', onWheel);
    canvas.removeEventListener('contextmenu', onContextMenu);
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    if (typeof window !== 'undefined') {
      window.removeEventListener('keydown', onWindowKeydown);
      window.removeEventListener('resize', onResize);
      if (window.__tt209mSpatialDebug === debugHandle) {
        delete window.__tt209mSpatialDebug;
      }
    }
    passes?.solids.dispose();
    passes?.lines.dispose();
    passes?.ribbons.dispose();
    passes?.flatFlow.dispose();
    passes?.sheets.dispose();
    device?.dispose();
    overlay.destroy();
    drawer.destroy();
    switcherHandle.destroy();
    host.innerHTML = '';
  };

  return {
    destroy,
    dispose: destroy,
    getSnapshot,
    setView: applyViewChange,
    setArm: (armId) => {
      session.patchState({ activeArmId: armId });
      syncLiveMiniForArmChange();
      syncUi();
      scheduleRender();
    },
  };
}

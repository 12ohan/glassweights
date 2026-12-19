/** TT209M glass scenes (1–4) and native SVG instruments (5–7). */
import { GlassCameraController } from '../../render/glassCamera';
import { GlassSlabPass, StudioFloorPass } from '../../render/glassPasses';
import {
  aabbCorners, buildCameraSnapshot, fitPerspectiveToBounds, makeViewportMetrics, projectWorldToHostCss,
  type CameraPose, type CameraSnapshot,
} from '../../render/camera';
import { RenderDevice } from '../../render/device';
import { clientPointToRay, pickMacroBay, type PickHit } from '../../render/pick';
import {
  handleTablistKeydown,
  isEditableShortcutTarget,
  syncRovingTabindex,
} from '../../shared/a11y';
import { MODEL_REGISTRY, type ModelEntryMeta } from '../../shared/modelRegistry';
import { mountModelSwitcher, type ModelSwitcherHandle } from '../../shared/modelSwitcher';
import {
  readViewQueryParams,
  syncViewQueryParams,
  watchDevicePixelRatio,
} from '../../shared/playback';
import { loadTt209mTraces } from '../dataLoader';
import { buildTt209mSpatialScene, isTt209mSpatial3DView, TT209M_VIEW_DESCRIPTORS } from '../scene';
import type { Tt209mSpatialScene } from '../scene/types';
import { createTt209mSession, toCoreArm as toCoreArmId, liveRollbackMatches, TT209M_SESSION_RAM_CAP_BYTES, type TwoTower209mSession } from '../session';
import { createTt209mGuidedTour, TT209M_TOUR_ACTS } from '../story/guidedTour';
import {
  ALL_ARM_IDS,
  CORE_ARM_IDS,
  escapeHtml,
  type Tt209mArmId,
  type Tt209mTracesBundle,
  type Tt209mViewId,
} from '../types';
import { renderTt209mNative2DView } from './charts2d';
import { createTt209mResearchDrawer, type Tt209mResearchDrawerHandle } from './researchDrawer';
import { createTt209mSpatialOverlay, type Tt209mSpatialOverlayHandle } from './spatialOverlay';
import { createTt209mTimelinePlayer } from './timelinePlayback';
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

const VALID_TT209M_VIEW_IDS: readonly Tt209mViewId[] = TT209M_VIEW_DESCRIPTORS.map((d) => d.id);

export function resolveTt209mInitialQueryState(
  options: Tt209mAppMountOptions = {},
  search?: string,
): {
  readonly viewId: Tt209mViewId;
  readonly e3aStep?: number;
  readonly samplerBlockIdx?: number;
  readonly hadQuery: boolean;
} {
  const { view, step } = readViewQueryParams(search);
  const queryView =
    view && (VALID_TT209M_VIEW_IDS as readonly string[]).includes(view)
      ? (view as Tt209mViewId)
      : null;
  const viewId: Tt209mViewId = options.initialView ?? queryView ?? 'macro';
  const clampedStep = step !== null ? Math.max(0, Math.min(15, step)) : null;
  return {
    viewId,
    ...(viewId === 'repair' && clampedStep !== null ? { e3aStep: clampedStep } : {}),
    ...(viewId === 'samplers' && clampedStep !== null ? { samplerBlockIdx: clampedStep } : {}),
    hadQuery: view !== null || step !== null,
  };
}

// ============================================================================
// 2. FULL 7-VIEW HYBRID C+ BROWSER APP SHELL
// ============================================================================

export function createTt209mSpatialApp(
  host: HTMLElement,
  options: Tt209mAppMountOptions = {},
): Tt209mSpatialAppHandle {
  const initialQuery = resolveTt209mInitialQueryState(options);
  const session: TwoTower209mSession = createTt209mSession({
    viewId: initialQuery.viewId,
    activeArmId: options.initialArm ?? 'arm3_dilution',
    ...(initialQuery.e3aStep !== undefined ? { e3aStep: initialQuery.e3aStep } : {}),
    ...(initialQuery.samplerBlockIdx !== undefined
      ? { samplerBlockIdx: initialQuery.samplerBlockIdx }
      : {}),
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
  // A pan/orbit invalidates the ray, not the viewport. Keep accepting all
  // deltas before the next paint, even for coalesced pinch streams.
  let gestureMetrics: CameraSnapshot['metrics'] | undefined;
  let hoverHit: PickHit | null = null;
  const motion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const camera = new GlassCameraController(TT209M_VIEW_DESCRIPTORS[0].defaultCameraPose, motion.matches);
  let frameTime = 0, flowStart: number | null = null;
  let homeKey = '', homeWidth = 0, homeHeight = 0;
  let home: CameraPose | null = null;
  let poseGeneration = 0;
  let pendingPose: { pose: CameraPose; key: string; generation: number } | null = null;
  const poseKey = () => {
    const state = session.getState();
    return state.viewId === 'bridge_dct' ? state.bridgeSubmode : state.viewId;
  };
  let previousKey = poseKey();
  const resetPose = () => {
    poseGeneration++;
    pendingPose = null;
    home = null;
    frameTime = 0;
    flowStart = null;
    camera.snap(camera.pose);
  };

  const syncLiveMiniForArmChange = (): void => {
    const st = session.getState();
    if (st.mbeLiveSimMode && session.peekMbeRollback()?.armId !== toCoreArmId(st.activeArmId)) {
      session.runMiniMbeCheck();
    }
  };

  const syncUrlFromState = (): void => {
    const st = session.getState();
    const step =
      st.viewId === 'repair'
        ? st.e3aStep
        : st.viewId === 'samplers'
          ? st.samplerBlockIdx
          : null;
    syncViewQueryParams(st.viewId, step);
  };

  const hasRepairIterTrace = (): boolean => {
    const st = session.getState();
    return (
      st.e3aItemIdx === 0 &&
      Boolean(traces?.diffusionRepairTrace.e3a.items[0]?.byArm[st.activeArmId]?.iterativeUnmasking)
    );
  };

  const getRepairMaxStep = (): number => {
    const st = session.getState();
    const steps =
      traces?.diffusionRepairTrace.e3a.items[0]?.byArm[st.activeArmId]?.iterativeUnmasking?.steps;
    return steps && steps.length > 0 ? steps.length - 1 : 15;
  };

  const hasSamplerBlockTrace = (): boolean => {
    const st = session.getState();
    return Boolean(
      traces?.samplerTrace.byArm[st.activeArmId]?.samplers?.[st.samplerKind]?.blockSummaries?.length,
    );
  };

  const getSamplerMaxBlock = (): number => {
    const st = session.getState();
    const sums =
      traces?.samplerTrace.byArm[st.activeArmId]?.samplers?.[st.samplerKind]?.blockSummaries;
    return sums && sums.length > 0 ? sums.length - 1 : 15;
  };

  const syncDockPlaybackControls = (): void => {
    const st = session.getState();
    if (st.viewId === 'repair') {
      const hasIter = hasRepairIterTrace();
      const slider = controlDock.querySelector<HTMLInputElement>('[data-testid="tt209m-ctrl-e3a-step"]');
      if (slider) {
        slider.max = String(getRepairMaxStep());
        slider.value = String(st.e3aStep);
        slider.disabled = !hasIter;
        const b = slider.closest('.tt209m-dock-field')?.querySelector('b');
        if (b) b.textContent = String(st.e3aStep + 1);
      }
      const playBtn = controlDock.querySelector<HTMLButtonElement>('[data-testid="tt209m-ctrl-e3a-play"]');
      if (playBtn) {
        const playing = repairPlayer.isPlaying();
        playBtn.textContent = repairPlayer.getButtonLabel();
        playBtn.classList.toggle('is-active', playing);
        playBtn.setAttribute('aria-pressed', String(playing));
        playBtn.disabled = !hasIter;
      }
      const loopBtn = controlDock.querySelector<HTMLButtonElement>('[data-testid="tt209m-ctrl-e3a-loop"]');
      if (loopBtn) {
        const looping = repairPlayer.isLooping();
        loopBtn.classList.toggle('is-active', looping);
        loopBtn.setAttribute('aria-pressed', String(looping));
        loopBtn.disabled = !hasIter;
      }
    } else if (st.viewId === 'samplers') {
      const hasSmp = hasSamplerBlockTrace();
      const slider = controlDock.querySelector<HTMLInputElement>('[data-testid="tt209m-ctrl-smp-block"]');
      if (slider) {
        slider.max = String(getSamplerMaxBlock());
        slider.value = String(st.samplerBlockIdx);
        slider.disabled = !hasSmp;
        const field = slider.closest('.tt209m-dock-field');
        field?.classList.toggle('is-disabled', !hasSmp);
        const b = field?.querySelector('b');
        if (b) b.textContent = `B${st.samplerBlockIdx}`;
      }
      const playBtn = controlDock.querySelector<HTMLButtonElement>('[data-testid="tt209m-ctrl-smp-play"]');
      if (playBtn) {
        const playing = samplerPlayer.isPlaying();
        playBtn.textContent = samplerPlayer.getButtonLabel();
        playBtn.classList.toggle('is-active', playing);
        playBtn.setAttribute('aria-pressed', String(playing));
        playBtn.disabled = !hasSmp;
      }
      const loopBtn = controlDock.querySelector<HTMLButtonElement>('[data-testid="tt209m-ctrl-smp-loop"]');
      if (loopBtn) {
        const looping = samplerPlayer.isLooping();
        loopBtn.classList.toggle('is-active', looping);
        loopBtn.setAttribute('aria-pressed', String(looping));
        loopBtn.disabled = !hasSmp;
      }
    }
  };

  const repairPlayer = createTt209mTimelinePlayer({
    stepIntervalMs: 650,
    getIndex: () => session.getState().e3aStep,
    getMaxIndex: getRepairMaxStep,
    setIndex: (nextStep) => {
      session.patchState({ e3aStep: nextStep });
      syncUrlFromState();
    },
    canPlay: () => !disposed && !contextLost && session.getState().viewId === 'repair' && hasRepairIterTrace(),
    onStateChange: () => {
      if (disposed) return;
      syncUi({ preserveDock: true });
      syncDockPlaybackControls();
    },
  });

  const samplerPlayer = createTt209mTimelinePlayer({
    stepIntervalMs: 650,
    getIndex: () => session.getState().samplerBlockIdx,
    getMaxIndex: getSamplerMaxBlock,
    setIndex: (nextBlk) => {
      session.patchState({ samplerBlockIdx: nextBlk });
      syncUrlFromState();
    },
    canPlay: () =>
      !disposed && !contextLost && session.getState().viewId === 'samplers' && hasSamplerBlockTrace(),
    onStateChange: () => {
      if (disposed) return;
      syncUi({ preserveDock: true });
      syncDockPlaybackControls();
    },
  });

  const pauseAllPlayback = (pauseOpts?: { readonly silent?: boolean }): void => {
    repairPlayer.pause(pauseOpts);
    samplerPlayer.pause(pauseOpts);
    drawer.pausePlayback();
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
    <span class="tt209m-brand-title">Royer · TwoTower 209M</span>
    <span class="tt209m-brand-sub">4+2 arms · staged training</span>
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
  const hint = document.createElement('span');
  hint.className = 'tt209m-orbit-hint';
  hint.textContent = 'Drag to orbit   ·   Shift + drag to pan   ·   Scroll to zoom';
  armBar.appendChild(hint);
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
  telemetryCard.id = 'tt209m-stats';
  telemetryCard.tabIndex = 0;
  telemetryCard.setAttribute('aria-label', 'Scene statistics');
  mobileTelToggle.setAttribute('aria-controls', telemetryCard.id);
  stage3d.appendChild(telemetryCard);

  // Compare the unconstrained card at home with actual pickable slabs, not
  // the entire world AABB. The disclosure itself must never affect the fit.
  let measuredKey = '';
  const fitStats = (scene: Tt209mSpatialScene, snapshot: CameraSnapshot) => {
    const { hostWidth: w, hostHeight: h } = snapshot.metrics;
    const key = `${w}:${h}:${drawer.isOpen()}:${currentSceneKey}`;
    if (key === measuredKey || !home) return;
    measuredKey = key;
    const atHome = buildCameraSnapshot(home, scene.bounds, snapshot.metrics);
    const r = stage3d.getBoundingClientRect();
    const card = telemetryCard.getBoundingClientRect();
    const x0 = card.left - r.left, x1 = card.right - r.left;
    const y1 = h - 12, y0 = y1 - telemetryCard.scrollHeight - 2;
    const intersects = (box: typeof scene.pickBoxes[number]) => {
      const pts = aabbCorners(box).map(p => projectWorldToHostCss(p, atHome)).filter(p => p.visible);
      return pts.length > 0 && Math.max(...pts.map(p => p.x)) > x0 && Math.min(...pts.map(p => p.x)) < x1 &&
        Math.max(...pts.map(p => p.y)) > y0 && Math.min(...pts.map(p => p.y)) < y1;
    };
    const compact = w < 520 || h < 300 || y0 < 10 || (drawer.isOpen() && scene.pickBoxes.some(intersects));
    stage3d.classList.toggle('is-compact', compact);
    if (!compact) mobileTelemetryOpen = false;
    telemetryCard.classList.toggle('is-mobile-open', mobileTelemetryOpen);
    mobileTelToggle.setAttribute('aria-expanded', String(mobileTelemetryOpen));
    mobileTelToggle.textContent = mobileTelemetryOpen ? 'Hide Stats' : 'Stats';
  };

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
    retainedLogitBytes: () => tour.getState().retainedLogitBytes,
    onStateChanged: () => {
      const state = session.getState();
      if (state.mbeLiveSimMode && !liveRollbackMatches(state, session.peekMbeRollback())) {
        session.patchState({ mbeLiveSimMode: false });
      }
      syncUi();
      scheduleRender();
    },
    onCloseRequested: () => {
      drawer.setOpen(false);
      drawerToggleBtn.focus();
      syncUi();
      scheduleRender();
    },
  });

  let device: RenderDevice | null = null;
  let passes: { glass: GlassSlabPass; floor: StudioFloorPass } | null = null;

  const initWebGl = (): void => {
    let glass: GlassSlabPass | null = null;
    try {
      device = new RenderDevice(canvas);
      const gl = device.gl;
      glass = new GlassSlabPass(gl);
      passes = { glass, floor: new StudioFloorPass(gl) };
      webglFallback.hidden = true;
      uploadedSceneKey = '';
      atlasTracker.clear();
    } catch (error) {
      if (device && !device.gl.isContextLost()) {
        glass?.dispose();
        device.dispose();
      }
      console.warn('TT209M renderer unavailable', error);
      webglFallback.hidden = false;
      webglFallback.textContent = 'WebGL2 context unavailable on this device.';
      device = null;
      passes = null;
    }
  };
  initWebGl();

  let hoverPoint: { clientX: number; clientY: number } | null = null;
  let generation = 0, renderedGeneration = -1;
  let chartCleanup: (() => void) | null = null;
  const invalidatePick = () => {
    generation++;
    currentSnapshot = null;
    hoverHit = null;
    overlay.update({ visible: false, scene: null, snapshot: null, hoverHit: null });
  };
  const hitAt = (point: typeof hoverPoint) => {
    if (disposed || contextLost || !device || !point || !currentSnapshot || !currentScene ||
        generation !== renderedGeneration || document.elementFromPoint(point.clientX, point.clientY) !== canvas) return null;
    return pickMacroBay(clientPointToRay(point.clientX, point.clientY, currentSnapshot), currentScene.pickBoxes, []);
  };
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
    const branchMeta = state.mbeLiveSimMode ? session.peekBranchMeta() : null;
    const liveRollback = state.mbeLiveSimMode ? session.peekMbeRollback() : null;
    // The fixed Case B bridge is independent of the requested arm. Its
    // selected-arm explanation is in the dock, refreshed even on a cache hit.
    const key = state.viewId === 'bridge_dct' && state.bridgeSubmode === 'bridge'
      ? `bridge:case_b:${state.selectedLayer}` : [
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
      state.mbeLiveSimMode ? `1:${branchMeta?.id ?? 'none'}:${liveRollback?.armId ?? 'none'}:${branchMeta?.stepCount ?? 0}` : '0',
      traces ? 'T' : tracesError ? 'E' : 'S',
    ].join('|');

    if (currentScene && currentSceneKey === key) {
      return currentScene;
    }
    invalidatePick();
    currentScene = buildTt209mSpatialScene(
      state.viewId,
      spec,
      state,
      traces,
      liveRollback,
      tracesError,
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
    if (!rect.width || !rect.height) return;
    const hostW = Math.max(1, Math.round(rect.width));
    const hostH = Math.max(1, Math.round(rect.height));
    const dpr = typeof window !== 'undefined' ? Math.min(2, window.devicePixelRatio || 1) : 1;
    const metrics = makeViewportMetrics(rect.left || 0, rect.top || 0, hostW, hostH, dpr, 0, 0);
    const now = performance.now();
    const nextKey = poseKey();
    const restorePose = pendingPose?.key === nextKey && pendingPose.generation === poseGeneration ? pendingPose.pose : null;
    if (!home || homeKey !== nextKey || hostW !== homeWidth || hostH !== homeHeight || restorePose) {
      const preset = scene.defaultCameraPose;
      const bounds = scene.bounds;
      camera.fitOrbit = (azimuth, elevation) => fitPerspectiveToBounds(
        bounds, azimuth, elevation, hostW, hostH, preset.fovDeg,
        hostW < hostH ? 0.91 : 0.765, { x: hostW > 900 ? 0.115 : 0, y: 0.035 },
      );
      const fit = camera.fitOrbit(preset.azimuthDeg, preset.elevationDeg);
      if (restorePose) camera.snap(restorePose);
      else if (!home) camera.snap(fit);
      else if (nextKey !== homeKey) camera.preset(fit);
      else {
        // Resize without discarding the user's orbit, pan or relative dolly.
        const goal = camera.destination;
        camera.snap({ ...goal, distance: goal.distance * fit.distance / home.distance,
          target: [goal.target[0] + fit.target[0] - home.target[0],
            goal.target[1] + fit.target[1] - home.target[1], goal.target[2] + fit.target[2] - home.target[2]] });
      }
      home = fit;
      homeKey = nextKey;
      homeWidth = hostW;
      homeHeight = hostH;
      pendingPose = null;
    }
    camera.advance(frameTime ? (now - frameTime) / 1000 : 1 / 60);
    const snapshot = buildCameraSnapshot(camera.pose, scene.bounds, metrics);
    const fb = device.ensureSize(metrics);
    if (uploadedSceneKey !== currentSceneKey) {
      passes.glass.uploadSlabs([...scene.solids, ...scene.sheets], scene.paths);
      uploadedSceneKey = currentSceneKey;
      flowStart = motion.matches || !traces ? null : now;
    }
    if (atlasTracker.shouldUpload(scene.atlasKey)) {
      passes.glass.uploadValueAtlas(scene.atlas);
      atlasTracker.recordUpload(scene.atlasKey, scene.atlas.data.byteLength);
    }

    if (motion.matches || (flowStart !== null && now - flowStart >= 950)) flowStart = null;
    const pulse = flowStart === null ? -1 : 1.24 * (now - flowStart) / 950 - 0.12;
    device.beginFrame(fb);
    passes.floor.draw(snapshot, scene.floor);
    passes.glass.draw(snapshot, pulse);
    device.endFrame(fb);
    frameTime = camera.moving || flowStart !== null ? now : 0;
    if (frameTime) rafScheduler.requestOneShot();

    const err = device.gl.getError();
    if (err !== device.gl.NO_ERROR && err !== device.gl.CONTEXT_LOST_WEBGL) {
      glErrorCount += 1;
    }
    frameCount += 1;
    currentSnapshot = snapshot;
    gestureMetrics = metrics;
    renderedGeneration = ++generation;
    fitStats(scene, snapshot);
    hoverHit = hitAt(hoverPoint);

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
    if (disposed || contextLost || !device) return;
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
      ? `<div class="tt209m-tel-row" data-tone="warn"><span>Trace Load Warning</span><details class="tt209m-warning"><summary>Details</summary>${escapeHtml(tracesError)}</details></div>`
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
    const miniMeta = session.peekBranchMeta();
    const live = liveRollbackMatches(state, session.peekMbeRollback());

    if (state.viewId === 'macro') {
      controlDock.innerHTML = `
        <label class="tt209m-dock-field">
          <span>Layer <b>L${state.selectedLayer}</b></span>
          <input type="range" min="0" max="23" value="${state.selectedLayer}" data-testid="tt209m-ctrl-layer" data-dock-range="layer" />
        </label>
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.divergenceRef === 'vsTowerA' ? 'is-active' : ''}" data-testid="tt209m-ctrl-div-towera" data-dock-act="div:vsTowerA">vs Tower A</button>
          <button type="button" class="tt209m-dock-btn ${state.divergenceRef === 'vsTowerBInit' ? 'is-active' : ''}" data-testid="tt209m-ctrl-div-init" data-dock-act="div:vsTowerBInit"
            ${state.activeArmId === 'case_b' ? '' : 'disabled'}>${state.activeArmId === 'case_b'
              ? 'vs Case B Init (2.88× ln_2 vs Arm 1)' : 'Init available on Case B only'}</button>
        </div>
      `;
    } else if (state.viewId === 'splicing') {
      const compareOptions = visibleArms.filter(id => id !== state.activeArmId)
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
          <button type="button" class="tt209m-dock-btn ${state.bridgeSubmode === 'bridge' ? 'is-active' : ''}" data-testid="tt209m-ctrl-sub-bridge" data-dock-act="sub:bridge">Case B Rank-256 Bridge${state.activeArmId === 'case_b' ? '' : ' (fixed reference)'}</button>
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
        <button type="button" class="tt209m-dock-btn ${live ? 'is-active' : ''}" aria-pressed="${live}" data-testid="tt209m-ctrl-mbe-livesim" data-dock-act="toggle:mbeLive">T3 Live Mini Rollback (${escapeHtml(activeCoreArm)})</button>
        ${!miniMeta || miniMeta.armId === activeCoreArm ? '' : '<span class="tt209m-dock-note">Different mini arm; live rollback off. Activate to sync.</span>'}
      `;
    } else if (state.viewId === 'repair') {
      const hasIterTrace = hasRepairIterTrace();
      const repairMax = getRepairMaxStep();
      const repairPlaying = repairPlayer.isPlaying();
      const repairLooping = repairPlayer.isLooping();
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.e3aItemIdx === 0 ? 'is-active' : ''}" data-testid="tt209m-ctrl-e3a-item0" data-dock-act="e3aItem:0">Fact Reversal (#0)</button>
          <button type="button" class="tt209m-dock-btn ${state.e3aItemIdx === 1 ? 'is-active' : ''}" data-testid="tt209m-ctrl-e3a-item1" data-dock-act="e3aItem:1">Paired Tag (#100)</button>
        </div>
        <div class="tt209m-dock-group tt209m-playback-group">
          <button type="button" class="tt209m-dock-btn ${repairPlaying ? 'is-active' : ''}" data-testid="tt209m-ctrl-e3a-play" data-dock-act="e3aPlay" aria-pressed="${repairPlaying}" ${
            hasIterTrace ? '' : 'disabled'
          }>${repairPlayer.getButtonLabel()}</button>
          <button type="button" class="tt209m-dock-btn ${repairLooping ? 'is-active' : ''}" data-testid="tt209m-ctrl-e3a-loop" data-dock-act="e3aLoop" aria-pressed="${repairLooping}" ${
            hasIterTrace ? '' : 'disabled'
          }>Loop</button>
        </div>
        <label class="tt209m-dock-field ${hasIterTrace ? '' : 'is-disabled'}" ${
          hasIterTrace ? '' : !traces ? 'title="Replay not loaded"' : 'title="Item #100 has single-pass predictions — select Fact Reversal (#0) for T=16 replay"'
        }>
          <span>${hasIterTrace ? `T=16 Step <b>${state.e3aStep + 1}</b>` : !traces ? 'No replay' : 'Single-pass predictions'}</span>
          <input type="range" min="0" max="${repairMax}" value="${state.e3aStep}" data-testid="tt209m-ctrl-e3a-step" data-dock-range="e3aStep" ${
            hasIterTrace ? '' : 'disabled'
          } />
        </label>
      `;
    } else if (state.viewId === 'samplers') {
      const hasSmpTrace = hasSamplerBlockTrace();
      const samplerMax = getSamplerMaxBlock();
      const samplerPlaying = samplerPlayer.isPlaying();
      const samplerLooping = samplerPlayer.isLooping();
      controlDock.innerHTML = `
        <div class="tt209m-dock-group">
          <button type="button" class="tt209m-dock-btn ${state.samplerKind === 'static_t16' ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-static" data-dock-act="smp:static_t16">Static T=16</button>
          <button type="button" class="tt209m-dock-btn ${state.samplerKind === 's2d2_reject_only' ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-s2d2" data-dock-act="smp:s2d2_reject_only">S2D2 reject_only</button>
          <button type="button" class="tt209m-dock-btn ${state.samplerKind === 'edlm_k8' ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-edlm" data-dock-act="smp:edlm_k8">EDLM k=8</button>
        </div>
        <div class="tt209m-dock-group tt209m-playback-group">
          <button type="button" class="tt209m-dock-btn ${samplerPlaying ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-play" data-dock-act="smpPlay" aria-pressed="${samplerPlaying}" ${
            hasSmpTrace ? '' : 'disabled'
          }>${samplerPlayer.getButtonLabel()}</button>
          <button type="button" class="tt209m-dock-btn ${samplerLooping ? 'is-active' : ''}" data-testid="tt209m-ctrl-smp-loop" data-dock-act="smpLoop" aria-pressed="${samplerLooping}" ${
            hasSmpTrace ? '' : 'disabled'
          }>Loop</button>
        </div>
        <label class="tt209m-dock-field ${hasSmpTrace ? '' : 'is-disabled'}" ${
          hasSmpTrace ? '' : 'title="Replay not loaded"'
        }>
          <span>${hasSmpTrace ? `Block <b>B${state.samplerBlockIdx}</b>` : 'No replay'}</span>
          <input type="range" min="0" max="${samplerMax}" value="${state.samplerBlockIdx}" data-testid="tt209m-ctrl-smp-block" data-dock-range="samplerBlock" ${
            hasSmpTrace ? '' : 'disabled'
          } />
        </label>
        <button type="button" class="tt209m-dock-btn" data-testid="tt209m-ctrl-smp-run-mini" data-dock-act="runMiniSampler">Run T3 Mini Sampler</button>
      `;
    } else {
      controlDock.innerHTML = `
        <span class="tt209m-dock-note">Stage D 4+2 Arm Matrix · EXPLORATORY Arm 1 WSD 1B–3B · T1 0 B-Diff Safetensors &amp; Zero-Weight Proof</span>
      `;
    }
    if (tracesError) controlDock.insertAdjacentHTML('afterbegin', `
      <button type="button" class="tt209m-dock-btn" data-testid="tt209m-retry" data-dock-act="retry">Retry replay</button>
      <button type="button" class="tt209m-dock-btn" data-dock-act="reload">Reload page</button>`);
    if (isTt209mSpatial3DView(state.viewId)) {
      controlDock.insertAdjacentHTML('beforeend', `
        <div class="tt209m-dock-group tt209m-camera-tools">
          <button type="button" class="tt209m-dock-btn" data-dock-act="flow">Replay flow</button>
          <button type="button" class="tt209m-dock-btn" data-dock-act="home">Reset view (R)</button>
        </div>`);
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
    const act = TT209M_TOUR_ACTS.find(a => a.id === beat.actId)!;
    const focused = document.activeElement;
    const action = focused instanceof HTMLElement && tourBanner.contains(focused) ? focused.dataset.tourAct : null;
    tourBanner.innerHTML = `
      <div class="tt209m-tour-meta">
        <span class="tt209m-badge tt209m-badge-${escapeHtml(beat.badge.toLowerCase())}">${escapeHtml(beat.badge)}</span>
        <strong>${escapeHtml(act.title)} · Beat ${tState.currentIndex + 1} / ${tState.totalBeats} · ${escapeHtml(beat.title)}</strong>
      </div>
      <p class="tt209m-tour-text">${escapeHtml(beat.narration)}</p>
      <div class="tt209m-tour-btns">
        <button type="button" class="tt209m-dock-btn" data-testid="tt209m-tour-prev" data-tour-act="prev">Prev</button>
        <button type="button" class="tt209m-dock-btn is-active" data-testid="tt209m-tour-next" data-tour-act="next">Next</button>
        <button type="button" class="tt209m-dock-btn" data-testid="tt209m-tour-exit" data-tour-act="exit">Exit Tour</button>
      </div>
    `;
    if (action) tourBanner.querySelector<HTMLButtonElement>(`[data-tour-act="${action}"]`)?.focus({ preventScroll: true });
  };

  const syncUi = (opts?: { readonly preserveDock?: boolean }): void => {
    const state = session.getState();

    chartCleanup?.();
    chartCleanup = null;
    invalidatePick();
    const key = poseKey();
    if (key !== previousKey) {
      if (pendingPose?.key !== key) {
        poseGeneration++;
        pendingPose = null;
      }
      previousKey = key;
      if (!isTt209mSpatial3DView(state.viewId)) resetPose();
    }
    const beat = tour.getState().currentBeat;
    bonusToggleBtn.disabled = tour.getState().active &&
      [beat.activeArmId, beat.compareArmId].some(id => id && !CORE_ARM_IDS.some(core => core === id));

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
      hint.hidden = false;
      stage3d.hidden = false;
      stage2d.hidden = true;
      const scene = ensure3DScene();
      renderTelemetryCard(scene);
    } else {
      rafScheduler.stop();
      homeKey = '';
      gestureMetrics = undefined;
      frameTime = 0;
      atlasTracker.clear();
      currentScene = null;
      currentSceneKey = '';
      uploadedSceneKey = '';
      hint.hidden = true;
      stage3d.hidden = true;
      stage2d.hidden = false;
      telemetryCard.hidden = true;
      mobileTelToggle.hidden = true;
      overlay.update({ visible: false, scene: null, snapshot: null, hoverHit: null });
      chartCleanup = renderTt209mNative2DView(
        stage2d,
        state.viewId,
        spec,
        state,
        traces,
        session.peekSamplerRun(),
        tracesError,
      );
    }

    if (!opts?.preserveDock) {
      const focused = document.activeElement;
      const id = focused instanceof HTMLElement && controlDock.contains(focused) ? focused.dataset.testid : null;
      renderControlDock();
      if (id) controlDock.querySelector<HTMLElement>(`[data-testid="${CSS.escape(id)}"]`)?.focus({ preventScroll: true });
    }
    renderTourBanner();
    drawer.update(traces, tracesError);
  };

  const applyViewChange = (nextView: Tt209mViewId): void => {
    const prevView = session.getState().viewId;
    if (prevView !== nextView) {
      pauseAllPlayback({ silent: true });
      hoverHit = null;
    }
    session.patchState({ viewId: nextView });
    syncUrlFromState();
    syncUi();
    scheduleRender();
  };

  const applyTourBeat = (): void => {
    pauseAllPlayback({ silent: true });
    const beat = tour.getState().currentBeat;
    const prevView = session.getState().viewId;
    session.patchState({
      showBonusArms: session.getState().showBonusArms ||
        [beat.activeArmId, beat.compareArmId].some(id => id != null && !CORE_ARM_IDS.some(core => core === id)),
      viewId: beat.viewId,
      activeArmId: beat.activeArmId,
      ...(beat.compareArmId ? { compareArmId: beat.compareArmId } : {}),
      ...beat.statePatch,
    });
    syncLiveMiniForArmChange();
    syncUrlFromState();
    if (tour.getState().currentIndex === 0) resetPose();
    if (prevView !== beat.viewId) {
      hoverHit = null;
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
    if (bonusToggleBtn.disabled) return;
    session.patchState({ showBonusArms: !session.getState().showBonusArms });
    syncLiveMiniForArmChange();
    syncUi();
    scheduleRender();
  };

  const onMobileTelToggle = (): void => {
    mobileTelemetryOpen = !mobileTelemetryOpen;
    syncUi();
    scheduleRender();
  };

  const onDrawerToggle = (): void => {
    drawer.setOpen(!drawer.isOpen());
    syncUi();
    scheduleRender();
  };

  const onTourToggle = (): void => {
    pauseAllPlayback({ silent: true });
    if (tour.getState().active) {
      const restore = tour.exit();
      if (restore?.workspace && restore.drawerState) {
        session.restore(restore.workspace);
        mobileTelemetryOpen = !!restore.statsOpen;
        drawer.restore(restore.drawerState, restore.drawerTab, restore.drawerOpen);
        resetPose();
        if (restore.cameraPose) pendingPose = { pose: restore.cameraPose, key: poseKey(), generation: poseGeneration };
      }
      syncUrlFromState();
      syncUi();
      tourBtn.focus({ preventScroll: true });
      scheduleRender();
    } else {
      tour.start({
        sessionState: session.getState(),
        workspace: session.snapshot(),
        statsOpen: mobileTelemetryOpen,
        drawerState: drawer.snapshot(),
        drawerOpen: drawer.isOpen(),
        drawerTab: drawer.getTab(),
        cameraPose: home && homeKey === poseKey() && isTt209mSpatial3DView(session.getState().viewId)
          ? camera.pose : null,
      });
      mobileTelemetryOpen = false;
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
      repairPlayer.pause({ silent: true });
      const nextStep = Number(target.value);
      session.patchState({ e3aStep: nextStep });
      syncUrlFromState();
      syncUi({ preserveDock: true });
      syncDockPlaybackControls();
    } else if (target.dataset.dockRange === 'samplerBlock') {
      samplerPlayer.pause({ silent: true });
      const nextBlk = Number(target.value);
      session.patchState({ samplerBlockIdx: nextBlk });
      syncUrlFromState();
      syncUi({ preserveDock: true });
      syncDockPlaybackControls();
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
    if (act === 'retry') return requestReplay();
    if (act === 'reload') return location.reload();
    if (act === 'flow' || act === 'home') {
      if (!device || contextLost) return;
      invalidatePick();
      if (act === 'flow' && !motion.matches) flowStart = performance.now();
      if (act === 'home' && home) camera.preset(home);
      scheduleRender();
      return;
    }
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
    } else if (act === 'e3aPlay') {
      repairPlayer.togglePlay();
      return;
    } else if (act === 'e3aLoop') {
      repairPlayer.toggleLoop();
      return;
    } else if (act === 'smpPlay') {
      samplerPlayer.togglePlay();
      return;
    } else if (act === 'smpLoop') {
      samplerPlayer.toggleLoop();
      return;
    } else if (act === 'e3aItem:0') {
      session.patchState({ e3aItemIdx: 0 });
    } else if (act === 'e3aItem:1') {
      repairPlayer.pause({ silent: true });
      session.patchState({ e3aItemIdx: 1 });
    } else if (act.startsWith('smp:')) {
      session.patchState({ samplerKind: act.slice(4) as 'static_t16' | 's2d2_reject_only' | 'edlm_k8' });
      if (!hasSamplerBlockTrace()) samplerPlayer.pause({ silent: true });
    } else if (act === 'runMiniSampler') {
      session.runMiniSampler();
    }
    syncUi();
    scheduleRender();
  };

  const onMotionChange = () => {
    if (disposed || contextLost) return;
    camera.setReducedMotion(motion.matches);
    scheduleRender();
  };

  const onContextLost = (ev: Event): void => {
    ev.preventDefault();
    if (disposed || contextLost) return;
    contextLost = true;
    pauseAllPlayback();
    releaseGestures();
    hoverPoint = null;
    invalidatePick();
    camera.snap(camera.pose);
    flowStart = null;
    frameTime = 0;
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
    if (disposed || !contextLost) return;
    contextLost = false;
    initWebGl();
    if (!device) return;
    camera.setReducedMotion(motion.matches);
    bindGestures();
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
        drawerToggleBtn.focus();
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
      if (!device || contextLost) return;
      invalidatePick();
      const viewId = session.getState().viewId;
      if (isTt209mSpatial3DView(viewId)) {
        ev.preventDefault();
        if (home) camera.preset(home);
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

  let observedSize = '';
  const onResize = (): void => {
    if (disposed) return;
    const rect = stage3d.getBoundingClientRect();
    const size = [rect.x, rect.y, rect.width, rect.height, window.devicePixelRatio, telemetryCard.scrollHeight].join(':');
    if (size === observedSize) return;
    observedSize = size;
    gestureMetrics = undefined;
    measuredKey = '';
    invalidatePick();
    scheduleRender();
  };
  const observer = new ResizeObserver(onResize);
  observer.observe(stage3d);
  observer.observe(telemetryCard);
  const stopWatchingDpr = watchDevicePixelRatio(onResize);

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
  motion.addEventListener('change', onMotionChange);
  let unbindGestures: (() => void) | null = null;
  const captured = new Set<number>();
  const capture = (event: PointerEvent) => captured.add(event.pointerId);
  const release = (event: PointerEvent) => captured.delete(event.pointerId);
  // Pointer capture becomes effective at pointerdown, before the browser
  // delivers gotpointercapture on the next event.
  canvas.addEventListener('pointerdown', capture);
  canvas.addEventListener('pointercancel', release);
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('lostpointercapture', release);
  const releaseGestures = () => {
    unbindGestures?.();
    unbindGestures = null;
    for (const id of captured) if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
    captured.clear();
    gestureMetrics = undefined;
  };
  const bindGestures = () => {
    if (unbindGestures || !device || contextLost || disposed) return;
    unbindGestures = camera.bind(canvas, {
      metrics: () => gestureMetrics,
      invalidate() {
        invalidatePick();
        scheduleRender();
      },
      hover(point) {
        hoverPoint = point && { clientX: point.clientX, clientY: point.clientY };
        const hit = hitAt(hoverPoint);
        if (hit?.partId === hoverHit?.partId && hit?.semanticTag === hoverHit?.semanticTag) return;
        hoverHit = hit;
        overlay.update({ visible: true, scene: currentScene, snapshot: currentSnapshot, hoverHit });
      },
      pick(point) {
        if (currentScene?.viewId !== 'macro') return;
        const hit = hitAt(point);
        if (!hit?.towerRole) return;
        session.patchState({ selectedLayer: hit.bayId % 100 });
        syncUi();
        scheduleRender();
      },
    });
  };
  bindGestures();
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
    const mem = session.measureMemoryBytes() + tState.retainedLogitBytes;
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
      memoryWithin12MiB: mem <= TT209M_SESSION_RAM_CAP_BYTES,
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
  if (initialQuery.hadQuery) {
    syncUrlFromState();
  }
  syncUi();
  scheduleRender();
  let requestId = 0;
  let pending = false;
  function requestReplay(): void {
    if (disposed || pending || traces) return;
    const generation = ++requestId;
    pending = true;
    if (tracesError) {
      tracesError = null;
      syncUi();
      scheduleRender();
    }
    void loadTt209mTraces().then(
      bundle => settle(bundle, null),
      error => settle(null, error instanceof Error ? error.message : 'Failed to load traces.json'),
    );
    function settle(bundle: Tt209mTracesBundle | null, error: string | null) {
      if (disposed || generation !== requestId) return;
      pending = false;
      traces = bundle;
      tracesError = error;
      // Refit late bounds once; preserve relative pan, orbit and zoom.
      if (currentScene?.viewId === 'splicing' || currentScene?.viewId === 'mbe_rollback') homeWidth = 0;
      syncUi();
      scheduleRender();
    }
  }
  requestReplay();

  const destroy = (): void => {
    if (disposed) return;
    disposed = true;
    requestId++;
    repairPlayer.dispose();
    samplerPlayer.dispose();
    rafScheduler.dispose();
    stopWatchingDpr();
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
    releaseGestures();
    canvas.removeEventListener('pointerdown', capture);
    canvas.removeEventListener('pointercancel', release);
    canvas.removeEventListener('pointerup', release);
    canvas.removeEventListener('lostpointercapture', release);
    observer.disconnect();
    chartCleanup?.();
    invalidatePick();
    motion.removeEventListener('change', onMotionChange);
    canvas.removeEventListener('webglcontextlost', onContextLost);
    canvas.removeEventListener('webglcontextrestored', onContextRestored);
    if (typeof window !== 'undefined') {
      window.removeEventListener('keydown', onWindowKeydown);
      window.removeEventListener('resize', onResize);
      if (window.__tt209mSpatialDebug === debugHandle) {
        delete window.__tt209mSpatialDebug;
      }
    }
    passes?.glass.dispose();
    passes?.floor.dispose();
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
    setView: (id) => { if (!disposed) applyViewChange(id); },
    setArm: (armId) => {
      if (disposed) return;
      session.patchState({ activeArmId: armId });
      syncLiveMiniForArmChange();
      syncUi();
      scheduleRender();
    },
  };
}

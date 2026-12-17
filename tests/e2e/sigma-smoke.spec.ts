import { expect, test, type Locator, type Page } from '@playwright/test';
import { PAGES_BASE_PATH, PAGES_BASE_URL, ROOT_BASE_URL } from '../../playwright.config';
import type { SigmaSpatialDebugSnapshot } from '../../src/sigma/app/types';
import type { SigmaViewId } from '../../src/sigma/scene/types';
import {
  assertCanvasNonBlank,
  assertCleanUiStrings,
  attachRuntimeGuards,
  getAppCanvasLocator,
  getAppGlErrorCount,
  waitForAppSettled,
  waitFrames,
} from './helpers';

const waitForSigmaSettled = (page: Page) => waitForAppSettled(page, 'sigma');

async function getSigmaDebug(page: Page): Promise<SigmaSpatialDebugSnapshot> {
  const snapshot = await page.evaluate(() => {
    const d = window.__sigmaSpatialDebug;
    return d ? d.getSnapshot() : null;
  });
  expect(snapshot, 'window.__sigmaSpatialDebug must be populated').not.toBeNull();
  return snapshot!;
}

async function assertSvgNonEmpty(svg: Locator, label: string): Promise<void> {
  await expect(svg, `${label}: SVG must be visible`).toBeVisible();
  const box = await svg.boundingBox();
  expect(box, `${label}: SVG must have a bounding box`).not.toBeNull();
  expect(box!.width, `${label}: SVG width > 80px`).toBeGreaterThan(80);
  expect(box!.height, `${label}: SVG height > 40px`).toBeGreaterThan(40);
  const childCount = await svg.locator('*').count();
  expect(childCount, `${label}: SVG must contain rendered primitives`).toBeGreaterThan(5);
}

const VIEWS_3D: readonly SigmaViewId[] = [
  'macro',
  'representation',
  'steering',
  'formation',
] as const;

const VIEWS_2D: readonly {
  readonly id: SigmaViewId;
  readonly containerTestId: string;
  readonly svgTestIds: readonly string[];
}[] = [
  {
    id: 'masks',
    containerTestId: 'sigma-view-masks',
    svgTestIds: ['sigma-mask-atlas-svg', 'sigma-commit-stride-svg'],
  },
  {
    id: 'spec_kv',
    containerTestId: 'sigma-view-speckv',
    svgTestIds: ['sigma-speckv-svg'],
  },
  {
    id: 'mode_d',
    containerTestId: 'sigma-view-moded',
    svgTestIds: ['sigma-moded-a58-svg', 'sigma-roofline-svg'],
  },
] as const;

test.describe('NVIDIA Nemotron-Labs-Sigma (3B / 8B) · Chromium WebGL2 E2E Suite', () => {
  test('1. Boot & Budget (/sigma/): Non-Blank WebGL2, 0 GL Errors, Idle-RAF, <= 12 MiB RAM & <= 512 KiB Atlas', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    await expect(page.getByTestId('sigma-app-root')).toBeVisible();
    await expect(page.getByTestId('sigma-app-shell')).toBeVisible();
    await expect(page.getByTestId('sigma-3d-stage')).toBeVisible();
    await expect(page.getByTestId('sigma-2d-stage')).toBeHidden();
    await expect(page.getByTestId('sigma-webgl-fallback')).toBeHidden();

    const canvas = getAppCanvasLocator(page, 'sigma');
    await expect(canvas).toBeVisible();
    await assertCanvasNonBlank(canvas, 'Root /sigma/ Macro initial frame');

    expect(await getAppGlErrorCount(page, 'sigma'), 'Initial WebGL2 GL error count').toBe(0);

    const initDbg = await getSigmaDebug(page);
    expect(initDbg.viewId).toBe('macro');
    expect(initDbg.viewKind).toBe('3d');
    expect(initDbg.modelScale).toBe('3b');
    expect(initDbg.mode).toBe('A');
    expect(initDbg.glErrorCount).toBe(0);
    expect(initDbg.rafActive).toBe(false);
    expect(initDbg.drawerOpen).toBe(false);
    expect(initDbg.tourActive).toBe(false);
    expect(initDbg.memoryWithin12MiB).toBe(true);
    expect(initDbg.memoryTotalBytes).toBeLessThanOrEqual(12 * 1024 * 1024);
    expect(initDbg.atlasByteLength).toBeGreaterThan(0);
    expect(initDbg.atlasByteLength).toBeLessThanOrEqual(512 * 1024);

    // Strict idle-RAF sleep across a 250ms rest window
    await page.waitForTimeout(250);
    const idleDbg = await getSigmaDebug(page);
    expect(idleDbg.rafActive).toBe(false);
    expect(idleDbg.glErrorCount).toBe(0);

    assertCleanUiStrings(await page.locator('body').textContent(), 'Root /sigma/ initial body');
    expect(guards.loadedJsAssets.length).toBeGreaterThan(0);
    expect(guards.loadedCssAssets.length).toBeGreaterThan(0);
    guards.assertClean();
  });

  test('2. All 7 Views & Idle-RAF Discipline (Views 1-4 3D Orbit Dedup + Views 5-7 Native 2D SVG)', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    const canvas = getAppCanvasLocator(page, 'sigma');

    // Cycle 3D WebGL2 Views 1-4
    for (const viewId of VIEWS_3D) {
      await page.getByTestId(`sigma-view-tab-${viewId}`).click();
      await waitForSigmaSettled(page);

      const dbg = await getSigmaDebug(page);
      expect(dbg.viewId).toBe(viewId);
      expect(dbg.viewKind).toBe('3d');
      expect(dbg.glErrorCount).toBe(0);
      expect(dbg.rafActive).toBe(false);
      expect(dbg.atlasByteLength).toBeGreaterThan(0);
      expect(dbg.atlasByteLength).toBeLessThanOrEqual(512 * 1024);

      await assertCanvasNonBlank(canvas, `3D View ${viewId}`);
      assertCleanUiStrings(
        await page.getByTestId('sigma-telemetry-card').textContent(),
        `Telemetry card on ${viewId}`,
      );
    }

    // Orbit-drag on View 4 (3D) must NOT re-upload the RG32F atlas and must settle to rafActive === false
    const beforeOrbit = await getSigmaDebug(page);
    expect(beforeOrbit.atlasKey).not.toBeNull();
    expect(beforeOrbit.atlasUploadCount).toBeGreaterThan(0);

    const box = await canvas.boundingBox();
    expect(box, 'Sigma WebGL2 canvas must have a valid bounding box').not.toBeNull();
    const cx = box!.x + box!.width * 0.5;
    const cy = box!.y + box!.height * 0.5;

    await page.mouse.move(cx - 30, cy - 15);
    await waitFrames(page, 2);
    await page.mouse.down();
    await page.mouse.move(cx + 60, cy + 15, { steps: 5 });
    await page.mouse.up();
    await waitForSigmaSettled(page);

    const afterOrbit = await getSigmaDebug(page);
    expect(afterOrbit.atlasKey).toBe(beforeOrbit.atlasKey);
    expect(afterOrbit.atlasUploadCount).toBe(beforeOrbit.atlasUploadCount);
    expect(afterOrbit.glErrorCount).toBe(0);
    expect(afterOrbit.rafActive).toBe(false);

    // Cycle Native-2D Views 5-7: non-empty SVGs and WebGL2 immediately idle (rafActive === false, 0 B atlas)
    for (const view of VIEWS_2D) {
      await page.getByTestId(`sigma-view-tab-${view.id}`).click();
      await waitForSigmaSettled(page);

      const dbg = await getSigmaDebug(page);
      expect(dbg.viewId).toBe(view.id);
      expect(dbg.viewKind).toBe('2d');
      expect(dbg.rafActive).toBe(false);
      expect(dbg.atlasByteLength).toBe(0);
      expect(dbg.glErrorCount).toBe(0);

      await expect(page.getByTestId('sigma-3d-stage')).toBeHidden();
      await expect(page.getByTestId('sigma-2d-stage')).toBeVisible();
      const container = page.getByTestId(view.containerTestId);
      await expect(container).toBeVisible();

      for (const svgId of view.svgTestIds) {
        await assertSvgNonEmpty(page.getByTestId(svgId), `View ${view.id} (${svgId})`);
      }

      assertCleanUiStrings(await container.textContent(), `Native 2D View ${view.id}`);
    }

    await page.waitForTimeout(150);
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    guards.assertClean();
  });

  test('3. View 2 3-Stage Morph (Readout -> Unfold -> Geometry, Op-LogitPost, A-11, rho_3) & View 3 Steering', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    const canvas = getAppCanvasLocator(page, 'sigma');
    const telemetry = page.getByTestId('sigma-telemetry-card');

    // View 2: Representation
    await page.getByTestId('sigma-view-tab-representation').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-stage-readout')).toHaveAttribute('aria-pressed', 'true');

    // Verify live rho_3 readout and default-ON Op-LogitPost
    await expect(telemetry).toContainText('rho_3(e_c)');
    await expect(telemetry).toContainText('rho_3(z_t)');
    await expect(telemetry).toContainText('18.75%');
    await expect(telemetry).toContainText('Op-LogitPost ON (FP32 Prior)');

    // Toggle Op-LogitPost OFF -> ON
    await page.getByTestId('sigma-ctrl-prior-off').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-prior-off')).toHaveAttribute('aria-pressed', 'true');
    await expect(telemetry).toContainText('Op-LogitPost OFF (Head Only)');

    await page.getByTestId('sigma-ctrl-prior-on').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-prior-on')).toHaveAttribute('aria-pressed', 'true');
    await expect(telemetry).toContainText('Op-LogitPost ON (FP32 Prior)');

    // Toggle A-11 scaling proof on Stage 1 (Readout)
    const a11Btn = page.getByTestId('sigma-ctrl-a11-toggle');
    await expect(a11Btn).toBeVisible();
    await a11Btn.click();
    await waitForSigmaSettled(page);
    await expect(a11Btn).toHaveAttribute('aria-pressed', 'true');
    expect((await getSigmaDebug(page)).glErrorCount).toBe(0);

    // 3-Stage Morph: Readout -> Unfold -> Geometry
    await page.getByTestId('sigma-ctrl-stage-unfold').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-stage-unfold')).toHaveAttribute('aria-pressed', 'true');
    await expect(telemetry).toContainText('2/3 Unfold');
    await expect(telemetry).toContainText('rho_3(e_c)');
    await assertCanvasNonBlank(canvas, 'View 2 Stage 2 Unfold');

    await page.getByTestId('sigma-ctrl-stage-geometry').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-stage-geometry')).toHaveAttribute('aria-pressed', 'true');
    await expect(telemetry).toContainText('3/3 Geometry');
    await expect(telemetry).toContainText('rho_3(e_c)');
    await expect(page.getByTestId('sigma-ctrl-a06-drag')).toBeVisible();
    await assertCanvasNonBlank(canvas, 'View 2 Stage 3 Geometry');
    expect((await getSigmaDebug(page)).glErrorCount).toBe(0);

    // View 3: Steering (A-16 2D disk SVG + A-37 quadrant + U1/U2/U3 sampler selector)
    await page.getByTestId('sigma-view-tab-steering').click();
    await waitForSigmaSettled(page);

    await expect(page.getByTestId('sigma-view3-rail')).toBeVisible();
    await expect(page.getByTestId('sigma-a16-disk-panel')).toBeVisible();
    await expect(page.getByTestId('sigma-a16-rank-badge')).toBeVisible();
    await assertSvgNonEmpty(page.getByTestId('sigma-a16-disk-svg'), 'View 3 A-16 2D Disk SVG');
    await expect(page.getByTestId('sigma-a37-panel')).toBeVisible();
    await assertSvgNonEmpty(
      page.getByTestId('sigma-a37-quadrant-svg'),
      'View 3 A-37 Unit-Power Quadrant SVG',
    );
    await assertSvgNonEmpty(page.getByTestId('sigma-a37-ruler-svg'), 'View 3 A-37 Grid Ruler SVG');

    for (const samplerId of ['U1_ddpm', 'U3_phased_dmd', 'U2_ddim'] as const) {
      const btn = page.getByTestId(`sigma-ctrl-sampler-${samplerId}`);
      await btn.click();
      await waitForSigmaSettled(page);
      await expect(btn).toHaveAttribute('aria-pressed', 'true');
      expect((await getSigmaDebug(page)).glErrorCount).toBe(0);
    }

    await assertCanvasNonBlank(canvas, 'View 3 Steering Cone');
    assertCleanUiStrings(await page.locator('body').textContent(), 'View 2 & View 3 body');
    guards.assertClean();
  });

  test('4. View 4 Formation (Trajectory <-> Stability, A-77 Quarantine), View 5 Masks (A-30) & View 6 Mode C (A-54, III-A <-> III-B)', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    const canvas = getAppCanvasLocator(page, 'sigma');
    const telemetry = page.getByTestId('sigma-telemetry-card');

    // View 4: Formation
    await page.getByTestId('sigma-view-tab-formation').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-axis-trajectory')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(telemetry).toContainText('Trajectory');

    // Trajectory <-> Stability true Z-buffer swap
    await page.getByTestId('sigma-ctrl-axis-stability').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-axis-stability')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(telemetry).toContainText('Stability');
    await assertCanvasNonBlank(canvas, 'View 4 Formation Stability Z-swap');

    await page.getByTestId('sigma-ctrl-axis-trajectory').click();
    await waitForSigmaSettled(page);
    await expect(telemetry).toContainText('Trajectory');

    // Toggle A-77 Analytic Posterior and verify mandatory quarantine badge
    await page.getByTestId('sigma-ctrl-source-AnalyticPosterior').click();
    await waitForSigmaSettled(page);
    await expect(page.getByTestId('sigma-ctrl-source-AnalyticPosterior')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(telemetry).toContainText(
      'ANALYTIC REFERENCE DENOISER — NOT A SIGMA TRANSFORMER FORWARD PASS',
    );
    expect((await getSigmaDebug(page)).glErrorCount).toBe(0);

    await page.getByTestId('sigma-ctrl-source-ExactMiniature').click();
    await waitForSigmaSettled(page);
    await expect(telemetry).not.toContainText('ANALYTIC REFERENCE DENOISER');

    // View 5: Masks (A-30 M3 <-> M3-alt 1x prefix conservation toggle)
    await page.getByTestId('sigma-view-tab-masks').click();
    await waitForSigmaSettled(page);
    const masksView = page.getByTestId('sigma-view-masks');
    await expect(masksView).toBeVisible();
    await expect(masksView).toContainText('1x Prefix Conserved');

    await page.getByTestId('sigma-a30-toggle').click();
    await expect(page.getByTestId('sigma-ctrl-mask-M3_alt')).toHaveAttribute('aria-pressed', 'true');
    await expect(masksView).toContainText('Dual-Prefix');

    await page.getByTestId('sigma-a30-toggle').click();
    await expect(page.getByTestId('sigma-ctrl-mask-M3')).toHaveAttribute('aria-pressed', 'true');
    await expect(masksView).toContainText('1x Prefix Conserved');
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    // View 6: Mode C Spec & KV (A-54 scissor cut & III-A <-> III-B exact work parity)
    await page.getByTestId('sigma-view-tab-spec_kv').click();
    await waitForSigmaSettled(page);
    const specView = page.getByTestId('sigma-view-speckv');
    await expect(specView).toBeVisible();

    await specView.locator('button[data-action="select-scissor"][data-scissor="0"]').click();
    await expect(specView).toContainText('AL = a = 0');
    await expect(specView).toContainText('a = 0 Bonus-Origin Wire');

    await specView.locator('button[data-action="select-scissor"][data-scissor="3"]').click();
    await expect(specView).toContainText('AL = a = 3');
    await expect(specView).toContainText('Retain +3 / Evict 5');

    await page.getByTestId('sigma-ctrl-spec-sched-III-B').click();
    await expect(page.getByTestId('sigma-ctrl-spec-sched-III-B')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(specView).toContainText('EXACT WORK PARITY VERIFIED');

    await page.getByTestId('sigma-ctrl-spec-sched-III-A').click();
    await expect(page.getByTestId('sigma-ctrl-spec-sched-III-A')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    await expect(specView).toContainText('EXACT WORK PARITY VERIFIED');
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    assertCleanUiStrings(await page.locator('body').textContent(), 'Views 4, 5 & 6 body');
    guards.assertClean();
  });

  test('5. View 7 Mode D Cooperative Async, Cancellation (requestGenId), Shuffle, Delta_cross & Prod 65k Mirror', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    await page.getByTestId('sigma-view-tab-mode_d').click();
    await waitForSigmaSettled(page);

    const modedView = page.getByTestId('sigma-view-moded');
    await expect(modedView).toBeVisible();
    await expect(page.getByTestId('sigma-moded-paper-only-plaque')).toBeVisible();
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    // 1. Mid-run cooperative async cancellation verifying monotonic requestGenId abort & zero stale result
    const cancelOutcomePromise = page.evaluate(() =>
      window.__sigmaSpatialDebug!
        .runModeDAsync({ lCand: 32, kappaFb: 2, sliceBudgetMs: 1 })
        .then((out) => ({
          requestGenId: out.requestGenId,
          cancelled: out.cancelled,
          hasResult: out.result !== null,
        })),
    );

    const cancelBtn = page.getByTestId('sigma-moded-cancel-btn');
    await expect(cancelBtn).toBeVisible();
    const runningDbg = await getSigmaDebug(page);
    expect(runningDbg.modeDRunning).toBe(true);
    const activeGenId = runningDbg.modeDRequestGenId;

    await cancelBtn.click();
    const cancelOutcome = await cancelOutcomePromise;
    expect(cancelOutcome.cancelled).toBe(true);
    expect(cancelOutcome.hasResult).toBe(false);
    expect(cancelOutcome.requestGenId).toBe(activeGenId);

    const afterCancelDbg = await getSigmaDebug(page);
    expect(afterCancelDbg.modeDRunning).toBe(false);
    expect(afterCancelDbg.modeDRequestGenId).toBeGreaterThan(activeGenId);
    await expect(cancelBtn).toBeHidden();

    // 2. Cooperative completion on L_cand = 8: finite NELBO + Welford i.i.d. badge + Draw-Order Shuffle + bipolar Delta_cross
    await page.getByTestId('sigma-ctrl-moded-lcand-8').click();
    await page.getByTestId('sigma-moded-run-btn').click();

    await expect
      .poll(async () => (await getSigmaDebug(page)).modeDRunning, { timeout: 25_000 })
      .toBe(false);

    const progressStatus = page.getByTestId('sigma-moded-progress-status');
    await expect(progressStatus).toContainText(/Complete · L_var = -?\d+\.\d{4} nats/);
    await expect(modedView).toContainText('i.i.d. diagnostic approximation');
    await expect(page.getByTestId('sigma-moded-a58-svg')).toContainText('Delta_cross');

    // Draw-Order Shuffle (< 1e-14 PASS)
    await page.getByTestId('sigma-moded-shuffle-btn').click();
    await expect(modedView).toContainText('Draw-Order Shuffle:');
    await expect(modedView).toContainText('< 1e-14 (PASS)');

    // 3. Prod 65k Spec-Scale Mirror: T_cross & 2*T_cross labels
    await page.getByTestId('sigma-ctrl-moded-scale-prod_65k').click();
    await expect(page.getByTestId('sigma-ctrl-moded-scale-prod_65k')).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    const rooflineSvg = page.getByTestId('sigma-roofline-svg');
    await assertSvgNonEmpty(rooflineSvg, 'View 7 Prod 65k Roofline SVG');
    await expect(rooflineSvg).toContainText('T_cross=');
    await expect(rooflineSvg).toContainText('2*T_cross=');
    await expect(modedView).toContainText('T <= 65,536');

    expect((await getSigmaDebug(page)).rafActive).toBe(false);
    assertCleanUiStrings(await page.locator('body').textContent(), 'View 7 Mode D body');
    guards.assertClean();
  });

  test('6. Slim Research Drawer: Lawful Probes vs Crimson Fault Lab (6/6 Oracle), Read-Only Training & Tier-2 Polish', async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    const drawer = page.getByTestId('sigma-research-drawer');
    await expect(drawer).toBeHidden();
    expect((await getSigmaDebug(page)).drawerOpen).toBe(false);

    // Open Slim Research Drawer
    await page.getByTestId('sigma-drawer-toggle-btn').click();
    await expect(drawer).toBeVisible();
    expect((await getSigmaDebug(page)).drawerOpen).toBe(true);

    // Tab 2: Lawful Probes (strictly separated from Crimson Fault Lab)
    await page.getByTestId('sigma-drawer-tab-lawful_probes').click();
    await expect(drawer).toHaveAttribute('data-zone', 'lawful_probe');
    await expect(page.getByTestId('sigma-drawer-zone-badge')).toContainText(
      'LAWFUL PROBE · NOT FAULT LAB',
    );
    await expect(page.getByTestId('sigma-lawful-probes-banner')).toBeVisible();
    await expect(page.getByTestId('sigma-drawer-panel-fault_lab')).toBeHidden();

    // A-62 BF16 tie-flip
    await page.getByTestId('sigma-lawful-probe-btn-a62_bf16_tie_flip').click();
    await expect(page.getByTestId('sigma-probe-a62')).toBeVisible();
    await expect(page.getByTestId('sigma-probe-a62')).toContainText('0 <-> 1 TIE-FLIP CONFIRMED');

    // A-64 U-repair
    await page.getByTestId('sigma-lawful-probe-btn-a64_u_repair').click();
    await expect(page.getByTestId('sigma-probe-a64')).toBeVisible();
    await expect(page.getByTestId('sigma-probe-a64-refutation')).toBeVisible();

    // A-10 V=1,920 online tiling
    await page.getByTestId('sigma-lawful-probe-btn-a10_tiled_v1920').click();
    const a10Card = page.getByTestId('sigma-probe-a10');
    await expect(a10Card).toBeVisible();
    await expect(a10Card).toContainText('1,920');
    await expect(a10Card).toContainText('<= 1 ULP GATE PASS');

    // Tab 3: Crimson Fault Lab (separated from Lawful Probes + 6/6 PASS on Healthy Oracle)
    await page.getByTestId('sigma-drawer-tab-fault_lab').click();
    await expect(drawer).toHaveAttribute('data-zone', 'crimson_fault_lab');
    await expect(page.getByTestId('sigma-fault-lab-banner')).toContainText('CRIMSON FAULT LAB');
    await expect(page.getByTestId('sigma-drawer-panel-lawful_probes')).toBeHidden();
    await expect(page.getByTestId('sigma-invariant-audit-strip')).toBeVisible();

    await page.getByTestId('sigma-fault-run-steered_feedback_leak').click();
    const faultComp = page.getByTestId('sigma-fault-comparison-panel');
    await expect(faultComp).toBeVisible();
    await expect(faultComp).toContainText('Healthy Oracle (6/6 PASS)');
    await expect(faultComp).toContainText('Source Branch Unmutated');
    await page.getByTestId('sigma-fault-clear').click();
    await expect(faultComp).toBeHidden();

    // Tab 4: Strictly Read-Only Training Cards
    await page.getByTestId('sigma-drawer-tab-training_cards').click();
    await expect(drawer).toHaveAttribute('data-zone', 'readonly_training');
    await expect(page.getByTestId('sigma-training-readonly-banner')).toContainText(
      'READ-ONLY · NO GRADIENTS',
    );
    await expect(page.getByTestId('sigma-training-a69-matrix')).toBeVisible();
    await expect(page.getByTestId('sigma-training-a71-spotlight')).toBeVisible();

    // Tab 5: Tier-2 Polish (A-38, A-35, A-61)
    await page.getByTestId('sigma-drawer-tab-polish').click();
    await expect(drawer).toHaveAttribute('data-zone', 'late_wave_polish');
    await expect(page.getByTestId('sigma-polish-stack')).toBeVisible();
    await expect(page.getByTestId('sigma-polish-card-a38')).toBeVisible();
    await expect(page.getByTestId('sigma-polish-card-a35')).toBeVisible();
    await expect(page.getByTestId('sigma-polish-card-a61')).toBeVisible();

    assertCleanUiStrings(await page.locator('body').textContent(), 'Slim Research Drawer body');
    guards.assertClean();
  });

  test(`7. A-76 20-Beat Guided Tour (Beat 1 -> 18 -> 19 Handoff -> 20 -> Escape Restore) & ${PAGES_BASE_PATH}sigma/ Subpath Parity`, async ({
    page,
  }) => {
    const guards = attachRuntimeGuards(page);

    // Part A: A-76 20-Beat Guided Tour on /sigma/
    await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    // Establish distinctive Free-Explore state on View 3 Steering before launching tour
    await page.getByTestId('sigma-view-tab-steering').click();
    await waitForSigmaSettled(page);
    const preTour = await getSigmaDebug(page);
    expect(preTour.viewId).toBe('steering');
    expect(preTour.tourActive).toBe(false);

    // Start 20-beat tour -> Beat 1 on View 1 Macro
    await page.getByTestId('sigma-tour-btn').click();
    await waitForSigmaSettled(page);

    const tourBanner = page.getByTestId('sigma-tour-banner');
    await expect(tourBanner).toBeVisible();
    await expect(page.getByTestId('sigma-tour-beat-counter')).toContainText('Beat 1 / 20');
    let dbg = await getSigmaDebug(page);
    expect(dbg.tourActive).toBe(true);
    expect(dbg.tourBeatIndex).toBe(0);
    expect(dbg.viewId).toBe('macro');
    expect(dbg.glErrorCount).toBe(0);

    // Jump to Beat 18 (index 17: View 4 Formation)
    await page.evaluate(() => {
      window.__sigmaSpatialDebug?.goToTourBeat(17);
    });
    await waitForSigmaSettled(page);
    dbg = await getSigmaDebug(page);
    expect(dbg.tourBeatIndex).toBe(17);
    expect(dbg.viewId).toBe('formation');
    expect(dbg.glErrorCount).toBe(0);
    await expect(page.getByTestId('sigma-tour-beat-counter')).toContainText('Beat 18 / 20');

    // Step to Beat 19 (index 18: View 4 -> View 7 Mode D exact candidate handoff)
    await page.getByTestId('sigma-tour-next-btn').click();
    await waitForSigmaSettled(page);
    dbg = await getSigmaDebug(page);
    expect(dbg.tourBeatIndex).toBe(18);
    expect(dbg.viewId).toBe('mode_d');
    expect(dbg.rafActive).toBe(false);
    await expect(page.getByTestId('sigma-tour-beat-counter')).toContainText('Beat 19 / 20');
    const handoffChip = page.getByTestId('sigma-tour-handoff-chip');
    await expect(handoffChip).toBeVisible();
    await expect(handoffChip).toContainText('V4 -> V7 Handoff');
    await expect(handoffChip).toContainText('FP64 NELBO');

    // Step to Beat 20 (index 19: A-67 Rooflines T = 65,536 Mirror)
    await page.getByTestId('sigma-tour-next-btn').click();
    await waitForSigmaSettled(page);
    dbg = await getSigmaDebug(page);
    expect(dbg.tourBeatIndex).toBe(19);
    expect(dbg.viewId).toBe('mode_d');
    await expect(page.getByTestId('sigma-tour-beat-counter')).toContainText('Beat 20 / 20');
    await expect(page.getByTestId('sigma-tour-next-btn')).toBeDisabled();
    assertCleanUiStrings(await tourBanner.textContent(), 'Beat 20 Tour Banner');

    // Press Escape to exit tour and restore Free-Explore state identically
    await page.keyboard.press('Escape');
    await waitForSigmaSettled(page);
    await expect(tourBanner).toBeHidden();

    const restored = await getSigmaDebug(page);
    expect(restored.tourActive).toBe(false);
    expect(restored.viewId).toBe(preTour.viewId);
    expect(restored.modelScale).toBe(preTour.modelScale);
    expect(restored.mode).toBe(preTour.mode);
    expect(restored.activeBranchId).toBe(preTour.activeBranchId);
    expect(restored.glErrorCount).toBe(0);

    // Part B: GitHub Pages Subpath Parity
    await page.goto(`${PAGES_BASE_URL}sigma/`, { waitUntil: 'networkidle' });
    await waitForSigmaSettled(page);

    const subpathJs = guards.loadedJsAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    const subpathCss = guards.loadedCssAssets.filter((u) => u.includes(`${PAGES_BASE_PATH}assets/`));
    expect(subpathJs.length, `Expected ${PAGES_BASE_PATH}assets/*.js HTTP 200`).toBeGreaterThan(0);
    expect(subpathCss.length, `Expected ${PAGES_BASE_PATH}assets/*.css HTTP 200`).toBeGreaterThan(0);

    await assertCanvasNonBlank(
      getAppCanvasLocator(page, 'sigma'),
      `Subpath ${PAGES_BASE_PATH}sigma/ Macro initial frame`,
    );
    expect(await getAppGlErrorCount(page, 'sigma')).toBe(0);
    expect((await getSigmaDebug(page)).rafActive).toBe(false);

    // Verify all 6 base-path-aware switcher links
    await expect(page.getByTestId('nav-to-nano')).toHaveAttribute('href', PAGES_BASE_PATH);
    await expect(page.getByTestId('nav-to-twotower')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}twotower/`,
    );
    await expect(page.getByTestId('nav-to-diffusion')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}diffusion/`,
    );
    await expect(page.getByTestId('nav-to-uni')).toHaveAttribute('href', `${PAGES_BASE_PATH}uni/`);
    await expect(page.getByTestId('nav-to-dory')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}dory/`,
    );
    await expect(page.getByTestId('nav-to-sigma')).toHaveAttribute(
      'href',
      `${PAGES_BASE_PATH}sigma/`,
    );
    await expect(page.getByTestId('nav-to-sigma')).toHaveAttribute('aria-current', 'page');

    assertCleanUiStrings(
      await page.locator('body').textContent(),
      `Subpath ${PAGES_BASE_PATH}sigma/ body`,
    );
    guards.assertClean();
  });
});

type SigmaDebug = import('../../src/sigma/app/spatialApp').SigmaSpatialDebugHandleEx;

async function loadSigmaProbe(page: Page) {
  await page.goto(ROOT_BASE_URL + '/sigma/', {waitUntil:'networkidle'});
  await waitForSigmaSettled(page);
}

async function recordCanvas(page: Page, name: string) {
  const canvas = getAppCanvasLocator(page, 'sigma');
  const stats = await canvas.evaluate((el:HTMLCanvasElement) => {
    const gl=el.getContext('webgl2')!;
    const info=gl.getExtension('WEBGL_debug_renderer_info');
    const rect=el.parentElement!.getBoundingClientRect();
    const d=window.__sigmaSpatialDebug as SigmaDebug;
    const pts=d.getActiveScene()!.landmarks.map(l=>d.projectPoint(l.world)!);
    const leaders=[...document.querySelectorAll<SVGLineElement>('.sigma-leader-svg line[data-sigma-landmark-leader]')].filter(l=>l.style.display!=='none');
    const errors=leaders.map(l=>Math.min(...pts.map(p=>Math.hypot(
      p.x-rect.left-l.x1.baseVal.value,p.y-rect.top-l.y1.baseVal.value))));
    return {css:[rect.width,rect.height],backing:[el.width,el.height],dpr:devicePixelRatio,
      renderer:info && gl.getParameter(info.UNMASKED_RENDERER_WEBGL),
      lost:gl.isContextLost(),error:gl.getError(),leaders:errors.length,maxError:Math.max(0,...errors)};
  });
  console.log(name,JSON.stringify(stats));
  expect(stats.error).toBe(0);
  expect(stats.lost).toBe(false);
  if (stats.css[1]>320) expect(stats.leaders).toBeGreaterThan(0);
  expect(stats.maxError).toBeLessThan(.2);
  for(const i of [0,1]) expect(Math.abs(stats.css[i]*stats.dpr-stats.backing[i])).toBeLessThanOrEqual(1);
  if (process.env.SIGMA_EVIDENCE) await page.screenshot({path:process.env.SIGMA_EVIDENCE+'/'+name+'.png'});
}

for (const deviceScaleFactor of [1,2]) {
  test.describe('Sigma projected cells DPR '+deviceScaleFactor,()=>{
    test.use({deviceScaleFactor});
    test('short stage, full stage, every U row, auxiliary, KV, ablation and all three sampler keys', async({page})=>{
      test.setTimeout(120_000);
      await loadSigmaProbe(page);
      for (const [width,height] of [[1440,900],[1280,330]]) {
        await page.setViewportSize({width,height});
        await page.evaluate(()=>window.__sigmaSpatialDebug!.setView('macro'));
        await waitForSigmaSettled(page);
        const tag=width+'x'+height+'-dpr'+deviceScaleFactor;
        await recordCanvas(page,'macro-'+tag);
        // CSS coordinates remain fractional for subpixel miniature tensors. Send
        // pointer events to the mounted canvas, not directly to a decoder.
        const evidence=await page.evaluate(()=>{
          const d=window.__sigmaSpatialDebug as SigmaDebug;
          const scene=d.getActiveScene()!;
          const el=document.querySelector<HTMLCanvasElement>('[data-testid="sigma-webgl-canvas"]')!;
          const hits:string[]=[];
          const failures:string[]=[];
          const check=(part:string,region:string,row:number,cols:number[])=>{
            const b=scene.pickBoxes.find(p=>p.partId===part)!;
            const f=b.frame!;
            const reg=scene.atlasAudit.regions.find(r=>r.id===region)!;
            for(const col of cols) {
              const u=(col+.5)/b.gridCols!-.5,v=(row+.5)/b.gridRows!-.5;
              const pt=f.center.map((c,i)=>c+f.axisU[i]*u*f.extent[0]+f.axisV[i]*v*f.extent[2]+f.axisN[i]*.5*f.extent[1]);
              const p=d.projectPoint([pt[0],pt[1],pt[2]])!;
              const opts={clientX:p.x,clientY:p.y,pointerId:7,pointerType:'mouse',bubbles:true};
              el.dispatchEvent(new PointerEvent('pointermove',opts));
              const h=d.getState().hoverPick;
              if (!p.visible || h?.partId!==part || h.row!==row || h.col!==col) continue;
              const idx=((reg.y0+row)*scene.atlasAudit.width+reg.x0+col)*2;
              const grid=h.cellGrid!, cell=row*grid.cols+col;
              const masked=!!grid.masked?.[cell];
              if (grid.values[cell]!==scene.atlas.data[idx] ||
                  (reg.isMaskedSheet && masked !== (scene.atlas.data[idx+1]===1)) ||
                  masked!==!!h.popover?.valueText.includes('MASKED')) {
                failures.push([part,row,col,masked,grid.values[cell],scene.atlas.data[idx],scene.atlas.data[idx+1]].join(':'));
              }
              hits.push([part,row,col,masked].join(':'));
              if(part==='macro_layer_n_minus_1') {
                el.dispatchEvent(new PointerEvent('pointerdown',opts));
                el.dispatchEvent(new PointerEvent('pointerup',opts));
              }
              return;
            }
            failures.push('no hit '+part+' r'+row);
          };
          for(let row=0;row<8;row++) check('macro_u_quarantine_lane','macro_u_lane',row,[12,8,20,4]);
          for(let row=0;row<4;row++) check('macro_aux_strip','macro_aux_strip',row,[0,11,5]);
          check('macro_kv_slab','macro_kv_slab',12,[1,0,2]);
          check('macro_kv_slab','macro_kv_slab',12,[15,14]);
          check('macro_layer_n_minus_1','macro_penult_act',4,[12,18,5]);
          const vd=d.getActiveScene()!.viewData;
          return {hits,failures,ablation:vd.kind==='macro'?vd.ablation.ablatedLayerIndex:null};
        });
        console.log('Cells',tag,JSON.stringify(evidence));
        expect(evidence.failures).toEqual([]);
        expect(evidence.ablation).toBe(width===1440 ? 25 : null);
        await page.evaluate(()=>window.__sigmaSpatialDebug!.setView('steering'));
        await waitForSigmaSettled(page);
        await recordCanvas(page,'steering-'+tag);
        for (const i of [0,1,2]) {
          const p=await page.evaluate(i=>(window.__sigmaSpatialDebug as SigmaDebug).projectPoint([6.55+(i-1)*.78,.22,.27])!,i);
          await page.mouse.click(p.x,p.y);
          const hit=await page.evaluate(()=>(window.__sigmaSpatialDebug as SigmaDebug).getState().selectedPick?.partId);
          expect(hit).toBe('steering_track_u'+(i+1));
        }
        expect((await getSigmaDebug(page)).glErrorCount).toBe(0);
      }
    });
  });
}

test('Sigma repeated WebGL2 restoration in Geometry and Steering including restore in 2D', async({page})=>{
  test.setTimeout(120_000);
  await loadSigmaProbe(page);
  const canvas=getAppCanvasLocator(page,'sigma');
  for (const view of ['representation','steering'] as const) {
    await page.evaluate(view=>{
      const d=window.__sigmaSpatialDebug!;
      if(view==='representation') d.setRepresentationStage('geometry');
      else d.setView(view);
    },view);
    await waitForSigmaSettled(page);
    await recordCanvas(page,view+'-1440x900-ready');
    const baseline=await canvas.screenshot();
    for (const background of [false,true]) {
      const before=await getSigmaDebug(page);
      await canvas.evaluate((el:HTMLCanvasElement,background)=>new Promise<void>((resolve,reject)=>{
        const gl=el.getContext('webgl2')!;
        const ext=gl.getExtension('WEBGL_lose_context');
        if(!ext) return reject(Error('WEBGL_lose_context required'));
        el.addEventListener('webglcontextlost',()=>{
          if(background) window.__sigmaSpatialDebug!.setView('masks');
          setTimeout(()=>ext.restoreContext(),100);
        },{once:true});
        el.addEventListener('webglcontextrestored',()=>resolve(),{once:true});
        ext.loseContext();
      }),background);
      if(background) await page.evaluate(view=>window.__sigmaSpatialDebug!.setView(view),view);
      await waitForSigmaSettled(page);
      await waitFrames(page,2);
      const after=await getSigmaDebug(page);
      expect(after.atlasUploadCount).toBeGreaterThan(before.atlasUploadCount);
      expect(after.atlasKey).toBe(before.atlasKey);
      expect(after.glErrorCount).toBe(0);
      await expect(page.getByTestId('sigma-webgl-fallback')).toBeHidden();
      await assertCanvasNonBlank(canvas,'restored '+view);
      const restored=await canvas.screenshot();
      console.log('restored',view,background,after.atlasUploadCount,restored.length,restored.equals(baseline));
      expect(restored.equals(baseline)).toBe(true);
    }
  }
  await page.setViewportSize({width:1280,height:330});
  await page.evaluate(()=>window.__sigmaSpatialDebug!.setRepresentationStage('geometry'));
  await waitForSigmaSettled(page);
  await recordCanvas(page,'representation-1280x330-ready');
});

test('Sigma keyboard focus, frontier navigation and read-only tour controls', async({page})=>{
  await loadSigmaProbe(page);
  const readBranch=()=>page.evaluate(()=>{
    const b=(window.__sigmaSpatialDebug as SigmaDebug).getSession().getActiveBranch();
    return {rev:b.revision,window:b.windowIndex,ids:b.committedTokens,len:b.kvCache.materializedLen};
  });
  const forward=page.getByTestId('sigma-dock-step-forward');
  const prev=page.getByTestId('sigma-dock-step-back');
  const before=await readBranch();
  await prev.press('Enter');
  await forward.press('Enter');
  expect(await readBranch()).toEqual(before);
  await forward.press('Enter');
  const after=await readBranch();
  expect(after.window).toBe(before.window+1);
  const windows=page.getByTestId('sigma-clock-window-slider');
  await windows.press('ArrowLeft');
  await windows.press('ArrowRight');
  expect(await readBranch()).toEqual(after);
  await page.getByTestId('sigma-view-tab-spec_kv').click();
  const cut=page.locator('[data-scissor="2"]');
  await cut.press('Enter');
  await expect(cut).toBeFocused();
  await page.locator('[data-action="run-modec-round"]').press('Enter');
  expect((await getSigmaDebug(page)).mode).toBe('C');
  await page.evaluate(()=>window.__sigmaSpatialDebug!.startTour(16));
  await expect(cut).toBeDisabled();
  await page.evaluate(()=>{const d=window.__sigmaSpatialDebug!;d.goToTourBeat(17);d.goToTourBeat(18);});
  await expect(page.locator('[data-action="select-candidate"]').first()).toBeDisabled();
  await expect(page.getByTestId('sigma-view-moded')).toContainText('L_diff (K=16)');
  await page.evaluate(()=>window.__sigmaSpatialDebug!.goToTourBeat(19));
  await expect(page.locator('[data-metric="flops"]')).toHaveClass(/is-active/);
  await page.keyboard.press('Escape');
  await expect(page.getByTestId('sigma-tour-banner')).toBeHidden();
  await page.setViewportSize({width:1280,height:330});
  const trigger=page.getByTestId('model-switcher-trigger');
  await trigger.press('ArrowDown');
  await page.keyboard.press('End');
  const menu=page.getByTestId('model-switcher-menu');
  await expect(menu.locator('a').last()).toBeFocused();
  await expect(menu.locator('a').last()).toBeInViewport();
  await page.keyboard.press('Escape');
  await expect(trigger).toBeFocused();
  expect((await getSigmaDebug(page)).glErrorCount).toBe(0);
});

test('Sigma cancels a live tour camera flight before restoring free explore and refitting on resize', async({page})=>{
  await loadSigmaProbe(page);
  const camera=()=>page.evaluate(()=>(window.__sigmaSpatialDebug as SigmaDebug).getCamera());
  const saved=await camera();
  await page.evaluate(()=>{
    const d=window.__sigmaSpatialDebug!;
    d.startTour(0); d.goToTourBeat(1); d.exitTour();
  });
  await waitForSigmaSettled(page);
  await waitFrames(page,5);
  expect(await camera()).toEqual(saved);
  await page.evaluate(()=>window.__sigmaSpatialDebug!.startTour(1));
  await page.setViewportSize({width:1280,height:330});
  await waitFrames(page,2);
  const short=await camera();
  await waitForSigmaSettled(page);
  expect(await camera()).toEqual(short);
  await page.keyboard.press('Escape');
  await waitForSigmaSettled(page);
  expect((await getSigmaDebug(page)).rafActive).toBe(false);
});

test('Sigma scores deferred tokens, retains ranked results on return from A-60, rejects stale work and tears down', async({page})=>{
  test.setTimeout(180_000);
  const guards=attachRuntimeGuards(page);
  await loadSigmaProbe(page);
  await page.evaluate(()=>{
    const d=window.__sigmaSpatialDebug as SigmaDebug;
    d.getSession().stepModeA({numSteps:2,deferCommitToNextM4:true});
    d.setView('mode_d');
  });
  await expect(page.getByTestId('sigma-moded-shuffle-btn')).toBeDisabled();
  await expect(page.locator('[data-action="drilldown-sphere"]').first()).toBeDisabled();
  const data=await page.evaluate(async()=>{
    const d=window.__sigmaSpatialDebug as SigmaDebug;
    const b=d.getSession().getActiveBranch();
    const start=b.kvCache.materializedLen;
    const out=await d.runModeDAsync({lCand:8,kappaFb:1,sliceBudgetMs:8});
    const r=out.result as import('../../src/sigma/modeD').SigmaModeDResultEx;
    return {start,ids:b.committedTokens,scored:Array.from(r.drawInputs.promptTokenIds!),end:b.kvCache.materializedLen};
  });
  expect(data.ids.length).toBeGreaterThan(data.start);
  expect(data.scored).toEqual(data.ids);
  expect(data.end).toBe(data.start);
  const rank=page.getByTestId('sigma-moded-rank-btn');
  await rank.click();
  await expect(page.locator('[data-sigma-draw]')).toHaveCount(3,{timeout:120_000});
  const rows=page.locator('tr').filter({has:page.locator('[data-action="drilldown-sphere"]')});
  const text=await rows.allTextContents();
  await rows.first().locator('[data-sigma-draw]').fill('4');
  await rows.first().locator('[data-sigma-slot]').fill('3');
  await rows.first().locator('button[data-action="drilldown-sphere"]').press('Enter');
  await waitForSigmaSettled(page);
  const coord=await page.evaluate(()=>window.__sigmaSpatialDebug!.getActiveScene()?.coord);
  expect([coord?.mode,coord?.stepIndex,coord?.slotIndex]).toEqual(['D',3,2]);
  await page.getByTestId('sigma-view-tab-mode_d').click();
  expect(await rows.allTextContents()).toEqual(text);
  const cancelled=await page.evaluate(async()=>{
    const d=window.__sigmaSpatialDebug as SigmaDebug;
    const pending=d.runModeDAsync({sliceBudgetMs:0});
    d.getSession().stepModeA({numSteps:2});
    return (await pending).cancelled;
  });
  expect(cancelled).toBe(true);
  for(let i=0;i<2;i++) {
    if(i) await loadSigmaProbe(page);
    const disposed=await page.evaluate(async()=>{
      const d=window.__sigmaSpatialDebug as SigmaDebug;
      d.setView('mode_d');
      const pending=d.runModeDAsync({sliceBudgetMs:0});
      window.dispatchEvent(new Event('beforeunload'));
      const result=await pending;
      await new Promise(requestAnimationFrame);
      return {gone:!window.__sigmaSpatialDebug,raf:d.rafActive,cancelled:result.cancelled,
        reattached:!!document.querySelector('[data-testid="sigma-view-moded"]')};
    });
    expect(disposed).toEqual({gone:true,raf:false,cancelled:true,reattached:false});
  }
  guards.assertClean();
});

test('Sigma Issue #18 & #20: Fault Lab 3B->8B->3B/step invalidation & coalesced A-16 disk drag replay', async ({
  page,
}) => {
  const guards = attachRuntimeGuards(page);
  await loadSigmaProbe(page);

  // ---- Issue #18: Fault Lab provenance + invalidation across 3B->8B->3B & same-branch Step Forward ----
  await page.getByTestId('sigma-drawer-toggle-btn').click();
  await page.getByTestId('sigma-drawer-tab-fault_lab').click();
  await page.getByTestId('sigma-fault-run-steered_feedback_leak').click();
  const faultComp = page.getByTestId('sigma-fault-comparison-panel');
  const invBadge = page.getByTestId('sigma-invariant-summary-badge');
  await expect(faultComp).toBeVisible();
  await expect(faultComp).toContainText('Source: 3B');
  await expect(invBadge).toContainText('Fault Clone');

  // Close drawer -> switch 3B -> 8B -> reopen drawer: stale 3B comparison must be cleared
  await page.getByTestId('sigma-drawer-close-btn').click();
  await page.getByTestId('sigma-ctrl-scale-8b').click();
  await waitForSigmaSettled(page);
  await page.getByTestId('sigma-drawer-toggle-btn').click();
  await expect(faultComp).toBeHidden();
  await expect(invBadge).toContainText('Healthy Branch');

  // Switch back to 3B branch pill 0: must stay cleared (no resurrection / silent rerun)
  await page.getByTestId('sigma-branch-pill-0').click();
  await waitForSigmaSettled(page);
  await expect(faultComp).toBeHidden();
  await expect(invBadge).toContainText('Healthy Branch');

  // Rerun on 3B, then Step Forward same branch -> comparison clears & KV advances
  await page.getByTestId('sigma-fault-run-steered_feedback_leak').click();
  await expect(faultComp).toBeVisible();
  const kvBefore = await page.evaluate(
    () => (window.__sigmaSpatialDebug as SigmaDebug).getSession().getActiveBranch().kvCache.materializedLen,
  );
  await page.getByTestId('sigma-dock-step-forward').click();
  await waitForSigmaSettled(page);
  const kvAfter = await page.evaluate(
    () => (window.__sigmaSpatialDebug as SigmaDebug).getSession().getActiveBranch().kvCache.materializedLen,
  );
  expect(kvAfter).toBeGreaterThan(kvBefore);
  await expect(faultComp).toBeHidden();
  await expect(invBadge).toContainText('Healthy Branch');
  await page.getByTestId('sigma-drawer-close-btn').click();

  // ---- Issue #20: Measure 20-move A-16 disk drag replay (coalesced DOM, atlas & GL work) ----
  await page.getByTestId('sigma-view-tab-steering').click();
  await waitForSigmaSettled(page);

  const replayMetrics = await page.evaluate(async () => {
    const debug = window.__sigmaSpatialDebug as SigmaDebug;
    const diskHost = document.querySelector<HTMLElement>('[data-testid=sigma-view3-a16-host]')!;
    const quadHost = document.querySelector<HTMLElement>('[data-testid=sigma-view3-a37-host]')!;
    const svg = diskHost.querySelector<SVGSVGElement>('[data-testid=sigma-a16-disk-svg]')!;
    const rect = svg.getBoundingClientRect();

    let diskMutations = 0;
    let quadMutations = 0;
    const diskObs = new MutationObserver(() => {
      diskMutations += 1;
    });
    const quadObs = new MutationObserver(() => {
      quadMutations += 1;
    });
    diskObs.observe(diskHost, { childList: true });
    quadObs.observe(quadHost, { childList: true });

    const atlasStart = debug.getSnapshot().atlasUploadCount;
    const startX = rect.left + rect.width * 0.56;
    const startY = rect.top + rect.height * 0.44;
    const endX = rect.left + rect.width * 0.84;
    const endY = rect.top + rect.height * 0.24;

    svg.dispatchEvent(
      new PointerEvent('pointerdown', {
        bubbles: true,
        cancelable: true,
        clientX: startX,
        clientY: startY,
        pointerId: 1,
      }),
    );
    // Burst 20 pointermove samples across the A-16 cone in one frame
    for (let i = 1; i <= 20; i += 1) {
      const t = i / 20;
      window.dispatchEvent(
        new PointerEvent('pointermove', {
          bubbles: true,
          cancelable: true,
          clientX: startX + (endX - startX) * t,
          clientY: startY + (endY - startY) * t,
          pointerId: 1,
        }),
      );
    }
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    window.dispatchEvent(
      new PointerEvent('pointerup', {
        bubbles: true,
        cancelable: true,
        clientX: endX,
        clientY: endY,
        pointerId: 1,
      }),
    );
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

    const burstDiskMutations = diskMutations;
    const burstQuadMutations = quadMutations;
    const burstAtlasUploads = debug.getSnapshot().atlasUploadCount - atlasStart;

    // Clamped no-op burst: 10 moves at identical extreme clamped corner
    diskMutations = 0;
    quadMutations = 0;
    const atlasBeforeClamp = debug.getSnapshot().atlasUploadCount;
    const curSvg = diskHost.querySelector<SVGSVGElement>('[data-testid=sigma-a16-disk-svg]')!;
    // Opposite the (+x, -y) positive cone: strictly clamped at apex (w=1.00, tau=1.00) for all 10 moves
    curSvg.dispatchEvent(
      new PointerEvent('pointerdown', {
        bubbles: true,
        cancelable: true,
        clientX: rect.left - rect.width * 5,
        clientY: rect.top + rect.height * 5,
        pointerId: 2,
      }),
    );
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    for (let i = 0; i < 10; i += 1) {
      window.dispatchEvent(
        new PointerEvent('pointermove', {
          bubbles: true,
          cancelable: true,
          clientX: rect.left - rect.width * (5 + i),
          clientY: rect.top + rect.height * (5 + i),
          pointerId: 2,
        }),
      );
      await new Promise((r) => requestAnimationFrame(r));
    }
    window.dispatchEvent(
      new PointerEvent('pointerup', {
        bubbles: true,
        cancelable: true,
        clientX: rect.left - rect.width * 16,
        clientY: rect.top + rect.height * 16,
        pointerId: 2,
      }),
    );
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));

    const clampedDiskMutations = diskMutations;
    const clampedQuadMutations = quadMutations;
    const clampedAtlasUploads = debug.getSnapshot().atlasUploadCount - atlasBeforeClamp;

    // Keyboard slider w-only input must NOT rebuild A-37 quadrant panel
    quadMutations = 0;
    const wSlider = document.querySelector<HTMLInputElement>('[data-testid=sigma-ctrl-w]')!;
    wSlider.value = '2.35';
    wSlider.dispatchEvent(new Event('input', { bubbles: true }));
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const sliderWQuadMutations = quadMutations;

    diskObs.disconnect();
    quadObs.disconnect();

    return {
      burstDiskMutations,
      burstQuadMutations,
      burstAtlasUploads,
      clampedDiskMutations,
      clampedQuadMutations,
      clampedAtlasUploads,
      sliderWQuadMutations,
      finalW: debug.getState().steeringW,
      glErrorCount: debug.getSnapshot().glErrorCount,
    };
  });

  console.log('[Sigma-Issue20-Replay]', JSON.stringify(replayMetrics));
  // Measured dramatic reduction from 22 disk / 22 A-37 / 21 atlas uploads down to <= 3!
  expect(replayMetrics.burstDiskMutations).toBeLessThanOrEqual(3);
  expect(replayMetrics.burstQuadMutations).toBeLessThanOrEqual(3);
  expect(replayMetrics.burstAtlasUploads).toBeLessThanOrEqual(3);
  expect(replayMetrics.clampedDiskMutations).toBeLessThanOrEqual(2);
  expect(replayMetrics.clampedQuadMutations).toBeLessThanOrEqual(2);
  expect(replayMetrics.clampedAtlasUploads).toBeLessThanOrEqual(2);
  expect(replayMetrics.sliderWQuadMutations).toBe(0);
  expect(replayMetrics.finalW).toBeCloseTo(2.35, 2);
  expect(replayMetrics.glErrorCount).toBe(0);
  guards.assertClean();
});

test('15. Issue #21: Each 3D frame clears the WebGL framebuffer exactly once with Sigma background across all 4 views (desktop & mobile)', async ({
  page,
}) => {
  const guards = attachRuntimeGuards(page);
  await page.goto(`${ROOT_BASE_URL}/sigma/`, { waitUntil: 'networkidle' });
  await waitForSigmaSettled(page);

  const canvas = getAppCanvasLocator(page, 'sigma');
  await canvas.evaluate((c) => {
    const gl = (c as HTMLCanvasElement).getContext('webgl2')!;
    const probe = {
      lastColor: [0, 0, 0, 0] as number[],
      inFrameClears: 0,
      perFrameClears: [] as number[],
      clearColors: [] as number[][],
    };
    Object.assign(window, { __sigmaClearProbe: probe });
    gl.clearColor = new Proxy(gl.clearColor, {
      apply(target, receiver, args) {
        probe.lastColor = [Number(args[0]), Number(args[1]), Number(args[2]), Number(args[3])];
        return Reflect.apply(target, receiver, args);
      },
    });
    gl.clear = new Proxy(gl.clear, {
      apply(target, receiver, args) {
        if (probe.inFrameClears === 0) {
          queueMicrotask(() => {
            probe.perFrameClears.push(probe.inFrameClears);
            probe.inFrameClears = 0;
          });
        }
        probe.inFrameClears += 1;
        probe.clearColors.push([...probe.lastColor]);
        return Reflect.apply(target, receiver, args);
      },
    });
  });

  const viewOrder: readonly SigmaViewId[] = ['representation', 'steering', 'formation', 'macro'];
  const viewports = [
    { label: 'desktop', width: 1440, height: 900 },
    { label: 'mobile', width: 320, height: 568 },
  ] as const;

  for (const vp of viewports) {
    await page.setViewportSize({ width: vp.width, height: vp.height });
    await waitFrames(page, 2);

    for (const viewId of viewOrder) {
      await page.evaluate(() => {
        const p = (window as unknown as Window & {
          __sigmaClearProbe: { perFrameClears: number[]; clearColors: number[][] };
        }).__sigmaClearProbe;
        p.perFrameClears.length = 0;
        p.clearColors.length = 0;
      });

      await page.getByTestId(`sigma-view-tab-${viewId}`).click();
      await waitForSigmaSettled(page);
      await waitFrames(page, 2);

      const sample = await page.evaluate(() => {
        const p = (window as unknown as Window & {
          __sigmaClearProbe: { perFrameClears: number[]; clearColors: number[][] };
        }).__sigmaClearProbe;
        return {
          perFrameClears: [...p.perFrameClears],
          clearColors: p.clearColors.map((c) => [...c]),
        };
      });

      expect(sample.perFrameClears.length, `${vp.label}/${viewId}: at least 1 rendered frame`).toBeGreaterThanOrEqual(1);
      for (const n of sample.perFrameClears) {
        expect(n, `${vp.label}/${viewId}: exactly 1 gl.clear per 3D frame`).toBe(1);
      }
      for (const rgba of sample.clearColors) {
        expect(rgba[0]).toBeCloseTo(0.9686, 4);
        expect(rgba[1]).toBeCloseTo(0.9725, 4);
        expect(rgba[2]).toBeCloseTo(0.9804, 4);
        expect(rgba[3]).toBeCloseTo(1.0, 4);
      }
      await assertCanvasNonBlank(canvas, `${vp.label} 3D view ${viewId}`);
      expect((await getSigmaDebug(page)).glErrorCount, `${vp.label}/${viewId} GL errors`).toBe(0);
    }
  }

  guards.assertClean();
});

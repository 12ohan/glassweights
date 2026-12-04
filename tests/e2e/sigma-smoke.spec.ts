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

import { writeFile } from 'node:fs/promises';
import { expect, test, type Locator, type Page } from '@playwright/test';
import { MODEL_REGISTRY, type ModelEntryId } from '../../src/shared/modelRegistry';
import { attachRuntimeGuards, getAppCanvasLocator, waitForAppSettled, waitFrames } from './helpers';

const views: Record<ModelEntryId, string[]> = {
  nano: [],
  twotower: ['view-tab-paired_gqa', 'view-tab-timestep'],
  diffusion: ['diffusion-view-gqa_rope', 'diffusion-view-mask_explorer', 'diffusion-view-spec_verify'],
  uni: ['uni-view-tab-joint_attn', 'uni-view-tab-ball_tree'],
  dory: ['dory-view-tab-hypersphere', 'dory-view-tab-gqa_rope'],
  sigma: ['sigma-view-tab-steering', 'sigma-view-tab-formation', 'sigma-view-tab-representation'],
  tt209m: [],
};

// Include calipers and projected sheet titles in the same collision set as landmarks.
const callouts: Record<ModelEntryId, string> = {
  nano: '.ov-pill, .ov-phase-tag',
  twotower: '.tt-ov-pill, .tt-ov-sheet-label, .tt-ov-caliper-label, .tt-ov-kv-tick, .tt-ov-axis-header',
  diffusion: '.df-ov-pill, .df-ov-sheet-label, .df-ov-caliper-label, .df-ov-kv-tick, .df-ov-axis-header',
  uni: '.uni-ov-pill, .uni-ov-caliper-label',
  dory: '.dory-ov-pill, .dory-ov-caliper-label, .dory-ov-kv-tick, .dory-ov-axis-header',
  sigma: '.sigma-lm-pill, .sigma-caliper-pill, .sigma-ov-axis-hdr',
  tt209m: '.tt209m-landmark-pill',
};

const panels = [
  '[data-testid$="-inspector-drawer"]', '[data-testid="sp-inspector"]',
  '[data-testid="sigma-research-drawer"]', '[data-testid="tt209m-drawer"]',
  '.stage-bottom-bar', '#floating-toolbar', '.sp-canvas-title-box', '.sp-bottom-dock',
  '.df-view-caption', '.df-rope-phasor', '.dory-charts-host', '.dory-stage-title-card',
  '.uni-stage-title-card', '.sigma-stage-action-strip', '.sigma-telemetry-card',
  '.sigma-camera-hint', '.sigma-view3-rail', '.tt209m-telemetry-card', '.tt209m-mobile-tel-toggle',
].join(',');

async function measure(canvas: Locator, id: ModelEntryId) {
  return canvas.evaluate((node, selectors) => {
    const stage = node.getBoundingClientRect();
    const viewport = new DOMRect(0, 0, innerWidth, innerHeight);
    const area = (r: DOMRect) => r.width * r.height;
    function intersect(a: DOMRect, b: DOMRect) {
      const left = Math.max(a.left, b.left);
      const top = Math.max(a.top, b.top);
      return new DOMRect(left, top, Math.max(0, Math.min(a.right, b.right) - left),
        Math.max(0, Math.min(a.bottom, b.bottom) - top));
    }
    const visibleStage = intersect(stage, viewport);
    function visible(el: Element) {
      return el.checkVisibility({ opacityProperty: true, visibilityProperty: true }) &&
        area(el.getBoundingClientRect()) > 0;
    }
    const labels = [...document.querySelectorAll(selectors.callouts)].filter(visible);
    const collisions: string[] = [];
    const describe = (el: Element) => el.textContent?.trim().slice(0, 50);
    for (const [i, label] of labels.entries()) {
      const box = label.getBoundingClientRect();
      if (box.left < stage.left - 1 || box.right > stage.right + 1 ||
          box.top < stage.top - 1 || box.bottom > stage.bottom + 1) {
        collisions.push(`${describe(label)} outside canvas`);
      }
      for (const other of labels.slice(i + 1)) {
        if (area(intersect(box, other.getBoundingClientRect())) > 0) {
          collisions.push(`${describe(label)} overlaps ${describe(other)}`);
        }
      }
    }

    // Also catch new absolute/fixed cards. Transparent full-stage overlay roots,
    // leader lines and the callouts themselves are not opaque control panels.
    const cards = [...document.querySelectorAll<HTMLElement>('body *')].filter((el) => {
      if (!(el instanceof HTMLElement) || el.contains(node) || !visible(el)) return false;
      if (el.matches(selectors.panels)) return true;
      const css = getComputedStyle(el);
      return (css.position === 'absolute' || css.position === 'fixed') &&
        css.backgroundColor !== 'rgba(0, 0, 0, 0)' && !el.closest(selectors.callouts);
    });
    const covers = cards.map(el => ({
      name: el.dataset.testid || el.className,
      rect: intersect(visibleStage, el.getBoundingClientRect()),
    })).filter(c => area(c.rect) > 0);
    for (const label of labels) {
      for (const { name, rect } of covers) {
        if (area(intersect(label.getBoundingClientRect(), rect)) > 0) {
          collisions.push(`${describe(label)} overlaps ${name}`);
        }
      }
    }

    // Union of clipped rectangles, so nested controls never count twice.
    const xs = [...new Set(covers.flatMap(c => [c.rect.left, c.rect.right]))].sort((a, b) => a - b);
    let blocked = 0;
    for (let i = 1; i < xs.length; i++) {
      const slice = covers.filter(c => c.rect.left < xs[i] && c.rect.right > xs[i - 1])
        .sort((a, b) => a.rect.top - b.rect.top);
      let bottom = 0;
      for (const { rect } of slice) {
        blocked += (xs[i] - xs[i - 1]) * Math.max(0, rect.bottom - Math.max(bottom, rect.top));
        bottom = Math.max(bottom, rect.bottom);
      }
    }
    return {
      overflow: document.documentElement.scrollWidth - innerWidth,
      available: (area(visibleStage) - blocked) / area(viewport),
      covered: blocked / area(visibleStage),
      cards: covers.map(c => ({ name: c.name, fraction: area(c.rect) / area(visibleStage) })),
      labels: labels.map(describe),
      collisions,
      top: stage.top,
    };
  }, { callouts: callouts[id], panels });
}

async function expectFits(locator: Locator) {
  await expect(locator).toBeVisible();
  const overflow = await locator.evaluate(el => {
    const r = el.getBoundingClientRect();
    let pixels = Math.max(-r.left, r.right - innerWidth, el.scrollWidth - el.clientWidth);
    for (let parent = el.parentElement; parent; parent = parent.parentElement) {
      const css = getComputedStyle(parent);
      if (css.display === 'contents' || css.overflowX === 'visible') continue;
      const clip = parent.getBoundingClientRect();
      pixels = Math.max(pixels, clip.left - r.left, r.right - clip.right);
    }
    return pixels;
  });
  expect(overflow, `${locator} clipped horizontally`).toBeLessThanOrEqual(1);
}

// A label can pass every pairwise collision check while covering the tensors.
// Keep the central quarter of the shorter stage dimension free at overview scale.
async function expectClearCutaway(canvas: Locator, id: 'uni' | 'dory') {
  const covered = await canvas.evaluate((node, selector) => {
    const stage = node.getBoundingClientRect();
    const mid = stage.top + stage.height / 2;
    const halfBand = Math.min(stage.width, stage.height) / 8;
    return [...document.querySelectorAll(selector)].filter(el => {
      const r = el.getBoundingClientRect();
      return r.height && r.top < mid + halfBand && r.bottom > mid - halfBand;
    }).map(el => el.textContent);
  }, `.${id}-ov-pill`);
  expect(covered, 'Captions encroach on the sheet cutaway').toEqual([]);
}

async function verifyView(page: Page, id: ModelEntryId, view: string, mobile: boolean) {
  const canvas = getAppCanvasLocator(page, id);
  await expect(canvas).toBeVisible();
  await waitForAppSettled(page, id);
  await page.evaluate(() => document.fonts.ready);
  await waitFrames(page, 2);
  const width = page.viewportSize()!.width;
  const name = `${id}-${width}-${view.split('-').at(-1)}`;
  await page.screenshot({ path: `.local/visual-qa/after/${name}.png` });
  const layout = await measure(canvas, id);
  await writeFile(`.local/visual-qa/after/${name}.json`, JSON.stringify(layout, null, 2));
  const details = `${name} ${(layout.available * 100).toFixed(1)}% available, ${JSON.stringify(layout.cards)}`;
  expect(layout.overflow, name).toBeLessThanOrEqual(1);
  expect(layout.labels, `${name} needs visible stage labels`).not.toHaveLength(0);
  expect(layout.collisions, name).toEqual([]);
  expect(layout.covered, details).toBeLessThanOrEqual(mobile ? 0.5 : 0.25);
  // Nano stacks its tutorial below the canvas on phones. Dory's plots share a side rail.
  const desktopMinimum = { dory: 0.65, twotower: 0.85, tt209m: 0.7, sigma: 0.55, nano: 0.6, uni: 0.55, diffusion: 0.5 };
  const minimum = mobile ? (id === 'nano' ? 0.35 : 0.4) : desktopMinimum[id];
  expect(layout.available, details).toBeGreaterThanOrEqual(minimum);
  await expectFits(page.getByTestId('model-switcher-trigger'));

  if (id === 'uni' || id === 'dory') {
    if (mobile) await expect(page.getByTestId(`${id}-inspector-drawer`)).toBeHidden();
    const summary = page.locator(`details.${id}-stage-title-card`);
    await expect(summary).toBeVisible();
    await expect(summary).not.toHaveAttribute('open');
    if (view === 'initial') {
      await summary.locator('summary').press('Enter');
      await expect(summary).toHaveAttribute('open');
      await page.keyboard.press('Escape');
      await expect(summary).not.toHaveAttribute('open');
      await waitForAppSettled(page, id);
    }
    if (id === 'uni') await expectFits(page.getByTestId('uni-timeline-dock'));
    if (id === 'uni' && view.endsWith('joint_attn')) {
      const checkJoint = async () => {
        for (const name of ['Scores Q0', 'Softmax Q0']) {
          await expect(page.locator('.uni-ov-pill:visible').filter({ hasText: name })).toHaveCount(1);
        }
        await expectClearCutaway(canvas, id);
      };
      await checkJoint();
      if (!mobile) {
        const stage = (await canvas.boundingBox())!;
        const x = stage.x + stage.width * 0.46;
        const y = stage.y + stage.height / 2;
        await page.mouse.move(x, y);
        await page.mouse.down();
        await page.mouse.move(x + 114, y - 42, { steps: 9 });
        await page.mouse.up();
        await page.mouse.move(2, 2);
        await waitForAppSettled(page, id);
        await checkJoint();
        expect((await measure(canvas, id)).collisions).toEqual([]);
      }
    }
    if (id === 'dory' && view !== 'initial') {
      if (view.endsWith('gqa_rope')) {
        await expectClearCutaway(canvas, id);
        if (!mobile) {
          const expansion = layout.labels.find(text => text?.startsWith('Q / Gate Expansion'));
          expect(expansion?.match(/8\.0x mini/gi)).toHaveLength(1);
          expect(expansion).toContain('1.60x PROD');
        }
      }
      const charts = page.getByTestId('dory-charts-inset-host');
      if (mobile) await expect(charts).toBeHidden();
      else {
        await expect(charts).toBeVisible();
        expect(layout.cards.map(c => c.name)).not.toContain('dory-charts-inset-host');
      }
      if (view.endsWith('hypersphere')) {
        const toggle = page.getByTestId('dory-inspector-toggle-btn');
        if (mobile) await toggle.click();
        await expectFits(page.getByTestId('dory-inspector-drawer').locator('table')
          .filter({ has: page.getByText('J_N', { exact: true }) }));
        if (mobile) await toggle.click();
      }
    }
  } else if (id === 'twotower') {
    await expect(page.getByTestId('sp-inspector')).toBeHidden();
    if (!mobile) expect(layout.top).toBeLessThanOrEqual(100);
    if (view === 'initial') {
      const toggle = page.getByTestId('btn-toggle-inspector');
      await toggle.click();
      const identity = page.getByTestId('selection-identity-card');
      await expectFits(identity);
      const clipped = await identity.locator('dd').evaluateAll(items =>
        items.filter(el => el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1)
          .map(el => el.textContent));
      expect(clipped, 'Inspector identity fields').toEqual([]);
      await toggle.click();
    }
  } else if (id === 'tt209m') {
    for (const tower of ['Tower A', 'Tower B']) {
      expect(layout.labels.some(text => text?.includes(tower)), tower).toBe(true);
    }
    if (mobile) expect(layout.top).toBeLessThanOrEqual(160);
  } else if (id === 'diffusion') {
    await expectFits(page.locator('.df-epistemic-pill'));
    const equation = page.locator('.df-formula-eq');
    await expectFits(equation);
    expect(await equation.evaluate(el =>
      el.scrollHeight <= el.clientHeight + 1 && el.getBoundingClientRect().bottom <= innerHeight + 1
    ), 'Formula must remain fully readable within the viewport').toBe(true);
    if (!mobile && !view.endsWith('gqa_rope')) expect(layout.top).toBeLessThanOrEqual(100);
    if (view.endsWith('mask_explorer')) {
      await expectFits(page.locator('.df-mask-tabs'));
      await expect(page.locator('.df-mask-tabs:visible')).toHaveCount(1);
      await expect(page.locator('.df-mask-tabs [role="tab"]:visible')).toHaveCount(5);
      await expect(page.getByRole('button', { name: /^VLM Quad(ratic)? SS$/ })
        .or(page.getByRole('tab', { name: /^VLM Quad(ratic)? SS$/ }))).toHaveCount(1);
      await expect(page.getByTestId('diffusion-stepper-bar').locator('button:visible')).toHaveCount(0);
    }
    if (view.endsWith('gqa_rope')) {
      const phasor = page.getByTestId('diffusion-rope-phasor');
      if (mobile) {
        await expect(phasor).toBeHidden();
        await page.getByTestId('diffusion-rope-phasor-toggle').click();
      }
      await expect(phasor).toBeVisible();
      const stage = (await canvas.boundingBox())!;
      const dock = (await phasor.boundingBox())!;
      expect(mobile ? dock.y - stage.y - stage.height : dock.x - stage.x - stage.width)
        .toBeGreaterThanOrEqual(-1);
      const texts = await phasor.locator('svg text').evaluateAll(nodes =>
        nodes.map(node => node.getBoundingClientRect().toJSON()));
      expect(texts.length).toBeGreaterThan(1);
      for (const [i, a] of texts.entries()) {
        for (const b of texts.slice(i + 1)) {
          expect(a.right <= b.left || b.right <= a.left || a.bottom <= b.top || b.bottom <= a.top,
            'Phasor SVG annotations must not overlap').toBe(true);
        }
      }
      if (mobile) {
        await page.screenshot({ path: `.local/visual-qa/after/${name}-phasor.png` });
        await page.getByTestId('diffusion-rope-phasor-toggle').click();
      }
    }
  } else if (id === 'sigma') {
    await expectFits(page.locator('.sigma-timeline-dock'));
    await expectFits(page.getByTestId('sigma-controls-bar'));
    if (view.endsWith('formation')) {
      await expectFits(page.getByTestId('sigma-ctrl-stride'));
      const bar = page.getByTestId('sigma-stage-action-strip');
      await expectFits(bar);
      if (mobile) await page.locator('.sigma-telemetry-toggle').click();
      const a = (await bar.boundingBox())!;
      const t = (await page.getByTestId('sigma-telemetry-card').boundingBox())!;
      expect(a.y >= t.y + t.height || a.x >= t.x + t.width).toBe(true);
      if (mobile) await page.locator('.sigma-telemetry-toggle').click();
    }
  }
}

// Use Chromium's native touch stream so pointer capture, CSS touch-action and
// accidental single-finger orbit/pick handlers are exercised together.
async function checkPinch(page: Page, id: ModelEntryId) {
  const canvas = getAppCanvasLocator(page, id);
  const box = (await canvas.boundingBox())!;
  const x = Math.round(box.x + box.width / 2);
  const y = Math.round(box.y + box.height / 2);
  const points = (radius: number) => [{ x: x - radius, y, id: 1 }, { x: x + radius, y, id: 2 }];
  const client = await page.context().newCDPSession(page);
  const capture = () => page.screenshot({ clip: { x: x - 120, y: y - 100, width: 240, height: 200 } });
  const before = await capture();
  await client.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: points(50) });
  await client.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: points(85) });
  await waitForAppSettled(page, id);
  const zoomed = await capture();
  await client.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: points(50) });
  await client.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
  await client.detach();
  await waitForAppSettled(page, id);
  expect(zoomed.equals(before), 'spreading two fingers must change the scene').toBe(false);
  expect((await capture()).equals(before), 'reversing the pinch must restore the scene').toBe(true);
  expect(await page.evaluate(() => window.visualViewport?.scale)).toBe(1);
}

for (const viewport of [{ width: 1440, height: 900 }, { width: 390, height: 844 }]) {
  const mobile = viewport.width === 390;
  test.describe(`Layout ${viewport.width}×${viewport.height}`, () => {
    test.use({ viewport, isMobile: mobile, hasTouch: mobile });
    for (const { id, pathSuffix } of MODEL_REGISTRY) {
      test(`/${pathSuffix} stage, overlays and controls`, async ({ page }) => {
        const guards = attachRuntimeGuards(page);
        await page.goto(`/${pathSuffix}`);
        for (const view of ['initial', ...views[id]]) {
          await test.step(view, async () => {
            if (view !== 'initial') await page.getByTestId(view).click();
            await verifyView(page, id, view, mobile);
            if (mobile && view === 'initial' && id !== 'nano') {
              await checkPinch(page, id);
            }
            guards.assertClean();
          });
        }
      });
    }
  });
}

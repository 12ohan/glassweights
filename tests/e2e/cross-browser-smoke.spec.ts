import { expect, test } from '@playwright/test';
import { MODEL_REGISTRY, type ModelEntryId } from '../../src/shared/modelRegistry';
import {
  assertCanvasNonBlank,
  attachRuntimeGuards,
  getAppCanvasLocator,
  getAppGlErrorCount,
  waitForAppSettled,
  waitFrames,
} from './helpers';

const SECONDARY_VIEW_TESTID: Readonly<Record<ModelEntryId, string>> = {
  nano: '[data-mode="cutaway_gqa"]',
  twotower: '[data-testid="view-tab-paired_gqa"]',
  diffusion: '[data-testid="diffusion-view-gqa_rope"]',
  uni: '[data-testid="uni-view-tab-joint_attn"]',
  dory: '[data-testid="dory-view-tab-hypersphere"]',
  sigma: '[data-testid="sigma-view-tab-steering"]',
  tt209m: '[data-testid="tt209m-view-tab-splicing"]',
};

test.describe('Cross-Browser WebGL2, GlassCamera & Responsive Smoke (All 7 Routes)', () => {
  for (const entry of MODEL_REGISTRY) {
    test(`/${entry.pathSuffix} renders WebGL2 cleanly, orbits/zooms, switches views, and handles mobile layout`, async ({
      page,
    }) => {
      const guards = attachRuntimeGuards(page);

      await page.goto(`/${entry.pathSuffix}`, { waitUntil: 'networkidle' });
      await waitForAppSettled(page, entry.id);

      const canvas = getAppCanvasLocator(page, entry.id);
      await expect(canvas).toBeVisible();
      await assertCanvasNonBlank(canvas, `${entry.id} initial frame`);

      // Verify zero WebGL2 errors (covers RG32F/RGBA32F textures, fwidth(), GlassManifoldPass, StudioFloorPass)
      if (entry.id !== 'nano') {
        expect(await getAppGlErrorCount(page, entry.id), `${entry.id} initial GL errors`).toBe(0);
      }

      // Exercise GlassCameraController orbit drag + cursor-centered wheel zoom
      const box = await canvas.boundingBox();
      expect(box, `${entry.id} canvas bounding box`).not.toBeNull();
      const cx = box!.x + box!.width * 0.5;
      const cy = box!.y + box!.height * 0.5;
      const beforeDrag = await canvas.screenshot();
      await page.mouse.move(cx - 25, cy - 10);
      await page.mouse.down();
      await page.mouse.move(cx + 55, cy + 18, { steps: 4 });
      await page.mouse.up();
      await page.mouse.wheel(0, -180);
      await waitForAppSettled(page, entry.id);
      const afterDrag = await canvas.screenshot();
      expect(afterDrag.equals(beforeDrag), `${entry.id} orbit+zoom must update rendered canvas`).toBe(
        false,
      );

      // Switch to a secondary 3D view (exercises cutaway/glass/hypersphere shaders)
      await page.locator(SECONDARY_VIEW_TESTID[entry.id]).click();
      await waitForAppSettled(page, entry.id);
      await assertCanvasNonBlank(canvas, `${entry.id} secondary view`);
      if (entry.id !== 'nano') {
        expect(await getAppGlErrorCount(page, entry.id), `${entry.id} secondary GL errors`).toBe(0);
      }

      // Responsive narrow viewport (390×844) checks CSS media queries (@media (width < 900px) etc.)
      await page.setViewportSize({ width: 390, height: 844 });
      await waitFrames(page, 4);
      await waitForAppSettled(page, entry.id);
      const overflowPx = await page.evaluate(
        () => document.documentElement.scrollWidth - window.innerWidth,
      );
      expect(overflowPx, `${entry.id} mobile horizontal overflow`).toBeLessThanOrEqual(2);

      // Verify OG social meta tags exist on every route
      const ogImg = await page.locator('meta[property="og:image"]').getAttribute('content');
      expect(ogImg).toContain(`/og/${entry.id}.png`);

      guards.assertClean();
    });
  }

  test('branded /404.html renders cleanly with links to all 7 visualizers', async ({ page }) => {
    const guards = attachRuntimeGuards(page);
    await page.goto('/404.html', { waitUntil: 'networkidle' });
    await expect(page.locator('#routes a')).toHaveCount(7);
    guards.assertClean();
  });
});

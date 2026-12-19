import { expect, test, type Locator, type Page } from '@playwright/test';
import { PAGES_BASE_PATH, PAGES_BASE_URL, ROOT_BASE_URL } from '../../playwright.config';
import { assertCanvasNonBlank, waitFrames } from './helpers';

import { createDefaultHybridModel } from '../../src/math/hybridFlow';
import { createDecodeSession, getActiveDecodeStep } from '../../src/math/incrementalDecode';
import { buildOutputCutaway } from '../../src/scene/outputCutaway';
import { localToWorldOnFrame } from '../../src/render/sheetFrame';

interface WebGL2Telemetry {
  vp?: number[];
  bufferWrites: number;
  atlasDiffs: number[];
  hasWebGL2: boolean;
  glErrors: number[];
  totalDrawCalls: number;
  linesPassProgramLinked: boolean;
  linesPassDraws: number;
  linesPassLastInstanceCount: number;
  linesPassLastTotalLineCount: number;
  linesPassLastGuideCount: number;
  rafCount: number;
  pendingRafCount: number;
}

declare global {
  interface Window {
    __webgl2Telemetry?: WebGL2Telemetry;
  }
}

interface PageErrorGuard {
  readonly pageErrors: string[];
  readonly consoleErrors: string[];
  assertClean: () => void;
}

function attachErrorGuards(page: Page): PageErrorGuard {
  const pageErrors: string[] = [];
  const consoleErrors: string[] = [];

  page.on('pageerror', (err) => {
    pageErrors.push(err.stack ?? err.message);
  });
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text());
    }
  });

  return {
    pageErrors,
    consoleErrors,
    assertClean: () => {
      expect(pageErrors, `Unexpected page errors: ${pageErrors.join('\n')}`).toEqual([]);
      expect(consoleErrors, `Unexpected console errors: ${consoleErrors.join('\n')}`).toEqual([]);
    },
  };
}

/**
 * Non-invasive WebGL2 & RAF telemetry probe injected before app boot.
 * Observes context creation, LinesPass guide-line uploads/draws (18-float stride, iStyle === 2),
 * WebGL errors (`gl.getError()`), and requestAnimationFrame counts without mutating app behavior.
 */
async function installWebGL2Telemetry(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const telemetry: WebGL2Telemetry = {
      bufferWrites: 0,
      atlasDiffs: [],
      hasWebGL2: false,
      glErrors: [],
      totalDrawCalls: 0,
      linesPassProgramLinked: false,
      linesPassDraws: 0,
      linesPassLastInstanceCount: 0,
      linesPassLastTotalLineCount: 0,
      linesPassLastGuideCount: 0,
      rafCount: 0,
      pendingRafCount: 0,
    };
    window.__webgl2Telemetry = telemetry;

    const pendingRafIds = new Set<number>();
    const origRaf = window.requestAnimationFrame.bind(window);
    const origCancelRaf = window.cancelAnimationFrame.bind(window);
    window.requestAnimationFrame = (cb: FrameRequestCallback): number => {
      let id = 0;
      id = origRaf((ts) => {
        pendingRafIds.delete(id);
        telemetry.pendingRafCount = pendingRafIds.size;
        telemetry.rafCount += 1;
        cb(ts);
      });
      pendingRafIds.add(id);
      telemetry.pendingRafCount = pendingRafIds.size;
      return id;
    };
    window.cancelAnimationFrame = (handle: number): void => {
      pendingRafIds.delete(handle);
      telemetry.pendingRafCount = pendingRafIds.size;
      origCancelRaf(handle);
    };

    const LINE_INSTANCE_FLOATS = 18;
    const LINE_STYLE_OFFSET = 7;
    const LINE_OWNER_OFFSET = 9;
    const LINE_STYLE_GUIDE = 2;

    const origGetContext = HTMLCanvasElement.prototype.getContext;
    const wrappedContexts = new WeakSet<WebGL2RenderingContext>();

    HTMLCanvasElement.prototype.getContext = function (
      this: HTMLCanvasElement,
      contextId: string,
      options?: unknown,
    ): RenderingContext | null {
      const ctx = origGetContext.call(
        this,
        contextId as never,
        options as never,
      ) as RenderingContext | null;
      if (contextId !== 'webgl2' || !ctx) {
        return ctx;
      }

      const gl = ctx as WebGL2RenderingContext;
      if (this.id === 'gl-canvas') {
        telemetry.hasWebGL2 = true;
      }
      if (wrappedContexts.has(gl)) {
        return ctx;
      }
      wrappedContexts.add(gl);
      const matrix = gl.uniformMatrix4fv.bind(gl);
      gl.uniformMatrix4fv = (location, transpose, data, ...args) => {
        telemetry.vp = Array.from(data);
        matrix(location, transpose, data, ...args);
      };

      const shaderSources = new WeakMap<WebGLShader, string>();
      const programShaders = new WeakMap<WebGLProgram, WebGLShader[]>();
      const linesPrograms = new WeakSet<WebGLProgram>();
      let currentProgram: WebGLProgram | null = null;
      let boundArrayBuffer: WebGLBuffer | null = null;
      const bufferLineStats = new WeakMap<WebGLBuffer, { total: number; guide: number }>();

      const origShaderSource = gl.shaderSource.bind(gl);
      gl.shaderSource = (shader: WebGLShader, source: string) => {
        shaderSources.set(shader, source);
        origShaderSource(shader, source);
      };

      const origAttachShader = gl.attachShader.bind(gl);
      gl.attachShader = (program: WebGLProgram, shader: WebGLShader) => {
        const list = programShaders.get(program) ?? [];
        list.push(shader);
        programShaders.set(program, list);
        origAttachShader(program, shader);
      };

      const origLinkProgram = gl.linkProgram.bind(gl);
      gl.linkProgram = (program: WebGLProgram) => {
        origLinkProgram(program);
        const shaders = programShaders.get(program) ?? [];
        const combinedSrc = shaders.map((sh) => shaderSources.get(sh) ?? '').join('\n');
        const isLinesPass =
          combinedSrc.includes('uGuideColor') && combinedSrc.includes('iCssWidth');
        if (isLinesPass && gl.getProgramParameter(program, gl.LINK_STATUS)) {
          linesPrograms.add(program);
          telemetry.linesPassProgramLinked = true;
        }
      };

      const origUseProgram = gl.useProgram.bind(gl);
      gl.useProgram = (program: WebGLProgram | null) => {
        currentProgram = program;
        origUseProgram(program);
      };

      const origBindBuffer = gl.bindBuffer.bind(gl);
      gl.bindBuffer = (target: number, buffer: WebGLBuffer | null) => {
        if (target === gl.ARRAY_BUFFER) {
          boundArrayBuffer = buffer;
        }
        origBindBuffer(target, buffer);
      };

      // Keep the copy inside the page. Only changed-byte counts cross the wire.
      let previous: Uint8Array | undefined;
      const upload = gl.texImage2D.bind(gl);
      gl.texImage2D = ((...args: unknown[]) => {
        const data = args[8];
        if (args[2] === gl.RG32F && data instanceof Float32Array) {
          const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
          let diff = 0;
          for (let i = 0; i < bytes.length; i++) if (bytes[i] !== previous?.[i]) diff++;
          telemetry.atlasDiffs.push(diff);
          previous = bytes.slice();
        }
        return (upload as (...a: unknown[]) => void)(...args);
      }) as WebGL2RenderingContext['texImage2D'];

      const origBufferData = gl.bufferData.bind(gl);
      gl.bufferData = ((...args: unknown[]) => {
        telemetry.bufferWrites++;
        const [target, srcData] = args;
        if (
          target === gl.ARRAY_BUFFER &&
          boundArrayBuffer &&
          srcData instanceof Float32Array &&
          srcData.length >= LINE_INSTANCE_FLOATS &&
          srcData.length % LINE_INSTANCE_FLOATS === 0
        ) {
          const total = srcData.length / LINE_INSTANCE_FLOATS;
          let guide = 0;
          for (let i = 0; i < total; i++) {
            const base = i * LINE_INSTANCE_FLOATS;
            const style = Math.round(srcData[base + LINE_STYLE_OFFSET]);
            const owner = Math.round(srcData[base + LINE_OWNER_OFFSET]);
            const face0 = Math.round(srcData[base + 10]);
            const face1 = Math.round(srcData[base + 11]);
            if (style === LINE_STYLE_GUIDE && owner === -1 && face0 === -1 && face1 === -1) {
              guide += 1;
            }
          }
          bufferLineStats.set(boundArrayBuffer, { total, guide });
          if (guide > 0) {
            telemetry.linesPassLastTotalLineCount = total;
            telemetry.linesPassLastGuideCount = guide;
          }
        }
        return (origBufferData as (...a: unknown[]) => void)(...args);
      }) as WebGL2RenderingContext['bufferData'];

      const recordError = () => {
        const err = gl.getError();
        if (err !== gl.NO_ERROR) {
          telemetry.glErrors.push(err);
        }
      };

      const origDrawElementsInstanced = gl.drawElementsInstanced.bind(gl);
      gl.drawElementsInstanced = (
        mode: number,
        count: number,
        type: number,
        offset: number,
        instanceCount: number,
      ) => {
        origDrawElementsInstanced(mode, count, type, offset, instanceCount);
        telemetry.totalDrawCalls += 1;
        if (currentProgram && linesPrograms.has(currentProgram)) {
          telemetry.linesPassDraws += 1;
          telemetry.linesPassLastInstanceCount = instanceCount;
        }
        recordError();
      };

      const origDrawElements = gl.drawElements.bind(gl);
      gl.drawElements = (mode: number, count: number, type: number, offset: number) => {
        origDrawElements(mode, count, type, offset);
        telemetry.totalDrawCalls += 1;
        recordError();
      };

      const origDrawArrays = gl.drawArrays.bind(gl);
      gl.drawArrays = (mode: number, first: number, count: number) => {
        origDrawArrays(mode, first, count);
        telemetry.totalDrawCalls += 1;
        recordError();
      };

      const origDrawArraysInstanced = gl.drawArraysInstanced.bind(gl);
      gl.drawArraysInstanced = (
        mode: number,
        first: number,
        count: number,
        instanceCount: number,
      ) => {
        origDrawArraysInstanced(mode, first, count, instanceCount);
        telemetry.totalDrawCalls += 1;
        recordError();
      };

      return ctx;
    } as HTMLCanvasElement['getContext'];
  });
}

async function assertCanvasRenderedNonBlank(canvas: Locator, label: string): Promise<void> {
  await assertCanvasNonBlank(canvas, label, {
    minWidth: 101,
    minHeight: 101,
    minBuckets: 8,
    minNonBgRatio: 0.015,
    bgTolerance: 24,
  });
}

async function getTelemetry(page: Page): Promise<WebGL2Telemetry> {
  const data = await page.evaluate(() => window.__webgl2Telemetry);
  expect(data, 'WebGL2 telemetry hook should be initialized').toBeDefined();
  return data!;
}

async function resetLineCounters(page: Page): Promise<void> {
  await page.evaluate(() => {
    if (!window.__webgl2Telemetry) return;
    window.__webgl2Telemetry.linesPassDraws = 0;
    window.__webgl2Telemetry.linesPassLastInstanceCount = 0;
    window.__webgl2Telemetry.linesPassLastTotalLineCount = 0;
    window.__webgl2Telemetry.linesPassLastGuideCount = 0;
  });
}

async function setRangeInputValue(locator: Locator, value: number): Promise<void> {
  await locator.evaluate((el, val) => {
    const input = el as HTMLInputElement;
    input.value = String(val);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

interface OverlayLabelRect {
  text: string;
  className: string;
  left: number;
  top: number;
  right: number;
  bottom: number;
}

interface OverlayBoxRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

interface OverlaySettleSnapshot {
  rafCount: number;
  pendingRafCount: number;
  labels: OverlayLabelRect[];
  popover: OverlayBoxRect | null;
}

interface WaitForProjectedOverlaySettledOptions {
  timeoutMs?: number;
  quietMs?: number;
  minLabels?: number;
  includePopover?: boolean;
  predicate?: (labels: OverlayLabelRect[]) => boolean;
  description?: string;
}

async function getVisibleOverlayLabelRects(page: Page): Promise<OverlayLabelRect[]> {
  return page.evaluate(() => {
    const host = document.getElementById('overlay-labels');
    if (!host) return [];
    const out: OverlayLabelRect[] = [];
    for (const child of Array.from(host.children)) {
      const el = child as HTMLElement;
      if (el.classList.contains('ov-cell-popover')) continue;
      const style = window.getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) {
        continue;
      }
      const text = (el.textContent ?? '').trim();
      if (!text) continue;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) continue;
      out.push({
        text,
        className: el.className,
        left: rect.left,
        top: rect.top,
        right: rect.right,
        bottom: rect.bottom,
      });
    }
    return out;
  });
}

async function captureOverlaySettleSnapshot(
  page: Page,
  includePopover: boolean,
): Promise<OverlaySettleSnapshot> {
  return page.evaluate((checkPopover) => {
    const telemetry = window.__webgl2Telemetry;
    const host = document.getElementById('overlay-labels');
    const labels: OverlayLabelRect[] = [];
    let popover: OverlayBoxRect | null = null;

    if (host) {
      for (const child of Array.from(host.children)) {
        const el = child as HTMLElement;
        const style = window.getComputedStyle(el);
        const hidden =
          style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0;
        if (el.classList.contains('ov-cell-popover')) {
          if (checkPopover && !hidden) {
            const rect = el.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
              popover = {
                left: rect.left,
                top: rect.top,
                right: rect.right,
                bottom: rect.bottom,
              };
            }
          }
          continue;
        }
        if (hidden) continue;
        const text = (el.textContent ?? '').trim();
        if (!text) continue;
        const rect = el.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) continue;
        labels.push({
          text,
          className: el.className,
          left: rect.left,
          top: rect.top,
          right: rect.right,
          bottom: rect.bottom,
        });
      }
    }

    return {
      rafCount: telemetry?.rafCount ?? 0,
      pendingRafCount: telemetry?.pendingRafCount ?? 0,
      labels,
      popover,
    };
  }, includePopover);
}

function maxOverlayBoxDeltaPx(a: OverlayBoxRect, b: OverlayBoxRect): number {
  return Math.max(
    Math.abs(a.left - b.left),
    Math.abs(a.top - b.top),
    Math.abs(a.right - b.right),
    Math.abs(a.bottom - b.bottom),
  );
}

/**
 * Waits for Nano's smooth camera fly (`CAMERA_FLY_DURATION_MS = 650 ms`) and projected DOM overlays
 * (`#overlay-labels` + optional `.ov-cell-popover`) to settle deterministically across fast GPU and
 * variable-rate SwiftShader runners:
 *  1. Observable RAF quiescence: zero pending RAFs and `rafCount` delta === 0 across `quietMs`
 *     (using a pure timer window with no test RAFs inside the window).
 *  2. Projected overlay stability: identical visible `#overlay-labels` texts/classes with
 *     `max(|deltaPx|) < 0.5` across the quiet window, plus optional popover stability and predicate.
 */
async function waitForProjectedOverlaySettled(
  page: Page,
  opts: WaitForProjectedOverlaySettledOptions = {},
): Promise<OverlayLabelRect[]> {
  const {
    timeoutMs = 6000,
    quietMs = 120,
    minLabels = 1,
    includePopover = false,
    predicate,
    description = 'projected overlay',
  } = opts;

  const sleep = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

  // Let the post-interaction click/key/resize handler render at least one frame first.
  await waitFrames(page, 1);

  const deadline = Date.now() + timeoutMs;
  let lastDiag = 'no samples captured';

  while (Date.now() < deadline) {
    const before = await captureOverlaySettleSnapshot(page, includePopover);
    if (before.pendingRafCount > 0) {
      lastDiag = `pendingRafCount=${before.pendingRafCount}, labels=${before.labels.length}`;
      const remaining = deadline - Date.now();
      if (remaining <= 0) break;
      await sleep(Math.min(50, remaining));
      continue;
    }

    const quietWindow = Math.min(quietMs, Math.max(10, deadline - Date.now()));
    await sleep(quietWindow);

    const after = await captureOverlaySettleSnapshot(page, includePopover);
    const rafDelta = after.rafCount - before.rafCount;
    const rafIdle =
      before.pendingRafCount === 0 && after.pendingRafCount === 0 && rafDelta === 0;

    let maxLabelDelta = Infinity;
    if (
      before.labels.length === after.labels.length &&
      before.labels.every(
        (lbl, idx) =>
          lbl.text === after.labels[idx].text && lbl.className === after.labels[idx].className,
      )
    ) {
      maxLabelDelta = 0;
      for (let i = 0; i < after.labels.length; i++) {
        const delta = maxOverlayBoxDeltaPx(before.labels[i], after.labels[i]);
        if (delta > maxLabelDelta) maxLabelDelta = delta;
      }
    }

    const labelsStable = after.labels.length >= minLabels && maxLabelDelta < 0.5;

    let popoverStable = true;
    let popoverDelta = 0;
    if (includePopover) {
      if (!before.popover || !after.popover) {
        popoverStable = false;
        popoverDelta = Infinity;
      } else {
        popoverDelta = maxOverlayBoxDeltaPx(before.popover, after.popover);
        popoverStable = popoverDelta < 0.5;
      }
    }

    const predicateOk = predicate ? predicate(after.labels) : true;

    if (rafIdle && labelsStable && popoverStable && predicateOk) {
      return after.labels;
    }

    lastDiag =
      `rafDelta=${rafDelta}, pendingRaf=${after.pendingRafCount}, ` +
      `labels=${after.labels.length} (min=${minLabels}), maxLabelDeltaPx=${
        Number.isFinite(maxLabelDelta) ? maxLabelDelta.toFixed(2) : 'mismatch'
      }, ` +
      `popoverOk=${popoverStable} (deltaPx=${
        Number.isFinite(popoverDelta) ? popoverDelta.toFixed(2) : 'missing'
      }), ` +
      `predicateOk=${predicateOk}, visible=[${after.labels.map((l) => l.text).join(' | ')}]`;

    const remaining = deadline - Date.now();
    if (remaining <= 0) break;
    await sleep(Math.min(40, remaining));
  }

  throw new Error(
    `Timed out after ${timeoutMs}ms waiting for ${description} to settle (${lastDiag})`,
  );
}

test.describe('Nemotron 3 Nano v1.0 · WebGL2 & UI Hardening Smoke Suite', () => {
  test('1. WebGL2 init, non-blank render, and zero browser or GL errors', async ({ page }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 4);

    const canvas = page.locator('#gl-canvas');
    await expect(canvas).toBeVisible();
    await expect(page.locator('#webgl-fallback')).toBeHidden();

    const box = await canvas.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.width).toBeGreaterThan(300);
    expect(box!.height).toBeGreaterThan(300);

    const tel = await getTelemetry(page);
    expect(tel.hasWebGL2).toBe(true);
    expect(tel.totalDrawCalls).toBeGreaterThan(0);
    expect(tel.glErrors).toEqual([]);

    await assertCanvasRenderedNonBlank(canvas, 'Initial Tower WebGL2 frame');
    guard.assertClean();
  });

  test('2. Tower & all 5 cutaways navigate cleanly with live landmarks and non-blank WebGL2 frames', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 3);

    // Exit tour so keyboard mode switching is verified in clean free-explore state
    await page.locator('#tour-toggle-btn').click();
    await page.locator('#gl-canvas').focus();
    await waitFrames(page, 2);

    const views: ReadonlyArray<{
      key: string;
      mode: string;
      landmarkPattern: RegExp;
    }> = [
      { key: '1', mode: 'tower', landmarkPattern: /Embed|Output|Bay|Mamba|GQA|Residual/i },
      { key: '2', mode: 'cutaway_mamba', landmarkPattern: /Conv1D|SSM|W_in|RMSNorm|H_t/i },
      { key: '3', mode: 'cutaway_moe', landmarkPattern: /Router|Shared|Expert|RMSNorm|Top-6/i },
      { key: '4', mode: 'cutaway_gqa', landmarkPattern: /Scores|KV|W_Q|Softmax|NoPE|RMSNorm/i },
      { key: '5', mode: 'cutaway_embedding', landmarkPattern: /NoPE|W_embed|X₀|Token|Pos/i },
      { key: '6', mode: 'cutaway_output', landmarkPattern: /#1\s+"|LM Head|Logits|RMSNorm|Top-5/i },
    ];

    const canvas = page.locator('#gl-canvas');
    for (const view of views) {
      await page.keyboard.press(view.key);
      const tab = page.locator(`.mode-btn[data-mode="${view.mode}"]`);
      await expect(tab).toHaveAttribute('aria-selected', 'true');
      await expect(tab).toHaveClass(/is-active/);
      await waitForProjectedOverlaySettled(page, { description: `Test 2 ${view.mode}` });

      await assertCanvasRenderedNonBlank(canvas, `View ${view.mode}`);

      const labels = await getVisibleOverlayLabelRects(page);
      expect(labels.length, `${view.mode}: expected visible overlay landmarks`).toBeGreaterThan(0);
      expect(
        labels.some((l) => view.landmarkPattern.test(l.text)),
        `${view.mode}: expected landmark matching ${view.landmarkPattern}, saw: ${labels.map((l) => l.text).join(' | ')}`,
      ).toBe(true);

      const tel = await getTelemetry(page);
      expect(tel.glErrors, `${view.mode}: WebGL errors`).toEqual([]);
    }

    guard.assertClean();
  });

  test('3. Rendered LinesPass guide-line geometry draws cleanly across Embedding, Mamba, MoE, and GQA cutaways', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await page.locator('#tour-toggle-btn').click();
    await page.locator('#gl-canvas').focus();
    await waitFrames(page, 2);

    const cutawayChecks: ReadonlyArray<{ key: string; name: string }> = [
      { key: '5', name: 'Embedding (NoPE X & stanchions)' },
      { key: '2', name: 'Mamba-2 (Conv1D/SSM frames)' },
      { key: '3', name: 'MoE (dashed routing frames)' },
      { key: '4', name: 'GQA (stanchions & rails)' },
    ];

    for (const item of cutawayChecks) {
      await resetLineCounters(page);
      await page.keyboard.press(item.key);
      await waitFrames(page, 4);

      const tel = await getTelemetry(page);
      expect(tel.linesPassProgramLinked, `${item.name}: LinesPass shader linked`).toBe(true);
      expect(tel.linesPassDraws, `${item.name}: LinesPass drawElementsInstanced calls`).toBeGreaterThan(0);
      expect(
        tel.linesPassLastInstanceCount,
        `${item.name}: LinesPass drawn instance count`,
      ).toBeGreaterThan(0);
      expect(
        tel.linesPassLastGuideCount,
        `${item.name}: uploaded LINE_STYLE_GUIDE instances (iStyle === 2)`,
      ).toBeGreaterThan(0);
      expect(tel.glErrors, `${item.name}: gl.getError() === 0`).toEqual([]);
    }

    guard.assertClean();
  });

  test('4. Guided Beats 7.1-7.3 continuity, AR branching, and tour vs free-explore session isolation', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 3);

    // Ensure Tour is active
    const tourBtn = page.locator('#tour-toggle-btn');
    await expect(tourBtn).toHaveClass(/is-active/);

    // Beat 7.1 (index 18): Output T=8 prediction matches prefix
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="18"]').click();
    await waitForProjectedOverlaySettled(page, {
      description: 'Test 4 Beat 7.1 Output Top-5',
      predicate: (labels) =>
        labels.some((l) => !l.className.includes('ov-axis-header') && l.text.startsWith('#1 ')),
    });
    await expect(page.locator('#editorial-panel .ed-title')).toContainText('7.1');
    await expect(page.locator('.mode-btn[data-mode="cutaway_output"]')).toHaveAttribute(
      'aria-selected',
      'true',
    );
    await expect(page.locator('#token-value')).toHaveText('8 / 16');

    const beat71Labels = await getVisibleOverlayLabelRects(page);
    const rank1Label = beat71Labels.find(
      (l) => !l.className.includes('ov-axis-header') && l.text.startsWith('#1 '),
    );
    expect(rank1Label, 'Beat 7.1 should render #1 Top-5 prediction label').toBeDefined();
    const top1Match = rank1Label!.text.match(/^#1\s+"([^"]+)"\s+·\s+\d+\.\d+%$/);
    expect(top1Match, `Beat 7.1 #1 label format: ${rank1Label!.text}`).not.toBeNull();
    const expectedT8Word = top1Match![1];

    // Beat 7.2 (index 19): Slow instructional spine replay + AR step emitting Beat 7.1 #1 token
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="19"]').click();
    await waitFrames(page, 4);
    await expect(page.locator('#editorial-panel .ed-title')).toContainText('7.2');
    await expect(page.locator('.mode-btn[data-mode="tower"]')).toHaveAttribute(
      'aria-selected',
      'true',
    );
    await expect(page.locator('#exec-mode-decode')).toHaveAttribute('aria-checked', 'true');
    await expect(page.locator('#token-value')).toHaveText('9 / 16 (AR)');
    await expect(page.locator('#spine-wave-hud')).toBeVisible();

    const seqChips = page.locator('[data-testid="ar-seq-strip"] .ar-seq-chip');
    await expect(seqChips).toHaveCount(9);
    await expect(seqChips.nth(8)).toContainText(`t8 ${expectedT8Word}`);

    // Beat 7.3 (index 20): GQA cached [1 × (P+1)] = [1 × 9] inspection in Bay 43
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="20"]').click();
    await waitFrames(page, 4);
    await expect(page.locator('#editorial-panel .ed-title')).toContainText('7.3');
    await expect(page.locator('.mode-btn[data-mode="cutaway_gqa"]')).toHaveAttribute(
      'aria-selected',
      'true',
    );
    await expect(page.locator('#gqa-subbar [data-gqa-bay="43"]')).toHaveClass(/is-active/);
    await expect(page.locator('#editorial-panel')).toContainText('[1 × 9]');

    // Beat 7.4 (index 21): Step back to prefill, select alt #2 candidate, and fork branch-1
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="21"]').click();
    await waitFrames(page, 3);
    await page.locator('[data-testid="ar-step-prev"]').click();
    await expect(page.locator('[data-testid="ar-decode-panel"] .ar-decode-title')).toContainText(
      'Step 1/2',
    );
    const candRows = page.locator('[data-testid="ar-cand-list"] .ar-cand-row');
    await expect(candRows).toHaveCount(5);
    await candRows.nth(1).click();
    await page.locator('[data-testid="ar-insert-selected"]').click();
    await waitFrames(page, 3);

    const branchStrip = page.locator('[data-testid="ar-branch-strip"]');
    await expect(branchStrip).toBeVisible();
    await expect(branchStrip.locator('button[data-decode-branch="branch-0"]')).toBeVisible();
    await expect(branchStrip.locator('button[data-decode-branch="branch-1"]')).toBeVisible();

    // Exit Tour -> free-explore AR session must remain completely isolated from Tour's branch-1
    await tourBtn.click();
    await expect(tourBtn).not.toHaveClass(/is-active/);
    await page.locator('#exec-mode-decode').click();
    await waitFrames(page, 3);

    await expect(page.locator('[data-testid="ar-decode-panel"]')).toBeVisible();
    await expect(page.locator('[data-testid="ar-branch-strip"]')).toHaveCount(0);
    await expect(page.locator('[data-testid="ar-decode-panel"] .ar-branch-tag')).toHaveText(
      'branch-0',
    );
    await expect(page.locator('[data-testid="ar-decode-panel"] .ar-decode-title')).toContainText(
      'Step 1/1',
    );

    guard.assertClean();
  });

  test('5. Native Space/Enter control activation, roving tablist ARIA, and modal focus capture/restore', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 3);

    // 5a. Focused button Space during Tour activates the button and does NOT hijack into beat advance
    await expect(page.locator('#tour-toggle-btn')).toContainText('Beat 1.1');
    const fp8Btn = page.locator('#precision-fp8');
    await fp8Btn.focus();
    await page.keyboard.press('Space');
    await expect(fp8Btn).toHaveAttribute('aria-checked', 'true');
    await expect(page.locator('#tour-toggle-btn')).toContainText('Beat 1.1');

    // 5b. Focused button Enter in Tower with selected bay activates button and does NOT hijack into bay zoom
    await page.locator('#tour-toggle-btn').click();
    await page.locator('#bay-next').click();
    await expect(page.locator('#zoom-bay-btn')).toBeVisible();
    const bf16Btn = page.locator('#precision-bf16');
    await bf16Btn.focus();
    await page.keyboard.press('Enter');
    await expect(bf16Btn).toHaveAttribute('aria-checked', 'true');
    await expect(page.locator('.mode-btn[data-mode="tower"]')).toHaveAttribute(
      'aria-selected',
      'true',
    );

    // 5c. Focused button Space in Cutaway activates button and does NOT hijack into stepper Play
    await page.locator('.mode-btn[data-mode="cutaway_gqa"]').click();
    await waitFrames(page, 3);
    const playBtn = page.locator('#gqa-step-play');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');
    await fp8Btn.focus();
    await page.keyboard.press('Space');
    await expect(fp8Btn).toHaveAttribute('aria-checked', 'true');
    await expect(playBtn).toHaveAttribute('aria-pressed', 'false');

    // 5d. #gqa-step-pills role="tab" roving tabindex + ArrowRight switching
    const stepTabs = page.locator('#gqa-step-pills [role="tab"]');
    await expect(stepTabs).toHaveCount(6);
    await expect(stepTabs.nth(0)).toHaveAttribute('tabindex', '0');
    await expect(stepTabs.nth(1)).toHaveAttribute('tabindex', '-1');

    await stepTabs.nth(0).click();
    await expect(stepTabs.nth(0)).toHaveAttribute('tabindex', '0');
    await expect(stepTabs.nth(0)).toHaveAttribute('aria-selected', 'true');
    await expect(stepTabs.nth(1)).toHaveAttribute('tabindex', '-1');
    await expect(stepTabs.nth(1)).toHaveAttribute('aria-selected', 'false');

    await stepTabs.nth(0).focus();
    await page.keyboard.press('ArrowRight');
    await expect(stepTabs.nth(1)).toBeFocused();
    await expect(stepTabs.nth(1)).toHaveAttribute('tabindex', '0');
    await expect(stepTabs.nth(1)).toHaveAttribute('aria-selected', 'true');
    await expect(stepTabs.nth(0)).toHaveAttribute('tabindex', '-1');
    await expect(stepTabs.nth(0)).toHaveAttribute('aria-selected', 'false');

    // 5e. '?' and 'M' modal focus move + Escape focus restoration
    const fitBtn = page.locator('#fit-btn');
    await fitBtn.focus();
    await expect(fitBtn).toBeFocused();

    await page.keyboard.press('?');
    const shortcutsDialog = page.locator('#shortcuts-popover');
    await expect(shortcutsDialog).toBeVisible();
    await expect(shortcutsDialog).toHaveAttribute('role', 'dialog');
    await expect(shortcutsDialog).toHaveAttribute('aria-modal', 'true');
    await expect(page.locator('#shortcuts-close')).toBeFocused();

    await page.keyboard.press('Escape');
    await expect(shortcutsDialog).toBeHidden();
    await expect(fitBtn).toBeFocused();

    await page.keyboard.press('m');
    const memDrawer = page.locator('#memory-chart-drawer');
    await expect(memDrawer).toBeVisible();
    await expect(memDrawer.locator('[role="dialog"]')).toHaveAttribute('aria-modal', 'true');
    await expect(memDrawer.locator('.mem-close-btn')).toBeFocused();

    await page.keyboard.press('Escape');
    await expect(memDrawer).toBeHidden();
    await expect(fitBtn).toBeFocused();

    guard.assertClean();
  });

  test('6. Reduced-motion emulation and live toggle disable continuous animations while preserving inspection', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.emulateMedia({ reducedMotion: 'no-preference' });
    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 3);

    // Jump to Beat 7.2 (live instructional spine wave)
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="19"]').click();
    await waitFrames(page, 3);
    const waveHud = page.locator('#spine-wave-hud');
    await expect(waveHud).toBeVisible();
    await expect(waveHud).not.toHaveClass(/is-reduced-motion/);

    // Live toggle to reducedMotion: 'reduce' settles wave & disables continuous animation
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await waitFrames(page, 3);
    await expect(waveHud).toHaveClass(/is-reduced-motion/);

    // Switch to GQA cutaway, click step 3, verify idle RAF stops spinning
    await page.locator('#tour-toggle-btn').click();
    await page.locator('.mode-btn[data-mode="cutaway_gqa"]').click();
    await page.locator('#gqa-step-pills button[data-gqa-step="2"]').click();
    await waitFrames(page, 4);

    // Clicking Play under reducedMotion steps cleanly instead of running an endless loop
    const rafBefore = (await getTelemetry(page)).rafCount;
    await page.waitForTimeout(350);
    const rafAfter = (await getTelemetry(page)).rafCount;
    expect(
      rafAfter - rafBefore,
      `Expected no idle RAF spin under reducedMotion (delta=${rafAfter - rafBefore})`,
    ).toBeLessThanOrEqual(2);

    // Full manual inspection remains functional under reducedMotion
    const eqBefore = await page.locator('#gqa-formula-eq').textContent();
    await page.locator('#gqa-step-pills button[data-gqa-step="3"]').click();
    await waitFrames(page, 2);
    const eqAfter = await page.locator('#gqa-formula-eq').textContent();
    expect(eqAfter?.trim().length ?? 0).toBeGreaterThan(0);
    expect(eqAfter).not.toBe(eqBefore);

    // Toggle back to no-preference cleanly
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    await page.locator('#gqa-step-play').click();
    await expect(page.locator('#gqa-step-play')).toHaveAttribute('aria-pressed', 'true');
    await page.locator('#gqa-step-play').click();
    await expect(page.locator('#gqa-step-play')).toHaveAttribute('aria-pressed', 'false');

    guard.assertClean();
  });

  test('7. Output Top-5 non-overlapping visibility, MoE running Σσ denominator & weight masking, and popover containment', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 3);

    // 7a. Beat 7.1 Output cutaway: ALL FIVE #1..#5 candidate pills visible, formatted, in-bounds, non-overlapping
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="18"]').click();
    await waitForProjectedOverlaySettled(page, {
      description: 'Test 7a Beat 7.1 Output Top-5',
      predicate: (labels) => {
        const pills = labels.filter((l) => !l.className.includes('ov-axis-header'));
        return [1, 2, 3, 4, 5].every((rank) => pills.some((l) => l.text.startsWith(`#${rank} `)));
      },
    });

    const stageBox = await page.locator('#stage-host').boundingBox();
    expect(stageBox).not.toBeNull();

    const outLabels = await getVisibleOverlayLabelRects(page);
    const outPillLabels = outLabels.filter((l) => !l.className.includes('ov-axis-header'));
    const top5 = [1, 2, 3, 4, 5].map((rank) => {
      const match = outPillLabels.find((l) => l.text.startsWith(`#${rank} `));
      expect(match, `Expected visible Output Top-5 label #${rank}`).toBeDefined();
      expect(
        match!.text,
        `Output Top-5 #${rank} should include token identity and % probability`,
      ).toMatch(new RegExp(`^#${rank}\\s+"[^"]+"\\s+·\\s+\\d+\\.\\d+%$`));
      expect(match!.left).toBeGreaterThanOrEqual(stageBox!.x - 1);
      expect(match!.right).toBeLessThanOrEqual(stageBox!.x + stageBox!.width + 1);
      expect(match!.top).toBeGreaterThanOrEqual(stageBox!.y - 1);
      expect(match!.bottom).toBeLessThanOrEqual(stageBox!.y + stageBox!.height + 1);
      return match!;
    });

    for (let i = 0; i < top5.length; i++) {
      for (let j = i + 1; j < top5.length; j++) {
        const a = top5[i];
        const b = top5[j];
        const overlaps =
          a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
        expect(overlaps, `Top-5 #${i + 1} overlaps #${j + 1}`).toBe(false);
      }
    }

    // 7b. MoE cutaway Step 3 (topk_weights) running Σσ denominator & sidebar masking (2/6 vs 6/6)
    await page.locator('#tour-toggle-btn').click();
    await page.locator('.mode-btn[data-mode="cutaway_moe"]').click();
    await waitFrames(page, 3);
    await page.locator('#gqa-step-pills button[data-gqa-step="2"]').click();
    await waitFrames(page, 2);

    // Scrub to 4% -> slot 0, term 2/6 running Σσ denominator
    await setRangeInputValue(page.locator('#gqa-step-scrub'), 4);
    await waitForProjectedOverlaySettled(page, {
      includePopover: true,
      description: 'Test 7b MoE Step 3 scrub=4%',
    });

    const eqRunning = (await page.locator('#gqa-formula-eq').textContent()) ?? '';
    expect(eqRunning).toContain('Σσ =');
    expect(eqRunning).toContain('(2/6)');
    expect(eqRunning).not.toContain('w ≈');

    const popover = page.locator('.ov-cell-popover');
    await expect(popover).toBeVisible();
    const popRunningText = (await popover.textContent()) ?? '';
    expect(popRunningText).toContain('Σσ =');
    expect(popRunningText).toContain('(2/6)');
    expect(popRunningText).not.toContain('w ≈');

    await checkLabelSpace(page);
    const popBox = await popover.boundingBox();
    expect(popBox).not.toBeNull();
    expect(popBox!.x).toBeGreaterThanOrEqual(stageBox!.x - 1);
    expect(popBox!.y).toBeGreaterThanOrEqual(stageBox!.y - 1);
    expect(popBox!.x + popBox!.width).toBeLessThanOrEqual(stageBox!.x + stageBox!.width + 1);
    expect(popBox!.y + popBox!.height).toBeLessThanOrEqual(stageBox!.y + stageBox!.height + 1);

    // Sidebar Top-6 Active Experts masks active ('…') and uncomputed ('—') weights
    const sidebarWeightsRunning = await page
      .locator('[data-testid="moe-inspector-controls"] .moe-exp-btn .moe-exp-w')
      .allTextContents();
    expect(sidebarWeightsRunning).toHaveLength(6);
    expect(sidebarWeightsRunning[0]).toBe('…');
    expect(sidebarWeightsRunning.slice(1)).toEqual(['—', '—', '—', '—', '—']);

    // Scrub to 99% -> 6/6 final normalized weight reveal across dock & all 6 sidebar experts
    await setRangeInputValue(page.locator('#gqa-step-scrub'), 99);
    await waitFrames(page, 4);

    const eqFinal = (await page.locator('#gqa-formula-eq').textContent()) ?? '';
    expect(eqFinal).toContain('× 2.5');
    const sidebarWeightsFinal = await page
      .locator('[data-testid="moe-inspector-controls"] .moe-exp-btn .moe-exp-w')
      .allTextContents();
    expect(sidebarWeightsFinal).toHaveLength(6);
    for (const w of sidebarWeightsFinal) {
      expect(w).toMatch(/^\d+\.\d{2}$/);
    }

    // 7c. Verify popover stays inside stage viewport bounds on GQA zoomed Scores accumulation too
    await page.locator('.mode-btn[data-mode="cutaway_gqa"]').click();
    await page.locator('#gqa-step-pills button[data-gqa-step="2"]').click();
    await setRangeInputValue(page.locator('#gqa-step-scrub'), 30);
    await waitForProjectedOverlaySettled(page, {
      includePopover: true,
      description: 'Test 7c GQA Step 3 scrub=30%',
    });

    await expect(popover).toBeVisible();
    await checkLabelSpace(page);
    const gqaPopBox = await popover.boundingBox();
    expect(gqaPopBox).not.toBeNull();
    expect(gqaPopBox!.x).toBeGreaterThanOrEqual(stageBox!.x - 1);
    expect(gqaPopBox!.y).toBeGreaterThanOrEqual(stageBox!.y - 1);
    expect(gqaPopBox!.x + gqaPopBox!.width).toBeLessThanOrEqual(stageBox!.x + stageBox!.width + 1);
    expect(gqaPopBox!.y + gqaPopBox!.height).toBeLessThanOrEqual(
      stageBox!.y + stageBox!.height + 1,
    );

    guard.assertClean();
  });

  test('8. Responsive layouts across 1440x900, 1024x800 (HUD & toolbar), and mobile 390x844 (Tower & shortcuts)', async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    // 8a. 1440x900 baseline
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto(ROOT_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 3);
    await assertCanvasRenderedNonBlank(page.locator('#gl-canvas'), '1440x900 desktop');

    // 8b. 1024x800 compact desktop: .spine-wave-hud unclipped & toolbar usable
    await page.setViewportSize({ width: 1024, height: 800 });
    await page.locator('[data-testid="tour-progress-rail"] button[data-tour-beat="19"]').click();
    await waitFrames(page, 4);

    const stage1024 = await page.locator('#stage-host').boundingBox();
    const hud1024 = await page.locator('#spine-wave-hud').boundingBox();
    expect(stage1024).not.toBeNull();
    expect(hud1024).not.toBeNull();
    expect(hud1024!.x).toBeGreaterThanOrEqual(stage1024!.x - 1);
    expect(hud1024!.x + hud1024!.width).toBeLessThanOrEqual(stage1024!.x + stage1024!.width + 1);
    expect(hud1024!.y).toBeGreaterThanOrEqual(stage1024!.y - 1);
    expect(hud1024!.y + hud1024!.height).toBeLessThanOrEqual(stage1024!.y + stage1024!.height + 1);

    // Toolbar remains clickable and usable at 1024px
    await page.locator('.mode-btn[data-mode="cutaway_mamba"]').click();
    await expect(page.locator('.mode-btn[data-mode="cutaway_mamba"]')).toHaveAttribute(
      'aria-selected',
      'true',
    );

    // 8c. Mobile 390x844: clean #stage-host, Tower landmarks near top (no 84px dead margin), unclipped shortcuts popover
    await page.setViewportSize({ width: 390, height: 844 });
    await page.locator('.mode-btn[data-mode="tower"]').click();
    await page.locator('#fit-btn').click();
    await waitForProjectedOverlaySettled(page, {
      description: 'Test 8c mobile 390x844 Tower fit',
    });

    const stageMobile = await page.locator('#stage-host').boundingBox();
    expect(stageMobile).not.toBeNull();
    expect(stageMobile!.width).toBeGreaterThanOrEqual(350);
    expect(stageMobile!.height).toBeGreaterThanOrEqual(280);
    await assertCanvasRenderedNonBlank(page.locator('#gl-canvas'), '390x844 mobile Tower');

    // Toolbar stacks statically above #stage-host on mobile (no floating overlap on top of canvas)
    const toolbarMobile = await page.locator('#floating-toolbar').boundingBox();
    expect(toolbarMobile).not.toBeNull();
    expect(toolbarMobile!.y + toolbarMobile!.height).toBeLessThanOrEqual(stageMobile!.y + 2);

    const mobileLabels = await getVisibleOverlayLabelRects(page);
    expect(mobileLabels.length).toBeGreaterThan(0);
    const minTopOffset = Math.min(...mobileLabels.map((l) => l.top - stageMobile!.y));
    expect(
      minTopOffset,
      `Expected mobile Tower landmarks near top of stage without 84px blank gap (got ${minTopOffset.toFixed(1)}px)`,
    ).toBeLessThan(78);

    // Open shortcuts popover on mobile -> must stay completely inside 390x844 viewport without clipping
    await page.locator('#shortcuts-btn').click();
    const shortcuts = page.locator('#shortcuts-popover');
    await expect(shortcuts).toBeVisible();
    const shortBox = await shortcuts.boundingBox();
    expect(shortBox).not.toBeNull();
    expect(shortBox!.x).toBeGreaterThanOrEqual(0);
    expect(shortBox!.y).toBeGreaterThanOrEqual(0);
    expect(shortBox!.x + shortBox!.width).toBeLessThanOrEqual(390);
    expect(shortBox!.y + shortBox!.height).toBeLessThanOrEqual(844);

    guard.assertClean();
  });

  test(`9. Production build under GitHub Pages subpath ${PAGES_BASE_PATH} serves all assets HTTP 200 and renders WebGL2 cutaways`, async ({
    page,
  }) => {
    const guard = attachErrorGuards(page);
    await installWebGL2Telemetry(page);

    const failedRequests: string[] = [];
    const errorResponses: string[] = [];
    const loadedJsAssets: string[] = [];
    const loadedCssAssets: string[] = [];

    page.on('requestfailed', (req) => {
      failedRequests.push(`${req.method()} ${req.url()} (${req.failure()?.errorText ?? 'failed'})`);
    });
    page.on('response', (res) => {
      const url = res.url();
      const status = res.status();
      if (status >= 400) {
        errorResponses.push(`${status} ${url}`);
      }
      if (status === 200 && url.includes(`${PAGES_BASE_PATH}assets/`)) {
        if (url.endsWith('.js')) loadedJsAssets.push(url);
        if (url.endsWith('.css')) loadedCssAssets.push(url);
      }
    });

    await page.goto(PAGES_BASE_URL, { waitUntil: 'networkidle' });
    await waitFrames(page, 4);

    expect(failedRequests, `Failed network requests under ${PAGES_BASE_PATH}`).toEqual([]);
    expect(errorResponses, `HTTP >= 400 responses under ${PAGES_BASE_PATH}`).toEqual([]);
    expect(loadedJsAssets.length, `Expected ${PAGES_BASE_PATH}assets/*.js HTTP 200`).toBeGreaterThan(0);
    expect(loadedCssAssets.length, `Expected ${PAGES_BASE_PATH}assets/*.css HTTP 200`).toBeGreaterThan(0);

    const canvas = page.locator('#gl-canvas');
    await expect(canvas).toBeVisible();
    await expect(page.locator('#webgl-fallback')).toBeHidden();
    await assertCanvasRenderedNonBlank(canvas, `${PAGES_BASE_PATH} Tower`);

    // Verify cutaways load and render cleanly under GitHub Pages subpath
    await page.locator('#tour-toggle-btn').click();
    await page.locator('#gl-canvas').focus();
    for (const [key, mode] of [
      ['5', 'cutaway_embedding'],
      ['2', 'cutaway_mamba'],
      ['3', 'cutaway_moe'],
      ['4', 'cutaway_gqa'],
      ['6', 'cutaway_output'],
    ] as const) {
      await page.keyboard.press(key);
      await expect(page.locator(`.mode-btn[data-mode="${mode}"]`)).toHaveAttribute(
        'aria-selected',
        'true',
      );
      await waitForProjectedOverlaySettled(page, { description: `Test 9 ${PAGES_BASE_PATH} ${mode}` });
      await assertCanvasRenderedNonBlank(canvas, `${PAGES_BASE_PATH} ${mode}`);
    }

    const tel = await getTelemetry(page);
    expect(tel.hasWebGL2).toBe(true);
    expect(tel.glErrors).toEqual([]);
    expect(errorResponses).toEqual([]);
    guard.assertClean();
  });
});

async function openNano(page: Page, width = 1440, height = 900, reduce = true) {
  await page.setViewportSize({ width, height });
  await page.emulateMedia({ reducedMotion: reduce ? 'reduce' : 'no-preference' });
  await installWebGL2Telemetry(page);
  await page.goto(ROOT_BASE_URL);
  await page.locator('#tour-toggle-btn').click();
}

async function pickWorld(page: Page, [x, y, z]: readonly number[]) {
  const m = (await getTelemetry(page)).vp!;
  const clip = (i: number) => m[i] * x + m[i + 4] * y + m[i + 8] * z + m[i + 12];
  const rect = (await page.locator('#gl-canvas').boundingBox())!;
  await page.mouse.click(
    rect.x + (rect.width * (1 + clip(0) / clip(3))) / 2,
    rect.y + (rect.height * (1 - clip(1) / clip(3))) / 2,
  );
  await waitFrames(page, 2);
}

for (const [width, height] of [
  [1440, 900],
  [1280, 330],
]) {
  test(`Nano output picks stage only the live distribution at ${width}`, async ({ page }) => {
    await openNano(page, width, height);
    await page.locator('#exec-mode-decode').click();
    await page.locator('[data-mode="cutaway_output"]').click();
    await waitFrames(page, 3);
    const model = createDefaultHybridModel();
    const step = getActiveDecodeStep(createDecodeSession(model, { promptTokenIds: [0, 1, 2, 3] }));
    const boxes = (focusToken: number) =>
      buildOutputCutaway({
        model,
        residualIn: step.residualStreams[52],
        finalNorm: step.finalNorm,
        lmHead: step.lmHead,
        tokenLabels: step.newTokenLabels,
        focusToken,
        precision: 'bf16',
        selectedPart: null,
        hoveredPart: null,
        isArDecode: true,
      }).solidPickBoxes;
    const row = boxes(3).find((b) => b.partId === 'residual-in')!.frame!;
    const bar = (t: number, rank: number) =>
      boxes(t).find((b) => b.partId === 'output-cand-' + step.lmHead.topKByToken[t][rank].tokenId)!
        .frame!.center;
    await pickWorld(page, localToWorldOnFrame(row, 0, 0.5, -0.375));
    await expect(page.locator('#gqa-math-dock')).toContainText('t0');
    await pickWorld(page, bar(0, 0));
    await expect(page.locator('#token-value')).toHaveText('4 / 16 (AR)');
    await expect(page.locator('#gqa-math-dock')).toContainText('memory');
    await pickWorld(page, localToWorldOnFrame(row, 0, 0.5, 0.375));
    await pickWorld(page, bar(3, 1));
    await expect(page.locator('#token-value')).toHaveText('4 / 16 (AR)');
    const insert = page.getByTestId('ar-insert-selected');
    await expect(insert).toContainText('growing');
    // Stage from either surface, switch focus away and return to the live source.
    await page.locator('.ar-cand-row').first().click();
    await expect(insert).toContainText('across');
    await page.locator('.ar-cand-row').nth(1).click();
    await expect(insert).toContainText('growing');
    await pickWorld(page, localToWorldOnFrame(row, 0, 0.5, -0.375));
    await expect(insert).toContainText('across');
    await pickWorld(page, localToWorldOnFrame(row, 0, 0.5, 0.375));
    await pickWorld(page, bar(3, 1));
    await expect(insert).toContainText('growing');
    await insert.click();
    await expect(page.locator('.ar-seq-chip').last()).toContainText('t4 growing');
  });
}

test('Nano tour retains keyboard focus, selects Q16 and restores the macro preset', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(ROOT_BASE_URL);
  const next = page.getByTestId('tour-beat-next');
  await next.focus();
  await page.keyboard.press('Enter');
  await page.keyboard.press('Enter');
  await expect(page.locator('.tour-counter')).toContainText('3 / 22');
  await page.getByTestId('tour-beat-prev').press('Enter');
  await expect(page.locator('.tour-counter')).toContainText('2 / 22');
  await page.locator('[data-tour-beat="13"]').press('Enter');
  await expect(page.locator('#gqa-formula-head')).toContainText(/Q16.*KV1/);
  await expect(page.locator('#gqa-formula-eq')).toContainText('64');
  await page.locator('#tour-exit-btn').press('Enter');
  await expect(page.locator('#tour-toggle-btn')).toBeFocused();
  await page.locator('[data-mode="tower"]').click();
  await page.locator('.toc-btn[data-section="overview"]').click();
  await page.locator('[data-mode="cutaway_moe"]').click();
  await page.locator('[data-mode="tower"]').click();
  await expect(page.locator('[data-preset="overview"]')).toHaveClass(/is-active/);
});

test('Nano tour exit cancels flights, playback and slow waves even before first draw', async ({
  page,
}) => {
  await installWebGL2Telemetry(page);
  await page.goto(ROOT_BASE_URL);
  for (const beat of [16, 5, 19]) {
    await page.evaluate((i) => {
      document.querySelector<HTMLButtonElement>('[data-tour-beat="' + i + '"]')!.click();
      if (i === 19) document.getElementById('tour-exit-btn')!.click();
    }, beat);
    if (beat !== 19) {
      await waitFrames(page, 2);
      await page.locator('#tour-exit-btn').click();
    }
    await waitFrames(page, 3);
    await expect(page.locator('#spine-wave-hud')).toBeHidden();
    await expect(page.locator('#gqa-step-play')).toHaveAttribute('aria-pressed', 'false');
    const before = await getTelemetry(page);
    await page.waitForTimeout(250);
    const after = await getTelemetry(page);
    expect(after.vp).toEqual(before.vp);
    expect(after.pendingRafCount).toBe(0);
    expect(after.totalDrawCalls).toBe(before.totalDrawCalls);
    if (beat !== 19) await page.locator('#tour-toggle-btn').click();
  }
  await expect(page.locator('#token-value')).toHaveText('4 / 16 (AR)');
});

async function cycleContext(page: Page) {
  const canvas = page.locator('#gl-canvas');
  const fallback = page.locator('#webgl-fallback');
  const ext = await canvas.evaluateHandle(
    (el: HTMLCanvasElement) => el.getContext('webgl2')!.getExtension('WEBGL_lose_context')!,
  );
  await ext.evaluate((e) => e.loseContext());
  await expect(fallback).toBeVisible();
  await ext.evaluate((e) => e.restoreContext());
  await expect(fallback).toBeHidden();
  await waitFrames(page, 3);
  await assertCanvasRenderedNonBlank(canvas, 'restored context');
}

test('Nano resumes Fast, preserves paused replay and redraws idle GQA after context loss', async ({
  page,
}) => {
  await openNano(page, 1440, 900, false);
  await page.locator('#exec-mode-decode').click();
  await page.getByTestId('ar-step-greedy').click();
  const pause = page.getByTestId('spine-wave-hud-pause');
  await expect(page.locator('#spine-wave-hud')).toBeVisible();
  expect(await pause.evaluate((el) => getComputedStyle(el).display)).toBe('none');
  await pause.evaluate((el: HTMLElement) => el.click());
  await cycleContext(page);
  await expect(page.locator('#spine-wave-hud')).toBeHidden();
  await page.getByTestId('ar-replay-wave-slow').click();
  await pause.click();
  const pct = page.getByTestId('spine-wave-hud-pct');
  const value = await pct.innerText();
  await cycleContext(page);
  await expect(pause).toContainText('Resume');
  await expect(pct).toHaveText(value);
  await pause.click();
  await expect(pct).not.toHaveText(value);
  await page.locator('[data-mode="cutaway_gqa"]').click();
  await expect.poll(async () => (await getTelemetry(page)).pendingRafCount).toBe(0);
  await cycleContext(page);
  await page.locator('#gqa-step-play').click();
  await expect(page.locator('#gqa-step-play')).toHaveAttribute('aria-pressed', 'true');
});

test('Nano bookend scrubs, direct steps and manual tour overrides share global progress', async ({
  page,
}) => {
  await openNano(page);
  const slider = page.locator('#gqa-step-scrub');
  const active = page.locator('.gqa-step-pill[aria-selected=true]');
  for (const [name, count] of [
    ['embedding', 4],
    ['output', 6],
  ] as const) {
    await page.locator('[data-mode="cutaway_' + name + '"]').click();
    for (const pct of [0, 1, 49, 67, 99, 100]) {
      await setRangeInputValue(slider, pct);
      await expect(slider).toHaveValue(String(pct));
      await expect(active).toHaveAttribute(
        'data-gqa-step',
        String(Math.min(count - 1, Math.floor((count * pct) / 100))),
      );
      await expect(active).toHaveAttribute('tabindex', '0');
    }
    await page.locator('[data-gqa-step="1"]').click();
    await expect(slider).toHaveValue(String(Math.round(100 / count)));
    await page.locator('#gqa-step-prev').click();
    await expect(active).toHaveAttribute('data-gqa-step', '0');
    await page.locator('#gqa-step-next').click();
    await page.locator('#gqa-step-play').click();
    await expect(active).toHaveAttribute('data-gqa-step', '2');
    await page.keyboard.press('Escape');
    await expect(active).toHaveCount(0);
  }
  await page.locator('#tour-toggle-btn').click();
  await page.locator('[data-tour-beat="18"]').click();
  await setRangeInputValue(slider, 67);
  await expect(active).toHaveAttribute('data-gqa-step', '4');
  await page.getByTestId('tour-resume-beat').click();
  await expect(slider).toHaveValue('0');
});

test('Nano radio keys stay local and dialogs hand focus back to the opener', async ({ page }) => {
  await openNano(page);
  await page.locator('#exec-mode-full').press('ArrowRight');
  await expect(page.locator('#exec-mode-decode')).toBeFocused();
  await expect(page.locator('#exec-mode-decode')).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByTestId('inspect-internals-btn')).toHaveCount(0);
  await page.locator('#fit-btn').focus();
  const memory = page.locator('#memory-chart-drawer');
  const shortcuts = page.locator('#shortcuts-popover');
  await page.keyboard.press('m');
  await page.keyboard.press('4');
  await expect(page.locator('[data-mode="tower"]')).toHaveAttribute('aria-selected', 'true');
  await memory.getByRole('radio').first().press('ArrowDown');
  await expect(memory.getByRole('radio').last()).toBeFocused();
  await expect(page.locator('#precision-fp8')).toHaveAttribute('aria-checked', 'true');
  await page.keyboard.press('?');
  await expect(memory).toBeHidden();
  await expect(page.locator('#shortcuts-close')).toBeFocused();
  await page.keyboard.press('m');
  await expect(shortcuts).toBeHidden();
  await expect(memory.locator('.mem-close-btn')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(page.locator('#fit-btn')).toBeFocused();
});

async function reachable(target: Locator) {
  await target.scrollIntoViewIfNeeded();
  expect(
    await target.evaluate((el) => {
      const r = el.getBoundingClientRect();
      return el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
    }),
    String(target),
  ).toBe(true);
}

async function checkLabelSpace(page: Page) {
  await waitFrames(page, 3);
  const collisions = await page.evaluate(() => {
    const boxes = (selector: string) =>
      Array.from(document.querySelectorAll(selector))
        .map((el) => el.getBoundingClientRect())
        .filter((r) => r.width && r.height);
    const reserved = boxes('#floating-toolbar, #gqa-math-dock, .ov-cell-popover');
    return boxes('.ov-sheet-label.is-active, .ov-pill, .ov-sheet-label:not(.is-dimmed)').filter(
      (a) =>
        reserved.some(
          (b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom,
        ),
    );
  });
  expect(collisions).toHaveLength(0);
}

test('Nano short desktop provides reachable controls and correct rays below 240px', async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 1280, height: 330 });
  await installWebGL2Telemetry(page);
  await page.goto(ROOT_BASE_URL);
  for (const height of [330, 270]) {
    await page.setViewportSize({ width: 1280, height });
    await waitFrames(page, 3);
    await checkLabelSpace(page);
    await page.getByTestId('model-switcher-trigger').click();
    await page.keyboard.press('End');
    await reachable(page.locator('.nv-switcher-item').nth(6));
    await page.keyboard.press('Escape');
    await reachable(page.locator('#tour-continue-btn'));
    await reachable(page.locator('#tour-exit-btn'));
    await page.keyboard.press('?');
    await reachable(page.locator('.shortcut-row').last());
    await page.keyboard.press('Escape');
  }
  await page.locator('#tour-exit-btn').click();
  expect((await page.locator('#gl-canvas').boundingBox())!.height).toBeLessThan(240);
  await pickWorld(page, [4.6, -43.95, 0]);
  await expect(page.locator('.ed-title')).toContainText('Bay 27');
  await checkLabelSpace(page);
  await page.locator('[data-mode="cutaway_gqa"]').click();
  await page.locator('[data-gqa-step="2"]').click();
  await checkLabelSpace(page);
});

test('Nano pinch handoff, lost capture, pan and orbit at DPR 2', async ({ browser }) => {
  const page = await browser.newPage({
    hasTouch: true,
    deviceScaleFactor: 2,
    viewport: { width: 1024, height: 800 },
  });
  await openNano(page, 1024, 800);
  const cdp = await page.context().newCDPSession(page);
  const touch = (type: 'touchStart' | 'touchMove' | 'touchEnd', xs: number[]) =>
    cdp.send('Input.dispatchTouchEvent', {
      type,
      touchPoints: xs.map((x) => ({ x, y: 390, id: x < 750 ? 1 : 2 })),
    });
  const view = async () => {
    await expect
      .poll(
        () => page.locator('#gl-canvas').evaluate((el) => (el as HTMLElement).dataset.rafActive),
        { timeout: 6000 },
      )
      .toBe('false');
    await waitFrames(page, 2);
    return (await getTelemetry(page)).vp!;
  };
  for (const first of [true, false]) {
    const before = await view();
    await touch('touchStart', [645, 800]);
    await touch('touchMove', [595, 800]);
    const zoom = await view();
    expect(zoom).not.toEqual(before);
    await touch('touchEnd', first ? [800] : [595]);
    await touch('touchMove', first ? [801] : [596]);
    await touch('touchEnd', []);
    expect(await view()).toEqual(zoom);
    await expect(page.getByTestId('inspect-internals-btn')).toHaveCount(0);
  }
  const canvas = page.locator('#gl-canvas');
  // CDP can end all contacts together. Explicitly deliver a lone move
  // after each possible first release as well.
  for (const release of [1, 2]) {
    await canvas.evaluate((el) => {
      for (const [id, x] of [
        [1, 645],
        [2, 800],
      ])
        el.dispatchEvent(
          new PointerEvent('pointerdown', {
            pointerId: id,
            pointerType: 'touch',
            clientX: x,
            clientY: 390,
          }),
        );
      el.dispatchEvent(
        new PointerEvent('pointermove', {
          pointerId: 1,
          pointerType: 'touch',
          clientX: 595,
          clientY: 390,
        }),
      );
    });
    const zoom = await view();
    await canvas.evaluate((el, id) => {
      for (const [type, pointerId] of [
        ['pointerup', id],
        ['pointermove', 3 - id],
        ['pointerup', 3 - id],
      ] as const)
        el.dispatchEvent(
          new PointerEvent(type, { pointerId, pointerType: 'touch', clientX: 596, clientY: 390 }),
        );
    }, release);
    expect(await view()).toEqual(zoom);
  }
  const start = await view();
  await canvas.evaluate((el) => {
    for (const type of ['pointerdown', 'lostpointercapture', 'pointermove', 'pointerup']) {
      el.dispatchEvent(
        new PointerEvent(type, {
          pointerId: 77,
          pointerType: 'touch',
          clientX: type === 'pointerdown' ? 650 : 750,
          clientY: 390,
        }),
      );
    }
  });
  expect(await view()).toEqual(start);
  for (const button of ['left', 'right'] as const) {
    await page.mouse.move(600, 380);
    const before = await view();
    await page.mouse.down({ button });
    await page.mouse.move(650, 420);
    await page.mouse.up({ button });
    expect(await view()).not.toEqual(before);
  }
  await page.close();
});

test('Nano efficiency keeps one pending scrub per frame and flushes the last probe', async ({
  page,
}) => {
  await openNano(page);
  await page.locator('[data-mode="cutaway_gqa"]').click();
  await waitFrames(page, 2);
  const slider = page.locator('#gqa-step-scrub');
  const writes = await slider.evaluate(async (input: HTMLInputElement) => {
    const t = window.__webgl2Telemetry!;
    const before = t.bufferWrites;
    for (const pct of [1, 20, 30, 47, 55, 60, 65, 67]) {
      input.value = String(pct);
      input.dispatchEvent(new Event('input'));
    }
    const queued = t.bufferWrites - before;
    await new Promise(requestAnimationFrame);
    return { queued, rendered: t.bufferWrites - before, value: input.value };
  });
  expect(writes.queued).toBe(0);
  expect(writes.rendered).toBeGreaterThan(0);
  expect(writes.rendered).toBeLessThanOrEqual(6);
  expect(writes.value).toBe('67');
  await page.keyboard.press('m');
  const probe = page.locator('#mem-probe-slider');
  const result = await probe.evaluate((el: HTMLInputElement) => {
    const svg = document.querySelector('.mem-svg')!;
    const out = () => document.querySelector('.mem-probe-output')!.textContent;
    const start = out();
    for (const n of [0, 31, 500, 909, 1000]) {
      el.value = String(n);
      el.dispatchEvent(new Event('input'));
    }
    const pending = out() === start;
    el.dispatchEvent(new Event('pointerup'));
    return { pending, retained: svg.isConnected, output: out(), value: el.value };
  });
  expect(result).toMatchObject({ pending: true, retained: true, value: '1000' });
  expect(result.output).toMatch(/1M|1,048,576/);
});

test('Nano efficiency compares RG32F bytes across presentation, Q27, Mamba and GL replacement', async ({
  page,
}) => {
  await openNano(page);
  const diffs = async () => (await getTelemetry(page)).atlasDiffs;
  for (const mode of ['embedding', 'moe', 'output', 'mamba', 'gqa']) {
    await page.locator('[data-mode="cutaway_' + mode + '"]').click();
    await waitFrames(page, 2);
    const start = (await diffs()).length;
    for (const pct of [0, 20, 49, 67, 99])
      await setRangeInputValue(page.locator('#gqa-step-scrub'), pct);
    await page.locator('#precision-fp8').click();
    await page.locator('#precision-bf16').click();
    if (mode === 'mamba') {
      await page.keyboard.press('Escape');
      await page.getByTestId('mamba-t-prev').click();
    }
    const changes = (await diffs()).slice(start);
    expect.soft(changes, mode).not.toContain(0);
    if (mode === 'mamba') expect(changes.some((n) => n > 0)).toBe(true);
  }
  await page.keyboard.press('Escape');
  const before = (await diffs()).length;
  await page.locator('[data-qhead="27"]').click();
  await waitFrames(page, 2);
  expect((await diffs()).slice(before)).toEqual([expect.any(Number)]);
  expect((await diffs()).at(-1)).toBeGreaterThan(0);
  await cycleContext(page);
  expect((await diffs()).slice(before + 1)).toEqual([0]);
});

test('Nano retries without MSAA after a failed resolve allocation', async ({ page }) => {
  await page.addInitScript(() => {
    const gl = WebGL2RenderingContext.prototype;
    const create = gl.createFramebuffer;
    let count = 0;
    gl.createFramebuffer = function (this: WebGL2RenderingContext) {
      if (++count === 2) {
        document.documentElement.dataset.resolveFailed = 'yes';
        return null;
      }
      return create.call(this);
    } as typeof create;
  });
  await openNano(page);
  await expect(page.locator('html')).toHaveAttribute('data-resolve-failed', 'yes');
  await assertCanvasRenderedNonBlank(page.locator('#gl-canvas'), 'resolve failure');
  expect((await getTelemetry(page)).glErrors).toEqual([]);
});

test('Nano Tower follows the live AR step through back, fork, branch and mode changes', async ({
  page,
}) => {
  await openNano(page);
  await page.locator('#exec-mode-decode').click();
  await page.getByTestId('ar-step-greedy').click();
  await page.locator('#sidebar-toc-toggle').click();
  await page.locator('.toc-btn[data-section="mamba"]').click();
  await expect(page.locator('#editorial-panel')).toContainText(
    't4 "across"): RMS 1.000 → Δ 0.167 → 0.957',
  );
  await page.locator('.toc-btn[data-section="output"]').click();
  const output = page.getByTestId('output-flow-card');
  await expect(output).toContainText('1.326807');
  await expect(output).toContainText(/memory.*17\.35%/);
  await page.getByTestId('ar-step-prev').click();
  await expect(output).toContainText('t3 ');
  const insert = page.getByTestId('ar-insert-selected');
  const second = page.locator('.ar-cand-row').nth(1);
  await second.click();
  await expect(insert).toContainText('growing');
  const stale = await insert.elementHandle();
  await insert.click();
  await expect(output).toContainText('t4 "growing"');
  await page.locator('[data-decode-branch="branch-0"]').click();
  await expect(output).toContainText('t4 "across"');
  await stale!.evaluate((el: HTMLElement) => el.click());
  await expect(output).toContainText('t4 "across"');
  await second.click();
  await page.locator('[data-mode="cutaway_output"]').click();
  await expect(insert).toContainText('memory');
});

test('Nano Full and AR breadcrumbs dispatch only exact supported destinations', async ({
  page,
}) => {
  await openNano(page);
  const breadcrumb = page.getByTestId('cutaway-breadcrumb');
  const current = page.getByTestId('cutaway-breadcrumb-current');
  const follow = async (id: number, label: string) => {
    const link = breadcrumb.locator('[data-breadcrumb-bay="' + id + '"]');
    await expect(link).toContainText(label);
    await link.click();
    await expect(current).toContainText(label);
    if (id > 0 && id < 53) {
      const kind = id === 1 || id === 42 ? 'mamba' : id === 43 ? 'gqa' : 'moe';
      await expect(page.locator('[data-' + kind + '-bay="' + id + '"]')).toHaveClass(/is-active/);
    }
  };
  for (const mode of ['full', 'decode']) {
    await page.locator('#exec-mode-' + mode).click();
    await page.locator('[data-mode="cutaway_embedding"]').click();
    await follow(1, 'Bay 01');
    await follow(2, 'Bay 02');
    await follow(1, 'Bay 01');
    await follow(0, 'Embed');
    await page.locator('[data-mode="cutaway_output"]').click();
    await follow(52, 'Bay 52');
    await follow(53, 'Output');
    await page.locator('[data-mode="cutaway_gqa"]').click();
    await page.locator('[data-gqa-bay="6"]').click();
    await expect(breadcrumb).toContainText(/Bay 05.*Bay 06.*Bay 07/);
    await expect(breadcrumb.getByRole('button')).toHaveCount(0);
    await page.locator('[data-gqa-bay="43"]').click();
    await follow(42, 'Bay 42');
    await follow(43, 'Bay 43');
  }
});

test('Nano memory chart blocks tour ArrowRight and mode shortcuts while guided tour is active', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(ROOT_BASE_URL);
  await expect(page.locator('.tour-counter')).toContainText('1 / 22');
  await page.locator('#fit-btn').focus();
  await page.keyboard.press('m');
  const memory = page.locator('#memory-chart-drawer');
  await expect(memory).toBeVisible();
  await expect(memory.locator('.mem-close-btn')).toBeFocused();
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('4');
  await expect(page.locator('.tour-counter')).toContainText('1 / 22');
  await expect(page.locator('[data-mode="tower"]')).toHaveAttribute('aria-selected', 'true');
  await expect(page.locator('#shortcuts-popover')).toBeHidden();
  await expect(memory.locator('.mem-close-btn')).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(memory).toBeHidden();
  await expect(page.locator('#fit-btn')).toBeFocused();
});

test('Nano lazy free-explore AR prefill preserves branches across both entry orders and tour restarts', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.goto(ROOT_BASE_URL);
  // Boots in Full Sequence
  await expect(page.locator('#exec-mode-full')).toHaveAttribute('aria-checked', 'true');
  await expect(page.locator('#token-value')).toHaveText('8 / 16');

  // Entry order A: Tour AR first (Beat 7.2, 8P+1S=9), then exit to Free Explore AR (lazy 4-token prefill)
  await page.locator('[data-tour-beat="19"]').click();
  await expect(page.locator('#exec-mode-decode')).toHaveAttribute('aria-checked', 'true');
  await expect(page.locator('#token-value')).toHaveText('9 / 16 (AR)');
  await page.locator('#tour-exit-btn').click();
  await expect(page.locator('#token-value')).toHaveText('4 / 16 (AR)');

  // Entry order B: Fresh reload -> Free Explore AR first -> step + fork branch -> view switches -> Tour AR -> Tour Restart -> Free Explore AR preserved
  await page.goto(ROOT_BASE_URL);
  await expect(page.locator('#exec-mode-full')).toHaveAttribute('aria-checked', 'true');
  await page.locator('#tour-toggle-btn').click();
  await page.locator('#exec-mode-decode').click();
  await expect(page.locator('#token-value')).toHaveText('4 / 16 (AR)');
  await page.getByTestId('ar-step-greedy').click();
  await expect(page.locator('#token-value')).toHaveText('5 / 16 (AR)');
  await page.getByTestId('ar-step-prev').click();
  await page.locator('.ar-cand-row').nth(1).click();
  await page.getByTestId('ar-insert-selected').click();
  await expect(page.locator('.ar-seq-chip').last()).toContainText('t4 growing');

  // Switch views and Full Sequence -> return to AR Decode preserves branched free-explore session
  await page.locator('[data-mode="cutaway_gqa"]').click();
  await page.locator('#exec-mode-full').click();
  await page.locator('[data-mode="tower"]').click();
  await page.locator('#exec-mode-decode').click();
  await expect(page.locator('#token-value')).toHaveText('5 / 16 (AR)');
  await expect(page.locator('.ar-seq-chip').last()).toContainText('t4 growing');

  // Re-enter Tour -> Beat 7.2 (independent 9-token tour session) -> Beat 7.4 Restart -> exit -> Free Explore branch intact
  await page.locator('#tour-toggle-btn').click();
  await page.locator('[data-tour-beat="19"]').click();
  await expect(page.locator('#token-value')).toHaveText('9 / 16 (AR)');
  await page.locator('[data-tour-beat="21"]').click();
  await page.getByRole('button', { name: 'Restart' }).click();
  await expect(page.locator('.tour-counter')).toContainText('1 / 22');
  await page.locator('#tour-exit-btn').click();
  await page.locator('#exec-mode-decode').click();
  await expect(page.locator('#token-value')).toHaveText('5 / 16 (AR)');
  await expect(page.locator('.ar-seq-chip').last()).toContainText('t4 growing');
});

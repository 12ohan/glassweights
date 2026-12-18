import type { ViewportMetrics } from './camera';

/** Crisp studio white + llm-viz charcoal-slate & tensor cell palette. */
export const PALETTE = {
  studioWhite: [248 / 255, 249 / 255, 251 / 255] as const, // #F8F9FB
  slabTop: [75 / 255, 82 / 255, 98 / 255] as const,        // #4B5262
  slabFront: [65 / 255, 71 / 255, 86 / 255] as const,      // #414756
  slabSide: [54 / 255, 60 / 255, 73 / 255] as const,       // #363C49
  cellDark: [30 / 255, 34 / 255, 43 / 255] as const,       // #1E222B
  cellBlue: [99 / 255, 123 / 255, 245 / 255] as const,     // #637BF5 periwinkle weights
  cellGreen: [74 / 255, 222 / 255, 128 / 255] as const,    // #4ADE80 emerald activations
  cellCyan: [56 / 255, 189 / 255, 248 / 255] as const,     // #38BDF8 Mamba SSM cyan
  cellAmber: [245 / 255, 158 / 255, 11 / 255] as const,    // #F59E0B MoE/norm amber
  fp8Frosted: [203 / 255, 210 / 255, 222 / 255] as const,  // #CBD2DE pale frosted slate
  hairline: [32 / 255, 37 / 255, 48 / 255] as const,       // #202530 crisp dark edge
  guideLine: [148 / 255, 163 / 255, 184 / 255] as const,   // #94A3B8 subtle structural guide
  activeStroke: [224 / 255, 79 / 255, 51 / 255] as const,  // #E04F33 vivid active selection
  bf16Gold: [245 / 255, 158 / 255, 11 / 255] as const,     // #F59E0B BF16 preserved border
  ribbonEmerald: [74 / 255, 222 / 255, 128 / 255] as const,
  ribbonPeriwinkle: [129 / 255, 140 / 255, 248 / 255] as const,
  ribbonCyan: [56 / 255, 189 / 255, 248 / 255] as const,
  ribbonAmber: [245 / 255, 158 / 255, 11 / 255] as const,
} as const;

export interface FramebufferViewport {
  readonly backingWidth: number;
  readonly backingHeight: number;
  readonly vpX: number;
  readonly vpY: number;
  readonly vpWidth: number;
  readonly vpHeight: number;
}

function compileShader(
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) {
    throw new Error('Failed to create WebGL shader');
  }
  try {
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      throw new Error(`Shader compile failed: ${gl.getShaderInfoLog(shader)}`);
    }
    return shader;
  } catch (error) {
    gl.deleteShader(shader);
    throw error;
  }
}

export function linkProgram(
  gl: WebGL2RenderingContext,
  vertexSrc: string,
  fragmentSrc: string,
): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vertexSrc);
  let fs, program;
  try {
    fs = compileShader(gl, gl.FRAGMENT_SHADER, fragmentSrc);
    program = gl.createProgram();
    if (!program) throw new Error('Failed to create WebGL program');
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error(`Program link failed: ${gl.getProgramInfoLog(program)}`);
    }
    return program;
  } catch (error) {
    if (program) gl.deleteProgram(program);
    throw error;
  } finally {
    gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
  }
}

// WebGL restores the same context object, but none of its old names are valid.
const generations = new WeakMap<WebGL2RenderingContext, object>();

/** Own each allocation immediately, including those made before setup throws.
 * Re-init matte passes or replace glass passes, then upload fresh scene data. */
export class PassResources {
  private generation?: object;
  private releases: (() => void)[] = [];

  constructor(readonly gl: WebGL2RenderingContext) {
    this.generation = generations.get(gl);
  }

  get ready(): boolean {
    return this.releases.length > 0 && this.generation === generations.get(this.gl)
      && !this.gl.isContextLost?.();
  }

  reset(setup: () => void): void {
    this.dispose();
    this.generation = generations.get(this.gl);
    try {
      setup();
    } catch (error) {
      this.dispose();
      throw error;
    }
  }

  private own<T>(handle: T | null, release: (handle: T) => void): T {
    if (!handle) throw new Error('WebGL resource allocation failed');
    this.releases.push(() => release.call(this.gl, handle));
    return handle;
  }

  program(vs: string, fs: string) {
    return this.own(linkProgram(this.gl, vs, fs), this.gl.deleteProgram);
  }

  vao() { return this.own(this.gl.createVertexArray(), this.gl.deleteVertexArray); }
  buffer() { return this.own(this.gl.createBuffer(), this.gl.deleteBuffer); }
  texture() { return this.own(this.gl.createTexture(), this.gl.deleteTexture); }

  dispose(): void {
    if (this.ready) for (const release of this.releases) release();
    this.releases.length = 0;
  }
}

const dimCap = (v: unknown): number =>
  Number.isFinite(v) && (v as number) >= 1 ? Math.floor(v as number) : Infinity;

interface FrameTarget {
  primary?: WebGLFramebuffer;
  resolve?: WebGLFramebuffer;
  storage: WebGLRenderbuffer[];
  samples: number;
}

/**
 * WebGL2 device managing 4x MSAA offscreen RGBA8 + DEPTH_COMPONENT24 FBO,
 * single-sample resolve FBO, and crisp blit to default canvas backbuffer.
 */
export class RenderDevice {
  readonly canvas: HTMLCanvasElement;
  readonly gl: WebGL2RenderingContext;
  private target?: FrameTarget;
  private disposed = false;
  private width = 0;
  private height = 0;
  private preferredSamples = 0;
  private maxW = Infinity;
  private maxH = Infinity;
  private lost = false;
  private fboAllocFailed = false;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      depth: true,
      antialias: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      throw new Error('WebGL2 is not available in this browser.');
    }
    this.gl = gl;
    this.queryCaps();
  }

  get isReady(): boolean {
    return !this.disposed && !this.lost && !this.gl.isContextLost?.();
  }

  get isLost(): boolean {
    return !this.isReady;
  }

  get isFboAllocationFailed(): boolean {
    return this.fboAllocFailed;
  }

  get sampleCount(): number {
    return this.target?.samples ?? 0;
  }

  markLost(value: boolean): void {
    if (this.disposed || this.lost === value) return;
    if (value) {
      this.destroyFramebuffer();
      generations.set(this.gl, {});
    } else {
      this.queryCaps();
    }
    this.lost = value;
  }

  private queryBestSampleCount(): number {
    const gl = this.gl;
    try {
      const colorSamples = gl.getInternalformatParameter(
        gl.RENDERBUFFER,
        gl.RGBA8,
        gl.SAMPLES,
      ) as Int32Array | null;
      const depthSamples = gl.getInternalformatParameter(
        gl.RENDERBUFFER,
        gl.DEPTH_COMPONENT24,
        gl.SAMPLES,
      ) as Int32Array | null;

      if (!colorSamples || !depthSamples) return 0;
      const depthSet = new Set<number>(Array.from(depthSamples));
      let best = 0;
      for (const s of colorSamples) {
        if (s <= 4 && s > best && depthSet.has(s)) {
          best = s;
        }
      }
      return best;
    } catch {
      return 0;
    }
  }

  private queryCaps(): void {
    this.preferredSamples = this.queryBestSampleCount();
    this.maxW = this.maxH = Infinity;
    try {
      const gl = this.gl;
      const rb = dimCap(gl.getParameter?.(gl.MAX_RENDERBUFFER_SIZE));
      this.maxW = this.maxH = rb;
      const vp = gl.getParameter?.(gl.MAX_VIEWPORT_DIMS) as ArrayLike<number> | null;
      this.maxW = Math.min(rb, dimCap(vp?.[0]));
      this.maxH = Math.min(rb, dimCap(vp?.[1]));
    } catch { /* mock or throwing GL */ }
  }

  ensureSize(metrics: ViewportMetrics): FramebufferViewport {
    const rawW = Math.max(1, Math.round(metrics.hostWidth * metrics.dpr));
    const rawH = Math.max(1, Math.round(metrics.hostHeight * metrics.dpr));
    const backingWidth = Math.min(rawW, this.maxW);
    const backingHeight = Math.min(rawH, this.maxH);
    const s = metrics.dpr * (backingHeight / rawH);
    const topPx = Math.round(metrics.insetTop * s);
    const bottomPx = Math.round(metrics.insetBottom * s);
    const vpY = Math.max(0, Math.min(backingHeight - 1, bottomPx));
    const vpHeight = Math.max(1, Math.min(backingHeight - vpY, backingHeight - topPx - vpY));
    const fb: FramebufferViewport = {
      backingWidth,
      backingHeight,
      vpX: 0,
      vpY,
      vpWidth: backingWidth,
      vpHeight,
    };
    if (!this.isReady) return fb;
    if (this.canvas.width !== fb.backingWidth || this.canvas.height !== fb.backingHeight) {
      this.canvas.width = fb.backingWidth;
      this.canvas.height = fb.backingHeight;
    }
    if (this.width !== fb.backingWidth || this.height !== fb.backingHeight) {
      this.allocateFramebuffer(fb.backingWidth, fb.backingHeight);
    }
    return fb;
  }

  private allocateFramebuffer(width: number, height: number): void {
    const gl = this.gl;
    this.destroyFramebuffer();

    // Always retry with fresh storage: changing a samples flag alone cannot
    // make a multisampled RGBA8 buffer blit-compatible with alpha:false.
    const tryBuild = (samples: number): FrameTarget | undefined => {
      const target: FrameTarget = { samples, storage: [] };
      const attach = (format: number, point: number, count: number): boolean => {
        const rb = gl.createRenderbuffer();
        if (!rb) return false;
        target.storage.push(rb);
        gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
        if (count) gl.renderbufferStorageMultisample(gl.RENDERBUFFER, count, format, width, height);
        else gl.renderbufferStorage(gl.RENDERBUFFER, format, width, height);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, point, gl.RENDERBUFFER, rb);
        return true;
      };
      let complete = false;
      try {
        const primary = gl.createFramebuffer();
        if (!primary) return;
        target.primary = primary;
        gl.bindFramebuffer(gl.FRAMEBUFFER, primary);
        if (!attach(gl.RGBA8, gl.COLOR_ATTACHMENT0, samples)
          || !attach(gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT, samples)
          || gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) return;

        if (samples) {
          const resolve = gl.createFramebuffer();
          if (!resolve) return;
          target.resolve = resolve;
          gl.bindFramebuffer(gl.FRAMEBUFFER, resolve);
          if (!attach(gl.RGBA8, gl.COLOR_ATTACHMENT0, 0)
            || gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) return;
        }
        complete = this.isReady;
        if (complete) return target;
      } catch {
        // Allocation errors follow the same fallback ladder as incomplete FBOs.
      } finally {
        if (this.isReady) {
          gl.bindFramebuffer(gl.FRAMEBUFFER, null);
          gl.bindRenderbuffer(gl.RENDERBUFFER, null);
          if (!complete) this.release(target);
        }
      }
    };

    this.target = (this.preferredSamples > 1 ? tryBuild(this.preferredSamples) : undefined)
      ?? (this.isReady ? tryBuild(0) : undefined);
    // Latch even a direct-to-default fallback until resize or restoration.
    this.width = width;
    this.height = height;
    this.fboAllocFailed = !this.target;
  }

  beginFrame(fb: FramebufferViewport, clearColor?: readonly [number, number, number, number]): void {
    const gl = this.gl;
    if (!this.isReady) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.target?.primary ?? null);
    gl.disable(gl.SCISSOR_TEST);
    gl.viewport(0, 0, fb.backingWidth, fb.backingHeight);
    gl.depthMask(true);
    gl.colorMask(true, true, true, true);
    const c = clearColor ?? PALETTE.studioWhite;
    gl.clearColor(c[0], c[1], c[2], clearColor ? clearColor[3] : 1.0);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    gl.viewport(fb.vpX, fb.vpY, fb.vpWidth, fb.vpHeight);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(fb.vpX, fb.vpY, fb.vpWidth, fb.vpHeight);
  }

  endFrame(fb: FramebufferViewport): void {
    if (!this.isReady) return;
    const gl = this.gl;
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.BLEND);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.depthMask(true);

    const target = this.target;
    if (!target?.primary || fb.backingWidth !== this.width || fb.backingHeight !== this.height) return;
    const blit = (src: WebGLFramebuffer, dst: WebGLFramebuffer | null) => {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, src);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, dst);
      gl.blitFramebuffer(0, 0, this.width, this.height, 0, 0, this.width, this.height,
        gl.COLOR_BUFFER_BIT, gl.NEAREST);
    };
    if (target.samples) {
      if (!target.resolve) return;
      blit(target.primary, target.resolve);
      blit(target.resolve, null);
    } else {
      blit(target.primary, null);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  private release(target: FrameTarget): void {
    if (target.primary) this.gl.deleteFramebuffer(target.primary);
    if (target.resolve) this.gl.deleteFramebuffer(target.resolve);
    for (const rb of target.storage) this.gl.deleteRenderbuffer(rb);
  }

  destroyFramebuffer(): void {
    if (this.target && this.isReady) this.release(this.target);
    this.target = undefined;
    this.width = 0;
    this.height = 0;
    this.fboAllocFailed = false;
  }

  dispose(): void {
    this.destroyFramebuffer();
    this.disposed = true;
  }
}

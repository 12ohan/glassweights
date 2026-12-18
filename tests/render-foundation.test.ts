import { describe, expect, it } from 'vitest';
import { makeViewportMetrics, type CameraSnapshot } from '../src/render/camera';
import { PALETTE, RenderDevice } from '../src/render/device';
import { GlassManifoldPass, GlassSlabPass, StudioFloorPass } from '../src/render/glassPasses';
import { LinesPass } from '../src/render/lines';
import { pickMacroBay, type PickBox } from '../src/render/pick';
import { FlatFlowRibbonsPass, RibbonsPass } from '../src/render/ribbons';
import { makeSheetFrame3D } from '../src/render/sheetFrame';
import { SHEET_BASIS_FLOATS, SHEET_INSTANCE_FLOATS, SHEET_REVEAL_FLOATS, SheetsPass } from '../src/render/sheets';
import { SolidsPass } from '../src/render/solids';

type Handle = { kind: string; samples: number };
type Fault = { op: string; nth: number; throws?: boolean };

/** Record actual storage, not just the device's sampleCount flag. A context
 * loss invalidates all names, so a stale delete is an error too. */
function mockGL(...faults: Fault[]) {
  const live = new Set<Handle>();
  const calls = new Map<string, number>();
  const blits: [number, number | null][] = [];
  const shaders: string[] = [];
  const clearColors: number[][] = [];
  const viewports: number[][] = [];
  const scissors: number[][] = [];
  const bufferUploads: { op: string; buffer: Handle | null; bytes: number }[] = [];
  const enabledAttribs: number[] = [];
  let invalid = 0, lost = false, draws = 0;
  let read: Handle | null, draw: Handle | null, storage: Handle, arrayBuf: Handle | null = null;
  const gl = new Proxy({}, {
    get(_, key: string) {
      if (key === key.toUpperCase()) return key;
      return (...args: any[]) => {
        const nth = (calls.get(key) ?? 0) + 1;
        calls.set(key, nth);
        const fault = faults.find(f => f.op === key && f.nth === nth);
        if (fault?.throws) throw new Error('injected ' + key);
        if (fault) return null;
        if (key.startsWith('create')) {
          const h = { kind: key.slice(6), samples: 0 };
          live.add(h);
          return h;
        }
        if (key.startsWith('delete')) {
          if (!live.delete(args[0]) || args[0].kind !== key.slice(6)) invalid++;
        }
        if (key.startsWith('draw')) draws++;
        switch (key) {
          case 'getInternalformatParameter': return new Int32Array([4, 2]);
          case 'getShaderParameter':
          case 'getProgramParameter': return true;
          case 'shaderSource': shaders.push(args[1]); break;
          case 'clearColor': clearColors.push(args.slice(0, 4)); break;
          case 'viewport': viewports.push(args.slice(0, 4)); break;
          case 'scissor': scissors.push(args.slice(0, 4)); break;
          case 'bindBuffer': if (args[0] === 'ARRAY_BUFFER') arrayBuf = args[1]; break;
          case 'bufferData': bufferUploads.push({ op: key, buffer: arrayBuf, bytes: args[1]?.byteLength ?? 0 }); break;
          case 'bufferSubData': bufferUploads.push({ op: key, buffer: arrayBuf, bytes: args[2]?.byteLength ?? 0 }); break;
          case 'enableVertexAttribArray': enabledAttribs.push(args[0]); break;
          case 'isContextLost': return lost;
          case 'checkFramebufferStatus': return 'FRAMEBUFFER_COMPLETE';
          case 'bindFramebuffer':
            if (args[0] !== 'DRAW_FRAMEBUFFER') read = args[1];
            if (args[0] !== 'READ_FRAMEBUFFER') draw = args[1];
            break;
          case 'bindRenderbuffer': storage = args[1]; break;
          case 'renderbufferStorageMultisample': storage.samples = args[1]; break;
          case 'renderbufferStorage': storage.samples = 0; break;
          case 'framebufferRenderbuffer':
            if (args[1] === 'COLOR_ATTACHMENT0') draw!.samples = args[3].samples;
            break;
          case 'blitFramebuffer':
            if (!read || !live.has(read) || (draw && !live.has(draw))
              || args[2] !== args[6] || args[3] !== args[7]) invalid++;
            blits.push([read!.samples, draw?.samples ?? null]);
        }
      };
    },
  }) as WebGL2RenderingContext;
  const canvas = { getContext: () => gl, width: 0, height: 0 } as unknown as HTMLCanvasElement;
  return {
    gl, canvas, calls, live, blits, shaders, clearColors, viewports, scissors, bufferUploads, enabledAttribs,
    lose() { lost = true; live.clear(); },
    restore() { lost = false; },
    get draws() { return draws; },
    assertClean() {
      expect(invalid).toBe(0);
      expect(live.size).toBe(0);
    },
  };
}

const metrics = makeViewportMetrics(0, 0, 320, 240);
const larger = makeViewportMetrics(0, 0, 640, 480);
function frame(device: RenderDevice, size = metrics) {
  const fb = device.ensureSize(size);
  device.beginFrame(fb);
  device.endFrame(fb);
}

describe('Atomic MSAA / single-sample / default fallback', () => {
  it.each([
    ['createFramebuffer', 1], ['createRenderbuffer', 1], ['createRenderbuffer', 2],
    ['checkFramebufferStatus', 1], ['createFramebuffer', 2], ['createRenderbuffer', 3],
    ['checkFramebufferStatus', 2],
  ] as const)('rebuilds after %s #%i fails or throws', (op, nth) => {
    for (const throws of [false, true]) {
      const m = mockGL({ op, nth, throws });
      const device = new RenderDevice(m.canvas);
      frame(device);
      expect(device.isFboAllocationFailed).toBe(false);
      expect(device.sampleCount).toBe(0);
      expect(m.blits).toEqual([[0, null]]);
      expect(m.live.size).toBe(3);
      frame(device, larger);
      expect(m.blits.slice(1)).toEqual([[4, 0], [0, null]]);
      expect(device.sampleCount).toBe(4);
      expect(m.live.size).toBe(5);
      device.dispose();
      device.dispose();
      device.markLost(false);
      frame(device);
      expect(device.isReady).toBe(false);
      m.assertClean();
    }
  });

  it('renders directly if the fresh single-sample build fails; retries only on resize', () => {
    const m = mockGL({ op: 'renderbufferStorage', nth: 1, throws: true },
      { op: 'checkFramebufferStatus', nth: 2 });
    const device = new RenderDevice(m.canvas);
    frame(device);
    frame(device);
    expect(m.calls.get('clear')).toBe(2);
    expect(m.calls.get('createFramebuffer')).toBe(3);
    expect(device.isFboAllocationFailed).toBe(true);
    expect(m.blits).toEqual([]);
    m.assertClean();
    frame(device, larger);
    expect(m.blits).toEqual([[4, 0], [0, null]]);
    device.dispose();
    m.assertClean();
  });

  it('stops in the pre-event loss window and drops stale names across two restores', () => {
    const m = mockGL();
    const device = new RenderDevice(m.canvas);
    frame(device);
    for (let i = 0; i < 2; i++) {
      m.lose();
      expect(device.isLost).toBe(true);
      const prior = m.calls.get('clear');
      frame(device, larger);
      expect(m.calls.get('clear')).toBe(prior);
      expect(m.canvas.width).toBe(320);
      device.markLost(true);
      device.markLost(true);
      expect(device.sampleCount).toBe(0);
      m.restore();
      frame(device);
      expect(m.live.size).toBe(0);
      device.markLost(false);
      frame(device);
      expect(m.live.size).toBe(5);
    }
    device.dispose();
    m.assertClean();
  });
});

const matte = [SolidsPass, LinesPass, RibbonsPass, FlatFlowRibbonsPass, SheetsPass];
const glass = [GlassManifoldPass, GlassSlabPass, StudioFloorPass];

describe('Pass ownership', () => {
  for (const Pass of [...matte, ...glass]) {
    it(Pass.name + ' rolls back each failed allocation and late setup exceptions', () => {
      const base = mockGL();
      const pass = new Pass(base.gl);
      pass.dispose();
      pass.dispose();
      base.assertClean();
      for (const [op, count] of base.calls) {
        const alloc = op.startsWith('create');
        if (!alloc && !['compileShader', 'getShaderParameter', 'linkProgram', 'getProgramParameter',
          'getUniformLocation', 'vertexAttribPointer', 'texImage2D', 'bufferData'].includes(op)) continue;
        for (let nth = alloc ? 1 : count; nth <= count; nth++) {
          for (const throws of alloc ? [false, true] : [true]) {
            const m = mockGL({ op, nth, throws });
            expect(() => new Pass(m.gl), op + ' #' + nth).toThrow();
            m.assertClean();
          }
        }
      }
    });
  }

  for (const Pass of matte) {
    it(Pass.name + ' re-inits after failure and restoration without drawing stale counts', () => {
      const m = mockGL({ op: 'createVertexArray', nth: 2 });
      const device = new RenderDevice(m.canvas);
      const pass = new Pass(m.gl);
      const data = new Float32Array(32);
      const draw = () => pass instanceof LinesPass ? pass.draw(data, 1, 1, 1, [0, 0, 1]) : pass.draw(data);
      const upload = () => pass instanceof FlatFlowRibbonsPass
        ? pass.upload(data, new Uint32Array([0, 1, 2])) : pass.upload(data, 1);
      upload();
      draw();
      expect(m.draws).toBe(1);
      expect(() => pass.init()).toThrow();
      m.assertClean();
      pass.init();
      for (let i = 0; i < 2; i++) {
        draw();
        expect(m.draws).toBe(1 + i);
        upload();
        draw();
        m.lose();
        upload();
        draw();
        device.markLost(true);
        m.restore();
        device.markLost(false);
        draw();
        expect(m.draws).toBe(2 + i);
        pass.init();
      }
      pass.dispose();
      upload();
      draw();
      expect(m.draws).toBe(3);
      m.assertClean();
    });
  }

  it('replaces glass and floor per generation; ignores old owners after restore', () => {
    const m = mockGL();
    const device = new RenderDevice(m.canvas);
    const camera = { viewProj: [], basis: { eyeDir: [0, 0, 1] }, eye: [0, 0, 1],
      pose: { distance: 1 }, metrics } as unknown as CameraSnapshot;
    for (let i = 0; i < 2; i++) {
      const slab = new GlassSlabPass(m.gl);
      const floor = new StudioFloorPass(m.gl);
      const draw = () => { slab.draw(camera); floor.draw(camera, { y: 0, contacts: [] }); };
      slab.uploadSlabs([{ center: [0, 0, 0], extent: [1, 1, 1], tint: [1, 1, 1], signal: 1 }]);
      const before = m.draws;
      draw();
      expect(m.draws).toBeGreaterThan(before);
      const after = m.draws;
      m.lose();
      device.markLost(true);
      m.restore();
      device.markLost(false);
      draw();
      expect(m.draws).toBe(after);
      slab.dispose();
      floor.dispose();
      m.assertClean();
    }
  });
});

describe('Cell guides and hit alignment', () => {
  const ray = { origin: [0, 5, 0], direction: [0, -1, 0] } as const;
  const box: PickBox = { bayId: 1, min: [-1, 0, -1], max: [1, 1, 1] };
  it('skips decorative AABBs and OBBs without losing packed position or fascia fallback', () => {
    const front = { ...box, bayId: 0, frame: makeSheetFrame3D([0, 2, 0], [2, 0.1, 2]) };
    const boxes = [front, box];
    expect(pickMacroBay(ray, boxes, [])?.bayId).toBe(0);
    const ghosts = boxes.map(b => ({ ...b, nonInteractive: true }));
    expect(pickMacroBay(ray, [ghosts[0], box], [])?.bayId).toBe(1);
    expect(pickMacroBay(ray, ghosts, [box])?.isFascia).toBe(true);
    expect(pickMacroBay(ray, [], ghosts)).toBeNull();
    expect(ghosts.map(b => b.bayId)).toEqual([0, 1]);
  });

  it('passes cell-space four-cell coordinates to both coarse shader axes', () => {
    const m = mockGL();
    new SheetsPass(m.gl).dispose();
    const fs = m.shaders[1];
    expect(fs).toContain('gridAxisAlpha(gridCoords.x / 4.0,');
    expect(fs).toContain('gridAxisAlpha((1.0 - vUv.y) * vGridDims.y / 4.0,');
    expect(fs).not.toContain('floor(vGridDims / 4.0)');
  });

  it.each([8, 9, 10, 13, 15, 16, 17, 24, 26, 32, 34])('picks both sides of every four-cell guide at %i', n => {
    const sheet = { ...box, frame: makeSheetFrame3D([0, 0, 0], [2, 0.1, 2]), gridRows: n, gridCols: n };
    for (let guide = 4; guide < n; guide += 4) {
      for (const delta of [-0.01, 0.01]) {
        const x = 2 * (guide + delta) / n - 1;
        const hit = pickMacroBay({ ...ray, origin: [x, 5, x] }, [sheet], []);
        const cell = Math.floor(guide + delta);
        expect([hit?.hitRow, hit?.hitCol]).toEqual([cell, cell]);
      }
    }
  });
});


describe('RenderDevice custom clearColor (#21) & SheetsPass reveal-only upload (#73)', () => {
  it('clears once per frame with default studioWhite or optional custom clearColor while preserving inset scissor', () => {
    const m = mockGL();
    const device = new RenderDevice(m.canvas);
    const inset = makeViewportMetrics(0, 0, 320, 240, 1, 24, 12);
    const fb = device.ensureSize(inset);

    device.beginFrame(fb);
    expect(m.calls.get('clear')).toBe(1);
    expect(m.clearColors.at(-1)).toEqual([...PALETTE.studioWhite, 1.0]);
    expect(m.viewports.slice(-2)).toEqual([
      [0, 0, fb.backingWidth, fb.backingHeight],
      [fb.vpX, fb.vpY, fb.vpWidth, fb.vpHeight],
    ]);
    expect(m.scissors.at(-1)).toEqual([fb.vpX, fb.vpY, fb.vpWidth, fb.vpHeight]);
    device.endFrame(fb);

    const sigmaClear = [0.9686, 0.9725, 0.9804, 1.0] as const;
    device.beginFrame(fb, sigmaClear);
    expect(m.calls.get('clear')).toBe(2);
    expect(m.clearColors.at(-1)).toEqual([...sigmaClear]);
    expect(m.viewports.slice(-2)).toEqual([
      [0, 0, fb.backingWidth, fb.backingHeight],
      [fb.vpX, fb.vpY, fb.vpWidth, fb.vpHeight],
    ]);
    expect(m.scissors.at(-1)).toEqual([fb.vpX, fb.vpY, fb.vpWidth, fb.vpHeight]);
    device.endFrame(fb);

    device.dispose();
    m.assertClean();
  });

  it('updates only revealVbo via uploadReveal and guards mismatch, missing init, and context loss', () => {
    const m = mockGL();
    const device = new RenderDevice(m.canvas);
    const pass = new SheetsPass(m.gl);
    const count = 2;
    const inst = new Float32Array(count * SHEET_INSTANCE_FLOATS);
    const basis = new Float32Array(count * SHEET_BASIS_FLOATS);
    const revA = new Float32Array(count * SHEET_REVEAL_FLOATS);
    const revB = new Float32Array(count * SHEET_REVEAL_FLOATS);
    revB.set([1, 3, 2, 0.5, 1, 1, 0, 0.25]);

    // Before first full upload: refuses safely with 0 uploads
    m.bufferUploads.length = 0;
    expect(pass.uploadReveal(revA)).toBe(false);
    expect(m.bufferUploads).toHaveLength(0);

    // Full upload with reveal buffer -> subsequent uploadReveal uses bufferSubData on revealVbo ONLY
    pass.upload(inst, count, basis, revA);
    const fullUploads = m.bufferUploads.slice();
    expect(fullUploads).toHaveLength(3);
    const [instBuf, basisBuf, revealBuf] = fullUploads.map(u => u.buffer);
    expect(revealBuf).not.toBe(instBuf);
    expect(revealBuf).not.toBe(basisBuf);

    m.bufferUploads.length = 0;
    expect(pass.uploadReveal(revB)).toBe(true);
    expect(m.bufferUploads).toEqual([
      { op: 'bufferSubData', buffer: revealBuf, bytes: revB.byteLength },
    ]);

    // Count mismatch (too short or too long) returns false with 0 uploads
    m.bufferUploads.length = 0;
    expect(pass.uploadReveal(new Float32Array((count - 1) * SHEET_REVEAL_FLOATS))).toBe(false);
    expect(pass.uploadReveal(new Float32Array((count + 1) * SHEET_REVEAL_FLOATS))).toBe(false);
    expect(m.bufferUploads).toHaveLength(0);

    // Full upload WITHOUT reveal -> first uploadReveal allocates via bufferData & enables attrib 12, next uses bufferSubData
    pass.upload(inst, count, basis);
    m.bufferUploads.length = 0;
    m.enabledAttribs.length = 0;
    expect(pass.uploadReveal(revA)).toBe(true);
    expect(m.bufferUploads).toEqual([
      { op: 'bufferData', buffer: revealBuf, bytes: revA.byteLength },
    ]);
    expect(m.enabledAttribs).toContain(12);
    m.bufferUploads.length = 0;
    expect(pass.uploadReveal(revB)).toBe(true);
    expect(m.bufferUploads).toEqual([
      { op: 'bufferSubData', buffer: revealBuf, bytes: revB.byteLength },
    ]);

    // Context loss and re-init before full upload both guard safely
    m.lose();
    m.bufferUploads.length = 0;
    expect(pass.uploadReveal(revB)).toBe(false);
    expect(m.bufferUploads).toHaveLength(0);

    device.markLost(true);
    m.restore();
    device.markLost(false);
    pass.init();
    m.bufferUploads.length = 0;
    expect(pass.uploadReveal(revB)).toBe(false);
    expect(m.bufferUploads).toHaveLength(0);

    pass.dispose();
    device.dispose();
    expect(pass.uploadReveal(revB)).toBe(false);
    m.assertClean();
  });

  it('clamps backing dimensions in ensureSize against GPU MAX_RENDERBUFFER_SIZE and MAX_VIEWPORT_DIMS and guards mock GLs', () => {
    const makeLimitedCanvas = (
      maxRb: unknown,
      maxVp: unknown,
      opts?: { throwOnParam?: boolean },
    ) => {
      const storageDims: Array<[number, number]> = [];
      let lost = false;
      let curRb = maxRb;
      let curVp = maxVp;
      const gl = new Proxy({}, {
        get(_, key: string) {
          if (key === key.toUpperCase()) return key;
          return (...args: any[]) => {
            switch (key) {
              case 'getInternalformatParameter': return new Int32Array([4]);
              case 'getParameter':
                if (opts?.throwOnParam) throw new Error('getParameter unsupported');
                if (args[0] === 'MAX_RENDERBUFFER_SIZE') return curRb;
                if (args[0] === 'MAX_VIEWPORT_DIMS') return curVp;
                return null;
              case 'createFramebuffer':
              case 'createRenderbuffer':
                return {};
              case 'checkFramebufferStatus':
                return 'FRAMEBUFFER_COMPLETE';
              case 'isContextLost':
                return lost;
              case 'renderbufferStorageMultisample':
                storageDims.push([args[3], args[4]]);
                break;
              case 'renderbufferStorage':
                storageDims.push([args[2], args[3]]);
                break;
            }
          };
        },
      }) as WebGL2RenderingContext;
      const canvas = { getContext: () => gl, width: 0, height: 0 } as unknown as HTMLCanvasElement;
      return {
        canvas,
        storageDims,
        setLimits(rb: unknown, vp: unknown) { curRb = rb; curVp = vp; },
        setLost(v: boolean) { lost = v; },
      };
    };

    // Clamps to min(MAX_RENDERBUFFER_SIZE, MAX_VIEWPORT_DIMS) per axis and scales insets proportionally
    const limited = makeLimitedCanvas(3072, new Int32Array([4096, 2048]));
    const dev = new RenderDevice(limited.canvas);
    const huge = makeViewportMetrics(0, 0, 4000, 2000, 2, 100, 100); // raw 8000 x 4000
    const fb = dev.ensureSize(huge);
    expect(fb.backingWidth).toBe(3072);
    expect(fb.backingHeight).toBe(2048);
    expect(limited.canvas.width).toBe(3072);
    expect(limited.canvas.height).toBe(2048);
    expect(fb.vpWidth).toBe(3072);
    expect(fb.vpY).toBe(Math.round(100 * 2 * (2048 / 4000)));
    expect(fb.vpY + fb.vpHeight).toBeLessThanOrEqual(fb.backingHeight);
    expect(limited.storageDims.every(([w, h]) => w === 3072 && h === 2048)).toBe(true);

    // Context restore re-queries GPU limits cleanly
    limited.setLost(true);
    dev.markLost(true);
    limited.setLimits(2048, new Int32Array([1536, 1024]));
    limited.setLost(false);
    dev.markLost(false);
    const fbRestored = dev.ensureSize(huge);
    expect(fbRestored.backingWidth).toBe(1536);
    expect(fbRestored.backingHeight).toBe(1024);
    dev.dispose();

    // Mock GLs returning 0 / null / undefined / throwing do not clamp normal sizes
    for (const [rb, vp, throwOnParam] of [
      [0, new Int32Array([0, 0]), false],
      [null, null, false],
      [undefined, undefined, false],
      [0, null, true],
    ] as const) {
      const m = makeLimitedCanvas(rb, vp, { throwOnParam });
      const d = new RenderDevice(m.canvas);
      const out = d.ensureSize(makeViewportMetrics(0, 0, 1200, 900, 2));
      expect(out.backingWidth).toBe(2400);
      expect(out.backingHeight).toBe(1800);
      d.dispose();
    }
  });
});

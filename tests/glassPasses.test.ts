import { readdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { buildCameraSnapshot, cross3, dot3, fitPerspectiveToBounds, makeViewportMetrics, sub3 } from '../src/render/camera';
import {
  arcPoints, GLASS, GLASS_STRIDE, GlassManifoldPass, icosphereMesh, manifoldInstances, ringMesh, sectorMesh,
  slabInstance, slabMesh, StudioFloorPass, type GlassManifold, type GlassMesh,
} from '../src/render/glassPasses';
import type { Vec3 } from '../src/render/primitives';

const vec = (a: ArrayLike<number>, i: number): Vec3 => [a[i], a[i + 1], a[i + 2]];
function checkWinding({ vertices, indices }: GlassMesh) {
  expect(vertices.every(Number.isFinite)).toBe(true);
  expect(indices.every(i => i < vertices.length / 6)).toBe(true);
  for (let i = 0; i < indices.length; i += 3) {
    const a = vec(vertices, indices[i] * 6);
    const b = vec(vertices, indices[i + 1] * 6), c = vec(vertices, indices[i + 2] * 6);
    if (dot3(cross3(sub3(b, a), sub3(c, a)), vec(vertices, indices[i] * 6 + 3)) <= 0) {
      throw new Error(`Degenerate or inward triangle ${i / 3}`);
    }
  }
}

describe('instanced glass', () => {
  it('builds outward faces for two-sided alpha, smooth shared sphere vertices and end caps', () => {
    const box = slabMesh(), ball = icosphereMesh(3), cone = ringMesh(64, true);
    expect(box.indices).toHaveLength(36);
    expect(ball.indices).toHaveLength(60 * 4 ** 3);
    expect(ball.vertices).toHaveLength((10 * 4 ** 3 + 2) * 6);
    expect(cone.indices).toHaveLength(64 * 12);
    for (const mesh of [box, ball, cone, sectorMesh(), ringMesh(12, false)]) checkWinding(mesh);
    expect(() => icosphereMesh(7)).toThrow(RangeError);
  });

  it('closes only the outer cuts of a clipped affine sector, skipping collapsed rays', () => {
    const facets = manifoldInstances({ kind: 'sector', apex: [0, 0, 3],
      rim: [[2, 0, 3], [2, 0, 3], [1, 1, 3], [0, 2, 3]], thickness: 0.07,
      tint: GLASS.amber, signal: 1 });
    expect(facets).toHaveLength(2);
    expect(facets[0].data.slice(12, 14)).toEqual([1, 0]);
    expect(facets[1].data.slice(12, 14)).toEqual([0, 1]);
    for (const { data, center } of facets) {
      expect(data.slice(9, 12)).toEqual([0, 0, 0.07]);
      expect(center[2]).toBe(3);
    }
  });

  it('packs a right-handed prism with its own scalar and full extents', () => {
    const { data } = slabInstance({ center: [1, 2, 3], extent: [4, 0.5, 2], tint: GLASS.ice,
      axes: [[1, 2, 3], [-2, 1, 0]], signal: 0.76 });
    expect(data).toHaveLength(GLASS_STRIDE);
    expect(data[21]).toBe(0.76);
    expect(dot3(cross3(vec(data, 3), vec(data, 6)), vec(data, 9))).toBeCloseTo(4);
  });

  it('transports radial frames without cracks and parameterizes pulses by path length', () => {
    const arc = arcPoints([0, 0, 0], [3, 2, 1], [4, 0, 0], 20);
    const instances = manifoldInstances({ kind: 'tube', points: [arc[0], ...arc],
      radius: 0.1, tint: GLASS.amber, signal: 0.6, arrow: true, flow: true });
    expect(instances.at(-1)?.kind).toBe('cone');
    expect(instances.every(i => i.data.length === GLASS_STRIDE && i.data.every(Number.isFinite))).toBe(true);
    const spans = instances.filter(i => i.kind === 'span');
    expect(spans).toHaveLength(20);
    expect(spans[0].data[30]).toBe(0);
    expect(spans[19].data[31]).toBe(1);
    for (let i = 1; i < spans.length; i++) {
      const prev = spans[i - 1].data, next = spans[i].data;
      expect(prev.slice(12, 15)).toEqual(next.slice(3, 6));
      expect(prev.slice(15, 18)).toEqual(next.slice(9, 12));
      expect(prev[31]).toBe(next[30]);
    }
  });

  it('packs per-sheet progress without moving the tensor rect or changing the instance stride', () => {
    const sheet = { center: [2, 0, 1], extent: [4, 0.2, 3], tint: GLASS.teal, signal: 0.6,
      texRect: [0.5, 0.125, 0.25, 0.5], valueScale: 2 } as const;
    const reveal = [2, 5, 3, 0.75] as const;
    const { data } = slabInstance({ ...sheet, reveal });
    expect(data).toHaveLength(GLASS_STRIDE);
    expect(data.slice(12, 16)).toEqual(reveal);
    expect(data.slice(25, 30)).toEqual([2, ...sheet.texRect]);
    expect(slabInstance(sheet).data.slice(12, 16)).toEqual([0, 0, 0, 0]);
  });

  it('limits the glass renderer to the 6 matte/glass apps and unifies spring camera across all 7 entries', () => {
    const renderers = new Set<string>();
    const controllers = new Set<string>();
    for (const file of readdirSync('src', { recursive: true, encoding: 'utf8' })) {
      if (!file.endsWith('.ts')) continue;
      const source = readFileSync(resolve('src', file), 'utf8');
      const app = file.split(/[\\/]/)[0];
      if (/['"][^'"]*\bglassPasses(?:\.ts)?['"]/.test(source)) {
        renderers.add(app);
      }
      if (/['"][^'"]*\bglassCamera(?:\.ts)?['"]/.test(source)) controllers.add(app);
    }
    expect(renderers).toEqual(new Set(['tt209m', 'sigma', 'dory', 'uni', 'twotower', 'diffusion']));
    expect(controllers).toEqual(new Set(['main.ts', 'tt209m', 'sigma', 'dory', 'uni', 'twotower', 'diffusion']));
  });

  it('keeps glassPasses out of Nano’s transitive source graph', () => {
    const visited = new Set<string>();
    function walk(path: string) {
      if (visited.has(path)) return;
      visited.add(path);
      const source = readFileSync(path, 'utf8');
      for (const [, dep] of source.matchAll(/(?:from\s*|import\s*\(?\s*)['"](\.[^'"]+)['"]/g)) {
        if (/\.(css|json)$/.test(dep)) continue;
        const next = resolve(dirname(path), dep);
        walk(next.endsWith('.ts') ? next : next + '.ts');
      }
    }
    walk(resolve('src/main.ts'));
    expect(visited.size).toBeGreaterThan(10);
    expect([...visited].filter(p => /glassPasses\.ts$/.test(p))).toEqual([]);
  });

  it('reuses RGBA32F instance table storage via texSubImage2D on orbit and reallocates only when row count changes', () => {
    const texImage2DCalls: Array<{ internalFormat: number; width: number; height: number }> = [];
    const texSubImage2DCalls: Array<{ xoffset: number; yoffset: number; width: number; height: number }> = [];
    const gl = {
      VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, COMPILE_STATUS: 0x8b81, LINK_STATUS: 0x8b82,
      ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, STATIC_DRAW: 0x88e4,
      TEXTURE_2D: 0x0de1, TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800,
      TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, NEAREST: 0x2600, CLAMP_TO_EDGE: 0x812f,
      TEXTURE0: 0x84c0, TEXTURE1: 0x84c1, RG: 0x8227, RG32F: 0x8230, RGBA: 0x1908, RGBA32F: 0x8814,
      FLOAT: 0x1406, UNSIGNED_SHORT: 0x1403, TRIANGLES: 0x0004,
      DEPTH_TEST: 0x0b71, BLEND: 0x0be2, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303,
      CULL_FACE: 0x0b44, FRONT: 0x0404, BACK: 0x0405,
      isContextLost: () => false,
      createShader: () => ({}),
      shaderSource() {},
      compileShader() {},
      getShaderParameter: () => true,
      getShaderInfoLog: () => '',
      deleteShader() {},
      createProgram: () => ({}),
      attachShader() {},
      linkProgram() {},
      getProgramParameter: () => true,
      getProgramInfoLog: () => '',
      deleteProgram() {},
      getUniformLocation: () => ({}),
      useProgram() {},
      createVertexArray: () => ({}),
      bindVertexArray() {},
      deleteVertexArray() {},
      createBuffer: () => ({}),
      bindBuffer() {},
      bufferData() {},
      deleteBuffer() {},
      enableVertexAttribArray() {},
      vertexAttribPointer() {},
      createTexture: () => ({}),
      activeTexture() {},
      bindTexture() {},
      texParameteri() {},
      deleteTexture() {},
      texImage2D(_t: number, _lvl: number, internalFormat: number, width: number, height: number) {
        texImage2DCalls.push({ internalFormat, width, height });
      },
      texSubImage2D(_t: number, _lvl: number, xoffset: number, yoffset: number, width: number, height: number) {
        texSubImage2DCalls.push({ xoffset, yoffset, width, height });
      },
      uniform1i() {},
      uniform1f() {},
      uniform3f() {},
      uniformMatrix4fv() {},
      enable() {},
      disable() {},
      depthMask() {},
      blendFunc() {},
      cullFace() {},
      drawElementsInstanced() {},
    } as unknown as WebGL2RenderingContext;

    const pass = new GlassManifoldPass(gl);
    const bounds = { min: [-2, -2, -2] as Vec3, max: [2, 2, 2] as Vec3 };
    const metrics = makeViewportMetrics(0, 0, 800, 600, 1, 0, 0);
    const camAt = (az: number) =>
      buildCameraSnapshot(fitPerspectiveToBounds(bounds, az, 20, 800, 600), bounds, metrics);

    const twoSpheres: readonly GlassManifold[] = [
      { kind: 'sphere', center: [0, 0, 0], radius: 1.0, tint: GLASS.ice, signal: 0.5, radial: 0.4 },
      { kind: 'sphere', center: [0.5, 0, 0], radius: 0.1, tint: GLASS.teal, signal: 0.8 },
    ];
    pass.upload(twoSpheres);
    texImage2DCalls.length = 0;
    texSubImage2DCalls.length = 0;

    // 1st draw allocates the RGBA32F table (1 shell => 2 rows + 1 ball => 3 rows total)
    pass.draw(camAt(-30));
    expect(texImage2DCalls).toEqual([{ internalFormat: 0x8814, width: GLASS_STRIDE / 4, height: 3 }]);
    expect(texSubImage2DCalls).toHaveLength(0);

    // 2nd & 3rd orbit draws reuse table storage via texSubImage2D (0 new texImage2D allocations)
    pass.draw(camAt(-10));
    pass.draw(camAt(25));
    expect(texImage2DCalls).toHaveLength(1);
    expect(texSubImage2DCalls).toEqual([
      { xoffset: 0, yoffset: 0, width: GLASS_STRIDE / 4, height: 3 },
      { xoffset: 0, yoffset: 0, width: GLASS_STRIDE / 4, height: 3 },
    ]);

    // Changing row count reallocates cleanly via texImage2D, then subsequent orbit uses texSubImage2D again
    pass.upload([
      ...twoSpheres,
      { kind: 'sphere', center: [-0.5, 0, 0], radius: 0.1, tint: GLASS.coral, signal: 0.9 },
    ]);
    pass.draw(camAt(25));
    expect(texImage2DCalls).toHaveLength(2);
    expect(texImage2DCalls[1]).toEqual({ internalFormat: 0x8814, width: GLASS_STRIDE / 4, height: 4 });
    pass.draw(camAt(50));
    expect(texImage2DCalls).toHaveLength(2);
    expect(texSubImage2DCalls).toHaveLength(3);
    expect(texSubImage2DCalls[2]).toEqual({ xoffset: 0, yoffset: 0, width: GLASS_STRIDE / 4, height: 4 });

    pass.dispose();
  });

  it('enforces clean texture state hygiene across init, uploadValueAtlas, sort, and draw', () => {
    const texParams: Array<{ tex: unknown; pname: number; param: number }> = [];
    const pixelStoreCalls: Array<{ pname: number; param: number }> = [];
    const boundByUnit = new Map<number, unknown>();
    let activeUnit = 0x84c1; // Start on TEXTURE1 to prove explicit TEXTURE0 activation
    const createdTextures: Array<{ id: number }> = [];
    const drawBindings: Array<{ unit0: unknown; unit1: unknown }> = [];

    const gl = {
      VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, COMPILE_STATUS: 0x8b81, LINK_STATUS: 0x8b82,
      ARRAY_BUFFER: 0x8892, ELEMENT_ARRAY_BUFFER: 0x8893, STATIC_DRAW: 0x88e4,
      TEXTURE_2D: 0x0de1, TEXTURE_MIN_FILTER: 0x2801, TEXTURE_MAG_FILTER: 0x2800,
      TEXTURE_WRAP_S: 0x2802, TEXTURE_WRAP_T: 0x2803, NEAREST: 0x2600, CLAMP_TO_EDGE: 0x812f,
      UNPACK_ALIGNMENT: 0x0cf5,
      TEXTURE0: 0x84c0, TEXTURE1: 0x84c1, RG: 0x8227, RG32F: 0x8230, RGBA: 0x1908, RGBA32F: 0x8814,
      FLOAT: 0x1406, UNSIGNED_SHORT: 0x1403, TRIANGLES: 0x0004,
      DEPTH_TEST: 0x0b71, BLEND: 0x0be2, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303,
      CULL_FACE: 0x0b44, FRONT: 0x0404, BACK: 0x0405,
      isContextLost: () => false,
      createShader: () => ({}),
      shaderSource() {},
      compileShader() {},
      getShaderParameter: () => true,
      getShaderInfoLog: () => '',
      deleteShader() {},
      createProgram: () => ({}),
      attachShader() {},
      linkProgram() {},
      getProgramParameter: () => true,
      getProgramInfoLog: () => '',
      deleteProgram() {},
      getUniformLocation: () => ({}),
      useProgram() {},
      createVertexArray: () => ({}),
      bindVertexArray() {},
      deleteVertexArray() {},
      createBuffer: () => ({}),
      bindBuffer() {},
      bufferData() {},
      deleteBuffer() {},
      enableVertexAttribArray() {},
      vertexAttribPointer() {},
      createTexture: () => {
        const t = { id: createdTextures.length };
        createdTextures.push(t);
        return t;
      },
      activeTexture(unit: number) { activeUnit = unit; },
      bindTexture(_target: number, tex: unknown) { boundByUnit.set(activeUnit, tex); },
      texParameteri(_target: number, pname: number, param: number) {
        texParams.push({ tex: boundByUnit.get(activeUnit), pname, param });
      },
      pixelStorei(pname: number, param: number) { pixelStoreCalls.push({ pname, param }); },
      deleteTexture() {},
      texImage2D() {},
      texSubImage2D() {},
      uniform1i() {},
      uniform1f() {},
      uniform3f() {},
      uniformMatrix4fv() {},
      enable() {},
      disable() {},
      depthMask() {},
      blendFunc() {},
      cullFace() {},
      drawElementsInstanced() {
        drawBindings.push({ unit0: boundByUnit.get(0x84c0), unit1: boundByUnit.get(0x84c1) });
      },
    } as unknown as WebGL2RenderingContext;

    const pass = new GlassManifoldPass(gl);
    const [tableTex, atlasTex] = createdTextures;
    expect(createdTextures).toHaveLength(2);
    // Both textures configure CLAMP_TO_EDGE wrap and NEAREST filters, and init unbinds TEXTURE_2D
    for (const tex of [tableTex, atlasTex]) {
      const forTex = texParams.filter(p => p.tex === tex);
      expect(forTex).toContainEqual({ tex, pname: gl.TEXTURE_WRAP_S, param: gl.CLAMP_TO_EDGE });
      expect(forTex).toContainEqual({ tex, pname: gl.TEXTURE_WRAP_T, param: gl.CLAMP_TO_EDGE });
      expect(forTex).toContainEqual({ tex, pname: gl.TEXTURE_MIN_FILTER, param: gl.NEAREST });
      expect(forTex).toContainEqual({ tex, pname: gl.TEXTURE_MAG_FILTER, param: gl.NEAREST });
    }
    expect(activeUnit).toBe(gl.TEXTURE0);
    expect(boundByUnit.get(gl.TEXTURE0)).toBeNull();
    expect(pixelStoreCalls).toEqual([{ pname: gl.UNPACK_ALIGNMENT, param: 1 }]);

    // uploadValueAtlas forces TEXTURE0, UNPACK_ALIGNMENT=1, and unbinds afterward
    activeUnit = gl.TEXTURE1;
    pixelStoreCalls.length = 0;
    pass.uploadValueAtlas({ width: 2, height: 2, data: new Float32Array(8) });
    expect(activeUnit).toBe(gl.TEXTURE0);
    expect(boundByUnit.get(gl.TEXTURE0)).toBeNull();
    expect(pixelStoreCalls).toEqual([{ pname: gl.UNPACK_ALIGNMENT, param: 1 }]);

    // draw sorts with UNPACK_ALIGNMENT=1, binds atlas@TEXTURE0 + table@TEXTURE1 during draw, and unbinds after
    const bounds = { min: [-2, -2, -2] as Vec3, max: [2, 2, 2] as Vec3 };
    const metrics = makeViewportMetrics(0, 0, 800, 600, 1, 0, 0);
    const cam = buildCameraSnapshot(fitPerspectiveToBounds(bounds, -25, 20, 800, 600), bounds, metrics);
    pass.upload([{ kind: 'sphere', center: [0, 0, 0], radius: 0.5, tint: GLASS.ice, signal: 0.7 }]);
    pixelStoreCalls.length = 0;
    pass.draw(cam);
    expect(pixelStoreCalls).toEqual([{ pname: gl.UNPACK_ALIGNMENT, param: 1 }]);
    expect(drawBindings.length).toBeGreaterThan(0);
    for (const b of drawBindings) {
      expect(b.unit0).toBe(atlasTex);
      expect(b.unit1).toBe(tableTex);
    }
    expect(activeUnit).toBe(gl.TEXTURE0);
    expect(boundByUnit.get(gl.TEXTURE0)).toBeNull();
    expect(boundByUnit.get(gl.TEXTURE1)).toBeNull();

    pass.dispose();
  });

  it('reuses a pre-allocated Float32Array(48) in StudioFloorPass.draw without per-frame contact allocations', () => {
    const uploadedContacts: Array<{ buf: Float32Array; snapshot: number[] }> = [];
    const uniformCounts: number[] = [];
    const countLoc = { name: 'count' };
    const contactsLoc = { name: 'patches[0]' };
    const gl = {
      VERTEX_SHADER: 0x8b31, FRAGMENT_SHADER: 0x8b30, COMPILE_STATUS: 0x8b81, LINK_STATUS: 0x8b82,
      CULL_FACE: 0x0b44, DEPTH_TEST: 0x0b71, BLEND: 0x0be2, SRC_ALPHA: 0x0302, ONE_MINUS_SRC_ALPHA: 0x0303,
      TRIANGLE_STRIP: 0x0005,
      isContextLost: () => false,
      createShader: () => ({}),
      shaderSource() {},
      compileShader() {},
      getShaderParameter: () => true,
      getShaderInfoLog: () => '',
      deleteShader() {},
      createProgram: () => ({}),
      attachShader() {},
      linkProgram() {},
      getProgramParameter: () => true,
      getProgramInfoLog: () => '',
      deleteProgram() {},
      getUniformLocation: (_p: unknown, name: string) =>
        name === 'count' ? countLoc : name === 'patches[0]' ? contactsLoc : {},
      useProgram() {},
      uniformMatrix4fv() {},
      uniform1f() {},
      uniform1i(loc: unknown, val: number) { if (loc === countLoc) uniformCounts.push(val); },
      uniform4fv(loc: unknown, data: Float32Array) {
        if (loc === contactsLoc) uploadedContacts.push({ buf: data, snapshot: Array.from(data) });
      },
      bindVertexArray() {},
      disable() {},
      enable() {},
      depthMask() {},
      blendFunc() {},
      drawArrays() {},
    } as unknown as WebGL2RenderingContext;

    const pass = new StudioFloorPass(gl);
    const bounds = { min: [-2, -2, -2] as Vec3, max: [2, 2, 2] as Vec3 };
    const metrics = makeViewportMetrics(0, 0, 800, 600, 1, 0, 0);
    const cam = buildCameraSnapshot(fitPerspectiveToBounds(bounds, -25, 20, 800, 600), bounds, metrics);

    pass.draw(cam, { y: -1, contacts: [[1, 2, 3, 4], [5, 6, 7, 8]] });
    pass.draw(cam, { y: -1, contacts: [[9, 10, 11, 12]] });
    const fifteen = Array.from({ length: 15 }, (_, i) => [i, i + 0.25, i + 0.5, i + 0.75] as const);
    pass.draw(cam, { y: -1, contacts: fifteen });
    pass.draw(cam, { y: -1, contacts: [] });

    expect(uniformCounts).toEqual([2, 1, 12, 0]);
    expect(uploadedContacts).toHaveLength(3);
    // Exact same Float32Array(48) instance reused across every draw
    expect(uploadedContacts[0].buf).toBeInstanceOf(Float32Array);
    expect(uploadedContacts[0].buf).toHaveLength(48);
    expect(uploadedContacts[1].buf).toBe(uploadedContacts[0].buf);
    expect(uploadedContacts[2].buf).toBe(uploadedContacts[0].buf);
    // First draw packs 2 contacts, second overwrites + clears slot 1, third clamps at 12 contacts
    expect(uploadedContacts[0].snapshot.slice(0, 8)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(uploadedContacts[1].snapshot.slice(0, 8)).toEqual([9, 10, 11, 12, 0, 0, 0, 0]);
    expect(uploadedContacts[2].snapshot.slice(44, 48)).toEqual([11, 11.25, 11.5, 11.75]);

    pass.dispose();
  });
});

import { readdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { cross3, dot3, sub3 } from '../src/render/camera';
import {
  arcPoints, GLASS, GLASS_STRIDE, icosphereMesh, manifoldInstances, ringMesh, sectorMesh,
  slabInstance, slabMesh, type GlassMesh,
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

  it('limits the glass renderer and spring camera to their respective app entry points', () => {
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
    expect(controllers).toEqual(new Set(['tt209m', 'uni', 'twotower', 'diffusion']));
  });

  it('keeps both glass modules out of Nano’s transitive source graph', () => {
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
    expect([...visited].filter(p => /glass(Camera|Passes)\.ts$/.test(p))).toEqual([]);
  });
});

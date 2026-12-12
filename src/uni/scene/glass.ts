import { add3, computeCameraBasis, dot3, scale3, type CameraPose, type ViewportMetrics } from '../../render/camera';
import type { GlassManifold, GlassSlab } from '../../render/glassPasses';
import type { Vec3 } from '../../render/primitives';
import { UniSolidBufferBuilder } from './provenance';

type Solid = Parameters<UniSolidBufferBuilder['push']>[0];

/** The headless scene exposes the same bounds, layer IDs and selection bits as
 * the picking/inspection tools. Only the optical instances go to the GPU. */
export class UniGlassBuilder {
  private readonly bounds = new UniSolidBufferBuilder();
  readonly slabs: GlassSlab[] = [];
  readonly manifolds: GlassManifold[] = [];

  slab(box: Omit<Solid, 'phase'>, material: Pick<GlassSlab, 'signal' | 'tint' | 'opacity' | 'frost'>): void {
    this.bounds.push({ ...box, phase: material.signal });
    this.slabs.push({
      center: [box.cx, box.cy, box.cz],
      extent: [box.ex, box.ey, box.ez],
      ...material,
    });
  }

  node(center: Vec3, radius: number, tint: Vec3, signal: number, opacity: number,
    meta: Pick<Solid, 'cellFamily' | 'fp8' | 'highlight'>): void {
    const [cx, cy, cz] = center;
    const size = radius * 2;
    this.bounds.push({ cx, cy, cz, ex: size, ey: size, ez: size, ...meta, phase: signal });
    this.manifolds.push({ kind: 'sphere', center, radius, glow: true, tint, signal, opacity, frost: 0.12 });
  }

  pack() { return this.bounds.pack(); }
}

/**
 * The cloud and the atlas occupy opposite corners of the stage. A single
 * bounding box also frames two empty corners, especially after a quarter turn
 * on phones. Instead, fit four frustum planes to the sphere and the flat slabs.
 */
export function fitBallTree(
  cloud: { readonly center: Vec3; readonly radius: number },
  slabs: readonly GlassSlab[], metrics: ViewportMetrics,
  azimuthDeg: number, elevationDeg: number, tour: boolean,
): CameraPose {
  const { right, up, eyeDir } = computeCameraBasis(azimuthDeg, elevationDeg);
  const fovDeg = 26;
  const halfY = Math.tan(fovDeg * Math.PI / 360);
  const halfX = halfY * metrics.innerWidth / metrics.innerHeight;
  const margin = (pixels: number) => Math.min(0.4, pixels / metrics.innerHeight);
  const top = halfY * (1 - 2 * margin(tour ? 135 : 93));
  const bottom = halfY * (1 - 2 * margin(64));

  // Largest dot product in the given plane's normal direction.
  function support(n: Vec3) {
    let limit = dot3(cloud.center, n) + cloud.radius * Math.hypot(...n);
    for (const { center, extent } of slabs) {
      const offset = Math.abs(n[0]) * extent[0] + Math.abs(n[1]) * extent[1] + Math.abs(n[2]) * extent[2];
      limit = Math.max(limit, dot3(center, n) + offset * 0.5);
    }
    return limit;
  }

  const x = halfX * 0.90;
  const r = support(add3(right, scale3(eyeDir, x)));
  const l = support(add3(scale3(right, -1), scale3(eyeDir, x)));
  const t = support(add3(up, scale3(eyeDir, top)));
  const b = support(add3(scale3(up, -1), scale3(eyeDir, bottom)));
  const eyeDepth = Math.max((r + l) / (2 * x), (t + b) / (top + bottom));
  const midDepth = (support(eyeDir) - support(scale3(eyeDir, -1))) * 0.5;
  const centerX = (r - l) * 0.5;
  const centerY = (t - b + eyeDepth * (bottom - top)) * 0.5;
  return {
    target: add3(add3(scale3(right, centerX), scale3(up, centerY)), scale3(eyeDir, midDepth)),
    distance: eyeDepth - midDepth, azimuthDeg, elevationDeg, fovDeg,
  };
}

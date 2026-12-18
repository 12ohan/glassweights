/** Light-studio glass. Geometry and instance construction are also usable headlessly. */
import { add3, cross3, dot3, normalize3, scale3, sub3, type CameraSnapshot } from './camera';
import { PassResources } from './device';
import type { Vec3 } from './primitives';
import type { Rg32fValueAtlas, TexRect } from '../scene/atlasPacker';

export const GLASS = {
  sapphire: [0.085, 0.32, 0.76], ice: [0.15, 0.59, 0.88],
  cyan: [0, 0.61, 0.68], teal: [0, 0.49, 0.45],
  amber: [0.98, 0.49, 0.065], coral: [0.91, 0.235, 0.14],
  slate: [0.23, 0.36, 0.54], violet: [0.39, 0.29, 0.77],
} as const;

interface Material {
  readonly tint: Vec3;
  /** Normalized measurement. Controls absorption, saturation and internal light. */
  readonly signal: number;
  readonly opacity?: number;
  readonly frost?: number;
  readonly radial?: number;
}
export interface GlassSlab extends Material {
  readonly center: Vec3;
  readonly extent: Vec3;
  /** Local X and Y. Z is their right-handed cross product. */
  readonly axes?: readonly [Vec3, Vec3];
  /** Optional actual RG32F tensor on the two local XZ faces. */
  readonly texRect?: TexRect;
  readonly valueScale?: number;
  /** Soften unresolved rims in dense stacks, restoring the bevel on zoom. */
  readonly softenSmallFaces?: boolean;
  /** Same progressive frontier as SheetsPass. Omit to show the entire matrix. */
  readonly reveal?: readonly [mode: number, col: number, row: number, pulse: number];
}

export interface GlassTube extends Material {
  readonly kind: 'tube';
  readonly points: readonly Vec3[];
  readonly radius: number;
  readonly arrow?: boolean;
  readonly flow?: boolean;
  readonly closed?: boolean;
}

export type GlassManifold = GlassTube | (Material & (
  | { kind: 'sphere'; center: Vec3; radius: number; glow?: boolean }
  | { kind: 'frustum'; start: Vec3; end: Vec3; radius: number; endRadius: number }
  | { kind: 'sector'; apex: Vec3; rim: readonly Vec3[]; thickness: number }
));

export interface StudioFloor {
  readonly y: number;
  /** x, z, width, depth of contact patches, in world units. */
  readonly contacts: readonly (readonly [number, number, number, number])[];
  readonly radius?: number;
  readonly spacing?: number;
}

export interface GlassMesh {
  /** Interleaved position and unit normal. Counterclockwise exterior. */
  vertices: Float32Array;
  indices: Uint16Array;
}

const X: Vec3 = [1, 0, 0], Y: Vec3 = [0, 1, 0], Z: Vec3 = [0, 0, 1];

export function slabMesh(): GlassMesh {
  const vertices: number[] = [], indices: number[] = [];
  for (const [n, u] of [[X, Y], [Y, Z], [Z, X]]) {
    for (const sign of [-1, 1]) {
      const normal = scale3(n, sign), v = cross3(normal, u);
      const i = vertices.length / 6;
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        vertices.push(...scale3(add3(normal, add3(scale3(u, a), scale3(v, b))), 0.5), ...normal);
      }
      indices.push(i, i + 1, i + 2, i, i + 2, i + 3);
    }
  }
  return { vertices: Float32Array.from(vertices), indices: Uint16Array.from(indices) };
}

export function icosphereMesh(level = 3): GlassMesh {
  if (!Number.isInteger(level) || level < 0 || level > 6) throw new RangeError('Invalid sphere subdivision');
  const g = (1 + Math.sqrt(5)) / 2;
  const points: Vec3[] = [
    [-1,g,0], [1,g,0], [-1,-g,0], [1,-g,0], [0,-1,g], [0,1,g],
    [0,-1,-g], [0,1,-g], [g,0,-1], [g,0,1], [-g,0,-1], [-g,0,1],
  ];
  let faces = [
    [0,11,5],[0,5,1],[0,1,7],[0,7,10],[0,10,11],
    [1,5,9],[5,11,4],[11,10,2],[10,7,6],[7,1,8],
    [3,9,4],[3,4,2],[3,2,6],[3,6,8],[3,8,9],
    [4,9,5],[2,4,11],[6,2,10],[8,6,7],[9,8,1],
  ];
  for (let i = 0; i < points.length; i++) points[i] = normalize3(points[i]);
  for (let i = 0; i < level; i++) {
    const edges = new Map<number, number>();
    const midpoint = (a: number, b: number): number => {
      const key = Math.min(a, b) * 65536 + Math.max(a, b);
      const cached = edges.get(key);
      if (cached !== undefined) return cached;
      const id = points.push(normalize3(add3(points[a], points[b]))) - 1;
      edges.set(key, id);
      return id;
    };
    faces = faces.flatMap(([a, b, c]) => {
      const ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
      return [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]];
    });
  }
  return {
    vertices: Float32Array.from(points.flatMap(p => [...p, ...p])),
    indices: Uint16Array.from(faces.flat()),
  };
}

/** Unit rings at y=0 and y=1. Instance frames give each ring its own orientation and radius. */
export function ringMesh(sides: number, caps: boolean): GlassMesh {
  const vertices: number[] = [], indices: number[] = [];
  for (let i = 0; i < sides; i++) {
    const a = 2 * Math.PI * i / sides;
    const x = Math.cos(a), z = Math.sin(a);
    for (const y of [0, 1]) vertices.push(x, y, z, x, 0, z);
    const j = i * 2, k = (i + 1) % sides * 2;
    indices.push(j, j + 1, k, k, j + 1, k + 1);
  }
  if (caps) {
    for (const y of [0, 1]) {
      const c = vertices.length / 6;
      vertices.push(0, y, 0, 0, 2 * y - 1, 0);
      for (let i = 0; i < sides; i++) {
        vertices.push(vertices[12 * i], y, vertices[12 * i + 2], 0, 2 * y - 1, 0);
        const j = c + 1 + i, k = c + 1 + (i + 1) % sides;
        indices.push(c, y ? k : j, y ? j : k);
      }
    }
  }
  return { vertices: Float32Array.from(vertices), indices: Uint16Array.from(indices) };
}

export function arcPoints(a: Vec3, control: Vec3, b: Vec3, steps = 36): Vec3[] {
  return Array.from({ length: steps + 1 }, (_, i) => {
    const t = i / steps;
    return add3(add3(scale3(a, (1 - t) ** 2), scale3(b, t * t)), scale3(control, 2 * t * (1 - t)));
  });
}

// A rank-two cone is a planar sector, not a solid of revolution. Extrude
// each sample interval normal to its plane. Only the outer two cuts get caps.
export function sectorMesh(): GlassMesh {
  const vertices: number[] = [], indices: number[] = [];
  const face = (normal: Vec3, ...corners: Vec3[]) => {
    const start = vertices.length / 6;
    for (const v of corners) vertices.push(...v, ...normal);
    indices.push(start, start + 1, start + 2);
    if (corners.length === 4) indices.push(start, start + 2, start + 3);
  };
  const a: Vec3 = [0, 0, 0.5], b: Vec3 = [1, 0, 0.5], c: Vec3 = [0, 1, 0.5];
  const d = sub3(a, Z), e = sub3(b, Z), f = sub3(c, Z);
  face(Z, a, b, c);
  face([0, 0, -1], d, f, e);
  face([1, 1, 0], e, f, c, b);
  face([0, -1, 0], d, e, b, a);
  face([-1, 0, 0], f, d, a, c);
  return { vertices: Float32Array.from(vertices), indices: Uint16Array.from(indices) };
}

type Shape = 'box' | 'ball' | 'cone' | 'span' | 'sector' | 'shell' | 'bead';
export const GLASS_STRIDE = 32;
interface Instance {
  kind: Shape;
  center: Vec3;
  data: number[];
}

function instance(kind: Shape, m: Material, origin: Vec3, x: Vec3, y: Vec3, z: Vec3,
  endX = x, endZ = z, t0 = -1, t1 = -1, slab?: GlassSlab): Instance {
  const center = kind === 'span' || kind === 'cone' ? add3(origin, scale3(y, 0.5)) : origin;
  return { kind, center, data: [
    ...origin, ...x, ...y, ...z,
    // Boxes reuse the tube end frame for the stepper, keeping the eight-texel stride.
    ...(slab ? [...(slab.reveal ?? [0, 0, 0, 0]), 0, 0] : [...endX, ...endZ]),
    ...m.tint, Math.max(0, Math.min(1, m.signal)),
    m.opacity ?? 0.58, m.frost ?? 0.22, slab?.softenSmallFaces ? -1 : m.radial ?? 0, slab?.valueScale ?? 1,
    ...slab?.texRect ?? [0, 0, 0, 0], t0, t1,
  ] };
}

export function slabInstance(s: GlassSlab): Instance {
  const [u, v] = s.axes ?? [X, Y];
  const x = normalize3(u), z = normalize3(cross3(x, v)), y = cross3(z, x);
  return instance('box', s, s.center, scale3(x, s.extent[0]), scale3(y, s.extent[1]),
    scale3(z, s.extent[2]), undefined, undefined, -1, -1, s);
}

function lateral(tangent: Vec3): Vec3 {
  return normalize3(cross3(tangent, Math.abs(tangent[2]) < 0.9 ? Z : X));
}

export function manifoldInstances(m: GlassManifold): Instance[] {
  if (m.kind === 'sector') {
    const facets: Instance[] = [];
    for (let i = 1; i < m.rim.length; i++) {
      const x = sub3(m.rim[i - 1], m.apex), y = sub3(m.rim[i], m.apex);
      const normal = cross3(x, y);
      if (Math.hypot(...normal) < 1e-10) continue;
      const z = scale3(normalize3(normal), m.thickness);
      const part = instance('sector', m, m.apex, x, y, z, [0, 0, 0]);
      part.center = add3(m.apex, scale3(add3(x, y), 1 / 3));
      facets.push(part);
    }
    if (facets.length) {
      facets[0].data[12] = 1;
      facets[facets.length - 1].data[13] = 1;
    }
    return facets;
  }
  const r = m.radius;
  if (r <= 0 && (m.kind !== 'frustum' || m.endRadius <= 0)) return [];
  if (m.kind === 'sphere') {
    // Signed radial mode: a clear shell (>0), a solid bead (0), or an emissive core (<0).
    const material = m.glow ? { ...m, radial: -1 } : m;
    return [instance(m.glow ? 'bead' : m.radial ? 'shell' : 'ball', material, m.center,
      scale3(X, r), scale3(Y, r), scale3(Z, r))];
  }
  if (m.kind === 'frustum') {
    const y = sub3(m.end, m.start);
    if (dot3(y, y) < 1e-12) return [];
    const axis = normalize3(y), x = lateral(axis), z = cross3(x, axis);
    return [instance('cone', m, m.start, scale3(x, r), y, scale3(z, r),
      scale3(x, m.endRadius), scale3(z, m.endRadius))];
  }
  const points = m.points.filter((p, i, all) => !i || Math.hypot(...sub3(p, all[i - 1])) > 1e-6);
  if (points.length < 2) return [];
  if (m.closed && Math.hypot(...sub3(points[0], points.at(-1)!)) > 1e-6) points.push(points[0]);
  const last = points.length - 1;
  const distances = [0];
  for (let i = 1; i <= last; i++) {
    distances.push(distances[i - 1] + Math.hypot(...sub3(points[i], points[i - 1])));
  }
  // Transport a radial frame down the path. Adjacent spans share identical
  // rings and normals, including at the seam of a closed trajectory.
  let previous: Vec3 | undefined;
  const rings = points.map((p, i) => {
    const a = points[i - 1] ?? (m.closed ? points[last - 1] : p);
    const b = points[i + 1] ?? (m.closed ? points[1] : p);
    const tangent = normalize3(sub3(b, a));
    const x: Vec3 = previous && Math.abs(dot3(previous, tangent)) < 0.9999
      ? normalize3(sub3(previous, scale3(tangent, dot3(previous, tangent)))) : lateral(tangent);
    previous = x;
    return { x: scale3(x, r), z: scale3(cross3(x, tangent), r) };
  });
  if (m.closed) rings[last] = rings[0];
  const result: Instance[] = [];
  for (let i = 0; i < last; i++) {
    const a = rings[i], b = rings[i + 1];
    result.push(instance('span', m, points[i], a.x, sub3(points[i + 1], points[i]), a.z, b.x, b.z,
      m.flow ? distances[i] / distances[last] : -1, m.flow ? distances[i + 1] / distances[last] : -1));
  }
  if (!m.closed) {
    const end = points[last];
    result.push(...manifoldInstances({ ...m, kind: 'sphere', center: points[0] }));
    if (m.arrow) {
      const direction = normalize3(sub3(end, points[last - 1]));
      result.push(...manifoldInstances({ ...m, kind: 'frustum', start: sub3(end, scale3(direction, 4 * r)),
        end: add3(end, scale3(direction, 2 * r)), radius: 2.65 * r, endRadius: 0 }));
    } else result.push(...manifoldInstances({ ...m, kind: 'sphere', center: end }));
  }
  return result;
}

const vertex = `#version 300 es
precision highp float;
layout(location=0) in vec3 p;
layout(location=1) in vec3 normal;
uniform mat4 vp;
uniform highp sampler2D instances;
uniform int first, kind;
uniform bool inside;
out vec3 world, n, local;
out float travel;
flat out vec4 ink, optics, rect, reveal;
flat out mat3 toLocal;
vec4 attr(int i) { return texelFetch(instances, ivec2(i, first + gl_InstanceID), 0); }
void main(){
  vec4 a=attr(0), b=attr(1), c=attr(2), d=attr(3), e=attr(4), f=attr(5), g=attr(6), h=attr(7);
  vec3 x=vec3(a.w,b.xy), y=vec3(b.zw,c.x), z=c.yzw;
  ink=vec4(e.zw,f.xy);
  optics=vec4(f.zw,g.xy);
  rect=vec4(g.zw,h.xy);
  reveal=d;
  local=p;
  travel=mix(h.z,h.w,p.y);
  n=normal;
  toLocal=mat3(1.);
  if(kind==4){
    world=a.xyz+mat3(x,y,z)*p;
    if((normal.y<0. && d.x==0.) || (normal.x<0. && d.y==0.)) world=a.xyz;
    n=normalize(mat3(cross(y,z),cross(z,x),cross(x,y))*normal);
  } else if(kind<=1){
    toLocal=transpose(mat3(x/dot(x,x),y/dot(y,y),z/dot(z,z)));
    // Reuse the inside pass for a soft halo. The pickable front sphere stays at its true radius.
    if(kind==1 && optics.z<0. && inside) local*=2.45;
    world=a.xyz+mat3(x,y,z)*local;
    n=mat3(normalize(x),normalize(y),normalize(z))*normal;
  } else {
    vec3 x1=d.xyz, z1=vec3(d.w,e.xy);
    vec3 u=mix(x,x1,p.y), v=mix(z,z1,p.y);
    world=a.xyz+u*p.x+y*p.y+v*p.z;
    if(normal.y!=0.) n=normalize(y)*normal.y;
    else if(kind==2){
      vec3 radial=normalize(x+x1)*p.x+normalize(z+z1)*p.z;
      n=normalize(radial+normalize(y)*(length(x)-length(x1))/length(y));
    } else n=normalize(u*p.x+v*p.z);
  }
  gl_Position=vp*vec4(world,1.);
}`;

const fragment = `#version 300 es
precision highp float;
uniform vec3 eye;
uniform float distanceToTarget, pulse, dpr;
uniform highp int kind;
uniform highp sampler2D atlas;
in vec3 world, n, local;
in float travel;
flat in vec4 ink, optics, rect, reveal;
flat in mat3 toLocal;
out vec4 color;
void main(){
  vec3 V=normalize(eye-world);
  vec3 N=normalize(n)*(gl_FrontFacing?1.:-1.);
  float facing=clamp(dot(N,V),0.,1.);
  float fresnel=.04+.96*pow(1.-facing,3.);
  float depth=clamp((length(eye-world)/distanceToTarget-.72)*1.8,0.,1.);
  float signal=ink.a;
  vec3 tint=ink.rgb;
  float edge=0., glint=0., grid=0., path=0., heat=0., caustic=0.;
  float slope=0., hatch=0., frontier=0., detail=1.;
  bool masked=false, pending=false;
  if(kind==0){
    // Screen-space bevel. The constant face coordinate is excluded from the distance field.
    vec3 fw=fwidth(local);
    vec3 px=(.5-abs(local))/max(fw,vec3(.000001))/dpr+step(fw,vec3(.000001))*100.;
    float border=min(px.x,min(px.y,px.z));
    edge=1.-smoothstep(.14,1.07,border);
    glint=1.-smoothstep(.08,.82,abs(border-1.33));
    if(optics.z<0.){
      // The narrowest projected side in CSS pixels. At overview scale, a
      // full-width bevel would turn the whole subcomponent into a dark line.
      float width=1./(dpr*max(max(fw.x,fw.y),fw.z));
      detail=smoothstep(.5,6.,width);
      edge*=mix(.20,1.,detail);
      glint*=detail;
    }
    // Air to borosilicate. Trace to the exit plane of the oriented box.
    vec3 D=toLocal*refract(-V,N,.68);
    vec3 t=(.5-sign(D)*local)/max(abs(D),vec3(.00001));
    float thickness=min(t.x,min(t.y,t.z));
    path=1.-exp(-thickness*(.85+signal*.74));
    vec3 exitP=local+D*thickness;
    vec3 wall=max(.5-abs(exitP),0.);
    float lip=max(min(wall.x,wall.y),min(max(wall.x,wall.y),wall.z));
    caustic=exp(-lip*28.);
    slope=dot(local,vec3(.31,.73,-.25));
    if(rect.z>0. && fw.y<.000001){
      vec2 size=vec2(textureSize(atlas,0));
      vec2 span=floor(rect.zw*size+.5);
      vec2 cell=clamp(local.xz+.5,0.,.999999)*span;
      vec2 df=min(fract(cell),1.-fract(cell))/max(fwidth(cell),vec2(.00001));
      grid=1.-smoothstep(.05,.68,min(df.x,df.y)/dpr);
      vec2 index=floor(cell);
      vec2 sampleRG=texelFetch(atlas,ivec2(floor(rect.xy*size+.5)+index),0).rg;
      float value=sampleRG.r*optics.w;
      masked=sampleRG.g>.5;
      // SHEET_REVEAL_ROW_MAJOR (1), COL_MAJOR (2), UNCOMPUTED (3).
      vec2 delta=index-floor(reveal.yz+.5);
      if(reveal.x==1.) delta=delta.yx;
      pending=reveal.x==3. || (reveal.x>0. && (delta.x>0. || (delta.x==0. && delta.y>0.)));
      if(reveal.x>0. && all(equal(delta,vec2(0.)))) frontier=.35+.55*reveal.w;
      float stripe=fract((gl_FragCoord.x+gl_FragCoord.y)/(7.*dpr));
      hatch=1.-smoothstep(.02,.20,abs(stripe-.5));
      heat=1.;
      signal=pending || masked ? 0. : clamp(abs(value),0.,1.);
      // Retain contrast even when the measured range is small.
      if(!pending && !masked && value<0.) tint=vec3(.96,.35,.13);
    }
  }
  vec3 L=normalize(vec3(-.54,.83,.37));
  float key=max(dot(N,L),0.);
  float spec=pow(max(dot(N,normalize(L+V)),0.),mix(105.,15.,optics.y));
  vec3 R=reflect(-V,N);
  float softbox=exp(-pow(abs(dot(R,normalize(vec3(.78,.29,.54))))*6.,2.));
  float rim=pow(max(dot(R,normalize(vec3(.64,.42,-.65))),0.),32.);
  float interior=max(optics.z,0.)*facing*facing;
  float beam=travel<0.?0.:1.-smoothstep(.015,.11,abs(pulse-travel));
  float reflection=dot(R,normalize(vec3(.89,.36,.20)));
  float window=1.-smoothstep(.018,.065,abs(reflection-.20));
  float streak=1.-smoothstep(.001,.013,abs(reflection-.24));
  float absorb=clamp(path*.70+.31*signal,0.,1.);
  vec3 base=mix(tint*1.16,tint*.68,absorb);
  base+=vec3(.018,.028,.035);
  base=mix(base,vec3(.89,.965,1.),clamp(key*.36+optics.y*.12+softbox*.08+slope*.18,0.,.8));
  base=mix(base,tint*.44,.54*fresnel);
  base=mix(base,vec3(.81,.97,1.),clamp(.58*interior+.28*rim+.37*caustic,0.,1.));
  float alpha=optics.x*(.28+.34*signal+.54*path)+fresnel*.25+spec*.2+interior*.16;
  if(heat>0.){
    base=mix(mix(vec3(.80,.9,.98),tint,.22),tint*.58,pow(signal,.72));
    alpha=optics.x*(.52+.48*signal)+.15*fresnel;
    if(pending){
      base=vec3(.75,.82,.91);
      alpha=.25;
    } else if(masked){
      base=mix(vec3(.79,.84,.90),vec3(.44,.52,.64),hatch);
      alpha=.63;
    } else {
      base=mix(base,vec3(1.,.69,.19),frontier);
      alpha=max(alpha,frontier);
    }
  }
  if(kind>0){
    base=mix(tint*.53,tint*1.1,facing);
    base=mix(base,vec3(.86,.99,1.),clamp(.46*interior+.17*softbox+.15*key,0.,.9));
    alpha=optics.x*(.64+.36*signal)+fresnel*.34+interior*.15;
  }
  if(kind==1 && optics.z<0.){
    if(!gl_FrontFacing){
      float r=length(cross(local,V));
      float aura=exp(-1.65*max(0.,r-1.))*(1.-smoothstep(1.65,2.4,r));
      color=vec4(tint,.45*signal*optics.x*aura);
      return;
    }
    float core=pow(facing,6.)*signal;
    base=mix(tint*.35,tint*1.24,smoothstep(.08,.92,facing));
    base=mix(base,vec3(1.),.66*core+.25*key*key);
    alpha=optics.x*(.82+.18*signal)+.18*fresnel;
  }
  if(kind==1 && optics.z>0.){
    // The chord length through a sphere is 2r cos(theta). Attenuate
    // along that chord and reflect two rectangular studio lights at the rim.
    float chord=1.-exp(-2.*facing*optics.z);
    float shoulder=pow(1.-facing,1.55);
    // Reflect a pair of long strip lights. Their apparent width narrows
    // at grazing angles, with a sharper inner line on the clear glass.
    float pane=dot(R,normalize(vec3(-.69,.60,-.40)));
    float strip=1.-smoothstep(.006,.038,abs(pane-.885));
    float upper=smoothstep(.25,.65,N.y);
    float box=smoothstep(.86,.96,pane)*upper;
    float highlight=upper*(.6*strip+.47*box);
    float hoop=1.-smoothstep(.008,.105,abs(facing-.36));
    float ring=hoop*(.24+.79*max(0.,dot(N,normalize(vec3(-.52,.85,.02)))));
    float foot=pow(max(-N.y,0.),4.)*chord;
    base=mix(tint*.87,tint*1.12+.06,chord);
    base=mix(base,vec3(.66,.96,1.),.31*interior+.43*foot);
    base=mix(base,tint*.46,shoulder);
    glint=highlight+.93*ring+.8*foot+.53*rim;
    alpha=optics.x*(.33+.26*signal+.22*chord)+.57*shoulder+.58*highlight+.39*foot+.2*ring;
    window=0.;
    streak=0.;
    edge=smoothstep(.61,.99,shoulder);
  }
  if(kind==4){
    base=mix(base,tint*.74,.25+.45*local.y);
    alpha*=.6+.4*(local.x+local.y);
  }
  float light=.84*spec+.76*glint+.91*beam+.37*grid;
  light+=kind==0 ? (.19*window+.36*streak)*(1.-heat) : .15*rim;
  base=mix(base,vec3(1.),clamp(light,0.,.97));
  base=mix(base,tint*.34+vec3(.012,.042,.091),edge*(.93-.22*depth));
  alpha=mix(alpha,.94,edge*.84)+glint*.18+beam*.15+window*.09+streak*.14;
  alpha*=mix(.47,1.,detail);
  if(!gl_FrontFacing) alpha*=kind==0?.29:.36;
  color=vec4(mix(base,vec3(.87,.92,.99),.085*depth),clamp(alpha,0.,.98));
}`;
function createMesh(resources: PassResources, mesh: GlassMesh) {
  const { gl } = resources;
  const vao = resources.vao(), vbo = resources.buffer(), ebo = resources.buffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.vertices, gl.STATIC_DRAW);
  for (const i of [0, 1]) {
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 24, 12 * i);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ebo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  return { vao, count: mesh.indices.length };
}

function texture(resources: PassResources): WebGLTexture {
  const { gl } = resources;
  const tex = resources.texture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.bindTexture(gl.TEXTURE_2D, null);
  return tex;
}

const shapes: Shape[] = ['box', 'ball', 'cone', 'span', 'sector', 'shell', 'bead'];

/** Replace glass and floor passes on restore; old generations become inert.
 * One global depth order across mesh types. The instancing table is eight
 * RGBA32F texels per instance. Only a camera rotation or new geometry reorders it. */
export class GlassManifoldPass {
  private readonly resources: PassResources;
  private readonly shader;
  private readonly mesh;
  private readonly atlas;
  private readonly table;
  private readonly u;
  private items: Instance[] = [];
  private order?: Vec3;
  private packed = new Float32Array(0);
  private tableRows = 0;
  private batches: { shape: number; first: number; size: number; surface: 'back' | 'front' | 'both' }[] = [];
  drawCallsLastFrame = 0;

  constructor(protected readonly gl: WebGL2RenderingContext) {
    const resources = this.resources = new PassResources(gl);
    try {
      this.shader = resources.program(vertex, fragment);
      const loc = (name: string) => gl.getUniformLocation(this.shader, name);
      this.u = { vp: loc('vp'), eye: loc('eye'), distance: loc('distanceToTarget'), dpr: loc('dpr'),
        pulse: loc('pulse'), kind: loc('kind'), first: loc('first'), atlas: loc('atlas'), table: loc('instances'),
        inside: loc('inside') };
      this.mesh = [
        slabMesh(), icosphereMesh(), ringMesh(64, true), ringMesh(12, false), sectorMesh(),
        icosphereMesh(4), icosphereMesh(2), // Large depth shells and small codebook beads.
      ].map(m => createMesh(resources, m));
      this.table = texture(resources);
      this.atlas = texture(resources);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.atlas);
      if (typeof gl.pixelStorei === 'function') gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, 1, 1, 0, gl.RG, gl.FLOAT, null);
      gl.bindTexture(gl.TEXTURE_2D, null);
    } catch (error) {
      resources.dispose();
      throw error;
    }
  }

  upload(manifolds: readonly GlassManifold[]): void {
    this.setInstances(manifolds.flatMap(manifoldInstances));
  }

  protected setInstances(items: Instance[]): void {
    this.order = undefined;
    this.items = items;
    const shells = items.filter(item => item.kind === 'shell').length;
    this.packed = new Float32Array((items.length + shells) * GLASS_STRIDE);
  }

  uploadValueAtlas({ width, height, data }: Rg32fValueAtlas): void {
    if (!this.resources.ready) return;
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.atlas);
    if (typeof gl.pixelStorei === 'function') gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, width, height, 0, gl.RG, gl.FLOAT, data);
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  private sort(direction: Vec3): void {
    if (this.order?.every((x, i) => x === direction[i])) return;
    this.order = direction;
    // A center sort reverses nested shells on orbit. Sort their back and front
    // caps by the far and near limits along the viewing axis, respectively.
    const sorted: { item: Instance; depth: number; surface: 'back' | 'front' | 'both' }[] = [];
    for (const item of this.items) {
      const depth = dot3(direction, item.center);
      if (item.kind === 'shell') {
        const radius = item.data[3]; // sphere's scaled X basis
        sorted.push({ item, depth: depth - radius, surface: 'back' },
          { item, depth: depth + radius, surface: 'front' });
      } else sorted.push({ item, depth, surface: 'both' });
    }
    sorted.sort((a, b) => a.depth - b.depth);
    this.batches = [];
    sorted.forEach(({ item, surface }, i) => {
      this.packed.set(item.data, i * GLASS_STRIDE);
      const shape = shapes.indexOf(item.kind), last = this.batches.at(-1);
      if (last?.shape === shape && last.surface === surface) last.size++;
      else this.batches.push({ shape, first: i, size: 1, surface });
    });
    const gl = this.gl;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.table);
    if (typeof gl.pixelStorei === 'function') gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (sorted.length > 0 && sorted.length === this.tableRows && typeof gl.texSubImage2D === 'function') {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, GLASS_STRIDE / 4, sorted.length, gl.RGBA, gl.FLOAT, this.packed);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, GLASS_STRIDE / 4, sorted.length, 0, gl.RGBA, gl.FLOAT, this.packed);
      this.tableRows = sorted.length;
    }
    gl.bindTexture(gl.TEXTURE_2D, null);
  }

  draw(camera: CameraSnapshot, pulse = -1): void {
    this.drawCallsLastFrame = 0;
    if (!this.items.length || !this.resources.ready) return;
    const gl = this.gl, u = this.u;
    this.sort(camera.basis.eyeDir);
    gl.useProgram(this.shader);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.atlas);
    gl.uniform1i(u.atlas, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.table);
    gl.uniform1i(u.table, 1);
    gl.uniformMatrix4fv(u.vp, false, camera.viewProj);
    gl.uniform3f(u.eye, ...camera.eye);
    gl.uniform1f(u.distance, camera.pose.distance);
    gl.uniform1f(u.dpr, camera.metrics.dpr);
    gl.uniform1f(u.pulse, pulse);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.CULL_FACE);
    // Draw inside surfaces first, then exterior faces. Never occlude another
    // transparent fragment with a depth write, but respect opaque scene depth.
    for (const face of [gl.FRONT, gl.BACK]) {
      gl.cullFace(face);
      gl.uniform1i(u.inside, face === gl.FRONT ? 1 : 0);
      for (const { shape, first, size, surface } of this.batches) {
        if (surface === (face === gl.FRONT ? 'front' : 'back')) continue;
        const { vao, count } = this.mesh[shape];
        gl.bindVertexArray(vao);
        gl.uniform1i(u.kind, shapes[shape] === 'shell' || shapes[shape] === 'bead' ? 1 : shape);
        gl.uniform1i(u.first, first);
        gl.drawElementsInstanced(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0, size);
        this.drawCallsLastFrame++;
      }
    }
    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.depthMask(true);
  }

  dispose(): void {
    this.tableRows = 0;
    this.resources.dispose();
  }
}

/** Slabs share the manifold surface queue so a tube can pass behind and in front of a stack. */
export class GlassSlabPass extends GlassManifoldPass {
  uploadSlabs(slabs: readonly GlassSlab[], paths: readonly GlassManifold[] = []): void {
    this.setInstances([...slabs.map(slabInstance), ...paths.flatMap(manifoldInstances)]);
  }
}

const floorVertex = `#version 300 es
precision highp float;
uniform mat4 vp;
uniform float y, radius;
out vec2 xz;
void main(){
  xz=vec2((gl_VertexID&1)*2-1,(gl_VertexID>>1)*2-1)*radius;
  gl_Position=vp*vec4(xz.x,y,xz.y,1.);
}`;
const floorFragment = `#version 300 es
precision highp float;
in vec2 xz;
uniform float radius, spacing;
uniform vec4 patches[12];
uniform int count;
out vec4 color;
float grid(float pitch) {
  vec2 uv=xz/pitch;
  vec2 fw=max(fwidth(uv),vec2(.00001));
  vec2 d=abs(fract(uv+.5)-.5)/fw;
  vec2 line=(1.-smoothstep(vec2(.02),vec2(.85),d))*(1.-smoothstep(vec2(.08),vec2(.36),fw));
  return max(line.x,line.y);
}
void main(){
  float fade=1.-smoothstep(radius*.20,radius*.98,length(xz));
  float drafting=.073*grid(spacing)+.065*grid(4.*spacing);
  float shade=0.;
  for(int i=0;i<12;i++){
    if(i>=count) break;
    vec4 patchData=patches[i];
    vec2 p=xz-patchData.xy;
    vec2 h=patchData.zw*.5;
    vec2 d=max(abs(p)-h*.88,0.);
    vec2 penumbra=max(abs(p-vec2(.27,.12))-h*.80,0.);
    shade=max(shade,.22*exp(-dot(d,d)*10.)+.16*exp(-dot(penumbra,penumbra)*.98));
  }
  color=vec4(.132,.229,.36,fade*(drafting+shade));
}`;

export class StudioFloorPass {
  private readonly resources: PassResources;
  private readonly shader;
  private readonly u;
  private readonly contactBuf = new Float32Array(48);
  constructor(private readonly gl: WebGL2RenderingContext) {
    const resources = this.resources = new PassResources(gl);
    try {
      this.shader = resources.program(floorVertex, floorFragment);
      const loc = (name: string) => gl.getUniformLocation(this.shader, name);
      this.u = { vp: loc('vp'), y: loc('y'), radius: loc('radius'), spacing: loc('spacing'),
        count: loc('count'), contacts: loc('patches[0]') };
    } catch (error) {
      resources.dispose();
      throw error;
    }
  }

  draw(camera: CameraSnapshot, floor: StudioFloor): void {
    if (!this.resources.ready) return;
    const gl = this.gl, u = this.u;
    gl.useProgram(this.shader);
    gl.uniformMatrix4fv(u.vp, false, camera.viewProj);
    gl.uniform1f(u.radius, floor.radius ?? 19);
    gl.uniform1f(u.spacing, floor.spacing ?? 0.65);
    gl.uniform1f(u.y, floor.y);
    const count = Math.min(floor.contacts.length, 12);
    gl.uniform1i(u.count, count);
    if (count) {
      const buf = this.contactBuf;
      for (let i = 0; i < count; i++) {
        const c = floor.contacts[i];
        const o = i * 4;
        buf[o] = c[0];
        buf[o + 1] = c[1];
        buf[o + 2] = c[2];
        buf[o + 3] = c[3];
      }
      if (count < 12) buf.fill(0, count * 4);
      gl.uniform4fv(u.contacts, buf);
    }
    gl.bindVertexArray(null);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
  }
  dispose(): void { this.resources.dispose(); }
}

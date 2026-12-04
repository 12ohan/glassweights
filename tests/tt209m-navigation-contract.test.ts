import { readdirSync, readFileSync, statSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { MODEL_REGISTRY, resolveModelHref } from '../src/shared/modelRegistry';
import { mountModelSwitcher } from '../src/shared/modelSwitcher';
import { buildTt209mSwitcherEntries } from '../src/tt209m/app/spatialApp';
import { TT209M_APP_THEME } from '../src/tt209m/app/types';

const ROOT = resolve(__dirname, '..');

const FORBIDDEN_TT209M_MARKERS = [
  '__tt209mSpatialDebug',
  'tt209m-glassweights-spec-v1',
  'tt209m-glassweights-traces-v1',
  'tt209m-webgl-canvas',
  'e2a_single_needle_idx0_seed9999',
  'scout_arm1_rope_wsd',
] as const;

const FORBIDDEN_SIBLING_MARKERS = [
  'NemotronHTwoTowerForCausalLM',
  'TwoTowerSession',
  'TWOTOWER_SPEC',
  'DIFFUSION_MINI_CONFIG',
  'DiffusionSession',
  'UNI_MINI_CONFIG',
  'UniSession',
  'DORY_MINI_CONFIG',
  'DorySession',
  '__sigmaSpatialDebug',
  'SigmaCausalMaskError',
] as const;

type Listener = (ev: unknown) => void;

class MockElement {
  readonly tagName: string;
  id = '';
  className = '';
  textContent = '';
  title = '';
  type = '';
  href = '';
  hidden = false;
  disabled = false;
  isConnected = true;
  parentNode: MockElement | null = null;
  readonly children: MockElement[] = [];
  readonly dataset: Record<string, string> = {};
  readonly style: Record<string, string> = {};
  readonly attrs = new Map<string, string>();
  readonly listeners = new Map<string, Listener[]>();
  rect = { left: 0, right: 90, top: 0, bottom: 26, width: 90, height: 26 };

  getBoundingClientRect() {
    return this.rect;
  }

  readonly classList = {
    set: new Set<string>(),
    toggle: (cls: string, force?: boolean) => {
      if (force === undefined) {
        if (this.classList.set.has(cls)) this.classList.set.delete(cls);
        else this.classList.set.add(cls);
      } else if (force) {
        this.classList.set.add(cls);
      } else {
        this.classList.set.delete(cls);
      }
    },
  };

  constructor(tag: string) {
    this.tagName = tag.toUpperCase();
  }

  appendChild(child: MockElement): MockElement {
    child.parentNode = this;
    this.children.push(child);
    return child;
  }

  append(...nodes: MockElement[]): void {
    for (const n of nodes) this.appendChild(n);
  }

  removeChild(child: MockElement): MockElement {
    const idx = this.children.indexOf(child);
    if (idx >= 0) this.children.splice(idx, 1);
    child.parentNode = null;
    return child;
  }

  setAttribute(k: string, v: string): void {
    this.attrs.set(k, v);
  }

  getAttribute(k: string): string | null {
    return this.attrs.get(k) ?? null;
  }

  addEventListener(type: string, fn: Listener): void {
    const arr = this.listeners.get(type) ?? [];
    arr.push(fn);
    this.listeners.set(type, arr);
  }

  removeEventListener(type: string, fn: Listener): void {
    const arr = this.listeners.get(type);
    if (!arr) return;
    const idx = arr.indexOf(fn);
    if (idx >= 0) arr.splice(idx, 1);
  }

  dispatch(type: string, ev: Record<string, unknown>): void {
    for (const fn of [...(this.listeners.get(type) ?? [])]) {
      fn(ev);
    }
  }

  contains(other: unknown): boolean {
    if (other === this) return true;
    for (const c of this.children) {
      if (c.contains(other)) return true;
    }
    return false;
  }

  focus(): void {
    (globalThis as unknown as { document: { activeElement: unknown } }).document.activeElement = this;
  }
}

function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const name of readdirSync(dir)) {
    const p = resolve(dir, name);
    if (statSync(p).isDirectory()) out.push(...collectTsFiles(p));
    else if (name.endsWith('.ts')) out.push(p);
  }
  return out;
}

describe('Small TwoTower 209M 7-Way MPA Navigation, Switcher & Isolation Contract', () => {
  it('registers tt209m as the 7th canonical entry in MODEL_REGISTRY for root / and /glassweights/', () => {
    expect(MODEL_REGISTRY.map((e) => e.id)).toEqual([
      'nano',
      'twotower',
      'diffusion',
      'uni',
      'dory',
      'sigma',
      'tt209m',
    ]);
    expect(MODEL_REGISTRY.map((e) => resolveModelHref('/', e))).toEqual([
      '/',
      '/twotower/',
      '/diffusion/',
      '/uni/',
      '/dory/',
      '/sigma/',
      '/tt209m/',
    ]);
    expect(MODEL_REGISTRY.map((e) => resolveModelHref('/glassweights/', e))).toEqual([
      '/glassweights/',
      '/glassweights/twotower/',
      '/glassweights/diffusion/',
      '/glassweights/uni/',
      '/glassweights/dory/',
      '/glassweights/sigma/',
      '/glassweights/tt209m/',
    ]);
    expect(buildTt209mSwitcherEntries()).toBe(MODEL_REGISTRY);
  });

  it('wires tt209m/index.html into vite.config.ts and scripts/verify_bundle_isolation.mjs (usesNanoHybridMath: false)', () => {
    const html = readFileSync(resolve(ROOT, 'tt209m/index.html'), 'utf8');
    expect(html).toContain('id="tt209m-app-root"');
    expect(html).toContain('data-testid="tt209m-app-root"');
    expect(html).toContain('/src/tt209m/app/main.ts');
    for (const m of FORBIDDEN_SIBLING_MARKERS) expect(html).not.toContain(m);

    const viteCfg = readFileSync(resolve(ROOT, 'vite.config.ts'), 'utf8');
    expect(viteCfg).toContain("resolve(__dirname, 'tt209m/index.html')");

    const isoSrc = readFileSync(resolve(ROOT, 'scripts/verify_bundle_isolation.mjs'), 'utf8');
    expect(isoSrc).toContain("key: 'tt209m'");
    expect(isoSrc).toContain('FORBIDDEN_TT209M_MARKERS');
    const slice = isoSrc.slice(isoSrc.indexOf("key: 'tt209m'"), isoSrc.indexOf("key: 'tt209m'") + 400);
    expect(slice).toContain('usesNanoHybridMath: false');
  });

  it('keeps shared switcher and all 6 sibling entry shells free of tt209m markers/imports & zero Math.random() in src/tt209m', () => {
    const isolatedFiles = [
      'src/shared/modelRegistry.ts',
      'src/shared/modelSwitcher.ts',
      'src/shared/modelSwitcher.css',
      'index.html',
      'src/main.ts',
      'twotower/index.html',
      'diffusion/index.html',
      'uni/index.html',
      'dory/index.html',
      'sigma/index.html',
      'src/twotower/app/spatialApp.ts',
      'src/diffusion/app/spatialApp.ts',
      'src/uni/app/spatialApp.ts',
      'src/dory/app/spatialApp.ts',
      'src/sigma/app/spatialApp.ts',
    ];
    for (const rel of isolatedFiles) {
      const src = readFileSync(resolve(ROOT, rel), 'utf8');
      for (const m of FORBIDDEN_TT209M_MARKERS) expect(src).not.toContain(m);
      expect(src).not.toMatch(/from\s+['"][^'"]*tt209m\//);
    }

    expect(TT209M_APP_THEME).toBe('light');
    for (const file of collectTsFiles(resolve(ROOT, 'src/tt209m'))) {
      const raw = readFileSync(file, 'utf8');
      const stripped = raw.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
      expect(stripped, `${file} must not use Math.random()`).not.toMatch(/\bMath\.random\b/);
      expect(raw, `${file} must not import sibling apps`).not.toMatch(
        /from\s+['"][^'"]*(?:twotower|diffusion|uni|dory|sigma|ui\/controls|ui\/overlay)/,
      );
      expect(raw, `${file} must never import tests/fixtures`).not.toContain('reference_math_parity');
    }
  });

  it('renders all 7 WAI-ARIA links and keyboard navigation when mounted with activeId="tt209m"', () => {
    const docListeners = new Map<string, Listener[]>();
    const prevDoc = (globalThis as unknown as { document?: unknown }).document;
    const mockDoc = {
      activeElement: null as unknown,
      createElement: (tag: string) => new MockElement(tag),
      addEventListener: (type: string, fn: Listener) => {
        const arr = docListeners.get(type) ?? [];
        arr.push(fn);
        docListeners.set(type, arr);
      },
      removeEventListener: (type: string, fn: Listener) => {
        const arr = docListeners.get(type);
        if (!arr) return;
        const idx = arr.indexOf(fn);
        if (idx >= 0) arr.splice(idx, 1);
      },
    };
    (globalThis as unknown as { document: unknown }).document = mockDoc;

    try {
      const host = new MockElement('div');
      const handle = mountModelSwitcher(host as unknown as HTMLElement, {
        activeId: 'tt209m',
        baseUrl: '/glassweights/',
        theme: 'light',
      });

      expect(handle.links).toHaveLength(7);
      expect(handle.links[6]!.getAttribute('aria-current')).toBe('page');
      for (let i = 0; i < 6; i++) {
        expect(handle.links[i]!.getAttribute('aria-current')).toBeNull();
      }

      (handle.trigger as unknown as MockElement).dispatch('keydown', {
        key: 'ArrowDown',
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(handle.isOpen()).toBe(true);
      expect(mockDoc.activeElement).toBe(handle.links[0]);

      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'End',
        target: handle.links[0],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(mockDoc.activeElement).toBe(handle.links[6]);

      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'Escape',
        target: handle.links[6],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(handle.isOpen()).toBe(false);
      expect(mockDoc.activeElement).toBe(handle.trigger);

      handle.destroy();
    } finally {
      (globalThis as unknown as { document?: unknown }).document = prevDoc;
    }
  });
});

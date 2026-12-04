import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { MODEL_REGISTRY, resolveModelHref } from '../src/shared/modelRegistry';
import { mountModelSwitcher } from '../src/shared/modelSwitcher';
import { buildSigmaSwitcherEntries } from '../src/sigma/app/spatialApp';
import { SIGMA_APP_THEME } from '../src/sigma/app/types';

const ROOT = resolve(__dirname, '..');

const FORBIDDEN_SIGMA_MARKERS = [
  '__sigmaSpatialDebug',
  'Reachable Affine Steering Cone',
  'SigmaCausalMaskError',
  'ms_susreg_3b',
  'sigma-webgl-canvas',
  'steered_feedback_leak',
  'post_expectation_unit_norm',
  'ANALYTIC REFERENCE DENOISER',
] as const;

const FORBIDDEN_SIBLING_MARKERS = [
  'NemotronHTwoTowerForCausalLM',
  'TwoTowerSession',
  'TWOTOWER_SPEC',
  'DIFFUSION_MINI_CONFIG',
  'DiffusionSession',
  'buildDiffusionSpatialScene',
  'UNI_MINI_CONFIG',
  'UniSession',
  'buildUniSpatialScene',
  'PackedLinearImageCodec',
  'DORY_MINI_CONFIG',
  'DorySession',
  'buildDorySpatialScene',
  'DORY_DISCREPANCY_LEDGER',
  'runDorySelfSpecCycle',
  'dory-nlerp-residual',
  '__dorySpatialDebug',
  'output_shallow',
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

describe('Sigma (3B / 8B) 6-Way MPA Navigation, Switcher & Release Metadata Contract', () => {
  it('registers sigma as the 6th canonical entry in MODEL_REGISTRY for root / and /glassweights/', () => {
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
    expect(MODEL_REGISTRY.map((e) => resolveModelHref('/glassweights', e))).toEqual([
      '/glassweights/',
      '/glassweights/twotower/',
      '/glassweights/diffusion/',
      '/glassweights/uni/',
      '/glassweights/dory/',
      '/glassweights/sigma/',
      '/glassweights/tt209m/',
    ]);

    const sigmaMeta = MODEL_REGISTRY.find((e) => e.id === 'sigma');
    expect(sigmaMeta).toEqual({
      id: 'sigma',
      shortLabel: 'Sigma 3B/8B',
      title: 'Nemotron-Labs-Sigma (3B / 8B)',
      subtitle: '26L/34L Dual-Stream · Continuous Diffusion + AR',
      pathSuffix: 'sigma/',
      testId: 'nav-to-sigma',
    });

    // Once registered in MODEL_REGISTRY, buildSigmaSwitcherEntries() returns the registry directly with 0 duplicates
    expect(buildSigmaSwitcherEntries()).toBe(MODEL_REGISTRY);
  });

  it('uses clean release metadata in sigma/index.html with zero dev/stage tags and wires all 6 MPA inputs in vite.config.ts', () => {
    const sigmaHtml = readFileSync(resolve(ROOT, 'sigma/index.html'), 'utf8');
    expect(sigmaHtml).toContain(
      '<title>Nemotron-Labs-Sigma (3B / 8B) — Interactive 3D Architecture Visualizer</title>',
    );
    expect(sigmaHtml).toContain('property="og:title"');
    expect(sigmaHtml).toContain('property="og:description"');
    expect(sigmaHtml).toContain('id="sigma-app-root"');
    expect(sigmaHtml).toContain('data-testid="sigma-app-root"');
    expect(sigmaHtml).toContain('/src/sigma/app/main.ts');
    expect(sigmaHtml).not.toMatch(/\bSIGMA[0-7]\b/);
    expect(sigmaHtml).not.toMatch(/Stage\s+SIGMA\d/i);
    expect(sigmaHtml).not.toMatch(/Milestone\s+SIGMA\d/i);
    for (const marker of FORBIDDEN_SIBLING_MARKERS) {
      expect(sigmaHtml).not.toContain(marker);
    }

    const viteCfg = readFileSync(resolve(ROOT, 'vite.config.ts'), 'utf8');
    expect(viteCfg).toContain("resolve(__dirname, 'index.html')");
    expect(viteCfg).toContain("resolve(__dirname, 'twotower/index.html')");
    expect(viteCfg).toContain("resolve(__dirname, 'diffusion/index.html')");
    expect(viteCfg).toContain("resolve(__dirname, 'uni/index.html')");
    expect(viteCfg).toContain("resolve(__dirname, 'dory/index.html')");
    expect(viteCfg).toContain("resolve(__dirname, 'sigma/index.html')");
  });

  it('keeps shared switcher and all 5 prior entry shells free of forbidden Sigma markers and imports', () => {
    const isolatedFiles = [
      'src/shared/modelRegistry.ts',
      'src/shared/modelSwitcher.ts',
      'src/shared/modelSwitcher.css',
      'index.html',
      'src/main.ts',
      'src/ui/theme.css',
      'twotower/index.html',
      'diffusion/index.html',
      'uni/index.html',
      'dory/index.html',
      'src/twotower/app/spatialApp.ts',
      'src/diffusion/app/spatialApp.ts',
      'src/uni/app/spatialApp.ts',
      'src/dory/app/spatialApp.ts',
    ];
    for (const rel of isolatedFiles) {
      const src = readFileSync(resolve(ROOT, rel), 'utf8');
      for (const marker of FORBIDDEN_SIGMA_MARKERS) {
        expect(src, `${rel} must not contain forbidden Sigma marker "${marker}"`).not.toContain(
          marker,
        );
      }
      expect(src, `${rel} must not import src/sigma/`).not.toMatch(/from\s+['"][^'"]*sigma\//);
    }
  });

  it('mounts light-theme compact model switcher in src/sigma/app/spatialApp.ts with zero sibling markers', () => {
    expect(SIGMA_APP_THEME).toBe('light');
    const src = readFileSync(resolve(ROOT, 'src/sigma/app/spatialApp.ts'), 'utf8');
    expect(src).toContain('mountModelSwitcher(switcherHost');
    expect(src).toContain("activeId: 'sigma'");
    expect(src).toContain("theme: 'light'");
    expect(src).not.toMatch(
      /from\s+['"][^'"]*(?:twotower|diffusion|uni|dory|ui\/controls|ui\/overlay)/,
    );
    for (const marker of FORBIDDEN_SIBLING_MARKERS) {
      expect(src, `sigma spatialApp.ts must not contain sibling marker "${marker}"`).not.toContain(
        marker,
      );
    }
  });

  it('registers sigma as a non-hybrid entry in scripts/verify_bundle_isolation.mjs', () => {
    const isoSrc = readFileSync(resolve(ROOT, 'scripts/verify_bundle_isolation.mjs'), 'utf8');
    expect(isoSrc).toContain("key: 'sigma'");
    expect(isoSrc).toContain("htmlRelPath: 'sigma/index.html'");
    expect(isoSrc).toContain('FORBIDDEN_SIGMA_MARKERS');
    const sigmaEntryIdx = isoSrc.indexOf("key: 'sigma'");
    const sigmaEntrySlice = isoSrc.slice(sigmaEntryIdx, sigmaEntryIdx + 400);
    expect(sigmaEntrySlice).toContain('usesNanoHybridMath: false');
  });

  it('renders all 6 WAI-ARIA links and Home/End/ArrowUp/ArrowDown/Escape navigation when mounted with activeId="sigma"', () => {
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
        activeId: 'sigma',
        baseUrl: '/glassweights/',
        theme: 'light',
      });

      expect(handle.links).toHaveLength(7);
      expect(handle.links.map((a) => a.href)).toEqual([
        '/glassweights/',
        '/glassweights/twotower/',
        '/glassweights/diffusion/',
        '/glassweights/uni/',
        '/glassweights/dory/',
        '/glassweights/sigma/',
        '/glassweights/tt209m/',
      ]);
      expect(handle.links[5]!.getAttribute('aria-current')).toBe('page');
      for (let i = 0; i < 5; i += 1) {
        expect(handle.links[i]!.getAttribute('aria-current')).toBeNull();
      }
      expect(handle.links[6]!.getAttribute('aria-current')).toBeNull();

      // Open via ArrowDown -> focuses first non-current entry (Nano, links[0])
      (handle.trigger as unknown as MockElement).dispatch('keydown', {
        key: 'ArrowDown',
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(handle.isOpen()).toBe(true);
      expect(mockDoc.activeElement).toBe(handle.links[0]);

      // ArrowDown -> moves to TwoTower (links[1])
      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'ArrowDown',
        target: handle.links[0],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(mockDoc.activeElement).toBe(handle.links[1]);

      // ArrowUp -> moves back to Nano (links[0])
      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'ArrowUp',
        target: handle.links[1],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(mockDoc.activeElement).toBe(handle.links[0]);

      // End -> focuses last entry (TwoTower-209M, links[6])
      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'End',
        target: handle.links[0],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(mockDoc.activeElement).toBe(handle.links[6]);

      // Home -> focuses first entry (Nano, links[0])
      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'Home',
        target: handle.links[6],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(mockDoc.activeElement).toBe(handle.links[0]);

      // Escape -> closes and restores focus to trigger
      (handle.menu as unknown as MockElement).dispatch('keydown', {
        key: 'Escape',
        target: handle.links[0],
        preventDefault: () => {},
        stopPropagation: () => {},
      });
      expect(handle.isOpen()).toBe(false);
      expect(mockDoc.activeElement).toBe(handle.trigger);

      handle.destroy();
      expect(host.children).toHaveLength(0);
      expect(docListeners.get('pointerdown') ?? []).toHaveLength(0);
      expect(docListeners.get('keydown') ?? []).toHaveLength(0);
    } finally {
      (globalThis as unknown as { document?: unknown }).document = prevDoc;
    }
  });
});

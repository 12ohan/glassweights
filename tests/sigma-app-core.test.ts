/**
 * Milestone `SIGMA5` — Wave 3 Comprehensive Node-Runnable App-Core & Guardrail Test Suite
 * (`tests/sigma-app-core.test.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§9.2, §11.1, §11.2, §15 SIGMA5).
 *
 * Verifies in headless Node (zero real browser or WebGL2 required):
 *   1. `createIdleRafScheduler`: idle initial rest (`isActive() === false`), one-shot `requestFrame()`
 *      coalescing + immediate return to idle, continuous reasons (`orbit`, `camera_fly`) with `dtMs`
 *      clamping & immediate idle settle on clear, and Native-2D view halting (`stop()` / `dispose()` +
 *      full 3D->2D view switch in `createSigmaSpatialApp`).
 *   2. `createAtlasUploadTracker` + `computeSigmaAtlasContentKey`: dual-hash content-addressed
 *      `RG32F` GPU upload deduplication (`shouldUpload` true on first upload, false + `skipCount++`
 *      on identical key, true + `uploadCount++` on any 1-texel R-value or G-mask change, `null`
 *      pass-through for Native-2D views, and context-loss `reset()`).
 *   3. `buildSigmaSwitcherEntries`: 6-model switcher list (`nano`, `twotower`, `diffusion`, `uni`,
 *      `dory`, `sigma`) with valid resolved paths for both `/` and `/glassweights/` without mutating
 *      `MODEL_REGISTRY`, plus post-`SIGMA7` duplicate-free idempotence.
 *   4. Mode D cooperative `requestGenId` cancellation & stale-write suppression: mid-run cancellation
 *      via `SigmaSession` and superseding requests return `cancelled: true` with `0` stale progress
 *      callbacks and `0` stale branch/UI mutations, plus app-shell `runModeDAsync` / `cancelModeD`.
 *   5. View control budget (`<= 3` primary controls per view across all 7 `Hybrid C+` views) &
 *      clean UI strings audit: zero literal `Infinity`, `∞`, `NaN`, or `undefined` across all 4
 *      3D scenes, all 5 Native-2D surfaces (`collectCharts2DTextAudit`), Timeline Dock, Research
 *      Drawer (all 4 Tier-1 tabs), Spatial Overlay, and static AST string scan of `src/sigma/app/*.ts`
 *      and `src/sigma/scene/*.ts`.
 *   6. Clean-room boundary isolation (AST import audit across `src/sigma/app/*` & `src/sigma/**`)
 *      and static CSS class coverage check verifying key semantic classes across `spatialApp.ts`,
 *      `charts2d.ts`, `timelineDock.ts`, `researchDrawer.ts`, and `spatialOverlay.ts` are defined
 *      in `spatial.css` (plus embedded `charts2d.ts` styles for `.sigma-c2d-*`).
 *   7. Core app-shell invariants: `spatialOverlay` `<= 64` cell-num / `<= 24` axis-header pools
 *      with zero post-mount `createElement` calls in `update()`, `timelineDock` in-place slider
 *      DOM identity & lock guards, `researchDrawer` closed-by-default Tier-1 vs `SIGMA6`-gated
 *      Tier-2 separation, and `window.__sigmaSpatialDebug` 7-view lifecycle.
 *
 * 100% clean-room original TypeScript — zero runtime npm deps, zero ambient RNG.
 */

import { readdirSync, readFileSync, statSync } from 'node:fs';
import { builtinModules } from 'node:module';
import { dirname, join, relative, resolve, sep } from 'node:path';
import ts from 'typescript';
import { describe, expect, it, vi } from 'vitest';
import {
  buildCameraSnapshot,
  fitOpBoundsCamera,
  makeViewportMetrics,
} from '../src/render/camera';
import { createRg32fAtlas } from '../src/scene/atlasPacker';
import {
  MODEL_REGISTRY,
  resolveModelHref,
  type ModelEntryMeta,
} from '../src/shared/modelRegistry';
import {
  buildMasksStrideMarkup,
  buildMasksStrideModel,
  buildModeDRooflinesMarkup,
  buildModeDRooflinesModel,
  buildSpecKvMarkup,
  buildSpecKvModel,
  buildSteeringDisk2DMarkup,
  buildSteeringDisk2DModel,
  buildUnitPowerQuadrant2DMarkup,
  buildUnitPowerQuadrant2DModel,
  collectCharts2DTextAudit,
  extractSteeringDisk2DContext,
  extractUnitPowerQuadrant2DContext,
  renderView3SteeringDisk2D,
} from '../src/sigma/app/charts2d';
import { mountSigmaApp } from '../src/sigma/app/main';
import { createSigmaResearchDrawer } from '../src/sigma/app/researchDrawer';
import {
  buildSigmaSwitcherEntries,
  createAtlasUploadTracker,
  createIdleRafScheduler,
  createSigmaSpatialApp,
  redecodeSigmaSurvivingPick,
} from '../src/sigma/app/spatialApp';
import {
  createSigmaSpatialOverlay,
  sanitizeSigmaOverlayText,
} from '../src/sigma/app/spatialOverlay';
import {
  buildTimelineDockStateFromSession,
  createSigmaTimelineDock,
} from '../src/sigma/app/timelineDock';
import {
  createDefaultSigmaAppState,
  SIGMA_APP_THEME,
  SIGMA_BG_HEX,
  SIGMA_DRAWER_TABS,
  SIGMA_MAX_OVERLAY_AXIS_HEADER_NODES,
  SIGMA_MAX_OVERLAY_CELL_NUM_NODES,
  SIGMA_STANDALONE_MODEL_META,
  type SigmaDrawerPolishPlugin,
  type SigmaGuidedTourHook,
  type SigmaLawfulProbeId,
} from '../src/sigma/app/types';
import {
  buildSigmaSpatialScene,
  computeSigmaAtlasContentKey,
  findForbiddenSigmaString,
  SIGMA_EXPECTED_4VIEW_ATLAS_BYTES,
  SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW,
  SIGMA_MAX_TOTAL_ATLAS_BYTES,
  SIGMA_NATIVE_2D_VIEW_IDS,
  SIGMA_SPATIAL_3D_VIEW_IDS,
  SIGMA_VIEW_DESCRIPTORS,
  type SigmaSpatialScene,
  type SigmaViewId,
} from '../src/sigma/scene';
import {
  createSigmaSession,
  SIGMA_FAULT_BREAKER_LIST,
  type SigmaSession,
} from '../src/sigma/session';
import { SIGMA_BOS_TOKEN_ID } from '../src/sigma/spec';
import type { SigmaModeDProgress } from '../src/sigma/types';

// ============================================================================
// SHARED FIXTURES & NODE HELPERS (ZERO BROWSER / WEBGL REQUIRED)
// ============================================================================

const REPO_ROOT = resolve(__dirname, '..');
const SIGMA_ROOT = resolve(REPO_ROOT, 'src/sigma');
const SIGMA_APP_DIR = resolve(SIGMA_ROOT, 'app');
const SIGMA_SCENE_DIR = resolve(SIGMA_ROOT, 'scene');
const SAMPLE_PROMPT = Object.freeze([SIGMA_BOS_TOKEN_ID, 6, 64, 67, 70, 75]);
const SAMPLE_MODED_CANDIDATE = Object.freeze([64, 65, 67, 68, 70, 71, 75, 76]);

function toPosix(p: string): string {
  return p.split(sep).join('/');
}

function stripComments(source: string): string {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, '')
    .replace(/(^|[^:\\])\/\/.*$/gm, '$1');
}

function collectTsFilesRecursive(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      out.push(...collectTsFilesRecursive(full));
    } else if (entry.endsWith('.ts')) {
      out.push(full);
    }
  }
  return out.sort();
}

function extractTsModuleSpecifiers(code: string, fileName: string): readonly string[] {
  const sf = ts.createSourceFile(
    fileName,
    code,
    ts.ScriptTarget.Latest,
    false,
    ts.ScriptKind.TS,
  );
  const specifiers: string[] = [];
  const visit = (node: ts.Node): void => {
    if (ts.isImportDeclaration(node) && ts.isStringLiteral(node.moduleSpecifier)) {
      specifiers.push(node.moduleSpecifier.text);
    } else if (
      ts.isExportDeclaration(node) &&
      node.moduleSpecifier &&
      ts.isStringLiteral(node.moduleSpecifier)
    ) {
      specifiers.push(node.moduleSpecifier.text);
    } else if (
      ts.isCallExpression(node) &&
      node.expression.kind === ts.SyntaxKind.ImportKeyword &&
      node.arguments.length >= 1 &&
      ts.isStringLiteralLike(node.arguments[0]!)
    ) {
      specifiers.push(node.arguments[0]!.text);
    } else if (
      ts.isImportTypeNode(node) &&
      ts.isLiteralTypeNode(node.argument) &&
      ts.isStringLiteral(node.argument.literal)
    ) {
      specifiers.push(node.argument.literal.text);
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
  return specifiers;
}

function findAstMathRandomAccesses(code: string, fileName: string): number {
  const sf = ts.createSourceFile(
    fileName,
    code,
    ts.ScriptTarget.Latest,
    false,
    ts.ScriptKind.TS,
  );
  let count = 0;
  const visit = (node: ts.Node): void => {
    if (
      ts.isPropertyAccessExpression(node) &&
      ts.isIdentifier(node.expression) &&
      node.expression.text === 'Math' &&
      node.name.text === 'random'
    ) {
      count += 1;
    } else if (
      ts.isElementAccessExpression(node) &&
      ts.isIdentifier(node.expression) &&
      node.expression.text === 'Math' &&
      ts.isStringLiteralLike(node.argumentExpression) &&
      node.argumentExpression.text === 'random'
    ) {
      count += 1;
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
  return count;
}

function extractStringFragments(node: ts.Node | undefined): string[] {
  if (!node) return [];
  if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) {
    return [node.text];
  }
  if (ts.isTemplateExpression(node)) {
    const out = [node.head.text];
    for (const span of node.templateSpans) {
      out.push(...extractStringFragments(span.expression));
      out.push(span.literal.text);
    }
    return out;
  }
  if (ts.isConditionalExpression(node)) {
    return [
      ...extractStringFragments(node.whenTrue),
      ...extractStringFragments(node.whenFalse),
    ];
  }
  if (
    ts.isBinaryExpression(node) &&
    node.operatorToken.kind === ts.SyntaxKind.PlusToken
  ) {
    return [
      ...extractStringFragments(node.left),
      ...extractStringFragments(node.right),
    ];
  }
  return [];
}

function extractEmittedClassesFromTs(filePath: string): ReadonlySet<string> {
  const raw = readFileSync(filePath, 'utf8');
  const sf = ts.createSourceFile(filePath, raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
  const out = new Set<string>();

  const pushTokens = (rawStr: string): void => {
    for (const token of rawStr.split(/\s+/)) {
      const cls = token.trim();
      if (cls.length > 0 && /^(?:sigma-|is-|has-)[a-z0-9_-]+$/.test(cls)) {
        out.add(cls);
      }
    }
  };

  const visit = (node: ts.Node): void => {
    if (ts.isCallExpression(node) && ts.isIdentifier(node.expression)) {
      if (node.expression.text === 'makeEl' && node.arguments.length >= 2) {
        for (const s of extractStringFragments(node.arguments[1])) pushTokens(s);
      }
    }
    if (
      ts.isBinaryExpression(node) &&
      node.operatorToken.kind === ts.SyntaxKind.EqualsToken &&
      ts.isPropertyAccessExpression(node.left) &&
      node.left.name.text === 'className'
    ) {
      for (const s of extractStringFragments(node.right)) pushTokens(s);
    }
    if (
      ts.isCallExpression(node) &&
      ts.isPropertyAccessExpression(node.expression) &&
      node.expression.name.text === 'setAttribute' &&
      node.arguments.length >= 2 &&
      ts.isStringLiteral(node.arguments[0]!) &&
      node.arguments[0]!.text === 'class'
    ) {
      for (const s of extractStringFragments(node.arguments[1])) pushTokens(s);
    }
    if (
      ts.isCallExpression(node) &&
      ts.isPropertyAccessExpression(node.expression) &&
      ts.isPropertyAccessExpression(node.expression.expression) &&
      node.expression.expression.name.text === 'classList'
    ) {
      const method = node.expression.name.text;
      if (method === 'add' || method === 'remove' || method === 'toggle') {
        const limit = method === 'toggle' ? 1 : node.arguments.length;
        for (let i = 0; i < limit; i += 1) {
          for (const s of extractStringFragments(node.arguments[i])) pushTokens(s);
        }
      }
    }
    ts.forEachChild(node, visit);
  };

  visit(sf);
  return out;
}

function createSampleSession(): SigmaSession {
  const session = createSigmaSession({
    modelScale: '3b',
    mode: 'A',
    promptTokenIds: SAMPLE_PROMPT,
  });
  session.stepModeA({ numSteps: 4, guidanceScale: 2.0, scoreTemp: 0.75, commitStride: 4 });
  return session;
}

function collectSceneUiStrings(scene: SigmaSpatialScene): string[] {
  const out: string[] = [];
  for (const lm of scene.landmarks) {
    out.push(lm.label);
    if (lm.sublabel !== undefined) out.push(lm.sublabel);
  }
  for (const cal of scene.calipers) {
    out.push(cal.label);
  }
  for (const badge of scene.provenanceBadges) {
    out.push(badge.label);
    if (badge.detail !== undefined) out.push(badge.detail);
  }
  for (const metric of scene.summaryMetrics) {
    out.push(metric.label, metric.value);
  }
  for (const meta of Object.values(scene.pickMetaByPartId)) {
    out.push(meta.title, meta.summary, meta.semanticTag);
    if (meta.badge !== undefined) out.push(meta.badge);
    for (const m of meta.metrics) {
      out.push(m.label, m.value);
    }
    if (meta.popover) {
      out.push(
        meta.popover.tensorLabel,
        meta.popover.coordLabel,
        meta.popover.equation,
        meta.popover.valueText,
      );
      if (meta.popover.badge !== undefined) out.push(meta.popover.badge);
    }
  }
  if (scene.viewData.kind === 'macro') {
    out.push(scene.viewData.ablation.statusLabel, scene.viewData.auxStrip.dualScaleDisclosure);
  } else if (scene.viewData.kind === 'representation') {
    out.push(scene.viewData.rmsProjectedRadiusLabel, scene.viewData.argmaxTokenText);
    for (const anchor of scene.viewData.projectedAnchors) {
      out.push(anchor.label);
    }
  } else if (scene.viewData.kind === 'steering') {
    out.push(scene.viewData.steeringConeLabel);
    if (scene.viewData.coplanarDisk.fallbackNotice !== null) {
      out.push(scene.viewData.coplanarDisk.fallbackNotice);
    }
    for (const tr of scene.viewData.samplerTracks) {
      out.push(tr.label);
    }
  } else if (scene.viewData.kind === 'formation') {
    if (scene.viewData.quarantinePlaque !== null) {
      out.push(scene.viewData.quarantinePlaque);
    }
    for (const b of scene.viewData.braids) {
      out.push(b.tokenText);
    }
  }
  return out;
}

// ============================================================================
// LIGHTWEIGHT HEADLESS MOCK DOM HARNESS FOR NODE-RUNNABLE APP-SHELL TESTS
// ============================================================================

interface MockDomNode {
  tagName: string;
  id: string;
  href: string;
  type: string;
  placeholder: string;
  htmlFor: string;
  className: string;
  textContent: string;
  value: string;
  min: string;
  max: string;
  step: string;
  checked: boolean;
  disabled: boolean;
  hidden: boolean;
  tabIndex: number;
  title: string;
  isConnected: boolean;
  clientWidth: number;
  clientHeight: number;
  offsetWidth: number;
  offsetHeight: number;
  style: Record<string, string>;
  dataset: Record<string, string>;
  attributes: Record<string, string>;
  classes: Set<string>;
  children: MockDomNode[];
  parentNode: MockDomNode | null;
  readonly parentElement: MockDomNode | null;
  readonly firstElementChild: MockDomNode | null;
  listeners: Map<string, Set<(...args: unknown[]) => void>>;
  classList: {
    toggle(cls: string, force?: boolean): boolean;
    add(...cls: string[]): void;
    remove(...cls: string[]): void;
    contains(cls: string): boolean;
  };
  setAttribute(k: string, v: string): void;
  getAttribute(k: string): string | null;
  addEventListener(type: string, fn: (...args: unknown[]) => void): void;
  removeEventListener(type: string, fn: (...args: unknown[]) => void): void;
  dispatchEvent(evOrType: string | Record<string, unknown>, event?: Record<string, unknown>): boolean;
  click(): void;
  contains(target: unknown): boolean;
  closest(selector: string): MockDomNode | null;
  querySelector(selector: string): MockDomNode | null;
  querySelectorAll(selector: string): MockDomNode[];
  getBoundingClientRect(): {
    left: number;
    top: number;
    right: number;
    bottom: number;
    width: number;
    height: number;
  };
  appendChild(child: MockDomNode): MockDomNode;
  append(...nodes: MockDomNode[]): void;
  removeChild(child: MockDomNode): MockDomNode;
  remove(): void;
  focus(): void;
  getContext?: () => WebGL2RenderingContext | null;
  innerHTML: string;
}

function createMockDomHarness(gl?: WebGL2RenderingContext): {
  readonly makeNode: (tag: string) => MockDomNode;
  readonly getCreateElementCount: () => number;
  readonly getCreateElementNsCount: () => number;
  readonly resetCounts: () => void;
  readonly findByTestId: (rootNode: MockDomNode, id: string) => MockDomNode | null;
  readonly collectAllTextAndLabels: (rootNode: MockDomNode) => string[];
  readonly stubGlobalDocument: () => { readonly head: MockDomNode };
  readonly stubGlobalWindow: (opts?: {
    readonly width?: number;
    readonly height?: number;
  }) => {
    readonly winObj: Record<string, unknown>;
    readonly getQueuedRafCount: () => number;
    readonly getCancelledRafCount: () => number;
    readonly flushRaf: (nowMs?: number) => void;
  };
} {
  let createElementCount = 0;
  let createElementNsCount = 0;
  const nodesById = new Map<string, MockDomNode>();

  const matchesSimpleSelector = (node: MockDomNode, rawSel: string): boolean => {
    const sel = rawSel.trim();
    if (!sel) return false;
    if (sel.startsWith('.')) {
      const cls = sel.slice(1);
      return node.classes.has(cls) || node.className.split(/\s+/).includes(cls);
    }
    if (sel.startsWith('#')) {
      return node.id === sel.slice(1);
    }
    const attrMatch = sel.match(/^\[([a-zA-Z0-9_-]+)(?:="([^"]*)")?\]$/);
    if (attrMatch) {
      const attr = attrMatch[1]!;
      const expected = attrMatch[2];
      let actual: string | null = node.attributes[attr] ?? null;
      if (actual === null && attr.startsWith('data-')) {
        const camel = attr
          .slice(5)
          .replace(/-([a-z])/g, (_, ch: string) => ch.toUpperCase());
        actual = node.dataset[camel] ?? null;
      }
      return expected === undefined ? actual !== null : actual === expected;
    }
    // Support FOCUSABLE_SELECTOR matching (buttons, inputs, links, etc.)
    if (sel.includes('button') && node.tagName === 'BUTTON' && !node.disabled) return true;
    if (sel.includes('input') && node.tagName === 'INPUT' && !node.disabled) return true;
    if (sel.includes('select') && node.tagName === 'SELECT' && !node.disabled) return true;
    if (sel.includes('a[href]') && node.tagName === 'A' && node.href.length > 0) return true;
    return node.tagName.toLowerCase() === sel.toLowerCase();
  };

  const buildNode = (tag: string): MockDomNode => {
    const classes = new Set<string>();
    const listeners = new Map<string, Set<(...args: unknown[]) => void>>();
    let rawClassName = '';
    let rawInnerHtml = '';
    let rawId = '';

    const node: MockDomNode = {
      tagName: tag.toUpperCase(),
      get id(): string {
        return rawId;
      },
      set id(v: string) {
        if (rawId && nodesById.get(rawId) === node) nodesById.delete(rawId);
        rawId = v;
        if (v) nodesById.set(v, node);
      },
      href: '',
      type: '',
      placeholder: '',
      htmlFor: '',
      get className(): string {
        return rawClassName;
      },
      set className(v: string) {
        rawClassName = v;
        classes.clear();
        for (const c of v.split(/\s+/)) {
          if (c) classes.add(c);
        }
      },
      textContent: '',
      value: '',
      min: '0',
      max: '0',
      step: '1',
      checked: false,
      disabled: false,
      hidden: false,
      tabIndex: 0,
      title: '',
      isConnected: true,
      clientWidth: 1280,
      clientHeight: 760,
      offsetWidth: 120,
      offsetHeight: 28,
      style: {},
      dataset: {},
      attributes: {},
      classes,
      children: [],
      parentNode: null,
      get parentElement(): MockDomNode | null {
        return node.parentNode;
      },
      get firstElementChild(): MockDomNode | null {
        return node.children[0] ?? null;
      },
      listeners,
      classList: {
        toggle(cls: string, force?: boolean): boolean {
          const next = force !== undefined ? force : !classes.has(cls);
          if (next) classes.add(cls);
          else classes.delete(cls);
          rawClassName = Array.from(classes).join(' ');
          return next;
        },
        add(...cls: string[]): void {
          for (const c of cls) classes.add(c);
          rawClassName = Array.from(classes).join(' ');
        },
        remove(...cls: string[]): void {
          for (const c of cls) classes.delete(c);
          rawClassName = Array.from(classes).join(' ');
        },
        contains(cls: string): boolean {
          return classes.has(cls);
        },
      },
      setAttribute(k: string, v: string): void {
        node.attributes[k] = v;
        if (k === 'class') {
          node.className = v;
        }
      },
      getAttribute(k: string): string | null {
        if (k === 'class') return node.className;
        return node.attributes[k] ?? null;
      },
      addEventListener(type: string, fn: (...args: unknown[]) => void): void {
        let set = listeners.get(type);
        if (!set) {
          set = new Set();
          listeners.set(type, set);
        }
        set.add(fn);
      },
      removeEventListener(type: string, fn: (...args: unknown[]) => void): void {
        listeners.get(type)?.delete(fn);
      },
      dispatchEvent(
        evOrType: string | Record<string, unknown>,
        event: Record<string, unknown> = {},
      ): boolean {
        const type =
          typeof evOrType === 'string'
            ? evOrType
            : String((evOrType as { type?: unknown }).type ?? '');
        const set = listeners.get(type);
        if (!set) return true;
        const payload =
          typeof evOrType === 'string'
            ? {
                type,
                target: node,
                preventDefault: () => {},
                stopPropagation: () => {},
                ...event,
              }
            : evOrType;
        for (const fn of Array.from(set)) {
          fn(payload);
        }
        return true;
      },
      click(): void {
        if (node.disabled) return;
        node.dispatchEvent('click');
      },
      contains(target: unknown): boolean {
        if (target === node) return true;
        for (const c of node.children) {
          if (c.contains(target)) return true;
        }
        return false;
      },
      closest(selector: string): MockDomNode | null {
        let cur: MockDomNode | null = node;
        while (cur) {
          if (matchesSimpleSelector(cur, selector)) return cur;
          cur = cur.parentNode;
        }
        return null;
      },
      querySelectorAll(selector: string): MockDomNode[] {
        const matches: MockDomNode[] = [];
        const parts = selector.split(',');
        const walk = (cur: MockDomNode): void => {
          if (parts.some((p) => matchesSimpleSelector(cur, p))) {
            matches.push(cur);
          }
          for (const c of cur.children) walk(c);
        };
        for (const c of node.children) walk(c);
        return matches;
      },
      querySelector(selector: string): MockDomNode | null {
        return node.querySelectorAll(selector)[0] ?? null;
      },
      getBoundingClientRect() {
        return {
          left: 0,
          top: 0,
          right: node.clientWidth,
          bottom: node.clientHeight,
          width: node.clientWidth,
          height: node.clientHeight,
        };
      },
      appendChild(child: MockDomNode): MockDomNode {
        if (child.parentNode) {
          child.parentNode.removeChild(child);
        }
        child.parentNode = node;
        child.isConnected = true;
        node.children.push(child);
        return child;
      },
      append(...nodes: MockDomNode[]): void {
        for (const c of nodes) node.appendChild(c);
      },
      removeChild(child: MockDomNode): MockDomNode {
        const idx = node.children.indexOf(child);
        if (idx >= 0) node.children.splice(idx, 1);
        child.parentNode = null;
        child.isConnected = false;
        return child;
      },
      remove(): void {
        if (node.parentNode) {
          node.parentNode.removeChild(node);
        }
      },
      focus(): void {
        // no-op
      },
      ...(tag.toLowerCase() === 'canvas' ? { getContext: () => gl ?? null } : {}),
      get innerHTML(): string {
        return rawInnerHtml;
      },
      set innerHTML(v: string) {
        rawInnerHtml = v;
        for (const c of node.children) {
          c.parentNode = null;
          c.isConnected = false;
        }
        node.children.length = 0;
      },
    };
    return node;
  };

  const findByTestId = (rootNode: MockDomNode, id: string): MockDomNode | null => {
    if (rootNode.dataset.testid === id) return rootNode;
    for (const c of rootNode.children) {
      const hit = findByTestId(c, id);
      if (hit) return hit;
    }
    return null;
  };

  const collectAllTextAndLabels = (rootNode: MockDomNode): string[] => {
    const out: string[] = [];
    const walk = (cur: MockDomNode): void => {
      if (cur.textContent.length > 0) out.push(cur.textContent);
      if (cur.title.length > 0) out.push(cur.title);
      if (cur.innerHTML.length > 0) out.push(cur.innerHTML);
      const ariaLabel = cur.attributes['aria-label'];
      if (ariaLabel) out.push(ariaLabel);
      const ariaValueText = cur.attributes['aria-valuetext'];
      if (ariaValueText) out.push(ariaValueText);
      for (const c of cur.children) walk(c);
    };
    walk(rootNode);
    return out;
  };

  return {
    makeNode: (tag: string) => buildNode(tag),
    getCreateElementCount: () => createElementCount,
    getCreateElementNsCount: () => createElementNsCount,
    resetCounts: () => {
      createElementCount = 0;
      createElementNsCount = 0;
    },
    findByTestId,
    collectAllTextAndLabels,
    stubGlobalDocument: () => {
      nodesById.clear();
      const head = buildNode('head');
      vi.stubGlobal('document', {
        head,
        activeElement: null,
        addEventListener: () => {},
        removeEventListener: () => {},
        getElementById: (id: string) => nodesById.get(id) ?? null,
        createElement: (tag: string) => {
          createElementCount += 1;
          return buildNode(tag);
        },
        createElementNS: (_ns: string, tag: string) => {
          createElementNsCount += 1;
          return buildNode(tag);
        },
      });
      return { head };
    },
    stubGlobalWindow: (opts) => {
      let nextRafHandle = 1;
      let cancelledRafCount = 0;
      const rafQueue = new Map<number, (nowMs: number) => void>();
      const reqRaf = (cb: (nowMs: number) => void): number => {
        const h = nextRafHandle++;
        rafQueue.set(h, cb);
        return h;
      };
      const cancelRaf = (h: number): void => {
        if (rafQueue.delete(h)) {
          cancelledRafCount += 1;
        }
      };
      vi.stubGlobal('requestAnimationFrame', reqRaf);
      vi.stubGlobal('cancelAnimationFrame', cancelRaf);
      const winObj: Record<string, unknown> = {
        innerWidth: opts?.width ?? 1440,
        innerHeight: opts?.height ?? 900,
        devicePixelRatio: 1,
        addEventListener: () => {},
        removeEventListener: () => {},
        matchMedia: () => ({ matches: false }),
      };
      vi.stubGlobal('window', winObj);
      return {
        winObj,
        getQueuedRafCount: () => rafQueue.size,
        getCancelledRafCount: () => cancelledRafCount,
        flushRaf: (nowMs = 16) => {
          const batch = Array.from(rafQueue.entries());
          rafQueue.clear();
          for (const [, cb] of batch) {
            cb(nowMs);
          }
        },
      };
    },
  };
}

// ============================================================================
// 1. `createIdleRafScheduler` TESTS (IDLE REST, ONE-SHOT, CONTINUOUS & 2D STOP)
// ============================================================================

describe('1. createIdleRafScheduler (idle-at-rest, continuous reasons & Native-2D halting)', () => {
  it('starts idle, schedules 1 coalesced frame on requestFrame(), runs callback once, and immediately returns to idle', () => {
    let nextHandle = 1;
    const queued = new Map<number, (nowMs: number) => void>();
    const cancelled: number[] = [];
    const frames: { nowMs: number; dtMs: number }[] = [];
    let reRequestOnce = false;

    const scheduler = createIdleRafScheduler({
      requestFrameFn: (cb) => {
        const h = nextHandle++;
        queued.set(h, cb);
        return h;
      },
      cancelFrameFn: (h) => {
        cancelled.push(h);
        queued.delete(h);
      },
      onFrame: (nowMs, dtMs) => {
        frames.push({ nowMs, dtMs });
        if (reRequestOnce) {
          reRequestOnce = false;
          scheduler.requestFrame();
        }
      },
    });

    // Starts strictly idle
    expect(scheduler.isActive()).toBe(false);
    expect(scheduler.getContinuousReasons()).toEqual([]);
    expect(queued.size).toBe(0);

    // requestFrame() coalesces duplicate requests into 1 scheduled frame
    scheduler.requestFrame();
    scheduler.requestFrame();
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // Execute the single frame -> callback runs once and scheduler immediately returns to idle
    const [h1, cb1] = Array.from(queued.entries())[0]!;
    queued.delete(h1);
    cb1(100);
    expect(frames).toEqual([{ nowMs: 100, dtMs: 0 }]);
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);

    // Re-entrant requestFrame() inside onFrame schedules exactly 1 follow-up frame, then returns to idle
    reRequestOnce = true;
    scheduler.requestFrame();
    expect(scheduler.isActive()).toBe(true);
    const [h2, cb2] = Array.from(queued.entries())[0]!;
    queued.delete(h2);
    cb2(116);
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    const [h3, cb3] = Array.from(queued.entries())[0]!;
    queued.delete(h3);
    cb3(132);
    expect(frames[frames.length - 1]).toEqual({ nowMs: 132, dtMs: 16 });
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);
    expect(cancelled).toEqual([]);
  });

  it("keeps active while setContinuousReason('orbit', true) is active and immediately returns to idle on false", () => {
    let nextHandle = 1;
    const queued = new Map<number, (nowMs: number) => void>();
    const cancelled: number[] = [];
    const frames: { nowMs: number; dtMs: number }[] = [];

    const scheduler = createIdleRafScheduler({
      requestFrameFn: (cb) => {
        const h = nextHandle++;
        queued.set(h, cb);
        return h;
      },
      cancelFrameFn: (h) => {
        cancelled.push(h);
        queued.delete(h);
      },
      onFrame: (nowMs, dtMs) => {
        frames.push({ nowMs, dtMs });
      },
    });

    scheduler.setContinuousReason('orbit', true);
    expect(scheduler.isActive()).toBe(true);
    expect(scheduler.getContinuousReasons()).toEqual(['orbit']);
    expect(queued.size).toBe(1);

    // Tick 1 -> re-queues automatically because 'orbit' is still active
    const [h1, cb1] = Array.from(queued.entries())[0]!;
    queued.delete(h1);
    cb1(200);
    expect(frames).toEqual([{ nowMs: 200, dtMs: 0 }]);
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // Tick 2 with large timestamp gap -> dtMs clamped safely to <= 100 ms
    const [h2, cb2] = Array.from(queued.entries())[0]!;
    queued.delete(h2);
    cb2(950);
    expect(frames[frames.length - 1]).toEqual({ nowMs: 950, dtMs: 100 });
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // Add second reason ('camera_fly'), clear 'orbit' -> still active until all reasons cleared
    scheduler.setContinuousReason('camera_fly', true);
    expect([...scheduler.getContinuousReasons()].sort()).toEqual(['camera_fly', 'orbit']);

    scheduler.setContinuousReason('orbit', false);
    expect(scheduler.isActive()).toBe(true);
    expect(scheduler.getContinuousReasons()).toEqual(['camera_fly']);

    // Clear final reason -> immediately cancels pending RAF and returns to idle
    scheduler.setContinuousReason('camera_fly', false);
    expect(scheduler.isActive()).toBe(false);
    expect(scheduler.getContinuousReasons()).toEqual([]);
    expect(queued.size).toBe(0);
    expect(cancelled.length).toBeGreaterThanOrEqual(1);
  });

  it('immediately cancels pending RAF & continuous reasons on stop()/dispose() (Native-2D halt) and ignores post-dispose wakes', () => {
    let nextHandle = 1;
    const queued = new Map<number, (nowMs: number) => void>();
    const cancelled: number[] = [];
    let frameCount = 0;

    const scheduler = createIdleRafScheduler({
      requestFrameFn: (cb) => {
        const h = nextHandle++;
        queued.set(h, cb);
        return h;
      },
      cancelFrameFn: (h) => {
        cancelled.push(h);
        queued.delete(h);
      },
      onFrame: () => {
        frameCount += 1;
      },
    });

    // Simulate active 3D view with both one-shot and continuous orbit/fly reasons
    scheduler.requestFrame();
    scheduler.setContinuousReason('orbit', true);
    scheduler.setContinuousReason('camera_fly', true);
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // Switching to Native-2D view calls stop() -> immediately cancels RAF & guarantees isActive() === false
    scheduler.stop();
    expect(scheduler.isActive()).toBe(false);
    expect(scheduler.getContinuousReasons()).toEqual([]);
    expect(queued.size).toBe(0);
    expect(cancelled.length).toBe(1);
    expect(frameCount).toBe(0);

    // Returning to a 3D view can cleanly wake again after stop()
    scheduler.requestFrame();
    expect(scheduler.isActive()).toBe(true);
    expect(queued.size).toBe(1);

    // dispose() permanently cancels pending RAF and suppresses all subsequent wakes
    scheduler.dispose();
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);
    expect(cancelled.length).toBe(2);

    scheduler.requestFrame();
    scheduler.setContinuousReason('orbit', true);
    expect(scheduler.isActive()).toBe(false);
    expect(queued.size).toBe(0);
  });

  it('switches from 3D Macro to Native-2D Views 5-7 inside createSigmaSpatialApp and immediately halts RAF with 0 B atlas', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    const win = harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'macro',
      });
      const debug = app.getDebugHandle();

      // View 1 (Macro, 3D) queues a single initial render frame
      expect(debug.getSnapshot().viewId).toBe('macro');
      expect(debug.getSnapshot().viewKind).toBe('3d');
      expect(debug.rafActive).toBe(true);
      expect(win.getQueuedRafCount()).toBe(1);

      // Switching immediately to View 5 (`masks`, Native-2D) cancels pending RAF without even ticking!
      for (const view2d of SIGMA_NATIVE_2D_VIEW_IDS) {
        const snap = debug.setView(view2d);
        expect(snap.viewId).toBe(view2d);
        expect(snap.viewKind).toBe('2d');
        expect(snap.rafActive).toBe(false);
        expect(debug.rafActive).toBe(false);
        expect(snap.atlasByteLength).toBe(0);
        expect(snap.atlasKey).toBeNull();
        expect(win.getQueuedRafCount()).toBe(0);
        expect(debug.getActiveScene()).toBeNull();
      }
      expect(win.getCancelledRafCount()).toBeGreaterThanOrEqual(1);

      // Switching back to 3D View 2 (`representation`) queues 1 frame, then settles to rafActive === false after 1 tick
      const snap3d = debug.setView('representation');
      expect(snap3d.viewKind).toBe('3d');
      expect(snap3d.atlasByteLength).toBe(131_072);
      expect(debug.rafActive).toBe(true);

      win.flushRaf(32);
      expect(debug.rafActive).toBe(false);
      expect(debug.getSnapshot().rafActive).toBe(false);
      expect(win.getQueuedRafCount()).toBe(0);

      app.destroy();
      expect(win.winObj.__sigmaSpatialDebug).toBeUndefined();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 2. `createAtlasUploadTracker` DUAL-HASH `RG32F` DEDUP TESTS
// ============================================================================

describe('2. createAtlasUploadTracker dual-hash RG32F upload deduplication', () => {
  it('uploads once on first key, skips identical keys (skipCount++, uploadCount stays 1), and re-uploads on 1-texel R or G change', () => {
    const tracker = createAtlasUploadTracker();

    // Clean initial state
    expect(tracker.getLastAtlasKey()).toBeNull();
    expect(tracker.getUploadCount()).toBe(0);
    expect(tracker.getSkipCount()).toBe(0);
    expect(tracker.getStats()).toEqual({ uploadCount: 0, skipCount: 0, lastKey: null });

    // Null atlas (Native-2D Views 5-7) never uploads or increments skipCount
    expect(tracker.shouldUpload(null)).toBe(false);
    expect(tracker.getUploadCount()).toBe(0);
    expect(tracker.getSkipCount()).toBe(0);

    // Build a real RG32F value atlas (16x16 = 256 texels, 2 Float32 channels per texel)
    const atlas = createRg32fAtlas(16, 16);
    for (let i = 0; i < 16 * 16; i += 1) {
      atlas.data[i * 2] = (i - 128) * 0.0125;
      atlas.data[i * 2 + 1] = i % 3 === 0 ? 1.0 : 0.0;
    }

    const key1 = computeSigmaAtlasContentKey(atlas);
    expect(key1.length).toBeGreaterThan(16);

    // First upload -> true, uploadCount = 1, skipCount = 0
    expect(tracker.shouldUpload(key1)).toBe(true);
    expect(tracker.getUploadCount()).toBe(1);
    expect(tracker.getSkipCount()).toBe(0);
    expect(tracker.getLastAtlasKey()).toBe(key1);

    // recordUpload() with already-recorded key is idempotent
    tracker.recordUpload(key1);
    expect(tracker.getUploadCount()).toBe(1);

    // Repeated identical key (orbit/hover frames) -> false, skipCount increments, uploadCount stays 1
    expect(tracker.shouldUpload(key1)).toBe(false);
    expect(tracker.shouldUpload(key1)).toBe(false);
    expect(tracker.shouldUpload(key1)).toBe(false);
    expect(tracker.getUploadCount()).toBe(1);
    expect(tracker.getSkipCount()).toBe(3);

    // Round-trip through null atlas and back to same key -> still skips (uploadCount stays 1)
    expect(tracker.shouldUpload(null)).toBe(false);
    expect(tracker.shouldUpload(key1)).toBe(false);
    expect(tracker.getUploadCount()).toBe(1);
    expect(tracker.getSkipCount()).toBe(4);

    // Mutate 1 single texel R-channel value by a tiny delta -> distinct dual-hash key -> uploadCount = 2
    atlas.data[42 * 2] = atlas.data[42 * 2]! + 1e-5;
    const keyAfterRChange = computeSigmaAtlasContentKey(atlas);
    expect(keyAfterRChange).not.toBe(key1);
    expect(tracker.shouldUpload(keyAfterRChange)).toBe(true);
    expect(tracker.getUploadCount()).toBe(2);
    expect(tracker.getSkipCount()).toBe(4);
    expect(tracker.getLastAtlasKey()).toBe(keyAfterRChange);

    // Mutate 1 single texel G-channel mask flag (0.0 -> 1.0) -> distinct dual-hash key -> uploadCount = 3
    atlas.data[7 * 2 + 1] = 1.0;
    const keyAfterGChange = computeSigmaAtlasContentKey(atlas);
    expect(keyAfterGChange).not.toBe(keyAfterRChange);
    expect(tracker.shouldUpload(keyAfterGChange)).toBe(true);
    expect(tracker.getUploadCount()).toBe(3);
    expect(tracker.getSkipCount()).toBe(4);

    // WebGL2 context loss/restore reset() clears lastKey (preserving cumulative counts) so restore re-uploads
    tracker.reset();
    expect(tracker.getLastAtlasKey()).toBeNull();
    expect(tracker.getUploadCount()).toBe(3);
    expect(tracker.getSkipCount()).toBe(4);
    expect(tracker.shouldUpload(keyAfterGChange)).toBe(true);
    expect(tracker.getUploadCount()).toBe(4);
  });

  it('deduplicates deterministic live 3D scene atlasContentKey across repeated builds and detects view/scale changes', () => {
    const session = createSampleSession();
    const tracker = createAtlasUploadTracker();

    const macroA = buildSigmaSpatialScene('macro', session);
    const macroB = buildSigmaSpatialScene('macro', session);
    expect(macroA.atlasContentKey).toBe(macroB.atlasContentKey);

    expect(tracker.shouldUpload(macroA.atlasContentKey)).toBe(true);
    expect(tracker.shouldUpload(macroB.atlasContentKey)).toBe(false);
    expect(tracker.getUploadCount()).toBe(1);
    expect(tracker.getSkipCount()).toBe(1);

    const reprScene = buildSigmaSpatialScene('representation', session);
    expect(reprScene.atlasContentKey).not.toBe(macroA.atlasContentKey);
    expect(tracker.shouldUpload(reprScene.atlasContentKey)).toBe(true);
    expect(tracker.getUploadCount()).toBe(2);
  });
});

// ============================================================================
// 3. `buildSigmaSwitcherEntries` 6-MODEL REGISTRY ADAPTER TESTS
// ============================================================================

describe('3. buildSigmaSwitcherEntries (7-model navigation without mutating MODEL_REGISTRY)', () => {
  const expectedIds = ['nano', 'twotower', 'diffusion', 'uni', 'dory', 'sigma', 'tt209m'] as const;

  it('returns 7 frozen entries without mutating MODEL_REGISTRY and resolves valid paths for / and /glassweights/', () => {
    const registrySnapshotBefore = MODEL_REGISTRY.map((e) => ({ ...e }));
    const entriesRoot = buildSigmaSwitcherEntries('/');
    const entriesSubpath = buildSigmaSwitcherEntries('/glassweights/');

    // MODEL_REGISTRY remains completely untouched
    expect(MODEL_REGISTRY).toHaveLength(registrySnapshotBefore.length);
    expect(MODEL_REGISTRY.map((e) => ({ ...e }))).toEqual(registrySnapshotBefore);

    for (const entries of [entriesRoot, entriesSubpath]) {
      expect(Object.isFrozen(entries)).toBe(true);
      expect(entries).toHaveLength(7);
      expect(entries.map((e) => e.id as string)).toEqual([...expectedIds]);

      const sigmaEntry = entries[5]!;
      expect(sigmaEntry.id as string).toBe('sigma');
      expect(sigmaEntry.pathSuffix).toBe(SIGMA_STANDALONE_MODEL_META.pathSuffix);
      expect(sigmaEntry.testId as string).toBe('nav-to-sigma');
      expect(sigmaEntry.shortLabel.length).toBeGreaterThan(0);
      expect(sigmaEntry.title.length).toBeGreaterThan(0);
      expect(sigmaEntry.subtitle.length).toBeGreaterThan(0);
    }

    // Valid resolved paths for root `/`
    expect(entriesRoot.map((e) => resolveModelHref('/', e))).toEqual([
      '/',
      '/twotower/',
      '/diffusion/',
      '/uni/',
      '/dory/',
      '/sigma/',
      '/tt209m/',
    ]);

    // Valid resolved paths for GitHub Pages subpath `/glassweights/`
    expect(entriesSubpath.map((e) => resolveModelHref('/glassweights/', e))).toEqual([
      '/glassweights/',
      '/glassweights/twotower/',
      '/glassweights/diffusion/',
      '/glassweights/uni/',
      '/glassweights/dory/',
      '/glassweights/sigma/',
      '/glassweights/tt209m/',
    ]);

    // Valid relative paths for `../` fallback
    expect(entriesRoot.map((e) => resolveModelHref('../', e))).toEqual([
      '../',
      '../twotower/',
      '../diffusion/',
      '../uni/',
      '../dory/',
      '../sigma/',
      '../tt209m/',
    ]);
  });

  it('is idempotent when passed a registry that already contains sigma (post-SIGMA7 zero duplicates)', () => {
    const sevenEntries = buildSigmaSwitcherEntries();
    const postSigma7 = buildSigmaSwitcherEntries(sevenEntries as readonly ModelEntryMeta[]);
    expect(postSigma7).toBe(sevenEntries);
    expect(postSigma7).toHaveLength(7);
    expect(postSigma7.filter((e) => (e.id as string) === 'sigma')).toHaveLength(1);
  });
});

// ============================================================================
// 4. MODE D COOPERATIVE `requestGenId` CANCELLATION & STALE-WRITE SUPPRESSION
// ============================================================================

describe('4. Mode D cooperative requestGenId cancellation & stale-write suppression (Guard #6)', () => {
  it('cancels cooperative Mode D run mid-flight when requestGenId increments and suppresses ALL stale progress & branch writes', async () => {
    const session = createSigmaSession({
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: SAMPLE_PROMPT,
    });
    const branch = session.getActiveBranch();

    // Snapshot clean pre-run branch state
    const initialMode = branch.mode;
    const initialStepIndex = branch.stepIndex;
    const initialReplayLen = branch.replayLog.length;
    const initialKvLen = branch.kvCache.materializedLen;
    const initialCoord = branch.lastCoord;
    expect(branch.lastModeDResult).toBeUndefined();

    const token = session.createCancellationToken();
    const runGenId = token.requestGenId;
    expect(runGenId).toBeGreaterThan(0);

    let progressBeforeCancel = 0;
    let staleProgressAfterCancel = 0;
    let cancelTriggered = false;
    let cancelledGenId = -1;

    const outcome = await session.runModeDCooperativeOnBranch({
      candidateTokenIds: SAMPLE_MODED_CANDIDATE,
      kappaFb: 2,
      kDiff: 16,
      kRec: 4,
      sliceBudgetMs: 0.01,
      cancellation: token,
      onProgress: (p: SigmaModeDProgress) => {
        if (cancelTriggered) {
          staleProgressAfterCancel += 1;
          return;
        }
        expect(p.requestGenId).toBe(runGenId);
        progressBeforeCancel += 1;
        // Increment requestGenId mid-run to cancel this cooperative execution!
        cancelTriggered = true;
        cancelledGenId = session.nextRequestGenId();
      },
    });

    expect(cancelTriggered).toBe(true);
    expect(progressBeforeCancel).toBe(1);
    expect(staleProgressAfterCancel).toBe(0);
    expect(cancelledGenId).toBeGreaterThan(runGenId);
    expect(session.currentRequestGenId()).toBe(cancelledGenId);
    expect(token.isCancelled()).toBe(true);

    // Run MUST report cancelled with ZERO stale writes onto the branch
    expect(outcome.cancelled).toBe(true);
    expect(outcome.result.cancelled).toBe(true);
    expect(outcome.invariantReport).toBeNull();
    expect(branch.lastModeDResult).toBeUndefined();
    expect(branch.mode).toBe(initialMode);
    expect(branch.stepIndex).toBe(initialStepIndex);
    expect(branch.replayLog.length).toBe(initialReplayLen);
    expect(branch.kvCache.materializedLen).toBe(initialKvLen);
    expect(branch.lastCoord).toBe(initialCoord);
  });

  it('supersedes an in-flight Mode D run cleanly when a newer requestGenId starts, writing ONLY the newer result', async () => {
    const session = createSigmaSession({
      modelScale: '3b',
      mode: 'A',
      promptTokenIds: SAMPLE_PROMPT,
    });
    const branch = session.getActiveBranch();

    const token1 = session.createCancellationToken();
    let staleProgressFromRun1 = 0;
    let run2Promise: ReturnType<SigmaSession['runModeDCooperativeOnBranch']> | null = null;
    let token2GenId = -1;

    const run1Promise = session.runModeDCooperativeOnBranch({
      candidateTokenIds: SAMPLE_MODED_CANDIDATE,
      kappaFb: 2,
      kDiff: 16,
      kRec: 4,
      sliceBudgetMs: 0.01,
      cancellation: token1,
      onProgress: () => {
        if (run2Promise !== null) {
          staleProgressFromRun1 += 1;
          return;
        }
        // Issue newer generation mid-run -> automatically invalidates token1!
        const token2 = session.createCancellationToken();
        token2GenId = token2.requestGenId;
        run2Promise = session.runModeDCooperativeOnBranch({
          candidateTokenIds: [64, 67, 70, 75, 78, 82],
          kappaFb: 1,
          kDiff: 2,
          kRec: 1,
          sliceBudgetMs: 8,
          cancellation: token2,
        });
      },
    });

    const outcome1 = await run1Promise;
    expect(run2Promise).not.toBeNull();
    const outcome2 = await run2Promise!;

    expect(outcome1.cancelled).toBe(true);
    expect(staleProgressFromRun1).toBe(0);
    expect(outcome2.cancelled).toBe(false);
    expect(outcome2.result.cancelled).toBe(false);
    expect(outcome2.result.requestGenId).toBe(token2GenId);
    expect(outcome2.result.candidateLen).toBe(6);
    expect(branch.lastModeDResult).toBe(outcome2.result);
    expect(branch.mode).toBe('D');
  });

  it('cancels in-flight debugHandle.runModeDAsync cleanly via debugHandle.cancelModeD() inside createSigmaSpatialApp', async () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'mode_d',
      });
      const debug = app.getDebugHandle();

      expect(debug.getSnapshot().viewId).toBe('mode_d');
      expect(debug.rafActive).toBe(false);
      const genBefore = debug.getSnapshot().modeDRequestGenId;

      const runPromise = debug.runModeDAsync({
        lCand: 8,
        kappaFb: 2,
        sliceBudgetMs: 0.01,
      });

      expect(debug.getSnapshot().modeDRunning).toBe(true);
      const genDuring = debug.getSnapshot().modeDRequestGenId;
      expect(genDuring).toBeGreaterThan(genBefore);

      // Cancel mid-run via debug handle
      const afterCancelSnap = debug.cancelModeD();
      expect(afterCancelSnap.modeDRunning).toBe(false);
      expect(afterCancelSnap.modeDRequestGenId).toBeGreaterThan(genDuring);

      const outcome = await runPromise;
      expect(outcome.cancelled).toBe(true);
      expect(outcome.result).toBeNull();
      expect(debug.getSnapshot().modeDRunning).toBe(false);
      expect(debug.rafActive).toBe(false);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 5. VIEW CONTROL BUDGET (`<= 3`), CLEAN UI STRINGS & STATIC AST AUDIT
// ============================================================================

describe('5. View control budget (<= 3 primary controls) & clean UI strings audit', () => {
  it('enforces 7 Hybrid C+ views (4 3D + 3 2D), 384 KiB <= 512 KiB atlas budget, and <= 3 primary controls per view', () => {
    expect(SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW).toBe(3);
    expect(SIGMA_VIEW_DESCRIPTORS).toHaveLength(7);
    expect(SIGMA_SPATIAL_3D_VIEW_IDS).toEqual(['macro', 'representation', 'steering', 'formation']);
    expect(SIGMA_NATIVE_2D_VIEW_IDS).toEqual(['masks', 'spec_kv', 'mode_d']);

    let totalAtlasBytes = 0;
    for (const desc of SIGMA_VIEW_DESCRIPTORS) {
      expect(desc.primaryControls.length).toBeGreaterThanOrEqual(1);
      expect(desc.primaryControls.length).toBeLessThanOrEqual(SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW);

      // Clean strings in every view descriptor
      for (const s of [desc.label, desc.shortLabel, desc.description, ...desc.primaryControls]) {
        expect(findForbiddenSigmaString(s)).toBeNull();
      }

      if (desc.kind === '3d') {
        expect(desc.atlasBudgetBytes).toBe(desc.atlasWidth * desc.atlasHeight * 8);
        expect(desc.atlasBudgetBytes).toBeGreaterThan(0);
        totalAtlasBytes += desc.atlasBudgetBytes;
      } else {
        expect(desc.atlasWidth).toBe(0);
        expect(desc.atlasHeight).toBe(0);
        expect(desc.atlasBudgetBytes).toBe(0);
      }
    }

    expect(totalAtlasBytes).toBe(SIGMA_EXPECTED_4VIEW_ATLAS_BYTES);
    expect(totalAtlasBytes).toBeLessThanOrEqual(SIGMA_MAX_TOTAL_ATLAS_BYTES);

    // Also verify mounted DOM header sub-strip renders strictly <= 3 primary controls for every view
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();
    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, { baseUrl: '/' });
      const primaryHost = harness.findByTestId(host, 'sigma-primary-controls');
      expect(primaryHost).not.toBeNull();

      for (const desc of SIGMA_VIEW_DESCRIPTORS) {
        const viewPanel = primaryHost!.children.find((c) => c.dataset.viewControls === desc.id);
        expect(viewPanel, `Missing primary control panel for view "${desc.id}"`).toBeDefined();
        const ctrlGroups = viewPanel!.children.filter((c) =>
          c.classList.contains('sigma-ctrl-group'),
        );
        expect(ctrlGroups.length).toBeGreaterThanOrEqual(1);
        expect(ctrlGroups.length).toBeLessThanOrEqual(SIGMA_MAX_PRIMARY_CONTROLS_PER_VIEW);
      }

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('emits ZERO forbidden strings (Infinity, ∞, NaN, undefined) across all 4 3D scenes & all 5 Native-2D surfaces', () => {
    const session = createSampleSession();

    // 1. All 4 True-3D views across key sub-stages, subtabs & data sources
    const scenes: readonly SigmaSpatialScene[] = [
      buildSigmaSpatialScene('macro', session, { ablateLayerIndex: 26 }),
      buildSigmaSpatialScene('representation', session, { stage: 'readout', showA11Proof: true }),
      buildSigmaSpatialScene('representation', session, { stage: 'unfold' }),
      buildSigmaSpatialScene('representation', session, { stage: 'geometry' }),
      buildSigmaSpatialScene('steering', session, { subtab: 'cfg', w: 2.5, tau: 0.75 }),
      buildSigmaSpatialScene('steering', session, { subtab: 'score_temp', w: 1.0, tau: 0.25 }),
      buildSigmaSpatialScene('steering', session, { subtab: 'self_cond' }),
      buildSigmaSpatialScene('steering', session, { subtab: 'sampler', samplerKind: 'U1_ddpm' }),
      buildSigmaSpatialScene('formation', session, {
        zAxisMode: 'trajectory',
        source: 'ExactMiniature',
      }),
      buildSigmaSpatialScene('formation', session, {
        zAxisMode: 'stability',
        source: 'AnalyticPosterior',
        showParadigmCompare: true,
      }),
    ];

    const sceneViolations: string[] = [];
    for (const scene of scenes) {
      for (const txt of collectSceneUiStrings(scene)) {
        const hit = findForbiddenSigmaString(txt);
        if (hit !== null) {
          sceneViolations.push(`${scene.viewId}: forbidden "${hit}" in "${txt.slice(0, 80)}"`);
        }
      }
    }
    expect(sceneViolations).toEqual([]);

    // 2. All 5 Native-2D instruments (Views 5, 6, 7 + View 3 paired A-16 disk & A-37 quadrant)
    const chartsAudit = collectCharts2DTextAudit(session);
    expect(chartsAudit.totalSurfacesAudited).toBeGreaterThanOrEqual(16);
    expect(chartsAudit.totalForbiddenHits).toBe(0);
    expect(chartsAudit.ok).toBe(true);

    // 3. Direct sanitizer verification for forbidden edge inputs
    expect(findForbiddenSigmaString('Infinity')).toBe('Infinity');
    expect(findForbiddenSigmaString('x -> ∞')).toBe('∞');
    expect(findForbiddenSigmaString('val=NaN')).toBe('NaN');
    expect(findForbiddenSigmaString('label undefined')).toBe('undefined');
    expect(sanitizeSigmaOverlayText('Infinity / ∞ / NaN / undefined')).not.toMatch(
      /Infinity|∞|\bNaN\b|\bundefined\b/i,
    );
  });

  it('statically scans ALL string literals and UI templates in src/sigma/app/*.ts & src/sigma/scene/*.ts for ZERO forbidden DOM literals', () => {
    const filesToScan = [
      ...collectTsFilesRecursive(SIGMA_APP_DIR),
      ...collectTsFilesRecursive(SIGMA_SCENE_DIR),
    ];
    expect(filesToScan.length).toBeGreaterThanOrEqual(14);

    const violations: string[] = [];

    const isTypeofUndefinedComparison = (node: ts.Node): boolean => {
      const parent = node.parent;
      if (!parent || !ts.isBinaryExpression(parent)) return false;
      const op = parent.operatorToken.kind;
      const isEqCheck =
        op === ts.SyntaxKind.EqualsEqualsEqualsToken ||
        op === ts.SyntaxKind.ExclamationEqualsEqualsToken ||
        op === ts.SyntaxKind.EqualsEqualsToken ||
        op === ts.SyntaxKind.ExclamationEqualsToken;
      if (!isEqCheck) return false;
      const other = parent.left === node ? parent.right : parent.left;
      return ts.isTypeOfExpression(other);
    };

    const isInsideForbiddenDetectorFunction = (node: ts.Node): boolean => {
      let cur: ts.Node | undefined = node.parent;
      while (cur) {
        if (
          ts.isFunctionDeclaration(cur) &&
          cur.name !== undefined &&
          (cur.name.text === 'findForbiddenSigmaString' ||
            cur.name.text === 'auditHtmlSvgMarkup')
        ) {
          return true;
        }
        cur = cur.parent;
      }
      return false;
    };

    for (const filePath of filesToScan) {
      const relFile = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');
      const sf = ts.createSourceFile(filePath, raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);

      const visit = (node: ts.Node): void => {
        if (
          ts.isStringLiteral(node) ||
          ts.isNoSubstitutionTemplateLiteral(node) ||
          ts.isTemplateHead(node) ||
          ts.isTemplateMiddle(node) ||
          ts.isTemplateTail(node)
        ) {
          const hit = findForbiddenSigmaString(node.text);
          if (
            hit !== null &&
            !(hit === 'undefined' && isTypeofUndefinedComparison(node)) &&
            !isInsideForbiddenDetectorFunction(node)
          ) {
            const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
            violations.push(`${relFile}:${line + 1} -> forbidden "${hit}" in ${JSON.stringify(node.text)}`);
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }

    expect(violations).toEqual([]);
  });
});

// ============================================================================
// 6. CLEAN-ROOM BOUNDARY ISOLATION & STATIC CSS CLASS COVERAGE GUARDRAILS
// ============================================================================

describe('6. Clean-room boundary isolation & static CSS class coverage guardrails', () => {
  const nodeBuiltinSet = new Set<string>([
    ...builtinModules,
    ...builtinModules.map((m) => (m.startsWith('node:') ? m.slice(5) : `node:${m}`)),
  ]);

  const allowedExternalModules = new Set<string>([
    'src/render/camera',
    'src/render/glassCamera',
    'src/render/glassPasses',
    'src/render/device',
    'src/render/linePacking',
    'src/render/lines',
    'src/render/pick',
    'src/render/primitives',
    'src/render/ribbons',
    'src/render/sheetFrame',
    'src/render/sheets',
    'src/render/solids',
    'src/scene/atlasPacker',
    'src/shared/a11y',
    'src/shared/format',
    'src/shared/modelRegistry',
    'src/shared/modelSwitcher',
    'src/shared/modelSwitcher.css',
    'src/shared/overlayLayout',
    'src/shared/playback',
  ]);

  it('enforces clean-room import isolation across src/sigma/app/* and all src/sigma/**/*.ts (ZERO sibling, Nano, or Node built-in imports)', () => {
    const sigmaFiles = collectTsFilesRecursive(SIGMA_ROOT);
    const appFiles = collectTsFilesRecursive(SIGMA_APP_DIR);
    expect(appFiles.length).toBeGreaterThanOrEqual(8);
    expect(sigmaFiles.length).toBeGreaterThanOrEqual(25);

    const siblingRe = /^src\/(?:twotower|diffusion|uni|dory)(?:\/|$)/i;
    const forbiddenNanoRe =
      /^src\/(?:main|scene\/sheetInspector|scene\/spine|ui\/.+|model\/.+|math\/.+|story\/.+)$/i;

    const violations: string[] = [];

    for (const filePath of sigmaFiles) {
      const relFile = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');
      const specifiers = extractTsModuleSpecifiers(raw, filePath);

      for (const spec of specifiers) {
        if (spec.startsWith('node:') || nodeBuiltinSet.has(spec)) {
          violations.push(`${relFile}: forbidden Node built-in import "${spec}"`);
          continue;
        }
        if (!spec.startsWith('.')) {
          violations.push(`${relFile}: forbidden bare / external runtime import "${spec}"`);
          continue;
        }

        const resolvedPath = toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec)));
        const normalized = resolvedPath.endsWith('.css')
          ? resolvedPath
          : resolvedPath.replace(/\.(?:[cm]?ts|[cm]?js|tsx|jsx)$/i, '');

        if (normalized.startsWith('src/sigma/')) {
          continue;
        }

        if (siblingRe.test(normalized)) {
          violations.push(`${relFile}: forbidden sibling visualizer import "${normalized}"`);
        } else if (forbiddenNanoRe.test(normalized)) {
          violations.push(`${relFile}: forbidden Nano/shared-core import "${normalized}"`);
        } else if (!allowedExternalModules.has(normalized)) {
          violations.push(`${relFile}: import "${normalized}" is outside the Sigma shared allowlist`);
        }
      }

      // Also verify zero ambient Math.random() calls in src/sigma/**
      const stripped = stripComments(raw);
      if (/\bMath\.random\s*\(/.test(stripped) || findAstMathRandomAccesses(raw, filePath) > 0) {
        violations.push(`${relFile}: forbidden Math.random() call`);
      }
    }

    expect(violations).toEqual([]);
  });

  it('verifies key semantic CSS classes across spatialApp, charts2d, timelineDock, researchDrawer & spatialOverlay are defined in spatial.css', () => {
    const spatialCssPath = resolve(SIGMA_APP_DIR, 'spatial.css');
    const spatialCssRaw = readFileSync(spatialCssPath, 'utf8');
    const spatialCss = spatialCssRaw.replace(/\/\*[\s\S]*?\*\//g, '');

    // Zero external CSS @import or remote http(s) url(...) leaks
    expect(spatialCss).not.toMatch(/@import\b/i);
    expect(spatialCss).not.toMatch(/url\(\s*['"]?https?:/i);

    // Light editorial drafting-table palette & root mount selectors
    expect(SIGMA_APP_THEME).toBe('light');
    expect(SIGMA_BG_HEX).toBe('#F7F8FA');
    expect(spatialCss).toMatch(/--sigma-bg\s*:\s*#f7f8fa/i);
    expect(spatialCss).toMatch(/#sigma-app-root[\s\S]*?height\s*:\s*100%/);
    expect(spatialCss).toMatch(/#app[\s\S]*?height\s*:\s*100%/);

    // Explicit visual separation between calm Lawful Probes and Crimson Fault Lab
    expect(spatialCss).toContain("[data-zone='lawful_probe']");
    expect(spatialCss).toContain("[data-zone='crimson_fault_lab']");

    const spatialCssClasses = new Set<string>();
    for (const m of spatialCss.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      spatialCssClasses.add(m[1]!);
    }

    // Extract charts2d.ts embedded editorial stylesheet classes as well
    const chartsSrc = readFileSync(resolve(SIGMA_APP_DIR, 'charts2d.ts'), 'utf8');
    const c2dStyleMatch = chartsSrc.match(/style\.textContent\s*=\s*`([\s\S]*?)`;/);
    expect(c2dStyleMatch).not.toBeNull();
    const chartsCssClasses = new Set<string>();
    for (const m of c2dStyleMatch![1]!.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      chartsCssClasses.add(m[1]!);
    }
    const combinedCssClasses = new Set<string>([...spatialCssClasses, ...chartsCssClasses]);

    // 1. Key semantic classes from each of the 5 app modules must exist in spatial.css
    const keySemanticClassesByFile: Readonly<Record<string, readonly string[]>> = {
      'spatialApp.ts': [
        'sigma-app-shell',
        'sigma-topbar',
        'sigma-topbar-main',
        'sigma-topbar-left',
        'sigma-brand',
        'sigma-brand-mark',
        'sigma-brand-sub',
        'sigma-switcher-host',
        'sigma-view-tablist',
        'sigma-view-tablist-sep',
        'sigma-view-tab',
        'sigma-view-tab-num',
        'sigma-view-tab-lbl',
        'sigma-view-tab-tag',
        'sigma-topbar-actions',
        'sigma-header-btn',
        'sigma-header-btn--drawer',
        'sigma-header-btn--tour',
        'sigma-controls-bar',
        'sigma-controls-primary',
        'sigma-controls-meta',
        'sigma-view-meta-pill',
        'sigma-action-btn',
        'sigma-view-ctrl-group',
        'sigma-ctrl-group',
        'sigma-ctrl-label',
        'sigma-seg',
        'sigma-seg-btn',
        'sigma-slider-wrap',
        'sigma-slider',
        'sigma-slider-val',
        'sigma-workspace',
        'sigma-stage-column',
        'sigma-stage-area',
        'sigma-3d-row',
        'sigma-3d-viewport',
        'sigma-webgl-canvas',
        'sigma-webgl-fallback',
        'sigma-stage-action-strip',
        'sigma-stage-pill-row',
        'sigma-stage-pill-btn',
        'sigma-camera-hint',
        'sigma-view3-rail',
        'sigma-view3-sampler-bar',
        'sigma-view3-panel-slot',
        'sigma-2d-stage',
        'sigma-dock-host',
        'is-active',
        'is-dragging',
        'has-drawer-open',
      ],
      'charts2d.ts': ['sigma-c2d-badge', 'sigma-c2d-compact'],
      'timelineDock.ts': [
        'sigma-timeline-dock-wrap',
        'sigma-switch-banner',
        'sigma-switch-banner-tag',
        'sigma-switch-banner-text',
        'sigma-switch-banner-actions',
        'sigma-switch-btn',
        'sigma-switch-btn--primary',
        'sigma-switch-dismiss',
        'sigma-timeline-dock',
        'sigma-clock-group',
        'sigma-clock-label',
        'sigma-dock-slider',
        'sigma-dock-slider--win',
        'sigma-clock-val',
        'sigma-dock-transport',
        'sigma-dock-btn',
        'sigma-dock-btn--icon',
        'sigma-dock-btn--accent',
        'sigma-dock-btn--loop',
        'sigma-dock-sep',
        'sigma-prefix-track',
        'sigma-prefix-hist',
        'sigma-prefix-pend',
        'sigma-branch-group',
        'sigma-branch-pills',
        'sigma-branch-slot',
        'sigma-branch-pill',
        'sigma-branch-fault-dot',
        'sigma-branch-name',
        'sigma-branch-meta',
        'sigma-branch-evict',
        'sigma-dock-ram-pill',
        'is-active',
        'is-fault',
        'is-playing',
      ],
      'researchDrawer.ts': [
        'sigma-research-drawer',
        'sigma-drawer-header',
        'sigma-drawer-title-wrap',
        'sigma-drawer-title',
        'sigma-drawer-zone-badge',
        'sigma-drawer-close-btn',
        'sigma-drawer-tablist',
        'sigma-drawer-tab',
        'sigma-drawer-body',
        'sigma-drawer-panel',
        'sigma-drawer-card',
        'sigma-drawer-card-head',
        'sigma-drawer-card-title',
        'sigma-drawer-chip',
        'sigma-drawer-chip--canonical',
        'sigma-drawer-seg',
        'sigma-drawer-seg-btn',
        'sigma-drawer-btn-primary',
        'sigma-drawer-btn-sm',
        'sigma-drawer-note',
        'sigma-drawer-warn-amber',
        'sigma-drawer-empty',
        'sigma-table-wrap',
        'sigma-drawer-table',
        'sigma-td-strong',
        'sigma-td-cite',
        'sigma-kv-grid',
        'sigma-kv-cell',
        'sigma-kv-k',
        'sigma-kv-v',
        'sigma-kv-line',
        'sigma-kv-line--bold',
        'sigma-c2-diff-grid',
        'sigma-c2-kv-pill',
        'sigma-c2-k',
        'sigma-c2-v',
        'sigma-formula-code',
        'sigma-drawer-spark-svg',
        'sigma-c4-preset-grid',
        'sigma-c4-preset-btn',
        'sigma-c4-readout',
        'sigma-ledger-controls',
        'sigma-ledger-search',
        'sigma-ledger-filter-row',
        'sigma-ledger-filter-btn',
        'sigma-ledger-count-note',
        'sigma-ledger-list',
        'sigma-ledger-item',
        'sigma-ledger-item-head',
        'sigma-ledger-id',
        'sigma-ledger-item-title',
        'sigma-ledger-badge',
        'sigma-ledger-comp',
        'sigma-ledger-side',
        'sigma-ledger-side-lbl',
        'sigma-ledger-side-txt',
        'sigma-ledger-foot',
        'sigma-ledger-cite',
        'sigma-lawful-banner',
        'sigma-lawful-pill',
        'sigma-lawful-sub',
        'sigma-probe-nav',
        'sigma-probe-pill',
        'sigma-probe-content',
        'sigma-probe-card',
        'sigma-probe-title',
        'sigma-probe-status-bar',
        'sigma-probe-status-badge',
        'sigma-probe-elapsed',
        'sigma-probe-refute-box',
        'sigma-cliff-section',
        'sigma-cliff-title',
        'sigma-cliff-metrics',
        'sigma-a68-controls',
        'sigma-fault-banner',
        'sigma-fault-banner-pill',
        'sigma-fault-banner-sub',
        'sigma-fault-list',
        'sigma-fault-card',
        'sigma-fault-card-head',
        'sigma-fault-ordinal',
        'sigma-fault-card-title',
        'sigma-fault-desc',
        'sigma-fault-oracle-desc',
        'sigma-fault-card-foot',
        'sigma-fault-warn-badge',
        'sigma-fault-run-btn',
        'sigma-fault-comp-panel',
        'sigma-fault-comp-title',
        'sigma-fault-seal-row',
        'sigma-fault-safe-chip',
        'sigma-fault-delta-chip',
        'sigma-fault-violated-chip',
        'sigma-compare-2col',
        'sigma-compare-col',
        'sigma-compare-col--oracle',
        'sigma-compare-col--fault',
        'sigma-compare-col-title',
        'sigma-invariant-card',
        'sigma-invariant-summary-badge',
        'sigma-invariant-rows',
        'sigma-invariant-row',
        'sigma-invariant-row-top',
        'sigma-inv-label',
        'sigma-inv-pill',
        'sigma-inv-val',
        'sigma-inv-summary',
        'sigma-readonly-banner',
        'sigma-readonly-pill',
        'sigma-readonly-sub',
        'sigma-readonly-mini-badge',
        'sigma-a69-stage-list',
        'sigma-a69-stage',
        'sigma-a69-stage-head',
        'sigma-a69-stage-num',
        'sigma-ar-lock-badge',
        'sigma-a69-param-line',
        'sigma-a69-verdict',
        'sigma-a69-lock-callout',
        'sigma-a71-slider-row',
        'sigma-a71-slider-lbl',
        'sigma-a71-slot-strip',
        'sigma-a71-slot-cell',
        'sigma-a71-legend',
        'sigma-a71-formulas',
        'is-bug-preset',
        'is-highlight-row',
      ],
      'spatialOverlay.ts': [
        'sigma-spatial-overlay',
        'sigma-leader-svg',
        'sigma-cells-layer',
        'sigma-landmarks-layer',
        'sigma-lm-pill',
        'sigma-lm-label',
        'sigma-lm-sublabel',
        'sigma-caliper-pill',
        'sigma-ov-cell-num',
        'sigma-ov-axis-hdr',
        'sigma-pick-popover',
        'sigma-popover-head',
        'sigma-popover-badge',
        'sigma-popover-pinned',
        'sigma-popover-title',
        'sigma-popover-summary',
        'sigma-popover-equation',
        'sigma-popover-metrics',
        'sigma-popover-metric-row',
        'sigma-popover-metric-k',
        'sigma-popover-metric-v',
        'sigma-telemetry-card',
        'sigma-badges-row',
        'sigma-badge',
        'sigma-metrics-row',
        'sigma-metric-item',
        'sigma-metric-key',
        'sigma-metric-val',
        'is-active',
        'is-masked',
      ],
    };

    const missingInSpatialCss: string[] = [];
    for (const [fileName, classList] of Object.entries(keySemanticClassesByFile)) {
      const fileText = readFileSync(resolve(SIGMA_APP_DIR, fileName), 'utf8');
      for (const cls of classList) {
        // Confirm class is genuinely referenced in the module AND styled in spatial.css
        expect(fileText, `${fileName} should reference class "${cls}"`).toContain(cls);
        if (!spatialCssClasses.has(cls)) {
          missingInSpatialCss.push(`${fileName} -> .${cls}`);
        }
      }
    }
    expect(missingInSpatialCss).toEqual([]);

    // 2. 100% AST class coverage on spatialOverlay.ts against spatial.css
    const overlayEmitted = extractEmittedClassesFromTs(resolve(SIGMA_APP_DIR, 'spatialOverlay.ts'));
    expect(overlayEmitted.size).toBeGreaterThanOrEqual(25);
    const missingOverlay = Array.from(overlayEmitted).filter((c) => !spatialCssClasses.has(c));
    expect(missingOverlay).toEqual([]);

    // 3. 100% coverage of all `.sigma-c2d-*` classes referenced in `class="..."` attributes in charts2d.ts
    const c2dClassRefs = new Set<string>();
    for (const m of chartsSrc.matchAll(/class="([^"]+)"/g)) {
      for (const clsMatch of m[1]!.matchAll(/\bsigma-c2d-[a-z0-9_-]+\b/g)) {
        c2dClassRefs.add(clsMatch[0]!);
      }
    }
    expect(c2dClassRefs.size).toBeGreaterThanOrEqual(30);
    const missingC2d = Array.from(c2dClassRefs).filter((c) => !combinedCssClasses.has(c));
    expect(missingC2d).toEqual([]);
  });
});

// ============================================================================
// 7. CORE APP-SHELL COMPONENT INVARIANTS (OVERLAY, DOCK, DRAWER & 7-VIEW DEBUG)
// ============================================================================

describe('7. Core app-shell component invariants (spatialOverlay, timelineDock, researchDrawer, spatialApp)', () => {
  it('spatialOverlay enforces <= 64 cell-num & <= 24 axis-header caps with ZERO post-mount createElement calls in update()', () => {
    expect(SIGMA_MAX_OVERLAY_CELL_NUM_NODES).toBe(64);
    expect(SIGMA_MAX_OVERLAY_AXIS_HEADER_NODES).toBe(24);

    // Static check: zero createElement / createElementNS inside update()
    const overlaySrc = stripComments(
      readFileSync(resolve(SIGMA_APP_DIR, 'spatialOverlay.ts'), 'utf8'),
    );
    const updateIdx = overlaySrc.indexOf('function update(input: SigmaSpatialOverlayUpdateInput)');
    const clearIdx = overlaySrc.indexOf('function clear(): void', updateIdx);
    expect(updateIdx).toBeGreaterThan(-1);
    expect(clearIdx).toBeGreaterThan(updateIdx);
    const updateBody = overlaySrc.slice(updateIdx, clearIdx);
    expect(updateBody).not.toContain('createElement(');
    expect(updateBody).not.toContain('createElementNS(');
    expect(updateBody).not.toContain('makeEl(');
    expect(updateBody).not.toContain('makeSvgEl(');

    // Runtime check in mock DOM: 0 post-mount allocations across multiple updates & clean UI strings
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const overlay = createSigmaSpatialOverlay(host as unknown as HTMLElement, {
        maxCellNumNodes: 999, // Must clamp to <= 64!
        maxAxisHeaderNodes: 999, // Must clamp to <= 24!
      });

      const session = createSampleSession();
      const scene = buildSigmaSpatialScene('macro', session);
      const metrics = makeViewportMetrics(0, 0, 1440, 900, 1, 0, 0);
      const pose = fitOpBoundsCamera(scene.cameraPreset.bounds, metrics, {
        azimuthDeg: scene.cameraPreset.azimuthDeg,
        elevationDeg: scene.cameraPreset.elevationDeg,
      });
      const snapshot = buildCameraSnapshot(pose, scene.bounds, metrics);

      // Reset DOM creation counters strictly after initial mount
      harness.resetCounts();

      const stats1 = overlay.update({ scene, snapshot });
      const stats2 = overlay.update({
        scene,
        snapshot,
        hoveredPick: Object.values(scene.pickMetaByPartId)[0]
          ? {
              ...Object.values(scene.pickMetaByPartId)[0]!,
            }
          : null,
      });

      expect(harness.getCreateElementCount()).toBe(0);
      expect(harness.getCreateElementNsCount()).toBe(0);
      expect(stats1.poolCellNumCapacity).toBe(64);
      expect(stats1.renderedCellNumNodes).toBeLessThanOrEqual(64);
      expect(stats1.renderedAxisHeaderNodes).toBeLessThanOrEqual(24);
      expect(stats2.popoverVisible).toBe(true);

      // Zero forbidden literals in rendered overlay DOM text & ARIA
      for (const text of harness.collectAllTextAndLabels(host)) {
        expect(findForbiddenSigmaString(text)).toBeNull();
      }

      overlay.clear();
      expect(overlay.getStats().renderedAnchorPills).toBe(0);
      overlay.dispose();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('timelineDock preserves slider DOM node identity across updates, locks during tourActive/modeDRunning, and emits clean text', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const resolvedSwitches: string[] = [];
      const dock = createSigmaTimelineDock(host as unknown as HTMLElement, {
        onScrubWindow: () => {},
        onScrubStep: () => {},
        onStepBack: () => {},
        onStepForward: () => {},
        onForkBranch: () => {},
        onSwitchBranch: () => {},
        onEvictBranch: () => {},
        onResetSession: () => {},
        onResolveMidSessionSwitch: (r) => resolvedSwitches.push(r),
      });

      const session = createSampleSession();
      const winSliderRef = harness.findByTestId(host, 'sigma-clock-window-slider')!;
      const stepSliderRef = harness.findByTestId(host, 'sigma-clock-step-slider')!;

      harness.resetCounts();
      const dockState = buildTimelineDockStateFromSession(session);
      dock.update(dockState);
      dock.update({ ...dockState, stepIndex: 1 });

      // Zero DOM node creation on repeated updates; sliders preserve exact DOM identity
      expect(harness.getCreateElementCount()).toBe(0);
      expect(harness.findByTestId(host, 'sigma-clock-window-slider')).toBe(winSliderRef);
      expect(harness.findByTestId(host, 'sigma-clock-step-slider')).toBe(stepSliderRef);
      expect(dockState.memoryAudit.within12MiBCeiling).toBe(true);

      // Locking during tourActive or modeDRunning disables interactive controls
      dock.update({ ...dockState, tourActive: true });
      expect(harness.findByTestId(host, 'sigma-dock-fork-btn')!.disabled).toBe(true);
      expect(harness.findByTestId(host, 'sigma-dock-reset-btn')!.disabled).toBe(true);
      expect(harness.findByTestId(host, 'sigma-dock-step-forward')!.disabled).toBe(true);

      // Mid-session switch banner surfaces & dispatches resolution cleanly
      dock.update({ ...dockState, tourActive: false, modeDRunning: false });
      dock.showMidSessionBanner('Switching 3B -> 8B requires CoW Fork, Clean Reset, or Replay.');
      const banner = harness.findByTestId(host, 'sigma-mid-session-switch-banner')!;
      expect(banner.hidden).toBe(false);
      harness.findByTestId(host, 'sigma-switch-resolve-cow-fork')!.click();
      expect(resolvedSwitches).toEqual(['cow_fork']);
      expect(banner.hidden).toBe(true);

      for (const text of harness.collectAllTextAndLabels(host)) {
        expect(findForbiddenSigmaString(text)).toBeNull();
      }

      dock.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('researchDrawer starts closed, keeps Tier-2 Polish gated until SIGMA6 plugin unlock, separates Lawful Probes vs Fault Lab, and emits clean text', () => {
    expect(SIGMA_DRAWER_TABS).toHaveLength(5);
    expect(SIGMA_FAULT_BREAKER_LIST).toHaveLength(6);

    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const session = createSampleSession();
      const activeBranch = session.getActiveBranch();
      const initialKvLen = activeBranch.kvCache.materializedLen;
      const appState = createDefaultSigmaAppState(activeBranch.branchId);

      const drawer = createSigmaResearchDrawer(
        host as unknown as HTMLElement,
        {
          onToggleOpen: () => {},
          onSelectTab: () => {},
          onFilterLedgerGroup: () => {},
          onSelectLawfulProbe: () => {},
          onRunFaultBreaker: () => {},
          onClearFaultComparison: () => {},
        },
        { session },
      );

      // Closed by default (`hidden === true`) & Tier-2 Polish tab hidden/disabled
      const drawerRoot = harness.findByTestId(host, 'sigma-research-drawer')!;
      const polishBtn = harness.findByTestId(host, 'sigma-drawer-tab-polish')!;
      expect(drawerRoot.hidden).toBe(true);
      expect(polishBtn.hidden).toBe(true);
      expect(polishBtn.disabled).toBe(true);

      // Requesting 'polish' before unlock falls back cleanly to 'ledger'
      drawer.update({
        open: true,
        activeTab: 'polish',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: null,
        polishUnlocked: false,
        appState,
        coord: activeBranch.lastCoord,
      });
      expect(drawerRoot.hidden).toBe(false);
      expect(drawerRoot.dataset.activeTab).toBe('ledger');

      // Exercise ALL 7 Lawful Probes (calm slate/teal zone, strictly NOT fault_lab)
      const allProbes: readonly SigmaLawfulProbeId[] = [
        'precision_stratigraphy',
        'n1_n11_cliffs',
        'a62_bf16_tie_flip',
        'a64_u_repair',
        'a10_tiled_v1920',
        'a17_zero_halving',
        'a68_sphere_packing',
      ];
      for (const probeId of allProbes) {
        drawer.update({
          open: true,
          activeTab: 'lawful_probes',
          ledgerGroupFilter: 'all',
          activeLawfulProbe: probeId,
          activeFaultId: null,
          lastInvariantReport: null,
          polishUnlocked: false,
          appState,
          coord: activeBranch.lastCoord,
        });
        expect(drawerRoot.dataset.zone).toBe('lawful_probe');
      }

      // Exercise Crimson Fault Lab + run an isolated breaker -> live source branch stays 100% unmutated!
      const faultComp = session.runFaultBreakerComparison('steered_feedback_leak');
      expect(faultComp.sourceBranchUnmutated).toBe(true);
      expect(activeBranch.kvCache.materializedLen).toBe(initialKvLen);
      drawer.update({
        open: true,
        activeTab: 'fault_lab',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: 'steered_feedback_leak',
        activeFaultComparison: faultComp,
        lastInvariantReport: faultComp.invariantReport,
        polishUnlocked: false,
        appState,
        coord: activeBranch.lastCoord,
      });
      expect(drawerRoot.dataset.zone).toBe('crimson_fault_lab');

      // Exercise Read-Only Training Cards (`A-69` + `A-71`)
      drawer.update({
        open: true,
        activeTab: 'training_cards',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: null,
        polishUnlocked: false,
        appState,
        coord: activeBranch.lastCoord,
      });
      expect(drawerRoot.dataset.zone).toBe('readonly_training');

      // Registering SIGMA6 Polish plugin + setting polishUnlocked=true cleanly enables the Tier-2 tab
      let polishMounted = 0;
      const plugin: SigmaDrawerPolishPlugin = {
        unlockedInMilestone: 'SIGMA6',
        itemIds: Object.freeze(['a38_sign_flip_plane']),
        mount: () => {
          polishMounted += 1;
        },
        update: () => {},
        destroy: () => {},
      };
      drawer.registerPolishPlugin(plugin);
      drawer.update({
        open: true,
        activeTab: 'polish',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: null,
        polishUnlocked: true,
        appState,
        coord: activeBranch.lastCoord,
      });
      expect(polishBtn.hidden).toBe(false);
      expect(polishBtn.disabled).toBe(false);
      expect(polishMounted).toBe(1);

      // Zero forbidden strings across all rendered drawer text & ARIA
      for (const text of harness.collectAllTextAndLabels(host)) {
        expect(findForbiddenSigmaString(text)).toBeNull();
      }

      drawer.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('cycles all 7 views in createSigmaSpatialApp verifying window.__sigmaSpatialDebug telemetry & <= 12 MiB RAM', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    const win = harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/glassweights/',
      });
      const debug = app.getDebugHandle();
      expect(win.winObj.__sigmaSpatialDebug).toBe(debug);

      const allViews: readonly SigmaViewId[] = [
        'macro',
        'representation',
        'steering',
        'formation',
        'masks',
        'spec_kv',
        'mode_d',
      ];

      for (const viewId of allViews) {
        const snap = debug.setView(viewId);
        expect(snap.viewId).toBe(viewId);
        expect(snap.glErrorCount).toBe(0);
        expect(snap.memoryWithin12MiB).toBe(true);
        expect(snap.memoryTotalBytes).toBeLessThanOrEqual(12_582_912);
        expect(snap.drawerOpen).toBe(false);

        if (snap.viewKind === '3d') {
          expect(snap.atlasByteLength).toBeGreaterThan(0);
          expect(snap.atlasByteLength).toBeLessThanOrEqual(131_072);
          win.flushRaf(16);
          expect(debug.rafActive).toBe(false);
        } else {
          expect(snap.atlasByteLength).toBe(0);
          expect(snap.rafActive).toBe(false);
          expect(debug.rafActive).toBe(false);
        }
      }

      // Verify zero forbidden strings in the entire mounted app shell DOM
      for (const text of harness.collectAllTextAndLabels(host)) {
        expect(findForbiddenSigmaString(text)).toBeNull();
      }

      app.destroy();
      expect(debug.rafActive).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('guarantees non-overlapping 4-way SVG labels in View 3 A-16 disk and screen-space axis-header overlap rejection in View 4', () => {
    const session = createSampleSession();

    // 1. View 3 A-16 disk 4-way label non-overlap across multiple (w, tau) configurations
    for (const cfg of [
      { w: 2.0, tau: 0.75 },
      { w: 1.15, tau: 0.95 },
      { w: 3.5, tau: 0.35 },
    ]) {
      const steeringScene = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: cfg.w,
        tau: cfg.tau,
      });
      const ctx = extractSteeringDisk2DContext(steeringScene);
      expect(ctx).not.toBeNull();
      const markup = buildSteeringDisk2DMarkup(buildSteeringDisk2DModel(ctx!));
      const boxes: { text: string; x0: number; y0: number; x1: number; y1: number }[] = [];
      for (const m of markup.matchAll(
        /<text x="([0-9.-]+)" y="([0-9.-]+)" text-anchor="middle" dominant-baseline="central"[^>]*>(e_c|e_hat|u \(CFG\)|v \(ST\))<\/text>/g,
      )) {
        const cx = Number(m[1]);
        const cy = Number(m[2]);
        const text = m[3]!;
        const hw = Math.max(11, text.length * 2.85 + 3);
        const hh = 6.5;
        boxes.push({ text, x0: cx - hw, y0: cy - hh, x1: cx + hw, y1: cy + hh });
      }
      expect(boxes.map((b) => b.text).sort()).toEqual(['e_c', 'e_hat', 'u (CFG)', 'v (ST)']);
      for (let i = 0; i < boxes.length; i += 1) {
        for (let j = i + 1; j < boxes.length; j += 1) {
          const a = boxes[i]!;
          const b = boxes[j]!;
          const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
          const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
          expect(
            ox > 0 && oy > 0,
            `Overlap between "${a.text}" and "${b.text}" at w=${cfg.w}, tau=${cfg.tau}`,
          ).toBe(false);
        }
      }
    }

    // 2. View 4 formationScene suppresses redundant floor colHeaders & collapsed delta rowHeaders,
    //    and spatialOverlay rejects overlapping axis header pills in screen space.
    const formationScene = buildSigmaSpatialScene('formation', session);
    expect(formationScene.activeCellGrids?.length).toBeGreaterThanOrEqual(2);
    expect(formationScene.activeCellGrids![0]!.suppressColHeaders).toBe(true);
    expect(formationScene.activeCellGrids![1]!.suppressRowHeaders).toBe(true);

    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();
    try {
      const host = harness.makeNode('div');
      const overlay = createSigmaSpatialOverlay(host as unknown as HTMLElement, {
        showTelemetryCard: false,
      });
      const metrics = makeViewportMetrics(0, 0, 1440, 900, 1, 0, 0);
      const pose = fitOpBoundsCamera(formationScene.cameraPreset.bounds, metrics, {
        azimuthDeg: formationScene.cameraPreset.azimuthDeg,
        elevationDeg: formationScene.cameraPreset.elevationDeg,
      });
      const snapshot = buildCameraSnapshot(pose, formationScene.bounds, metrics);
      overlay.update({ scene: formationScene, snapshot });

      const visibleHeaders = host
        .querySelectorAll('.sigma-ov-axis-hdr')
        .filter((n) => !n.hidden);
      const headerRects = visibleHeaders.map((n) => {
        const match = (n.style.transform ?? '').match(/translate3d\(([0-9.-]+)px,\s*([0-9.-]+)px/);
        const cx = Number(match?.[1] ?? 0);
        const cy = Number(match?.[2] ?? 0);
        const w = Math.max(20, Math.ceil(n.textContent.length * 5.6 + 10));
        const h = 16;
        return { text: n.textContent, x0: cx - w / 2, y0: cy - h / 2, x1: cx + w / 2, y1: cy + h / 2 };
      });
      expect(headerRects.length).toBeGreaterThan(0);
      for (let i = 0; i < headerRects.length; i += 1) {
        for (let j = i + 1; j < headerRects.length; j += 1) {
          const a = headerRects[i]!;
          const b = headerRects[j]!;
          const ox = Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0);
          const oy = Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0);
          expect(
            ox > 0 && oy > 0,
            `Overlapping 3D axis headers "${a.text}" and "${b.text}"`,
          ).toBe(false);
        }
      }
      overlay.dispose();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('aligns A-71 slot dataset.role with spatial.css (accepted | first_reject | masked_tail), syncs 3-way View 6 schedule, and scrubs/steps Modes B & D', async () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      // 1. A-71 dataset.role matches spatial.css selectors strictly
      const drawerHost = harness.makeNode('div');
      const session = createSampleSession();
      const activeBranch = session.getActiveBranch();
      const drawer = createSigmaResearchDrawer(
        drawerHost as unknown as HTMLElement,
        {
          onToggleOpen: () => {},
          onSelectTab: () => {},
          onFilterLedgerGroup: () => {},
          onSelectLawfulProbe: () => {},
          onRunFaultBreaker: () => {},
          onClearFaultComparison: () => {},
        },
        { session },
      );
      drawer.update({
        open: true,
        activeTab: 'training_cards',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: null,
        polishUnlocked: false,
        appState: createDefaultSigmaAppState(activeBranch.branchId),
        coord: activeBranch.lastCoord,
      });
      const a71Cells = drawerHost.querySelectorAll('.sigma-a71-slot-cell');
      expect(a71Cells).toHaveLength(32);
      const roles = a71Cells.map((c) => c.dataset.role);
      expect(roles.every((r) => r === 'accepted' || r === 'first_reject' || r === 'masked_tail')).toBe(
        true,
      );
      expect(roles.filter((r) => r === 'first_reject')).toHaveLength(1);
      expect(roles.filter((r) => r === 'masked_tail').length).toBeGreaterThan(0);
      drawer.destroy();

      // 2. View 6 3-way schedule control ('III-A' | 'III-B' | 'hf_eager') & Mode B/D Timeline Dock step scrub
      const appHost = harness.makeNode('div');
      const app = createSigmaSpatialApp(appHost as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'spec_kv',
      });
      const debug = app.getDebugHandle();
      const hfBtn = harness.findByTestId(appHost, 'sigma-ctrl-spec-sched-hf_eager')!;
      const iiiBBtn = harness.findByTestId(appHost, 'sigma-ctrl-spec-sched-III-B')!;
      const iiiABtn = harness.findByTestId(appHost, 'sigma-ctrl-spec-sched-III-A')!;
      expect(iiiABtn).not.toBeNull();
      expect(iiiBBtn).not.toBeNull();
      expect(hfBtn).not.toBeNull();
      expect(iiiABtn.parentElement!.children).toHaveLength(3);
      expect(iiiABtn.attributes['aria-pressed']).toBe('true');

      hfBtn.click();
      expect(app.getSession().getActiveBranch().policy.modeCSchedule).toBe('hf_eager');
      expect(hfBtn.attributes['aria-pressed']).toBe('true');
      expect(iiiBBtn.attributes['aria-pressed']).toBe('false');

      iiiBBtn.click();
      expect(app.getSession().getActiveBranch().policy.modeCSchedule).toBe('III-B');
      expect(iiiBBtn.attributes['aria-pressed']).toBe('true');

      // Activate C-2 Shipped HF preset in Drawer -> top-bar schedule syncs to hf_eager (never both false)
      debug.openDrawer(true, 'ledger');
      harness.findByTestId(appHost, 'sigma-drawer-policy-hf')!.click();
      expect(app.getSession().getActiveBranch().policy.modeCSchedule).toBe('hf_eager');
      expect(hfBtn.attributes['aria-pressed']).toBe('true');
      expect(iiiBBtn.attributes['aria-pressed']).toBe('false');
      expect(iiiABtn.attributes['aria-pressed']).toBe('false');
      debug.openDrawer(false);

      debug.openDrawer(true, 'ledger');
      harness.findByTestId(appHost, 'sigma-drawer-policy-december')!.click();
      expect(app.getSession().getActiveBranch().policy.hfRevision).toBe('december');
      expect(iiiABtn.attributes['aria-pressed']).toBe('true');
      harness.findByTestId(appHost, 'sigma-drawer-policy-hf')!.click();
      expect(app.getSession().getActiveBranch().policy.hfRevision).toBe('november');
      debug.openDrawer(false);

      // 3. Mode B Timeline Dock scrub + step-forward (zero wedge)
      debug.setMode('B');
      app.getSession().stepModeB();
      app.getSession().stepModeB();
      const stepFwdBtn = harness.findByTestId(appHost, 'sigma-dock-step-forward')!;
      const stepBackBtn = harness.findByTestId(appHost, 'sigma-dock-step-back')!;
      const modeBMax = buildTimelineDockStateFromSession(app.getSession()).maxStepIndex;
      expect(modeBMax).toBeGreaterThanOrEqual(2);
      const b = app.getSession().getActiveBranch();
      const beforeB = JSON.stringify(b);
      stepBackBtn.click();
      expect(JSON.stringify(b) === beforeB).toBe(true);
      stepFwdBtn.click();
      expect(JSON.stringify(b) === beforeB).toBe(true);
      const len = b.committedTokens.length;
      stepFwdBtn.click();
      expect(b.committedTokens.length).toBe(len + 1);

      // 4. Mode D Timeline Dock scrub + step-forward (zero wedge across diffDraws 1..K_diff)
      debug.setView('mode_d');
      const modeDOutcome = await debug.runModeDAsync({ lCand: 8, kappaFb: 1, sliceBudgetMs: 16 });
      expect(modeDOutcome.cancelled).toBe(false);
      const branchD = app.getSession().getActiveBranch();
      const dockD = buildTimelineDockStateFromSession(app.getSession());
      expect(branchD.mode).toBe('D');
      expect(dockD.maxStepIndex).toBe(branchD.lastModeDResult!.diffDraws.length - 1);
      const beforeD = JSON.stringify(branchD);
      stepBackBtn.click();
      stepFwdBtn.click();
      expect(JSON.stringify(branchD) === beforeD).toBe(true);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 8. SIGMA5 VISUAL GATE 2 & CODE AUDIT REGRESSION GUARDRAILS
// ============================================================================

describe('8. SIGMA5 Visual Gate 2 & Code Audit regression guardrails', () => {
  it('View 7 A-67 Roofline SVG emits dashed pin lines before polylines and opaque T_cross / 2*T_cross pills in a clear header band above curves across Mini & Prod 65k (3B & 8B)', () => {
    for (const scale of ['3b', '8b'] as const) {
      const session = createSigmaSession({ modelScale: scale, mode: 'D' });
      const baseState = createDefaultSigmaAppState(session.activeBranchId);
      for (const scaleMode of ['mini', 'prod_65k'] as const) {
        for (const rooflineMetric of ['bytes', 'flops', 'calls'] as const) {
          const model = buildModeDRooflinesModel({
            session,
            state: { ...baseState, modelScale: scale, modeDScale: scaleMode },
            rooflineMetric,
            result: null,
          });
          const markup = buildModeDRooflinesMarkup(model);
          const svgMatch = markup.match(
            /<svg[^>]*data-testid="sigma-roofline-svg"[\s\S]*?<\/svg>/,
          );
          expect(svgMatch, `Roofline SVG missing for ${scale}/${scaleMode}/${rooflineMetric}`).not.toBeNull();
          const svg = svgMatch![0]!;

          const firstPolyIdx = svg.indexOf('<polyline');
          const lastPolyIdx = svg.lastIndexOf('<polyline');
          const tCrossPillIdx = svg.indexOf('data-role="roofline-pin-tcross"');
          const twoTCrossPillIdx = svg.indexOf('data-role="roofline-pin-2tcross"');
          const firstPinLineIdx = svg.indexOf('stroke-dasharray="4 3"');

          expect(firstPolyIdx).toBeGreaterThan(-1);
          expect(firstPinLineIdx).toBeGreaterThan(-1);
          expect(firstPinLineIdx).toBeLessThan(firstPolyIdx);
          expect(tCrossPillIdx).toBeGreaterThan(lastPolyIdx);
          expect(twoTCrossPillIdx).toBeGreaterThan(lastPolyIdx);

          // Parse both pill boxes and confirm they sit strictly above plot top (`padT = 40`) with zero horizontal overlap
          const pillRects: { role: string; x: number; y: number; w: number; h: number }[] = [];
          for (const m of svg.matchAll(
            /<rect data-role="(roofline-pin-2?tcross)" x="([0-9.-]+)" y="([0-9.-]+)" width="([0-9.-]+)" height="([0-9.-]+)"[^>]*fill-opacity="1"/g,
          )) {
            pillRects.push({
              role: m[1]!,
              x: Number(m[2]),
              y: Number(m[3]),
              w: Number(m[4]),
              h: Number(m[5]),
            });
          }
          expect(pillRects).toHaveLength(2);
          for (const pr of pillRects) {
            expect(pr.y + pr.h).toBeLessThanOrEqual(38);
          }
          const [p1, p2] = pillRects.sort((a, b) => a.x - b.x);
          expect(p1!.x + p1!.w).toBeLessThan(p2!.x);

          // Every decode-mode polyline vertex must lie strictly below the pill band (`y >= 40`)
          for (const pm of svg.matchAll(/<polyline points="([^"]+)"/g)) {
            for (const pair of pm[1]!.trim().split(/\s+/)) {
              const [, yStr] = pair.split(',');
              expect(Number(yStr)).toBeGreaterThanOrEqual(40);
            }
          }
        }
      }
    }
  });

  it('View 6 Spec & KV SVG terminates scissor line at y2 <= 222 strictly above bonus-origin wire label across a=0..L_prime and shows 6-char verify previews', () => {
    const session = createSampleSession();
    const baseState = createDefaultSigmaAppState(session.activeBranchId);
    for (const forcedScissorA of [0, 1, 4, 8]) {
      const model = buildSpecKvModel({
        session,
        state: baseState,
        forcedScissorA,
      });
      const markup = buildSpecKvMarkup(model);
      const svgMatch = markup.match(/<svg[^>]*data-testid="sigma-speckv-svg"[\s\S]*?<\/svg>/);
      expect(svgMatch).not.toBeNull();
      const svg = svgMatch![0]!;

      const scissorLineMatch = svg.match(
        /data-role="scissor-handle"[^>]*><line x1="[0-9.-]+" y1="88" x2="[0-9.-]+" y2="([0-9.-]+)"/,
      );
      expect(scissorLineMatch).not.toBeNull();
      const scissorY2 = Number(scissorLineMatch![1]);
      expect(scissorY2).toBeLessThanOrEqual(222);

      // Bonus-origin wire text baseline must sit cleanly below scissorY2 with >= 10px clearance above ascenders
      const wireTextMatch = svg.match(
        /<text x="[0-9.-]+" y="([0-9.-]+)"[^>]*>a\s*=\s*0 bonus-origin wire/,
      );
      expect(wireTextMatch).not.toBeNull();
      const wireTextY = Number(wireTextMatch![1]);
      expect(wireTextY - 10).toBeGreaterThan(scissorY2);

      // Verify boxes should not hard-slice 6-char words down to 5 chars
      expect(svg).not.toContain(':spher<');
      expect(svg).not.toContain(':strea<');
      expect(svg).not.toContain(':smoot<');
    }
  });

  it('View 3 A-37 Ruler separates SHAPE-DEP/INDEP tags cleanly from ticks & borders, and View 5 wraps KPI labels without penultimate tick crowding', () => {
    const session = createSampleSession();
    const baseState = createDefaultSigmaAppState(session.activeBranchId);

    // 1. View 3 A-37 Ruler geometry
    const steeringScene = buildSigmaSpatialScene('steering', session, {
      subtab: 'cfg',
      w: 2.0,
      tau: 0.75,
    });
    const quadCtx = extractUnitPowerQuadrant2DContext(session, baseState, steeringScene);
    const quadMarkup = buildUnitPowerQuadrant2DMarkup(buildUnitPowerQuadrant2DModel(quadCtx));
    const rulerMatch = quadMarkup.match(
      /<svg[^>]*data-testid="sigma-a37-ruler-svg"[\s\S]*?<\/svg>/,
    );
    expect(rulerMatch).not.toBeNull();
    const rulerSvg = rulerMatch![0]!;

    // Horizontal axis tracks must stop at rx1 <= 246
    const axisMatches = Array.from(
      rulerSvg.matchAll(/<line x1="56" y1="([0-9.-]+)" x2="([0-9.-]+)" y2="[0-9.-]+"/g),
    );
    expect(axisMatches).toHaveLength(3);
    for (const am of axisMatches) {
      expect(Number(am[2])).toBeLessThanOrEqual(246);
    }

    // SHAPE-DEP / INDEP tags must sit in the right-hand column (`x >= 300`) centered vertically on row `st.y`
    const tagMatches = Array.from(
      rulerSvg.matchAll(
        /<text data-role="ruler-dep-tag" x="([0-9.-]+)" y="([0-9.-]+)" text-anchor="end" dominant-baseline="middle"[^>]*>(SHAPE-DEP|INDEP)<\/text>/g,
      ),
    );
    expect(tagMatches).toHaveLength(3);
    for (let i = 0; i < tagMatches.length; i += 1) {
      expect(Number(tagMatches[i]![1])).toBeGreaterThanOrEqual(300);
      expect(Number(tagMatches[i]![2])).toBe(Number(axisMatches[i]![1]));
    }

    // 2. View 5 `.sigma-c2d-kpi-label` wraps cleanly without ellipsis clipping
    const chartsSrc = readFileSync(resolve(SIGMA_APP_DIR, 'charts2d.ts'), 'utf8');
    const kpiLabelBlock = chartsSrc.match(/\.sigma-c2d-kpi-label\s*\{([\s\S]*?)\n\}/);
    expect(kpiLabelBlock).not.toBeNull();
    expect(kpiLabelBlock![1]).toContain('white-space: normal');
    expect(kpiLabelBlock![1]).not.toContain('text-overflow: ellipsis');

    // 3. View 5 Mask Atlas (`M3`, T=10, Q=16, K=26) skips penultimate column ticks `8` and `U14` at y=48
    const masksModel = buildMasksStrideModel({
      session,
      state: { ...baseState, masksKind: 'M3' },
      cachedPrefixLen: 10,
    });
    const masksMarkup = buildMasksStrideMarkup(masksModel);
    const atlasMatch = masksMarkup.match(
      /<svg[^>]*data-testid="sigma-mask-atlas-svg"[\s\S]*?<\/svg>/,
    );
    expect(atlasMatch).not.toBeNull();
    const atlasSvg = atlasMatch![0]!;
    const colHeaderTicks = Array.from(
      atlasSvg.matchAll(/<text x="[0-9.]+" y="48"[^>]*>([^<]+)<\/text>/g),
      (m) => m[1]!,
    );
    expect(colHeaderTicks).toContain('6');
    expect(colHeaderTicks).toContain('9');
    expect(colHeaderTicks).not.toContain('8');
    expect(colHeaderTicks).toContain('U12');
    expect(colHeaderTicks).toContain('U15');
    expect(colHeaderTicks).not.toContain('U14');
  });

  it('View 7 Mode D mid-run candidate switch never wedges UI, progress ticks avoid innerHTML churn, and stale results never leak across candidate/config/policy/branch switches', async () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'mode_d',
      });
      const debug = app.getDebugHandle();
      const stage2dHost = harness.findByTestId(host, 'sigma-2d-stage')!;
      expect(stage2dHost).not.toBeNull();

      // Track innerHTML assignments on stage2dHost during an active cooperative Mode D run
      let innerHtmlWrites = 0;
      const origDesc = Object.getOwnPropertyDescriptor(stage2dHost, 'innerHTML')!;
      Object.defineProperty(stage2dHost, 'innerHTML', {
        configurable: true,
        get: () => origDesc.get!.call(stage2dHost),
        set: (v: string) => {
          innerHtmlWrites += 1;
          origDesc.set!.call(stage2dHost, v);
        },
      });

      // 1. Start cooperative run with tiny sliceBudgetMs so multiple progress callbacks fire
      innerHtmlWrites = 0;
      const runPromise = debug.runModeDAsync({ lCand: 8, kappaFb: 1, sliceBudgetMs: 0.05 });
      expect(app.getState().modeDRunning).toBe(true);
      expect(innerHtmlWrites).toBe(1); // Only the initial run-start render!
      expect(stage2dHost.innerHTML).toContain('data-testid="sigma-moded-cancel-btn"');
      expect(stage2dHost.innerHTML).toMatch(/data-testid="sigma-moded-rank-btn"[^>]*disabled/);

      // Wait briefly so cooperative progress callbacks execute while running
      await new Promise((r) => setTimeout(r, 15));
      if (app.getState().modeDRunning) {
        // ZERO full innerHTML replacements during active progress ticks!
        expect(innerHtmlWrites).toBe(1);

        // Simulate clicking `Use` on Candidate A (`cand_short_6`) MID-RUN via delegated click event
        const fakeBtn = harness.makeNode('button');
        fakeBtn.setAttribute('data-action', 'select-candidate');
        fakeBtn.setAttribute('data-candidate-id', 'cand_short_6');
        stage2dHost.dispatchEvent('click', { target: fakeBtn });

        // UI must immediately un-wedge: modeDRunning=false, Run enabled, Cancel gone!
        expect(app.getState().modeDRunning).toBe(false);
        expect(stage2dHost.innerHTML).not.toContain('data-testid="sigma-moded-cancel-btn"');
        expect(stage2dHost.innerHTML).not.toMatch(/data-testid="sigma-moded-run-btn"[^>]*disabled/);
        expect(stage2dHost.innerHTML).not.toMatch(/data-testid="sigma-moded-rank-btn"[^>]*disabled/);
      }

      const midRunOutcome = await runPromise;
      expect(app.getState().modeDRunning).toBe(false);
      expect(stage2dHost.innerHTML).not.toContain('data-testid="sigma-moded-cancel-btn"');
      if (midRunOutcome.cancelled) {
        expect(midRunOutcome.result).toBeNull();
      }

      // 2. Complete a full Mode D run on Candidate B (L_cand=8, kappa_fb=2, 3B)
      const useCandB = harness.makeNode('button');
      useCandB.setAttribute('data-action', 'select-candidate');
      useCandB.setAttribute('data-candidate-id', 'cand_active');
      stage2dHost.dispatchEvent('click', { target: useCandB });

      innerHtmlWrites = 0;
      const doneOutcome = await debug.runModeDAsync({ lCand: 8, kappaFb: 2, sliceBudgetMs: 8 });
      expect(doneOutcome.cancelled).toBe(false);
      expect(doneOutcome.result).not.toBeNull();
      // Exactly 2 innerHTML renders across the ENTIRE run: start + completion (0 progress-tick rebuilds!)
      expect(innerHtmlWrites).toBe(2);
      expect(stage2dHost.innerHTML).toContain('Complete · L_var =');
      expect(stage2dHost.innerHTML).not.toContain('Ready · Instant closed-form');

      // 3. Switch to Candidate A (6 tok): stale Candidate B scores MUST NOT leak or divide by Candidate A's charLength!
      const useCandA = harness.makeNode('button');
      useCandA.setAttribute('data-action', 'select-candidate');
      useCandA.setAttribute('data-candidate-id', 'cand_short_6');
      stage2dHost.dispatchEvent('click', { target: useCandA });
      expect(stage2dHost.innerHTML).toContain('Ready · Instant closed-form');
      expect(stage2dHost.innerHTML).not.toContain('Complete · L_var =');

      // 4. Re-populate Candidate B and test kappa_fb switch (2 -> 1) clears stale result
      stage2dHost.dispatchEvent('click', { target: useCandB });
      await debug.runModeDAsync({ lCand: 8, kappaFb: 2, sliceBudgetMs: 16 });
      expect(stage2dHost.innerHTML).toContain('Complete · L_var =');
      harness.findByTestId(host, 'sigma-ctrl-moded-kappa-1')!.click();
      expect(stage2dHost.innerHTML).toContain('Ready · Instant closed-form');
      expect(stage2dHost.innerHTML).not.toContain('Complete · L_var =');

      // 5. Re-populate at kappa_fb=1, then switch L_cand (8 -> 16) -> clears stale result
      await debug.runModeDAsync({ lCand: 8, kappaFb: 1, sliceBudgetMs: 16 });
      expect(stage2dHost.innerHTML).toContain('Complete · L_var =');
      harness.findByTestId(host, 'sigma-ctrl-moded-lcand-16')!.click();
      expect(stage2dHost.innerHTML).toContain('Ready · Instant closed-form');

      // 6. Re-populate + run Draw-Order Shuffle, then switch policy via Drawer C-2 preset & toggle disableOutputPrior:
      //    cached shuffle badge clears, and stale modeDLastResult NEVER shadows the replayed outputPrior=OFF result!
      harness.findByTestId(host, 'sigma-ctrl-moded-lcand-8')!.click();
      const priorOnOut = await debug.runModeDAsync({ lCand: 8, kappaFb: 1, sliceBudgetMs: 16 });
      expect(priorOnOut.result).not.toBeNull();
      const nelboPriorOn = priorOnOut.result!.nelbo;
      const shuffleBtn = harness.makeNode('button');
      shuffleBtn.setAttribute('data-action', 'run-shuffle');
      stage2dHost.dispatchEvent('click', { target: shuffleBtn });
      expect(stage2dHost.innerHTML).toContain('Draw-Order Shuffle:');

      debug.openDrawer(true, 'ledger');
      harness.findByTestId(host, 'sigma-drawer-policy-hf')!.click();
      debug.openDrawer(false);
      expect(stage2dHost.innerHTML).not.toContain('Draw-Order Shuffle:');

      // Toggle disableOutputPrior (ON -> OFF) -> stale prior-ON modeDLastResult must NOT shadow fresh prior-OFF replay!
      harness.findByTestId(host, 'sigma-ctrl-prior-off')!.click();
      const branchPriorOff = app.getSession().getActiveBranch();
      expect(branchPriorOff.policy.disableOutputPrior).toBe(true);
      expect(branchPriorOff.lastModeDResult?.outputPriorEnabled).toBe(false);
      expect(branchPriorOff.lastModeDResult!.nelbo).not.toBeCloseTo(nelboPriorOn, 3);
      expect(stage2dHost.innerHTML).toContain(branchPriorOff.lastModeDResult!.nelbo.toFixed(4));
      expect(stage2dHost.innerHTML).not.toContain(nelboPriorOn.toFixed(4));

      // 7. Switch scale to 8B (new 8B branch) -> 3B result MUST NOT shadow 8B branch
      debug.setScale('8b', 'cow_fork');
      expect(app.getState().modelScale).toBe('8b');
      expect(stage2dHost.innerHTML).toContain('Ready · Instant closed-form');
      expect(stage2dHost.innerHTML).not.toContain('Complete · L_var =');

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  }, 60_000);

  it('ResearchDrawer refreshes A-64 dim on 3B<->8B switch while open, View 4 disables A-45 drag at S=L_prime, and mountSigmaApp re-mounts after direct destroy()', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      // 1. ResearchDrawer A-64 refreshes immediately on 3B -> 8B scale change while Tab 2 stays open on a64_u_repair
      const drawerHost = harness.makeNode('div');
      const session = createSigmaSession({ modelScale: '3b', mode: 'A' });
      const drawer = createSigmaResearchDrawer(
        drawerHost as unknown as HTMLElement,
        {
          onToggleOpen: () => {},
          onSelectTab: () => {},
          onFilterLedgerGroup: () => {},
          onSelectLawfulProbe: () => {},
          onRunFaultBreaker: () => {},
          onClearFaultComparison: () => {},
        },
        { session },
      );

      const updateA64 = (): void => {
        const b = session.getActiveBranch();
        drawer.update({
          open: true,
          activeTab: 'lawful_probes',
          ledgerGroupFilter: 'all',
          activeLawfulProbe: 'a64_u_repair',
          activeFaultId: null,
          lastInvariantReport: null,
          polishUnlocked: false,
          appState: { ...createDefaultSigmaAppState(b.branchId), modelScale: b.modelScale },
          coord: b.lastCoord,
        });
      };

      updateA64();
      const text3b = harness.collectAllTextAndLabels(drawerHost).join(' ');
      expect(text3b).toContain('24');

      session.requestConfigSwitch({ modelScale: '8b' }, 'cow_fork', { activate: true });
      updateA64();
      const text8b = harness.collectAllTextAndLabels(drawerHost).join(' ');
      expect(text8b).toContain('32');
      drawer.destroy();

      // 2. View 4 disables A-45 drag slider when S === L' (8)
      const appHost = harness.makeNode('div');
      const app = createSigmaSpatialApp(appHost as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'formation',
      });
      const a45Slider = harness.findByTestId(appHost, 'sigma-ctrl-a45-drag')!;
      const a45Val = harness.findByTestId(appHost, 'sigma-ctrl-a45-drag-val')!;
      expect(a45Slider.disabled).toBe(false);
      app.getDebugHandle().setFormationStride(8);
      expect(a45Slider.disabled).toBe(true);
      expect(a45Val.textContent).toContain("S=L'");
      app.destroy();

      // 3. mountSigmaApp resets module singleton on direct handle.destroy() so re-mount succeeds
      const mountHost1 = harness.makeNode('div');
      const h1 = mountSigmaApp({ host: mountHost1 as unknown as HTMLElement, baseUrl: '/' });
      expect(h1).not.toBeNull();
      h1!.destroy();
      const mountHost2 = harness.makeNode('div');
      const h2 = mountSigmaApp({ host: mountHost2 as unknown as HTMLElement, baseUrl: '/' });
      expect(h2).not.toBeNull();
      expect(h2).not.toBe(h1);
      h2!.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

it('rejects pre-run shuffle and cannot reattach View 7 after teardown', async () => {
  const h = createMockDomHarness();
  h.stubGlobalDocument();
  h.stubGlobalWindow();
  try {
    const host = h.makeNode('div');
    const app = createSigmaSpatialApp(host as unknown as HTMLElement,{initialView:'mode_d'});
    const stage = h.findByTestId(host,'sigma-2d-stage')!;
    const action = h.makeNode('button');
    action.setAttribute('data-action','run-shuffle');
    stage.dispatchEvent('click',{target:action});
    expect.soft(stage.innerHTML.includes('Draw-Order Shuffle:')).toBe(false);
    const pending = app.getDebugHandle().runModeDAsync({sliceBudgetMs:0});
    app.destroy();
    const html = stage.innerHTML;
    await pending;
    expect(stage.listeners.get('click')?.size ?? 0).toBe(0);
    expect(stage.innerHTML === html).toBe(true);
  } finally { vi.unstubAllGlobals(); }
});

it('exposes the full pending suffix and within-window clock, including terminal MAP', () => {
  const s = createSigmaSession({promptTokenIds:[7,8],kvCapacity:18});
  s.stepModeA({numSteps:2,deferCommitToNextM4:true});
  s.stepModeA({numSteps:2,deferCommitToNextM4:true});
  const state = buildTimelineDockStateFromSession(s);
  expect(state.kPend).toBe(8);
  expect(state.maxStepIndex).toBe(2);
  expect(state.stepIndex).toBe(2);
  expect(state.atCapacity).toBe(true);
});

for (const mode of ['A','A_prime','C'] as const) {
  it(mode + ' inspects the previous window without touching execution or the next seed', () => {
    const h=createMockDomHarness();
    h.stubGlobalDocument(); h.stubGlobalWindow();
    try {
      const host=h.makeNode('div');
      const app=createSigmaSpatialApp(host as unknown as HTMLElement,{initialMode:mode});
      const s=app.getSession();
      const b=s.getActiveBranch();
      const next=h.findByTestId(host,'sigma-dock-step-forward')!;
      next.click();
      const before=JSON.stringify(b);
      h.findByTestId(host,'sigma-dock-step-back')!.click();
      next.click();
      expect(JSON.stringify(b) === before).toBe(true);
      const win=h.findByTestId(host,'sigma-clock-window-slider')!;
      win.value='1'; win.dispatchEvent('input',{target:win});
      expect(JSON.stringify(b) === before).toBe(true);
      win.value=String(b.windowIndex); win.dispatchEvent('input',{target:win});
      expect(JSON.stringify(b) === before).toBe(true);
      app.destroy();
    } finally { vi.unstubAllGlobals(); }
  });
}

it('renews lazy passes on each generation including a 2D restore and releases all device names', () => {
  type Handle = {generation:number; kind:string};
  const live = new Set<Handle>();
  let generation=1, stale=0, lost=false;
  const gl = new Proxy({}, {get(_,key:string) {
    if (key===key.toUpperCase()) return key;
    return (...args:Handle[])=>{
      if(key.startsWith('create')) {
        const h={kind:key.slice(6),generation};
        live.add(h);
        return h;
      }
      if(args.some(h=>h?.generation && h.generation!==generation)) stale++;
      if(key.startsWith('delete') && !live.delete(args[0])) stale++;
      if(key==='getError') return 'NO_ERROR';
      if(key==='getInternalformatParameter') return new Int32Array([4,2]);
      if(key==='checkFramebufferStatus') return 'FRAMEBUFFER_COMPLETE';
      if(key==='getProgramParameter'||key==='getShaderParameter') return true;
      if(key==='isContextLost') return lost;
    };
  }}) as WebGL2RenderingContext;
  const h=createMockDomHarness(gl);
  h.stubGlobalDocument(); const w=h.stubGlobalWindow();
  try {
    const host=h.makeNode('div');
    const app=createSigmaSpatialApp(host as unknown as HTMLElement,{initialView:'steering'});
    const debug=app.getDebugHandle();
    const canvas=h.findByTestId(host,'sigma-webgl-canvas')!;
    w.flushRaf();
    const programs=()=>[...live].filter(x=>x.kind==='Program').length;
    expect(programs()).toBe(7);
    for (const background of [false,true,false]) {
      lost=true; live.clear(); generation++;
      canvas.dispatchEvent('webglcontextlost');
      if (background) debug.setView('mode_d');
      lost=false; canvas.dispatchEvent('webglcontextrestored');
      if (background) debug.setView('steering');
      w.flushRaf();
      expect.soft(programs()).toBe(7);
    }
    expect([...live].some(x=>x.kind==='Framebuffer')).toBe(true);
    app.destroy();
    expect(stale).toBe(0);
    expect(live.size).toBe(0);
    expect(w.getQueuedRafCount()).toBe(0);
  } finally {vi.unstubAllGlobals();}
});

describe('Chart input ownership, A-60 and tour isolation', () => {
  const charts=(session:ReturnType<typeof createSigmaSession>)=>{
    const state={...createDefaultSigmaAppState(session.activeBranchId), masksKind:'M3' as const};
    const ctx={session,state,cachedPrefixLen:6};
    return {head:buildMasksStrideModel(ctx).attentionWeights!, spec:buildSpecKvModel(ctx)};
  };
  it('keys both views on six-token content, with equivalent attention reusable past T=6', () => {
    const a=createSigmaSession({promptTokenIds:[1,8,9,10,11,12]});
    const b=createSigmaSession({promptTokenIds:[1,9,8,11,10,13]});
    const x=charts(a), y=charts(b);
    expect.soft(x.head.some((v,i)=>v!==y.head[i])).toBe(true);
    expect.soft(x.spec.round.vStarLogits.some((v,i)=>v!==y.spec.round.vStarLogits[i])).toBe(true);
    expect(y.spec.round.tCurr).toBe(6);
    const cold=charts(createSigmaSession({promptTokenIds:[1,9,8,11,10,13]}));
    expect(cold.head).toEqual(y.head);
    expect(cold.spec.round.vStarLogits).toEqual(y.spec.round.vStarLogits);
    a.stepModeA({numSteps:2});
    expect(charts(a).head).toBe(x.head);
  });
  it('keeps exact T beyond sixteen, flushes the pending suffix privately and handles a full prefix', () => {
    const s=createSigmaSession({promptTokenIds:Array.from({length:17},(_,i)=>i+1),kvCapacity:25});
    expect(charts(s).spec.round.tHist).toBe(17);
    for(const T of [21,25]) {
      s.stepModeA({numSteps:2,commitStride:4,deferCommitToNextM4:true});
      const before=JSON.stringify(s.getActiveBranch());
      const m=charts(s).spec;
      expect([m.round.tHist,m.round.tCurr]).toEqual([T,T]);
      expect(buildSpecKvMarkup(m)).toContain('T_hist='+T);
      expect(JSON.stringify(s.getActiveBranch())===before).toBe(true);
    }
  });
  it('does not need spare KV space for a full healthy branch', () => {
    const s=createSigmaSession({promptTokenIds:[1,8,9,10,11,12,13],kvCapacity:7});
    const model=charts(s).spec;
    expect(model.round.tHist).toBe(7);
    expect(buildSpecKvMarkup(model)).toMatch(/data-action="run-modec-round"[^>]*disabled/);
  });
  it('A-60 only opens a completed candidate, decoupling the draw from token position', async () => {
    const h=createMockDomHarness(); h.stubGlobalDocument(); h.stubGlobalWindow();
    try {
      const host=h.makeNode('div');
      const app=createSigmaSpatialApp(host as unknown as HTMLElement,{initialView:'mode_d'});
      const debug=app.getDebugHandle();
      const stage=h.findByTestId(host,'sigma-2d-stage')!;
      const click=(cid:string,draw:number)=>{
        const b=h.makeNode('button');
        b.setAttribute('data-action','drilldown-sphere');
        b.setAttribute('data-candidate-id',cid);
        const td = h.makeNode('td');
        const i=h.makeNode('input'), j=h.makeNode('input');
        i.setAttribute('data-sigma-draw',''); i.value=String(draw+1);
        j.setAttribute('data-sigma-slot',''); j.value='3';
        td.append(i,j,b);
        stage.dispatchEvent('click',{target:b});
      };
      click('cand_active',0);
      expect(debug.getState().activeView).toBe('mode_d');
      const out=await debug.runModeDAsync({lCand:8,kappaFb:1,sliceBudgetMs:25});
      const {reconstructModeDDiffDrawState}=await import('../src/sigma/modeD');
      const result=out.result as import('../src/sigma/modeD').SigmaModeDResultEx;
      expect(result.cancelled).toBe(false);
      click('cand_short_6',0);
      expect(debug.getState().activeView).toBe('mode_d');
      for(const draw of [0,3]) {
        click('cand_active',draw);
        const v=debug.getActiveScene()!.viewData;
        if (v.kind!=='representation') throw Error('missing geometry');
        const expected=reconstructModeDDiffDrawState({...result.drawInputs,weights:app.getSession().getWeightsForScale('3b')},draw);
        expect(v.slotIndex).toBe(2);
        expect(v.gamma).toBe(expected.gamma);
        expect(v.zt16dNorm).toBeCloseTo(Math.hypot(...expected.zT.subarray(32,48)),10);
        expect(v.expectedEmbed16dNorm).toBeCloseTo(Math.hypot(...expected.ePred.subarray(32,48)),6);
        debug.setView('mode_d');
        expect(stage.innerHTML).toContain('Complete · L_var =');
      }
      app.destroy();
    } finally {vi.unstubAllGlobals();}
  });
  it('prevents local mutations on beats 17 and 19, reports actual samples and selects FLOPs on 20',()=>{
    const h=createMockDomHarness(); h.stubGlobalDocument(); h.stubGlobalWindow();
    try {
      const host=h.makeNode('div');
      const app=createSigmaSpatialApp(host as unknown as HTMLElement);
      const debug=app.getDebugHandle();
      const stage=h.findByTestId(host,'sigma-2d-stage')!;
      debug.startTour(16);
      const simulate=(action:string,attr:string,val:string)=>{
        const b=h.makeNode('button'); b.setAttribute('data-action',action); b.setAttribute(attr,val);
        const before=stage.innerHTML;
        stage.dispatchEvent('click',{target:b});
        expect.soft(stage.innerHTML===before).toBe(true);
      };
      simulate('select-scissor','data-scissor','1');
      debug.goToTourBeat(17); debug.goToTourBeat(18);
      expect.soft(stage.innerHTML.includes('L_diff (K=16)')).toBe(true);
      simulate('select-candidate','data-candidate-id','cand_short_6');
      debug.goToTourBeat(19);
      expect(/is-active" data-action="select-roofline-metric" data-metric="flops"/.test(stage.innerHTML)).toBe(true);
      debug.exitTour(); app.destroy();
    } finally {vi.unstubAllGlobals();}
  });
});

it('switches the shell from paper A-prime to December native sampling and back by replay', () => {
  const h=createMockDomHarness(); h.stubGlobalDocument(); h.stubGlobalWindow();
  try {
    const host=h.makeNode('div');
    const app=createSigmaSpatialApp(host as unknown as HTMLElement,{initialMode:'A_prime'});
    app.getDebugHandle().openDrawer(true,'ledger');
    h.findByTestId(host,'sigma-drawer-policy-december')!.click();
    const b=app.getSession().getActiveBranch();
    expect(b.lastModeATrace!.terminalGamma).toBe(-3);
    expect(b.lastModeATrace!.steps.length).toBe(2);
    h.findByTestId(host,'sigma-drawer-policy-hf')!.click();
    expect(b.policy.hfRevision).toBe('november');
    expect(b.lastModeATrace!.terminalGamma).not.toBe(-3);
    app.destroy();
  } finally {vi.unstubAllGlobals();}
});

it('inspects B and D clocks without changing committed bytes; debug and scene share the active coordinate', () => {
  const h=createMockDomHarness(); h.stubGlobalDocument(); h.stubGlobalWindow();
  try {
    const host=h.makeNode('div');
    const app=createSigmaSpatialApp(host as unknown as HTMLElement,{initialMode:'B'});
    const d=app.getDebugHandle(),s=app.getSession();
    const forward=h.findByTestId(host,'sigma-dock-step-forward')!;
    for(const mode of ['B','D'] as const) {
      if(mode==='B') forward.click();
      else {
        s.runModeDSyncOnBranch({candidateTokenIds:[4,5,6,7],kDiff:4,kRec:1});
        d.setView('macro');
      }
      const b=s.getActiveBranch();
      const before=JSON.stringify(b);
      const end=mode==='B'?2:3;
      h.findByTestId(host,'sigma-dock-step-back')!.click();
      expect.soft(d.getSnapshot().coord?.stepIndex).toBe(end-1);
      expect.soft(d.getActiveScene()?.coord.stepIndex).toBe(end-1);
      forward.click();
      expect(JSON.stringify(b)===before).toBe(true);
      expect.soft(d.getSnapshot().coord?.stepIndex).toBe(end);
    }
    app.destroy();
  } finally {vi.unstubAllGlobals();}
});

it('does not reuse a local shuffle or drilldown after an out-of-band prefix revision', () => {
  const h=createMockDomHarness(); h.stubGlobalDocument(); h.stubGlobalWindow();
  try {
    const host=h.makeNode('div');
    const app=createSigmaSpatialApp(host as unknown as HTMLElement,{initialView:'mode_d'});
    const d=app.getDebugHandle(),s=app.getSession();
    const stage=h.findByTestId(host,'sigma-2d-stage')!;
    s.runModeDSyncOnBranch({candidateTokenIds:[64,65,67,68,70,71,75,76],kDiff:4,kRec:1});
    d.setView('mode_d');
    expect(stage.innerHTML.includes('Complete · L_var =')).toBe(true);
    s.stepModeB();
    const action=h.makeNode('button');
    action.setAttribute('data-action','run-shuffle');
    stage.dispatchEvent('click',{target:action});
    expect(stage.innerHTML.includes('Draw-Order Shuffle:')).toBe(false);
    expect(stage.innerHTML.includes('Complete · L_var =')).toBe(false);
    app.destroy();
  } finally {vi.unstubAllGlobals();}
});

it('makes the paired quadrant controls read-only before any local rerender', () => {
  const h=createMockDomHarness(); h.stubGlobalDocument(); h.stubGlobalWindow();
  try {
    const host=h.makeNode('div');
    const app=createSigmaSpatialApp(host as unknown as HTMLElement);
    const d=app.getDebugHandle();
    d.startTour(12);
    const button=h.makeNode('button');
    button.setAttribute('data-action','select-time-grid');
    button.setAttribute('data-grid','G1_uniform_t');
    const panel=host.querySelectorAll('div').find(n=>n.innerHTML.includes('data-action="select-time-grid"'));
    expect(panel).toBeDefined();
    const before=panel!.innerHTML;
    panel!.dispatchEvent('click',{target:button});
    expect(panel!.innerHTML===before).toBe(true);
    app.destroy();
  } finally {vi.unstubAllGlobals();}
});

describe('Sigma polish regressions (View 6 Mode C->B fast path, standalone macro coord.stepIndex)', () => {
  it('invalidates lastModeCRound fast path after stepModeB consumes pending bonus without changing committedLen', () => {
    const s = createSigmaSession({ modelScale: '3b', mode: 'C' });
    s.prefillPrompt([1, 2, 3, 4]);
    s.stepModeC({ schedule: 'III-A' });
    s.stepModeB();
    const b = s.getActiveBranch();
    expect(b.mode).toBe('B');
    const baseState = createDefaultSigmaAppState(s.activeBranchId);
    const model = buildSpecKvModel({
      session: s,
      state: {
        ...baseState,
        modelScale: '3b',
        policy: { ...baseState.policy, modeCSchedule: 'III-A', modeCDrafter: 'paper_lora' },
      },
    });
    expect(model.round).not.toBe(b.lastModeCRound);
  });

  it('stamps standalone buildSigmaMacroScene coord.stepIndex from branch.lastCoord.stepIndex', async () => {
    const { buildSigmaMacroScene } = await import('../src/sigma/scene/macroScene');
    const s = createSigmaSession({ modelScale: '3b', mode: 'A' });
    s.stepModeA();
    s.stepModeA();
    const b = s.getActiveBranch();
    const overridden = { ...b, lastCoord: { ...b.lastCoord, stepIndex: 0 } };
    const proxy = Object.assign(Object.create(Object.getPrototypeOf(s)), s, {
      getActiveBranch: () => overridden,
      getBranch: (id: string) => (id === overridden.branchId ? overridden : s.getBranch(id)),
    });
    const scene = buildSigmaMacroScene(proxy, { focusLayerIndex: 12 });
    expect(scene.coord.stepIndex).toBe(0);
  });
});


// ============================================================================
// 9. ISSUE #18 & #20 REGRESSION GUARDRAILS (FAULT LAB PROVENANCE/INVALIDATION
//    & A-16 DISK DRAG RAF COALESCING / NO-OP / UNCHANGED A-37 PRESERVATION)
// ============================================================================

describe('Issue #18: Fault Lab provenance, invalidation (3B->8B->3B & same-branch forward), no silent rerun', () => {
  it('clears Fault Lab comparison on 3B->8B->3B and same-branch Step Forward, labels provenance, and never mutates healthy branch', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement);
      const debug = app.getDebugHandle();
      const session = app.getSession();

      // Open drawer to Fault Lab on default 3B branch and snapshot healthy branch
      debug.openDrawer(true, 'fault_lab');
      const branch3b = session.getActiveBranch();
      const branch3bId = branch3b.branchId;
      const before3b = JSON.stringify(branch3b);

      const runBtn = h.findByTestId(host, 'sigma-fault-run-steered_feedback_leak')!;
      runBtn.click();

      const compPanel = h.findByTestId(host, 'sigma-fault-comparison-panel')!;
      const invBadge = h.findByTestId(host, 'sigma-invariant-summary-badge')!;
      expect(compPanel.hidden).toBe(false);
      expect(invBadge.textContent).toContain('Fault Clone');
      const compText = h.collectAllTextAndLabels(compPanel).join(' ');
      expect(compText).toContain('3B');
      expect(compText).toContain(branch3b.label);
      expect(JSON.stringify(branch3b)).toBe(before3b);

      // Close drawer, switch to 8B, reopen drawer: stale 3B comparison MUST be cleared
      debug.openDrawer(false);
      debug.setScale('8b');
      const branch8b = session.getActiveBranch();
      const before8b = JSON.stringify(branch8b);
      debug.openDrawer(true, 'fault_lab');
      expect(compPanel.hidden).toBe(true);
      expect(invBadge.textContent).toContain('Healthy Branch');
      expect(JSON.stringify(branch8b)).toBe(before8b);

      // Switch back to 3B branch: MUST stay cleared (no resurrection, no silent rerun)
      const spy = vi.spyOn(session, 'runFaultBreakerComparison');
      h.findByTestId(host, 'sigma-branch-pill-0')!.click();
      expect(session.getActiveBranch().branchId).toBe(branch3bId);
      expect(compPanel.hidden).toBe(true);
      expect(invBadge.textContent).toContain('Healthy Branch');
      expect(spy).toHaveBeenCalledTimes(0);
      expect(JSON.stringify(branch3b)).toBe(before3b);
      spy.mockRestore();

      // Rerun on 3B, then advance same branch via Step Forward -> MUST invalidate & never silently rerun
      runBtn.click();
      expect(compPanel.hidden).toBe(false);
      const kvBeforeStep = session.getActiveBranch().kvCache.materializedLen;
      const spy2 = vi.spyOn(session, 'runFaultBreakerComparison');
      h.findByTestId(host, 'sigma-dock-step-forward')!.click();
      expect(session.getActiveBranch().kvCache.materializedLen).toBeGreaterThan(kvBeforeStep);
      expect(compPanel.hidden).toBe(true);
      expect(invBadge.textContent).toContain('Healthy Branch');
      expect(spy2).toHaveBeenCalledTimes(0);
      spy2.mockRestore();

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('standalone ResearchDrawer never silently reruns Fault Lab when source branch or revision changes', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const session = createSigmaSession({ modelScale: '3b', mode: 'A' });
      session.stepModeA({ numSteps: 2 });
      const host = h.makeNode('div');
      const drawer = createSigmaResearchDrawer(
        host as unknown as HTMLElement,
        {
          onToggleOpen: () => {},
          onSelectTab: () => {},
          onFilterLedgerGroup: () => {},
          onSelectLawfulProbe: () => {},
          onRunFaultBreaker: () => {},
          onClearFaultComparison: () => {},
        },
        { getSession: () => session },
      );

      const baseAppState = createDefaultSigmaAppState(session.activeBranchId);
      drawer.update({
        open: true,
        activeTab: 'fault_lab',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: session.getActiveBranch().lastInvariantReport ?? null,
        polishUnlocked: false,
        appState: baseAppState,
        coord: session.getActiveBranch().lastCoord,
      });

      // User explicitly runs a fault breaker once on 3B
      h.findByTestId(host, 'sigma-fault-run-steered_feedback_leak')!.click();
      const compPanel = h.findByTestId(host, 'sigma-fault-comparison-panel')!;
      expect(compPanel.hidden).toBe(false);

      // Advance same branch revision and re-update drawer while host still passes old activeFaultId without activeFaultComparison
      const spy = vi.spyOn(session, 'runFaultBreakerComparison');
      session.stepModeA({ numSteps: 2 });
      drawer.update({
        open: true,
        activeTab: 'fault_lab',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: 'steered_feedback_leak',
        lastInvariantReport: session.getActiveBranch().lastInvariantReport ?? null,
        polishUnlocked: false,
        appState: baseAppState,
        coord: session.getActiveBranch().lastCoord,
      });

      expect(spy).toHaveBeenCalledTimes(0);
      expect(compPanel.hidden).toBe(true);
      expect(h.findByTestId(host, 'sigma-invariant-summary-badge')!.textContent).toContain('Healthy Branch');
      spy.mockRestore();
      drawer.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('Issue #20: A-16 disk drag RAF coalescing, clamped no-ops, and unchanged A-37 preservation', () => {
  function attachWindowEventBus(winObj: Record<string, unknown>) {
    const map = new Map<string, Set<(...args: unknown[]) => void>>();
    winObj.addEventListener = (type: string, fn: (...args: unknown[]) => void) => {
      let set = map.get(type);
      if (!set) {
        set = new Set();
        map.set(type, set);
      }
      set.add(fn);
    };
    winObj.removeEventListener = (type: string, fn: (...args: unknown[]) => void) => {
      map.get(type)?.delete(fn);
    };
    const dispatch = (type: string, payload: Record<string, unknown> = {}) => {
      const set = map.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) fn({ type, preventDefault: () => {}, ...payload });
    };
    return { dispatch, count: (type: string) => map.get(type)?.size ?? 0 };
  }

  it('renderView3SteeringDisk2D coalesces 20 pointermoves to 1 update per RAF, skips clamped no-ops, and flushes on release/cancel', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    const bus = attachWindowEventBus(w.winObj);
    try {
      const session = createSigmaSession({ modelScale: '3b', mode: 'A' });
      session.stepModeA({ numSteps: 3, guidanceScale: 2.0 });
      const scene = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: 2.0,
        tau: 0.7,
        samplerKind: 'U2_ddim',
      });
      const diskCtx = extractSteeringDisk2DContext(scene)!;
      const model = buildSteeringDisk2DModel(diskCtx);
      expect(model.canInvert2D).toBe(true);

      const markup0 = buildSteeringDisk2DMarkup(model);
      const vb = markup0.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/)!;
      const svgW = Number(vb[1]);
      const svgH = Number(vb[2]);

      const container = h.makeNode('div');
      const pointFor = (targetW: number, targetTau: number) => {
        const curHtml = container.innerHTML || markup0;
        const curCx = Number(curHtml.match(/data-cx="([^"]+)"/)![1]);
        const curCy = Number(curHtml.match(/data-cy="([^"]+)"/)![1]);
        const curScale = Number(curHtml.match(/data-scale="([^"]+)"/)![1]);
        const lu = (targetW - 1.0) / targetTau;
        const lv = 1.0 / targetTau - 1.0;
        const x2d = model.disk.eCond2D[0] + lu * model.disk.rayU2D[0] + lv * model.disk.rayV2D[0];
        const y2d = model.disk.eCond2D[1] + lu * model.disk.rayU2D[1] + lv * model.disk.rayV2D[1];
        return { clientX: curCx + x2d * curScale, clientY: curCy - y2d * curScale };
      };

      const mockSvg = h.makeNode('svg');
      mockSvg.dataset.testid = 'sigma-a16-disk-svg';
      mockSvg.clientWidth = svgW;
      mockSvg.clientHeight = svgH;

      let innerHtmlWrites = 0;
      const origDesc = Object.getOwnPropertyDescriptor(container, 'innerHTML')!;
      Object.defineProperty(container, 'innerHTML', {
        get: () => origDesc.get!.call(container),
        set: (v: string) => {
          innerHtmlWrites += 1;
          origDesc.set!.call(container, v);
        },
        configurable: true,
      });
      container.querySelector = (sel: string) =>
        sel.includes('sigma-a16-disk-svg') ? mockSvg : null;

      const dragSamples: Array<{ w: number; tau: number }> = [];
      let dragEnds = 0;
      const handle = renderView3SteeringDisk2D(
        container as unknown as HTMLElement,
        diskCtx,
        {
          onSteeringDrag: (nw, nt) => dragSamples.push({ w: nw, tau: nt }),
          onSteeringDragEnd: () => {
            dragEnds += 1;
          },
        } as Parameters<typeof renderView3SteeringDisk2D>[2],
      );

      // Reset after initial mount
      innerHtmlWrites = 0;

      // Start drag with pointerdown at w=1.5, tau=0.8
      const p0 = pointFor(1.5, 0.8);
      container.dispatchEvent('pointerdown', { target: mockSvg, ...p0 });
      expect(dragSamples.length).toBe(1);
      expect(innerHtmlWrites).toBe(1);
      expect(bus.count('pointermove')).toBe(1);

      // Fire 20 rapid pointermove samples within ONE animation frame
      innerHtmlWrites = 0;
      dragSamples.length = 0;
      for (let i = 1; i <= 20; i += 1) {
        const pt = pointFor(1.5 + i * 0.08, 0.8 - i * 0.015);
        bus.dispatch('pointermove', pt);
      }
      // Must NOT synchronously rebuild 20 times before RAF
      expect(innerHtmlWrites).toBe(0);
      expect(dragSamples.length).toBe(0);

      // Flush ONE RAF -> coalesces to the 20th sample ONLY
      w.flushRaf();
      expect(innerHtmlWrites).toBe(1);
      expect(dragSamples.length).toBe(1);
      expect(dragSamples[0]!.w).toBeCloseTo(1.5 + 20 * 0.08, 3);
      expect(dragSamples[0]!.tau).toBeCloseTo(0.8 - 20 * 0.015, 3);

      // Fire 10 clamped moves far beyond (wMax=4.0, tauMin=0.25) -> only the first updates, rest are clamped no-ops
      innerHtmlWrites = 0;
      dragSamples.length = 0;
      for (let i = 0; i < 10; i += 1) {
        const clampedPt = pointFor(25 + i * 5, 0.02);
        bus.dispatch('pointermove', clampedPt);
        w.flushRaf();
      }
      expect(innerHtmlWrites).toBe(1);
      expect(dragSamples.length).toBe(1);
      expect(dragSamples[0]!.w).toBeCloseTo(4.0, 5);
      expect(dragSamples[0]!.tau).toBeCloseTo(0.25, 5);

      // Queue one more valid pointermove and immediately pointerup without flushing RAF -> MUST flush final sample
      innerHtmlWrites = 0;
      dragSamples.length = 0;
      const pFinal = pointFor(2.4, 0.65);
      bus.dispatch('pointermove', pFinal);
      expect(dragSamples.length).toBe(0);
      bus.dispatch('pointerup', pFinal);
      expect(dragSamples.length).toBe(1);
      expect(dragSamples[0]!.w).toBeCloseTo(2.4, 3);
      expect(dragSamples[0]!.tau).toBeCloseTo(0.65, 3);
      expect(dragEnds).toBe(1);
      expect(bus.count('pointermove')).toBe(0);

      // Verify pointercancel also flushes pending sample and detaches listeners
      dragSamples.length = 0;
      container.dispatchEvent('pointerdown', { target: mockSvg, ...pointFor(1.8, 0.75) });
      const pCancel = pointFor(2.9, 0.55);
      bus.dispatch('pointermove', pCancel);
      bus.dispatch('pointercancel', pCancel);
      expect(dragSamples.at(-1)!.w).toBeCloseTo(2.9, 3);
      expect(dragSamples.at(-1)!.tau).toBeCloseTo(0.55, 3);
      expect(dragEnds).toBe(2);
      expect(bus.count('pointermove')).toBe(0);

      handle.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('createSigmaSpatialApp coalesces Steering drag GL uploads/frames, preserves unchanged A-37 panel, and preserves keyboard sliders', () => {
    let bufferUploads = 0;
    let atlasUploads = 0;
    const gl = new Proxy(
      {},
      {
        get(_, key: string) {
          if (key === key.toUpperCase()) return key;
          return (..._args: unknown[]) => {
            if (key === 'bufferData') bufferUploads += 1;
            if (key === 'texImage2D' || key === 'texSubImage2D') atlasUploads += 1;
            if (key.startsWith('create')) return { kind: key.slice(6) };
            if (key === 'getError') return 'NO_ERROR';
            if (key === 'getInternalformatParameter') return new Int32Array([4, 2]);
            if (key === 'checkFramebufferStatus') return 'FRAMEBUFFER_COMPLETE';
            if (key === 'getProgramParameter' || key === 'getShaderParameter') return true;
            if (key === 'isContextLost') return false;
            return undefined;
          };
        },
      },
    ) as unknown as WebGL2RenderingContext;

    const h = createMockDomHarness(gl);
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    const bus = attachWindowEventBus(w.winObj);
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, { initialView: 'steering' });
      const debug = app.getDebugHandle();
      w.flushRaf();

      const diskHost = h.findByTestId(host, 'sigma-view3-a16-host')!;
      const quadHost = h.findByTestId(host, 'sigma-view3-a37-host')!;

      const initMarkup = diskHost.innerHTML;
      const vb = initMarkup.match(/viewBox="0 0 ([\d.]+) ([\d.]+)"/)!;
      const svgW = Number(vb[1]);
      const svgH = Number(vb[2]);

      const mockSvg = h.makeNode('svg');
      mockSvg.dataset.testid = 'sigma-a16-disk-svg';
      mockSvg.clientWidth = svgW;
      mockSvg.clientHeight = svgH;
      diskHost.querySelector = (sel: string) =>
        sel.includes('sigma-a16-disk-svg') ? mockSvg : null;

      let diskWrites = 0;
      let quadWrites = 0;
      const diskDesc = Object.getOwnPropertyDescriptor(diskHost, 'innerHTML')!;
      Object.defineProperty(diskHost, 'innerHTML', {
        get: () => diskDesc.get!.call(diskHost),
        set: (v: string) => {
          diskWrites += 1;
          diskDesc.set!.call(diskHost, v);
        },
        configurable: true,
      });
      const quadDesc = Object.getOwnPropertyDescriptor(quadHost, 'innerHTML')!;
      Object.defineProperty(quadHost, 'innerHTML', {
        get: () => quadDesc.get!.call(quadHost),
        set: (v: string) => {
          quadWrites += 1;
          quadDesc.set!.call(quadHost, v);
        },
        configurable: true,
      });

      const scene0 = debug.getActiveScene()!;
      const diskCtx0 = extractSteeringDisk2DContext(scene0)!;
      const model0 = buildSteeringDisk2DModel(diskCtx0);
      const pointFor = (targetW: number, targetTau: number) => {
        const curHtml = diskHost.innerHTML || initMarkup;
        const curCx = Number(curHtml.match(/data-cx="([^"]+)"/)![1]);
        const curCy = Number(curHtml.match(/data-cy="([^"]+)"/)![1]);
        const curScale = Number(curHtml.match(/data-scale="([^"]+)"/)![1]);
        const lu = (targetW - 1.0) / targetTau;
        const lv = 1.0 / targetTau - 1.0;
        const x2d = model0.disk.eCond2D[0] + lu * model0.disk.rayU2D[0] + lv * model0.disk.rayV2D[0];
        const y2d = model0.disk.eCond2D[1] + lu * model0.disk.rayU2D[1] + lv * model0.disk.rayV2D[1];
        return { clientX: curCx + x2d * curScale, clientY: curCy - y2d * curScale };
      };

      // Set tau=0.7 first via slider so ray-u drag stays strictly inside (w, tau) cone
      const tauInput = h.findByTestId(host, 'sigma-ctrl-tau')!;
      tauInput.value = '0.7';
      tauInput.dispatchEvent('input', { target: tauInput });
      w.flushRaf();
      expect(debug.getState().steeringTau).toBeCloseTo(0.7, 5);

      const atlasBeforeRay = debug.getSnapshot().atlasUploadCount;
      bufferUploads = 0;
      atlasUploads = 0;
      diskWrites = 0;
      quadWrites = 0;

      // Start A-16 disk drag at (w=1.4, tau=0.7), then 20 rapid moves keeping tau=0.7 and varying w -> 3.4
      diskHost.dispatchEvent('pointerdown', { target: mockSvg, ...pointFor(1.4, 0.7) });
      for (let i = 1; i <= 20; i += 1) {
        bus.dispatch('pointermove', pointFor(1.4 + i * 0.1, 0.7));
      }
      // Flush frames (1st RAF renders pointerdown & coalesces move #20 -> queues scene RAF; 2nd RAF renders move #20)
      w.flushRaf();
      w.flushRaf();
      bus.dispatch('pointerup', pointFor(3.4, 0.7));
      w.flushRaf();

      // Dramatically coalesced: <= 2 atlas uploads & <= 3 disk writes (pointerdown + coalesced move + optional release scale refit, NOT 21!), and ZERO A-37 rebuilds since tau stayed 0.7!
      expect(diskWrites).toBeLessThanOrEqual(3);
      expect(quadWrites).toBe(0);
      expect(debug.getSnapshot().atlasUploadCount - atlasBeforeRay).toBeLessThanOrEqual(2);
      expect(atlasUploads).toBeLessThanOrEqual(4);
      expect(bufferUploads).toBeLessThanOrEqual(24);
      expect(debug.getState().steeringW).toBeCloseTo(3.4, 2);
      expect(debug.getState().steeringTau).toBeCloseTo(0.7, 2);

      // Diagonal drag (varying BOTH w and tau across 20 moves): A-37 updates at most once per coalesced frame (<= 2, NOT 22!)
      const atlasBeforeDiag = debug.getSnapshot().atlasUploadCount;
      bufferUploads = 0;
      atlasUploads = 0;
      diskWrites = 0;
      quadWrites = 0;
      diskHost.dispatchEvent('pointerdown', { target: mockSvg, ...pointFor(1.6, 0.8) });
      for (let i = 1; i <= 20; i += 1) {
        bus.dispatch('pointermove', pointFor(1.6 + i * 0.08, 0.8 - i * 0.015));
      }
      w.flushRaf();
      w.flushRaf();
      bus.dispatch('pointerup', pointFor(3.2, 0.5));
      w.flushRaf();
      expect(diskWrites).toBeLessThanOrEqual(3);
      expect(quadWrites).toBeLessThanOrEqual(2);
      expect(quadWrites).toBeGreaterThanOrEqual(1);
      expect(debug.getSnapshot().atlasUploadCount - atlasBeforeDiag).toBeLessThanOrEqual(2);
      expect(debug.getState().steeringW).toBeCloseTo(3.2, 2);
      expect(debug.getState().steeringTau).toBeCloseTo(0.5, 2);
      expect(debug.getActiveScene()?.viewData.kind).toBe('steering');
      const activeVd = debug.getActiveScene()?.viewData;
      if (activeVd?.kind === 'steering') {
        expect(activeVd.guidanceScale).toBeCloseTo(3.2, 2);
      }

      // Keyboard slider w-only change preserves A-37 unchanged (0 A-37 writes)
      quadWrites = 0;
      const wInput = h.findByTestId(host, 'sigma-ctrl-w')!;
      wInput.value = '2.2';
      wInput.dispatchEvent('input', { target: wInput });
      w.flushRaf();
      expect(debug.getState().steeringW).toBeCloseTo(2.2, 5);
      expect(quadWrites).toBe(0);

      // Keyboard slider tau change updates A-37 ONCE; repeated same tau does 0 rebuilds
      tauInput.value = '0.4';
      tauInput.dispatchEvent('input', { target: tauInput });
      w.flushRaf();
      expect(debug.getState().steeringTau).toBeCloseTo(0.4, 5);
      expect(quadWrites).toBe(1);

      const atlasBeforeNoop = debug.getSnapshot().atlasUploadCount;
      quadWrites = 0;
      tauInput.value = '0.4';
      tauInput.dispatchEvent('input', { target: tauInput });
      w.flushRaf();
      expect(quadWrites).toBe(0);
      expect(debug.getSnapshot().atlasUploadCount).toBe(atlasBeforeNoop);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('UI-Charts audit fixes (SIGMA-REG02, SIGMA-V18, SIGMA-V35, SIGMA-V37, SIGMA-V38, SIGMA-V45)', () => {
  function attachWindowEventBus(winObj: Record<string, unknown>) {
    const map = new Map<string, Set<(...args: unknown[]) => void>>();
    winObj.addEventListener = (type: string, fn: (...args: unknown[]) => void) => {
      let set = map.get(type);
      if (!set) {
        set = new Set();
        map.set(type, set);
      }
      set.add(fn);
    };
    winObj.removeEventListener = (type: string, fn: (...args: unknown[]) => void) => {
      map.get(type)?.delete(fn);
    };
    const dispatch = (type: string, payload: Record<string, unknown> = {}) => {
      const set = map.get(type);
      if (!set) return;
      for (const fn of Array.from(set)) fn({ type, preventDefault: () => {}, ...payload });
    };
    return { dispatch };
  }

  it('SIGMA-REG02(a/b): View 5 masks renders rewound prefix history and scrubs truncate fractional indices', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'masks',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      const stepFwd = h.findByTestId(host, 'sigma-dock-step-forward')!;
      const winSlider = h.findByTestId(host, 'sigma-clock-window-slider')!;
      const stepSlider = h.findByTestId(host, 'sigma-clock-step-slider')!;
      const stage2d = h.findByTestId(host, 'sigma-2d-stage')!;

      // Advance to Window 2
      stepFwd.click();
      const liveLen = debug.getSession().getActiveBranch().kvCache.committedLen;
      expect(debug.getSession().getActiveBranch().windowIndex).toBe(2);
      expect(stage2d.innerHTML).toContain(`Live KV T=${liveLen}`);

      // Scrub with fractional index 1.9 -> Math.trunc(1.9) === 1 and View 5 reflects W1 prefix (< liveLen)
      winSlider.value = '1.9';
      winSlider.dispatchEvent('input', { target: winSlider });
      const winVal = h.findByTestId(host, 'sigma-clock-window-value')!;
      expect(winVal.textContent).toBe('W1/2');
      expect(stage2d.innerHTML).not.toContain(`Live KV T=${liveLen}`);
      expect(stage2d.innerHTML).toContain(`Live KV T=${liveLen - 4}`);

      // Fractional step scrub truncates cleanly
      stepSlider.value = '1.7';
      stepSlider.dispatchEvent('input', { target: stepSlider });
      expect(h.findByTestId(host, 'sigma-clock-step-value')!.textContent).toContain('S1/');

      // Return to W2 restores live prefix
      winSlider.value = '2';
      winSlider.dispatchEvent('input', { target: winSlider });
      expect(stage2d.innerHTML).toContain(`Live KV T=${liveLen}`);

      app.destroy();
      void w;
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-REG02(c/d): cross-mode A->B replays prior Mode A window at S0 & steps forward past frontier, and post-A Mode D disables winSlider & btnStepBack at MC1', async () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'masks',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      const winSlider = h.findByTestId(host, 'sigma-clock-window-slider')!;
      const stepSlider = h.findByTestId(host, 'sigma-clock-step-slider')!;
      const stepBack = h.findByTestId(host, 'sigma-dock-step-back')!;
      const stepFwd = h.findByTestId(host, 'sigma-dock-step-forward')!;
      const prefixVal = h.findByTestId(host, 'sigma-clock-prefix-value')!;

      // Mode A Window 1 committedLen (prompt 6 + 4 = 10), then fork to Mode B via CoW fork (same KV, windowIndex=1)
      const modeABranchId = debug.getSession().getActiveBranch().branchId;
      const modeALen = debug.getSession().getActiveBranch().kvCache.committedLen;
      debug.getSession().forkBranch(modeABranchId, 'A-to-B', { mode: 'B', activate: true });
      debug.getSession().stepModeB();
      debug.getSession().stepModeB();
      debug.setView('masks');

      expect(debug.getSession().getActiveBranch().mode).toBe('B');
      expect(debug.getSession().getActiveBranch().windowIndex).toBe(1);
      expect(debug.getSession().getActiveBranch().lastModeBTrace?.steps.length).toBe(2);
      expect(winSlider.disabled).toBe(true);

      // Scrub Mode B back to S0/2 -> MUST keep prior Mode A window committedLen (NOT drop back to 6!)
      stepSlider.value = '0';
      stepSlider.dispatchEvent('input', { target: stepSlider });
      expect(prefixVal.textContent).toContain(`T_curr ${modeALen}`);
      expect(stepBack.disabled).toBe(true);
      expect(h.findByTestId(host, 'sigma-clock-step-value')!.textContent).toContain('S0/2 · g=0.00');

      // Scrub back to S2/2 frontier and click Step Forward -> MUST advance to S3/3 (NOT jump back to S0/2!)
      stepSlider.value = '2';
      stepSlider.dispatchEvent('input', { target: stepSlider });
      stepFwd.click();
      expect(debug.getSession().getActiveBranch().lastModeBTrace?.steps.length).toBe(3);
      expect(h.findByTestId(host, 'sigma-clock-step-value')!.textContent).toContain('S3/3');

      // Post-Mode-A Mode D: fork Mode A branch to Mode D with windowIndex=1 and run Mode D
      debug.getSession().forkBranch(modeABranchId, 'A-to-D', { mode: 'D', activate: true });
      debug.setView('mode_d');
      await debug.runModeDAsync({ lCand: 8, sliceBudgetMs: 100 });
      const drawCount = debug.getSession().getActiveBranch().lastModeDResult!.diffDraws.length;
      expect(debug.getSession().getActiveBranch().windowIndex).toBe(1);
      expect(winSlider.disabled).toBe(true);

      // Scrub to MC1/N -> btnStepBack MUST be disabled even though windowIndex === 1
      stepSlider.value = '0';
      stepSlider.dispatchEvent('input', { target: stepSlider });
      expect(h.findByTestId(host, 'sigma-clock-step-value')!.textContent).toContain(`MC1/${drawCount}`);
      expect(stepBack.disabled).toBe(true);

      // Scrub to MCN/N and attempt window scrub -> MUST be ignored in Mode D (stays MCN/N)
      stepSlider.value = String(drawCount - 1);
      stepSlider.dispatchEvent('input', { target: stepSlider });
      winSlider.disabled = false;
      winSlider.value = '0';
      winSlider.dispatchEvent('input', { target: winSlider });
      expect(h.findByTestId(host, 'sigma-clock-step-value')!.textContent).toContain(`MC${drawCount}/${drawCount}`);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-V18: customTourHook goToTourBeat and tour-act click cancel an in-flight Mode D run', async () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'mode_d',
        initialMode: 'D',
      });
      const debug = app.getDebugHandle();
      let hookActive = false;
      let curBeat = 0;
      const makeBeatSnap = (beatIndex: number) => ({
        beatIndex,
        totalBeats: 20,
        actId: 'act1_macro' as const,
        actIndex: 0,
        title: `Beat ${beatIndex + 1}`,
        summary: 'Tour beat summary',
        targetView: 'macro' as const,
        coord: null,
      });
      const hook: SigmaGuidedTourHook = {
        start: (beatIndex = 0) => {
          hookActive = true;
          curBeat = beatIndex;
          return makeBeatSnap(curBeat);
        },
        goToBeat: (beatIndex) => {
          hookActive = true;
          curBeat = beatIndex;
          return makeBeatSnap(curBeat);
        },
        nextBeat: () => {
          curBeat = Math.min(19, curBeat + 1);
          return makeBeatSnap(curBeat);
        },
        prevBeat: () => {
          curBeat = Math.max(0, curBeat - 1);
          return makeBeatSnap(curBeat);
        },
        exit: () => {
          hookActive = false;
        },
        isActive: () => hookActive,
        getBeatIndex: () => curBeat,
        getBeatCount: () => 20,
        getCurrentBeat: () => (hookActive ? makeBeatSnap(curBeat) : null),
      };
      debug.registerGuidedTourController(hook);

      // Start Mode D cooperatively and immediately call goToTourBeat via customTourHook
      const run1 = debug.runModeDAsync({ lCand: 8, sliceBudgetMs: 1 });
      const genBefore1 = debug.getSession().currentRequestGenId();
      expect(debug.getState().modeDRunning).toBe(true);
      debug.goToTourBeat(2);
      expect(debug.getState().modeDRunning).toBe(false);
      expect(debug.getSession().currentRequestGenId()).toBeGreaterThan(genBefore1);
      await run1;

      // Also verify tour-act jump button cancels in-flight Mode D via customTourHook
      debug.exitTour();
      debug.setView('mode_d');
      const run2 = debug.runModeDAsync({ lCand: 8, sliceBudgetMs: 1 });
      const genBefore2 = debug.getSession().currentRequestGenId();
      expect(debug.getState().modeDRunning).toBe(true);
      const actBtn = h.findByTestId(host, 'sigma-tour-act-act2_representation')!;
      actBtn.click();
      expect(debug.getState().modeDRunning).toBe(false);
      expect(debug.getSession().currentRequestGenId()).toBeGreaterThan(genBefore2);
      await run2;

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-V35: Free-Explore steeringTimeGrid and masksInspectedHead do not bleed into Tour Beats and restore on exit', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, { initialView: 'steering' });
      const debug = app.getDebugHandle();

      const isGridActive = (html: string, gridId: string): boolean => {
        const start = html.indexOf(`data-grid="${gridId}"`);
        if (start < 0) return false;
        const end = html.indexOf('</g>', start);
        return html.slice(start, end).includes('stroke="#B8CFE3"');
      };

      // Mutate Free-Explore steering time grid to G1_uniform_t
      const quadHost = h.findByTestId(host, 'sigma-view3-a37-host')!;
      const g1Btn = h.makeNode('button');
      g1Btn.setAttribute('data-action', 'select-time-grid');
      g1Btn.setAttribute('data-grid', 'G1_uniform_t');
      g1Btn.closest = (sel: string) => (sel.includes('select-time-grid') ? g1Btn : null);
      quadHost.dispatchEvent('click', { target: g1Btn });
      expect(isGridActive(quadHost.innerHTML, 'G1_uniform_t')).toBe(true);

      // Mutate Free-Explore masks inspected head to Head 2
      debug.setView('masks');
      const stage2d = h.findByTestId(host, 'sigma-2d-stage')!;
      const headBtn = h.makeNode('button');
      headBtn.setAttribute('data-action', 'select-head');
      headBtn.setAttribute('data-head', '2');
      headBtn.closest = (sel: string) => (sel.includes('data-action') ? headBtn : null);
      stage2d.dispatchEvent('click', { target: headBtn });
      expect(stage2d.innerHTML).toContain('class="sigma-c2d-btn is-active" data-action="select-head" data-head="2"');

      // Enter Tour Beat 11 (steering) -> MUST reset time grid to canonical G2_uniform_gamma
      debug.startTour(10);
      expect(debug.getState().activeView).toBe('steering');
      expect(isGridActive(quadHost.innerHTML, 'G2_uniform_gamma')).toBe(true);
      expect(isGridActive(quadHost.innerHTML, 'G1_uniform_t')).toBe(false);

      // Jump to Tour Beat 15 (masks) -> MUST reset inspected head to Head 0
      debug.goToTourBeat(14);
      expect(debug.getState().activeView).toBe('masks');
      expect(stage2d.innerHTML).toContain('class="sigma-c2d-btn is-active" data-action="select-head" data-head="0"');

      // Exit Tour -> restores Free-Explore Head 2 and G1_uniform_t
      debug.exitTour();
      expect(debug.getState().activeView).toBe('masks');
      expect(stage2d.innerHTML).toContain('class="sigma-c2d-btn is-active" data-action="select-head" data-head="2"');
      debug.setView('steering');
      expect(isGridActive(quadHost.innerHTML, 'G1_uniform_t')).toBe(true);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-V37: A-16 anchors pxPerUnit during active pointer drag and restores dynamic scale on release; pointer range sliders coalesce to RAF', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    const bus = attachWindowEventBus(w.winObj);
    try {
      // Part A: A-16 anchored pxPerUnit across drag
      const session = createSigmaSession({ modelScale: '3b', mode: 'A' });
      session.stepModeA({ numSteps: 3, guidanceScale: 1.2 });
      const scene = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: 1.2,
        tau: 0.9,
        samplerKind: 'U2_ddim',
      });
      const diskCtx = extractSteeringDisk2DContext(scene)!;
      const model = buildSteeringDisk2DModel(diskCtx);
      const container = h.makeNode('div');
      const mockSvg = h.makeNode('svg');
      mockSvg.dataset.testid = 'sigma-a16-disk-svg';
      mockSvg.clientWidth = 310;
      mockSvg.clientHeight = 184;
      container.querySelector = (sel: string) => (sel.includes('sigma-a16-disk-svg') ? mockSvg : null);

      const handle = renderView3SteeringDisk2D(container as unknown as HTMLElement, diskCtx);
      const readScale = () => Number(container.innerHTML.match(/data-scale="([^"]+)"/)![1]);
      const readCx = () => Number(container.innerHTML.match(/data-cx="([^"]+)"/)![1]);
      const readCy = () => Number(container.innerHTML.match(/data-cy="([^"]+)"/)![1]);
      const initialScale = readScale();

      const ptFor = (tw: number, tt: number) => {
        const s = readScale();
        const lu = (tw - 1.0) / tt;
        const lv = 1.0 / tt - 1.0;
        const x2d = model.disk.eCond2D[0] + lu * model.disk.rayU2D[0] + lv * model.disk.rayV2D[0];
        const y2d = model.disk.eCond2D[1] + lu * model.disk.rayU2D[1] + lv * model.disk.rayV2D[1];
        return { clientX: readCx() + x2d * s, clientY: readCy() - y2d * s };
      };

      container.dispatchEvent('pointerdown', { target: mockSvg, ...ptFor(1.4, 0.85) });
      expect(readScale()).toBeCloseTo(initialScale, 6);

      bus.dispatch('pointermove', ptFor(3.8, 0.3));
      w.flushRaf();
      // Mid-drag scale MUST remain bit-for-bit anchored to initialScale!
      expect(readScale()).toBeCloseTo(initialScale, 6);

      // On pointerup, dynamic scale restores to accommodate the larger steered norm
      bus.dispatch('pointerup', ptFor(3.8, 0.3));
      const releasedScale = readScale();
      expect(releasedScale).toBeLessThanOrEqual(initialScale);
      handle.destroy();

      // Part B: Pointer-driven range sliders (w, A-06, A-45) coalesce 15 rapid inputs into 1 RAF rebuild
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, { initialView: 'steering' });
      const debug = app.getDebugHandle();
      w.flushRaf();

      const wSlider = h.findByTestId(host, 'sigma-ctrl-w')!;
      const sceneBeforeW = debug.getActiveScene();
      wSlider.dispatchEvent('pointerdown', { target: wSlider });
      for (let i = 1; i <= 15; i += 1) {
        wSlider.value = String(1.5 + i * 0.1);
        wSlider.dispatchEvent('input', { target: wSlider });
      }
      // State updates immediately, but expensive 3D scene rebuild is deferred until RAF!
      expect(debug.getState().steeringW).toBeCloseTo(3.0, 5);
      expect(debug.getActiveScene()).toBe(sceneBeforeW);
      expect(w.getQueuedRafCount()).toBe(1);
      w.flushRaf();
      expect(debug.getActiveScene()).not.toBe(sceneBeforeW);
      const vdAfterW = debug.getActiveScene()?.viewData;
      expect(vdAfterW?.kind).toBe('steering');
      if (vdAfterW?.kind === 'steering') {
        expect(vdAfterW.guidanceScale).toBeCloseTo(3.0, 5);
      }
      bus.dispatch('pointerup');

      // A-06 slider pointer-drag coalescing on View 2
      debug.setRepresentationStage('geometry');
      w.flushRaf();
      const a06Slider = h.findByTestId(host, 'sigma-ctrl-a06-drag')!;
      const sceneBeforeA06 = debug.getActiveScene();
      a06Slider.dispatchEvent('pointerdown', { target: a06Slider });
      for (let i = 1; i <= 10; i += 1) {
        a06Slider.value = String(i * 0.08);
        a06Slider.dispatchEvent('input', { target: a06Slider });
      }
      expect(debug.getActiveScene()).toBe(sceneBeforeA06);
      w.flushRaf();
      expect(debug.getActiveScene()).not.toBe(sceneBeforeA06);
      bus.dispatch('pointerup');

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-V38: Reset Camera at rest queues 0 RAF frames and off-Macro X-Ray toggle skips 3D scene rebuild', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, { initialView: 'macro' });
      const debug = app.getDebugHandle();
      w.flushRaf();
      expect(debug.rafActive).toBe(false);
      expect(w.getQueuedRafCount()).toBe(0);

      // Reset Camera while already at rest -> 0 RAF frames queued!
      debug.resetCamera();
      expect(debug.rafActive).toBe(false);
      expect(w.getQueuedRafCount()).toBe(0);

      // Off-Macro X-Ray toggle via Polish A-61 does NOT rebuild View 2 3D scene
      debug.setView('representation');
      w.flushRaf();
      debug.openDrawer(true, 'polish');
      const sceneBefore = debug.getActiveScene();
      const a61Btn = h.findByTestId(host, 'sigma-polish-a61-toggle')!;
      a61Btn.click();
      expect(debug.getActiveScene()).toBe(sceneBefore);
      expect(w.getQueuedRafCount()).toBe(0);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-V45: timelineDock resets dismissedStateNotice after midSessionGuardNotice clears to null', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const session = createSigmaSession({ modelScale: '3b', mode: 'A' });
      const dock = createSigmaTimelineDock(host as unknown as HTMLElement, {
        onScrubWindow: () => {},
        onScrubStep: () => {},
        onStepBack: () => {},
        onStepForward: () => {},
        onForkBranch: () => {},
        onSwitchBranch: () => {},
        onEvictBranch: () => {},
        onResetSession: () => {},
      });
      const base = buildTimelineDockStateFromSession(session);
      const notice = 'KV cache full. Inspect history or reset.';

      dock.update({ ...base, midSessionGuardNotice: notice });
      const banner = h.findByTestId(host, 'sigma-mid-session-switch-banner')!;
      expect(banner.hidden).toBe(false);

      // Dismiss banner
      h.findByTestId(host, 'sigma-switch-dismiss')!.click();
      expect(banner.hidden).toBe(true);

      // Clear notice to null -> resets dismissedStateNotice
      dock.update({ ...base, midSessionGuardNotice: null });
      expect(banner.hidden).toBe(true);

      // Re-trigger the exact same notice string -> MUST display again!
      dock.update({ ...base, midSessionGuardNotice: notice });
      expect(banner.hidden).toBe(false);

      dock.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('Phase 2 Sigma playback (BUG-2a/2b), 30-40 step cooperative scaling, P3 anchor stability, DPR watch & URL deep-links', () => {
  it('BUG-2a: 3D Views auto-rewind at W1/1 MAP, display ▶ Replay, stop on exact final tick without dead tick, support opt-in Loop with 1500ms dwell, and auto-pause on transitions', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'macro',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      const playBtn = h.findByTestId(host, 'sigma-dock-play-step')!;
      const loopBtn = h.findByTestId(host, 'sigma-dock-loop-toggle')!;
      const stepVal = h.findByTestId(host, 'sigma-clock-step-value')!;
      const canvas = h.findByTestId(host, 'sigma-webgl-canvas')!;
      const stepSlider = h.findByTestId(host, 'sigma-clock-step-slider')!;

      let now = 100;
      const tickMs = (ms: number) => {
        const steps = Math.ceil(ms / 100);
        for (let i = 0; i < steps; i += 1) {
          now += Math.min(100, ms - i * 100);
          w.flushRaf(now);
        }
      };

      w.flushRaf(now);
      // Boot lands at W1/1 MAP (step 4 of 4); Play shows ▶ Replay; Loop starts OFF
      expect(debug.getSnapshot().coord.windowIndex).toBe(1);
      expect(debug.getSnapshot().coord.stepIndex).toBe(4);
      expect(stepVal.textContent).toContain('MAP');
      expect(playBtn.textContent).toBe('▶ Replay');
      expect(loopBtn.getAttribute('aria-pressed')).toBe('false');
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(debug.getSnapshot().playbackLoop).toBe(false);

      // Click ▶ Replay -> immediately rewinds to W1 S0 and begins playing forward!
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      expect(debug.getSnapshot().coord.windowIndex).toBe(1);
      expect(debug.getSnapshot().coord.stepIndex).toBe(0);
      expect(playBtn.textContent).toBe('Pause');
      expect(debug.rafActive).toBe(true);

      // Advance first frame to establish lastTimestampMs, then 4 ticks of 650ms each (S0->S1->S2->S3->S4)
      now += 16;
      w.flushRaf(now);
      tickMs(650);
      expect(debug.getSnapshot().coord.stepIndex).toBe(1);
      expect(debug.getSnapshot().isPlaying).toBe(true);
      tickMs(650);
      expect(debug.getSnapshot().coord.stepIndex).toBe(2);
      expect(debug.getSnapshot().isPlaying).toBe(true);
      tickMs(650);
      expect(debug.getSnapshot().coord.stepIndex).toBe(3);
      expect(debug.getSnapshot().isPlaying).toBe(true);

      // Tick 4 lands on S4 (MAP) -> MUST stop immediately on this exact tick (ZERO dead tick!)
      tickMs(650);
      expect(debug.getSnapshot().coord.stepIndex).toBe(4);
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(debug.rafActive).toBe(false);
      expect(playBtn.textContent).toBe('▶ Replay');
      expect(debug.getSession().getActiveBranch().windowIndex).toBe(1);

      // Enable opt-in Loop toggle -> plays to S4, dwells 1500ms, then wraps cleanly to S0!
      loopBtn.click();
      expect(loopBtn.getAttribute('aria-pressed')).toBe('true');
      expect(debug.getSnapshot().playbackLoop).toBe(true);
      playBtn.click();
      expect(debug.getSnapshot().coord.stepIndex).toBe(0);
      expect(debug.getSnapshot().isPlaying).toBe(true);
      now += 16;
      w.flushRaf(now);
      for (let s = 1; s <= 4; s += 1) {
        tickMs(650);
        expect(debug.getSnapshot().coord.stepIndex).toBe(s);
      }
      // Still playing on S4, dwelling for 1500ms (must NOT wrap after only 700ms!)
      expect(debug.getSnapshot().isPlaying).toBe(true);
      tickMs(700);
      expect(debug.getSnapshot().coord.stepIndex).toBe(4);
      expect(debug.getSnapshot().isPlaying).toBe(true);
      // Completing remaining 800ms (total 1500ms = LOOP_END_DWELL_MS) wraps cleanly to S0!
      tickMs(800);
      expect(debug.getSnapshot().coord.stepIndex).toBe(0);
      expect(debug.getSnapshot().isPlaying).toBe(true);

      // Auto-pause on manual scrub (paints 1 frame for S2 then settles to idle)
      stepSlider.value = '2';
      stepSlider.dispatchEvent('input', { target: stepSlider });
      expect(debug.getSnapshot().isPlaying).toBe(false);
      w.flushRaf(now + 16);
      expect(debug.rafActive).toBe(false);

      // Auto-pause on view switch
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      debug.setView('formation');
      expect(debug.getSnapshot().isPlaying).toBe(false);

      // Auto-pause on webglcontextlost
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      canvas.dispatchEvent('webglcontextlost', { preventDefault: () => {} });
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(debug.rafActive).toBe(false);

      // Auto-pause on mode switch and tour entry
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      debug.setMode('B');
      expect(debug.getSnapshot().isPlaying).toBe(false);
      // Mode B auto-rewind at tip
      app.getSession().stepModeB();
      debug.setView('macro');
      expect(debug.getSnapshot().coord.stepIndex).toBe(2);
      playBtn.click();
      expect(debug.getSnapshot().coord.stepIndex).toBe(0);
      expect(debug.getSnapshot().isPlaying).toBe(true);
      debug.startTour(0);
      expect(debug.getSnapshot().isPlaying).toBe(false);
      debug.exitTour();

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('BUG-2b: Native-2D Views 5-7 Play replays recorded history without mutating windowIndex or waking WebGL2 RAF, while +Step computes new windows', () => {
    vi.useFakeTimers();
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'masks',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      const playBtn = h.findByTestId(host, 'sigma-dock-play-step')!;
      const stepFwdBtn = h.findByTestId(host, 'sigma-dock-step-forward')!;
      const stage2d = h.findByTestId(host, 'sigma-2d-stage')!;

      for (const view2d of ['masks', 'spec_kv', 'mode_d'] as const) {
        debug.setView(view2d);
        const winBefore = app.getSession().getActiveBranch().windowIndex;
        expect(debug.rafActive).toBe(false);
        expect(playBtn.textContent).toBe('▶ Replay');

        // Pressing Play on 2D view MUST rewind to S0 and replay without generating a new window!
        playBtn.click();
        expect(app.getSession().getActiveBranch().windowIndex).toBe(winBefore);
        expect(debug.getSnapshot().isPlaying).toBe(true);
        expect(debug.getSnapshot().coord.stepIndex).toBe(0);
        expect(debug.rafActive).toBe(false);

        // Advance 4 x 650ms ticks via timer -> S1, S2, S3, S4 (exact stop, zero mutation!)
        vi.advanceTimersByTime(650);
        expect(debug.getSnapshot().coord.stepIndex).toBe(1);
        expect(debug.rafActive).toBe(false);
        vi.advanceTimersByTime(650 * 3);
        expect(debug.getSnapshot().coord.stepIndex).toBe(4);
        expect(debug.getSnapshot().isPlaying).toBe(false);
        expect(debug.rafActive).toBe(false);
        expect(app.getSession().getActiveBranch().windowIndex).toBe(winBefore);
        expect(playBtn.textContent).toBe('▶ Replay');
      }

      // Meanwhile `+ Step` (`sigma-dock-step-forward`) on View 5 computes a new window cleanly!
      debug.setView('masks');
      const winBeforeStep = app.getSession().getActiveBranch().windowIndex;
      stepFwdBtn.click();
      expect(app.getSession().getActiveBranch().windowIndex).toBe(winBeforeStep + 1);
      expect(stage2d.innerHTML).toContain('Live KV T=');

      app.destroy();
    } finally {
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });

  it('Axis A: Mode A numSteps=40 preset runs cooperatively via 4L chunks (<= 8ms/slice), supports clean cancellation on Pause/Cancel/ViewSwitch/Reset, and exposes View 3 Steering 6/16/32 CRN preset', async () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'formation',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      w.flushRaf();

      // Default boot stays instant at numSteps = 4
      expect(debug.getSnapshot().modeANumSteps).toBe(4);
      expect(app.getSession().getActiveBranch().lastModeATrace?.numSteps).toBe(4);

      // Select numSteps = 40 via compact preset control
      const btn40 = h.findByTestId(host, 'sigma-ctrl-num-steps-40')!;
      btn40.click();
      expect(debug.getSnapshot().modeANumSteps).toBe(40);
      expect(btn40.getAttribute('aria-pressed')).toBe('true');

      // Cooperative 4L step at N = 40 yields multiple slices and renders 1:1 in Formation 128x128 atlas
      const yields: number[] = [];
      const res = await debug.stepModeACooperativeAsync({
        sliceBudgetMs: 1,
        yieldTurn: async () => {
          yields.push(1);
        },
      });
      expect(res.cancelled).toBe(false);
      expect(res.yieldCount).toBeGreaterThanOrEqual(1);
      expect(yields.length).toBe(res.yieldCount);
      expect(app.getSession().getActiveBranch().lastModeATrace?.numSteps).toBe(40);
      expect(res.snapshot.memoryWithin12MiB).toBe(true);
      const formScene = debug.getActiveScene()!;
      expect(formScene.viewId).toBe('formation');
      expect(formScene.atlas.data.byteLength).toBe(131_072);
      expect(formScene.atlas.data.byteLength).toBeLessThanOrEqual(SIGMA_MAX_TOTAL_ATLAS_BYTES);
      const elevRegion = formScene.atlasAudit.regions.find((r) => r.id === 'formation_elevation_active')!;
      expect(elevRegion.rows).toBe(41); // Exact 1:1 fidelity for N=40 (steps 0..40)!

      // Clean cancellation mid-flight via Cancel button leaves branch windowIndex untouched!
      const winBeforeCancel = app.getSession().getActiveBranch().windowIndex;
      const yieldResolvers: Array<() => void> = [];
      const pendingStep = debug.stepModeACooperativeAsync({
        sliceBudgetMs: 0.001,
        yieldTurn: () =>
          new Promise<void>((resolve) => {
            yieldResolvers.push(resolve);
          }),
      });
      expect(debug.getSnapshot().modeARunning).toBe(true);
      const cancelBtn = h.findByTestId(host, 'sigma-modea-cancel-btn')!;
      cancelBtn.click();
      expect(debug.getSnapshot().modeARunning).toBe(false);
      for (const resolve of yieldResolvers) resolve();
      const cancelledOut = await pendingStep;
      expect(cancelledOut.cancelled).toBe(true);
      expect(app.getSession().getActiveBranch().windowIndex).toBe(winBeforeCancel);

      // View 3 Steering CRN Steps preset (6 / 16 / 32)
      debug.setView('steering');
      expect(debug.getSnapshot().steeringCrnSteps).toBe(6);
      const crn32Btn = h.findByTestId(host, 'sigma-ctrl-crn-steps-32')!;
      crn32Btn.click();
      expect(debug.getSnapshot().steeringCrnSteps).toBe(32);
      const steerScene = debug.getActiveScene()!;
      expect(steerScene.viewData.kind).toBe('steering');
      if (steerScene.viewData.kind === 'steering') {
        expect(steerScene.viewData.crnSamplerSteps).toBe(32);
        expect(steerScene.viewData.samplerTracks[0]!.stepCount).toBe(32);
        expect(steerScene.viewData.samplerTracks[1]!.stepCount).toBe(32);
      }

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('P3 anchor stability: redecodeSigmaSurvivingPick anchors non-frame pins to AABB center (not [0,0,0]) and sheet-cell pins to popover.world (not frame.center)', () => {
    const session = createSigmaSession({ modelScale: '3b', mode: 'A', promptTokenIds: SAMPLE_PROMPT });
    session.stepModeA({ numSteps: 4, guidanceScale: 1.5, scoreTemp: 0.85 });

    // 1. Non-frame PickBox (`!box.frame`): primary AABB PickBox (not shadowed by a front framed sheet)
    const macroScene = buildSigmaSpatialScene('macro', session);
    const nonFrameBox = macroScene.pickBoxes.find(
      (b) =>
        !b.frame &&
        b.partId &&
        macroScene.pickBoxes.find((x) => x.partId === b.partId) === b &&
        macroScene.pickMetaByPartId[b.partId] &&
        Math.hypot(
          (b.min[0] + b.max[0]) * 0.5,
          (b.min[1] + b.max[1]) * 0.5,
          (b.min[2] + b.max[2]) * 0.5,
        ) > 0.25,
    )!;
    expect(nonFrameBox).toBeDefined();
    const expectedAabbCenter = [
      (nonFrameBox.min[0] + nonFrameBox.max[0]) * 0.5,
      (nonFrameBox.min[1] + nonFrameBox.max[1]) * 0.5,
      (nonFrameBox.min[2] + nonFrameBox.max[2]) * 0.5,
    ];
    const redecodedAabb = redecodeSigmaSurvivingPick(
      {
        viewId: 'macro',
        role: macroScene.pickMetaByPartId[nonFrameBox.partId!]!.role,
        layerIndex: null,
        slotIndex: null,
        streamBranch: null,
        tokenIndex: null,
        stepIndex: null,
        semanticTag: nonFrameBox.semanticTag ?? '',
        title: 'prev',
        summary: 'prev',
        metrics: [],
        partId: nonFrameBox.partId,
        row: null,
        col: null,
      },
      macroScene,
    )!;
    expect(redecodedAabb).not.toBeNull();
    expect(redecodedAabb.worldPoint).toEqual(expectedAabbCenter);
    expect(redecodedAabb.worldPoint).not.toEqual([0, 0, 0]);

    // 2. Sheet-cell PickBox (`box.frame` + cellGrid + non-center `(row, col)`): worldPoint MUST equal exact cell popover.world!
    const formScene = buildSigmaSpatialScene('formation', session);
    const cellBox = formScene.pickBoxes.find(
      (b) =>
        b.frame &&
        b.partId &&
        (b.gridRows ?? 0) >= 3 &&
        (b.gridCols ?? 0) >= 3 &&
        formScene.pickMetaByPartId[b.partId]?.cellGrid,
    )!;
    expect(cellBox).toBeDefined();
    const redecodedCell = redecodeSigmaSurvivingPick(
      {
        viewId: 'formation',
        role: formScene.pickMetaByPartId[cellBox.partId!]!.role,
        layerIndex: null,
        slotIndex: null,
        streamBranch: null,
        tokenIndex: null,
        stepIndex: null,
        semanticTag: cellBox.semanticTag ?? '',
        title: 'prev',
        summary: 'prev',
        metrics: [],
        partId: cellBox.partId,
        row: 0,
        col: 0,
      },
      formScene,
    )!;
    expect(redecodedCell).not.toBeNull();
    expect(redecodedCell.popover?.world).toBeDefined();
    expect(redecodedCell.worldPoint).toEqual(redecodedCell.popover!.world);
    const frameDist = Math.hypot(
      redecodedCell.worldPoint![0] - cellBox.frame!.center[0],
      redecodedCell.worldPoint![1] - cellBox.frame!.center[1],
      redecodedCell.worldPoint![2] - cellBox.frame!.center[2],
    );
    expect(frameDist).toBeGreaterThan(0.1);
  });

  it('wires watchDevicePixelRatio with clean teardown and syncs ?view=&step= URL deep-links on boot & navigation', () => {
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    const mqlListeners: Array<{ query: string; fn: () => void; removed: boolean }> = [];
    const replacedUrls: string[] = [];
    let currentSearch = '?foo=bar&view=formation&step=2';
    w.winObj.location = {
      pathname: '/sigma/',
      get search() {
        return currentSearch;
      },
      hash: '#anchor',
    };
    w.winObj.history = {
      state: { k: 1 },
      replaceState: (_s: unknown, _t: string, url: string) => {
        replacedUrls.push(url);
        const qIdx = url.indexOf('?');
        const hIdx = url.indexOf('#');
        currentSearch = qIdx >= 0 ? url.slice(qIdx, hIdx >= 0 ? hIdx : undefined) : '';
      },
    };
    w.winObj.matchMedia = (query: string) => ({
      matches: false,
      addEventListener: (_type: string, fn: () => void) => {
        mqlListeners.push({ query, fn, removed: false });
      },
      removeEventListener: (_type: string, fn: () => void) => {
        const entry = mqlListeners.find((e) => e.fn === fn && !e.removed);
        if (entry) entry.removed = true;
      },
    });

    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement);
      const debug = app.getDebugHandle();
      w.flushRaf();

      // Boot deep-link honored `?view=formation&step=2`!
      expect(debug.getSnapshot().viewId).toBe('formation');
      expect(debug.getSnapshot().coord.stepIndex).toBe(2);
      expect(mqlListeners.some((l) => l.query.includes('resolution: 1dppx') && !l.removed)).toBe(true);

      // DPR change triggers a 3D frame request cleanly and re-subscribes at new DPR
      expect(w.getQueuedRafCount()).toBe(0);
      w.winObj.devicePixelRatio = 2;
      const activeListener = mqlListeners.find((l) => !l.removed)!;
      activeListener.fn();
      expect(w.getQueuedRafCount()).toBe(1);
      expect(mqlListeners.some((l) => l.query.includes('resolution: 2dppx') && !l.removed)).toBe(true);
      w.flushRaf();

      // Switching view and scrubbing step syncs `?view=&step=` while preserving unrelated params & hash
      debug.setView('steering');
      expect(currentSearch).toContain('foo=bar');
      expect(currentSearch).toContain('view=steering');
      expect(currentSearch).toContain('step=2');
      expect(replacedUrls[replacedUrls.length - 1]).toContain('#anchor');

      const stepSlider = h.findByTestId(host, 'sigma-clock-step-slider')!;
      stepSlider.value = '1';
      stepSlider.dispatchEvent('input', { target: stepSlider });
      expect(currentSearch).toContain('view=steering');
      expect(currentSearch).toContain('step=1');

      // Switching to 2D view and firing DPR change does NOT wake WebGL2 RAF
      debug.setView('masks');
      expect(debug.rafActive).toBe(false);
      const latestListener = mqlListeners.find((l) => !l.removed)!;
      w.winObj.devicePixelRatio = 1.5;
      latestListener.fn();
      expect(debug.rafActive).toBe(false);
      expect(w.getQueuedRafCount()).toBe(0);

      // Teardown disposes DPR listener cleanly
      app.destroy();
      expect(mqlListeners.every((l) => l.removed)).toBe(true);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('Regressions: Mode A_prime explicit Steps -> December switch never throws, and View 6/7 in-view mutations cleanly stop 2D playback and sync URL', async () => {
    vi.useFakeTimers();
    const h = createMockDomHarness();
    h.stubGlobalDocument();
    const w = h.stubGlobalWindow();
    let currentSearch = '';
    w.winObj.location = {
      pathname: '/sigma/',
      get search() {
        return currentSearch;
      },
      hash: '',
    };
    w.winObj.history = {
      state: null,
      replaceState: (_s: unknown, _t: string, url: string) => {
        const qIdx = url.indexOf('?');
        currentSearch = qIdx >= 0 ? url.slice(qIdx) : '';
      },
    };
    try {
      const host = h.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        initialView: 'macro',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      const playBtn = h.findByTestId(host, 'sigma-dock-play-step')!;
      const stage2d = h.findByTestId(host, 'sigma-2d-stage')!;

      // 1. Selecting Steps=4 -> Mode A' -> switching to December policy in drawer must succeed without RangeError
      h.findByTestId(host, 'sigma-ctrl-num-steps-4')!.click();
      debug.setMode('A_prime');
      expect(app.getSession().getActiveBranch().mode).toBe('A_prime');
      expect(app.getSession().getActiveBranch().lastModeATrace?.numSteps).toBe(3); // M = 4 phases -> 3 transitions + terminal pass
      debug.openDrawer(true, 'ledger');
      expect(() => h.findByTestId(host, 'sigma-drawer-policy-december')!.click()).not.toThrow();
      expect(app.getSession().getActiveBranch().policy.hfRevision).toBe('december');
      expect(app.getSession().getActiveBranch().lastModeATrace?.numSteps).toBe(2); // hf_generate_M_plus_1 with nativeNfe=2 -> M transitions + terminal pass
      debug.openDrawer(false);

      // 2. View 6 (`spec_kv`): starting 2D Replay then clicking Run New Round / Schedule switch stops playback immediately & syncs URL
      debug.setView('spec_kv');
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      expect(debug.getSnapshot().coord.stepIndex).toBe(0);
      const runRoundBtn = h.makeNode('button');
      runRoundBtn.setAttribute('data-action', 'run-modec-round');
      stage2d.dispatchEvent('click', { target: runRoundBtn });
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(app.getSession().getActiveBranch().mode).toBe('C');
      expect(currentSearch).toContain('view=spec_kv');
      // Advancing timers after Run New Round must NOT resume or mutate stepIndex
      const stepAfterRound = debug.getSnapshot().coord.stepIndex;
      vi.advanceTimersByTime(2000);
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(debug.getSnapshot().coord.stepIndex).toBe(stepAfterRound);

      // Schedule toggle while playing on View 6 also stops 2D Replay cleanly
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      h.findByTestId(host, 'sigma-ctrl-spec-sched-III-B')!.click();
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(currentSearch).toContain('view=spec_kv');

      // 3. View 7 (`mode_d`): starting 2D Replay then running Mode D or switching kappa stops playback cleanly
      debug.setView('mode_d');
      await debug.runModeDAsync({ lCand: 8, kappaFb: 1, sliceBudgetMs: 16 });
      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      h.findByTestId(host, 'sigma-ctrl-moded-kappa-2')!.click();
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(currentSearch).toContain('view=mode_d');

      playBtn.click();
      expect(debug.getSnapshot().isPlaying).toBe(true);
      await debug.runModeDAsync({ lCand: 8, kappaFb: 2, sliceBudgetMs: 16 });
      expect(debug.getSnapshot().isPlaying).toBe(false);
      expect(currentSearch).toContain('view=mode_d');

      app.destroy();
    } finally {
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });
});

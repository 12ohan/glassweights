/**
 * Milestone `SIGMA6` Wave 3 Slice 6D — Comprehensive Vitest Suite for the
 * `A-76` 20-Beat Guided Tour, All 8 Tier-2 Late-Wave Drawer Polish Instruments,
 * Static CSS/DOM Class Coverage & Clean-Room Hygiene Guards
 * (`tests/sigma-tour-and-polish.test.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§11.2, §11.3, §12, §15 SIGMA6).
 *
 * Verifies in headless Node (zero real browser or WebGL2 required):
 *   1. `A-76` 20-Beat Guided Tour (`src/sigma/story/{types,guidedTour,walkthrough}.ts`):
 *      - Exact 20 beats across all 5 Acts (`Act I` Beats 1–4 Macro, `Act II` Beats 5–9 Repr,
 *        `Act III` Beats 10–13 Steering, `Act IV` Beats 14–17 Masks/Spec, `Act V` Beats 18–20 Formation -> Mode D).
 *      - Full 20-beat traversal via `createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene })`:
 *        every 3D beat builds a valid finite scene (`validateSigmaSceneGeometry(scene).ok === true`,
 *        `0` NaN/Inf, `0` atlas collisions, `<= 128 KiB` per view, `<= 512 KiB` combined 4-view);
 *        every Native-2D beat keeps WebGL2 idle (`lastScene === null`).
 *      - Exact Beat 18 -> Beat 19 continuous candidate token-ID handoff from View 4 Formation into
 *        View 7 Paper-Only `FP64` `M5` Mode D producing finite 3-term NELBO + `SNR'(t)` + bipolar `Delta_cross`.
 *      - Byte-for-byte Free-Explore isolation: external multi-branch `SigmaSession` (every layer KV byte,
 *        committed tokens, active branch, policy, mode) AND restored `SigmaFreeExploreRestoreState`
 *        match byte-for-byte after running all 20 beats and exiting.
 *      - `Escape` deferral (`handleEscapeKey(true) === 'deferred'`, `handleEscapeKey(false) === 'exited'`)
 *        and navigation bounds (`goToBeat(-5) -> 0`, `goToBeat(99) -> 19`, `goToAct(...)`), plus
 *        app-shell end-to-end tour integration in headless mock DOM.
 *   2. All 8 Tier-2 Late-Wave Drawer Polish Instruments (`src/sigma/app/drawerPolish.ts`, `C-7` unlocked):
 *      - `A-38`: `U1` (`-expm1(dGamma)`) strictly `> U2` (`-expm1(dGamma/2)`) for all `dGamma < 0`.
 *      - `A-35`: Llama-4 query scale `=== 1.0` (`0.000000` shift delta) for `pos < 16,384`,
 *        strictly `> 1.0` for `pos >= 16,384`, AND unordered prefix KV permutation delta `=== 0.000000`.
 *      - `A-26`/`A-27`: 4-state compute table exact `Pi_M` & FLOPs ordering (mini & prod, 3B & 8B).
 *      - `A-55`: Pass 1 Row 0 (LoRA OFF, Layer-`N_L` LIVE) vs Draft (LoRA ON) vs Pass 2 (LoRA OFF).
 *      - `A-39`: all 4 `C-4` endpoint presets (`3B`, `8B`, `unreg-3B`, `HF Bug-A`) have
 *        `alpha1^2 + sigma1^2 == 1` (`< 1e-14`) and `L_prior >= 0`.
 *      - `A-22`: Layer-0 zero-init `e_fb = 0` contributes exact `0.000000` delta (with live `A_c` contrast).
 *      - `A-03`: strictly 2D Pythagorean identity `rho_3(x) + complement(x) === 1.0` (`< 1e-12`).
 *      - `A-61`: 3-tier precision legend + HF `3 F32 + 3 BF16` note + 1-click X-Ray toggle wired into Drawer & App.
 *   3. Static CSS/DOM Class Coverage & Clean-Room Hygiene Guard:
 *      - Extracts `.sigma-tour-*` and `.sigma-polish-*` classes referenced in `spatialApp.ts`,
 *        `drawerPolish.ts`, and `researchDrawer.ts` (plus all emitted classes in `spatialApp.ts`
 *        & `drawerPolish.ts`) and verifies they exist in `src/sigma/app/spatial.css`.
 *      - Verifies ZERO literal `Infinity`, `∞`, `NaN`, or `undefined` across all 20 tour beats,
 *        all 8 polish instruments, SVGs, rendered DOM, and static AST literals.
 *      - Verifies ZERO sibling imports, ZERO `sheetInspector`, ZERO DOM/WebGL/Node built-ins in
 *        `src/sigma/story/*`, ZERO `Math.random()`, and ZERO edits to shared/5-way files.
 *
 * 100% clean-room original TypeScript — zero runtime npm deps, zero ambient RNG.
 */

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { builtinModules } from 'node:module';
import { dirname, join, relative, resolve, sep } from 'node:path';
import ts from 'typescript';
import { describe, expect, it, vi } from 'vitest';
import { MODEL_REGISTRY } from '../src/shared/modelRegistry';
import {
  buildA03ComplementStripSvgMarkup,
  buildA38SignFlipPlaneSvgMarkup,
  buildA39ResidualSignalGaugeSvgMarkup,
  collectDrawerPolishTextAudit,
  computeA03ComplementStrip,
  computeA22Layer0ZeroInitCheck,
  computeA26A27ComputeTable,
  computeA35UShiftProbe,
  computeA38SignFlipPlaneData,
  computeA39ResidualSignalGauge,
  computeA55PassConditionalAudit,
  computeA61XRayPrecisionLegend,
  createSigmaDrawerPolishPlugin,
  renderA03ComplementStripCard,
  renderA55PassConditionalAuditCard,
  renderTier2DrawerPolish,
  SIGMA_DRAWER_POLISH_ITEM_ORDER,
} from '../src/sigma/app/drawerPolish';
import { createSigmaResearchDrawer } from '../src/sigma/app/researchDrawer';
import { createSigmaSpatialApp } from '../src/sigma/app/spatialApp';
import {
  createDefaultSigmaAppState,
  type SigmaAppState,
  type SigmaDrawerPolishContext,
} from '../src/sigma/app/types';
import { buildSigmaSpatialScene } from '../src/sigma/scene';
import {
  auditSigmaAtlasLayout,
  findForbiddenSigmaString,
  validateSigmaSceneGeometry,
} from '../src/sigma/scene/provenance';
import {
  isSigmaSpatial3DView,
  SIGMA_MAX_TOTAL_ATLAS_BYTES,
  type SigmaSpatial3DViewId,
  type SigmaSpatialScene,
  type SigmaViewId,
} from '../src/sigma/scene/types';
import { createSigmaSession, type SigmaSession } from '../src/sigma/session';
import {
  SIGMA_BOS_TOKEN_ID,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_POLICY_HF_SHIPPED,
} from '../src/sigma/spec';
import {
  adaptSigmaGuidedTourToAppHook,
  buildSigmaAppStatePatchFromBeat,
  captureSigmaFreeExploreRestoreState,
  createSigmaGuidedTour,
  getSigmaTourActDescriptor,
  getSigmaTourBeatSpec,
  SIGMA_GUIDED_TOUR_BEATS,
} from '../src/sigma/story/guidedTour';
import {
  SIGMA_TOUR_ACTS,
  SIGMA_TOUR_TOTAL_ACTS,
  SIGMA_TOUR_TOTAL_BEATS,
  type SigmaFreeExploreRestoreState,
  type SigmaTourActId,
} from '../src/sigma/story/types';
import {
  auditAllSigmaTourCopy,
  auditSigmaTourBeatStrings,
  runSigmaWalkthroughVerification,
} from '../src/sigma/story/walkthrough';

// ============================================================================
// SHARED PATHS, CONSTANTS & STATIC ANALYSIS HELPERS
// ============================================================================

const REPO_ROOT = resolve(__dirname, '..');
const SIGMA_ROOT = resolve(REPO_ROOT, 'src/sigma');
const SIGMA_APP_DIR = resolve(SIGMA_ROOT, 'app');
const SIGMA_STORY_DIR = resolve(SIGMA_ROOT, 'story');

const MAX_SINGLE_VIEW_ATLAS_BYTES = 131_072; // 128 KiB per view
const SAMPLE_EXTERNAL_PROMPT = Object.freeze([SIGMA_BOS_TOKEN_ID, 6, 64, 67, 70, 75]);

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
      if (
        node.expression.text === 'makeSvgEl' &&
        node.arguments.length >= 2 &&
        ts.isObjectLiteralExpression(node.arguments[1]!)
      ) {
        for (const prop of node.arguments[1]!.properties) {
          if (
            ts.isPropertyAssignment(prop) &&
            ((ts.isIdentifier(prop.name) && prop.name.text === 'class') ||
              (ts.isStringLiteral(prop.name) && prop.name.text === 'class'))
          ) {
            for (const s of extractStringFragments(prop.initializer)) pushTokens(s);
          }
        }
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
    // Also capture `class="..."` inside template SVG/HTML markup strings
    if (
      ts.isStringLiteral(node) ||
      ts.isNoSubstitutionTemplateLiteral(node) ||
      ts.isTemplateHead(node) ||
      ts.isTemplateMiddle(node) ||
      ts.isTemplateTail(node)
    ) {
      for (const match of node.text.matchAll(/\bclass="([^"]+)"/g)) {
        pushTokens(match[1]!);
      }
    }
    ts.forEachChild(node, visit);
  };

  visit(sf);
  return out;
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
  return out;
}

// ============================================================================
// BYTE-LEVEL SESSION SNAPSHOTTER FOR EXACT FREE-EXPLORE ISOLATION PROOF
// ============================================================================

interface BranchBinarySnapshot {
  readonly branchId: string;
  readonly label: string;
  readonly modelScale: string;
  readonly mode: string;
  readonly policyJson: string;
  readonly trajectorySource: string;
  readonly committedTokens: readonly number[];
  readonly promptTokenIds: readonly number[];
  readonly pendingBonusTokenId: number | null;
  readonly pendingCleanTokenIds: readonly number[];
  readonly windowIndex: number;
  readonly stepIndex: number;
  readonly crnSeed: number;
  readonly lastCoordJson: string;
  readonly lastInvariantReportJson: string | null;
  readonly kvMaterializedLen: number;
  readonly kvCommittedLen: number;
  readonly kvTokenIdsBytes: Uint8Array;
  readonly kvPositionIdsBytes: Uint8Array;
  readonly kvLayerKBytes: readonly Uint8Array[];
  readonly kvLayerVBytes: readonly Uint8Array[];
  readonly prefixLastLogitsBytes: Uint8Array | null;
}

interface SessionBinarySnapshot {
  readonly activeBranchId: string;
  readonly requestGenId: number;
  readonly branches: readonly BranchBinarySnapshot[];
}

function copyTypedArrayBytes(view: ArrayBufferView): Uint8Array {
  return Uint8Array.from(new Uint8Array(view.buffer, view.byteOffset, view.byteLength));
}

function captureSessionBinarySnapshot(session: SigmaSession): SessionBinarySnapshot {
  const branches = session.listBranches().map((branch) => {
    const kvLayerKBytes = branch.kvCache.keys.map((kArr) => copyTypedArrayBytes(kArr));
    const kvLayerVBytes = branch.kvCache.values.map((vArr) => copyTypedArrayBytes(vArr));
    return {
      branchId: branch.branchId,
      label: branch.label,
      modelScale: branch.modelScale,
      mode: branch.mode,
      policyJson: JSON.stringify(branch.policy),
      trajectorySource: branch.trajectorySource,
      committedTokens: [...branch.committedTokens],
      promptTokenIds: [...branch.promptTokenIds],
      pendingBonusTokenId: branch.pendingBonusTokenId,
      pendingCleanTokenIds: [...branch.pendingCleanTokenIds],
      windowIndex: branch.windowIndex,
      stepIndex: branch.stepIndex,
      crnSeed: branch.crnSeed,
      lastCoordJson: JSON.stringify(branch.lastCoord),
      lastInvariantReportJson: branch.lastInvariantReport
        ? JSON.stringify(branch.lastInvariantReport)
        : null,
      kvMaterializedLen: branch.kvCache.materializedLen,
      kvCommittedLen: branch.kvCache.committedLen,
      kvTokenIdsBytes: copyTypedArrayBytes(branch.kvCache.tokenIds),
      kvPositionIdsBytes: copyTypedArrayBytes(branch.kvCache.positionIds),
      kvLayerKBytes,
      kvLayerVBytes,
      prefixLastLogitsBytes: branch.prefixLastLogits
        ? copyTypedArrayBytes(branch.prefixLastLogits)
        : null,
    };
  });

  return {
    activeBranchId: session.activeBranchId,
    requestGenId: session.currentRequestGenId(),
    branches,
  };
}

function assertSessionSnapshotsByteIdentical(
  before: SessionBinarySnapshot,
  after: SessionBinarySnapshot,
): void {
  expect(after.activeBranchId).toBe(before.activeBranchId);
  expect(after.requestGenId).toBe(before.requestGenId);
  expect(after.branches).toHaveLength(before.branches.length);

  for (let b = 0; b < before.branches.length; b += 1) {
    const pre = before.branches[b]!;
    const post = after.branches[b]!;
    expect(post.branchId).toBe(pre.branchId);
    expect(post.label).toBe(pre.label);
    expect(post.modelScale).toBe(pre.modelScale);
    expect(post.mode).toBe(pre.mode);
    expect(post.policyJson).toBe(pre.policyJson);
    expect(post.trajectorySource).toBe(pre.trajectorySource);
    expect(post.committedTokens).toEqual(pre.committedTokens);
    expect(post.promptTokenIds).toEqual(pre.promptTokenIds);
    expect(post.pendingBonusTokenId).toBe(pre.pendingBonusTokenId);
    expect(post.pendingCleanTokenIds).toEqual(pre.pendingCleanTokenIds);
    expect(post.windowIndex).toBe(pre.windowIndex);
    expect(post.stepIndex).toBe(pre.stepIndex);
    expect(post.crnSeed).toBe(pre.crnSeed);
    expect(post.lastCoordJson).toBe(pre.lastCoordJson);
    expect(post.lastInvariantReportJson).toBe(pre.lastInvariantReportJson);
    expect(post.kvMaterializedLen).toBe(pre.kvMaterializedLen);
    expect(post.kvCommittedLen).toBe(pre.kvCommittedLen);
    expect(Buffer.compare(post.kvTokenIdsBytes, pre.kvTokenIdsBytes)).toBe(0);
    expect(Buffer.compare(post.kvPositionIdsBytes, pre.kvPositionIdsBytes)).toBe(0);

    expect(post.kvLayerKBytes).toHaveLength(pre.kvLayerKBytes.length);
    expect(post.kvLayerVBytes).toHaveLength(pre.kvLayerVBytes.length);
    for (let l = 0; l < pre.kvLayerKBytes.length; l += 1) {
      expect(Buffer.compare(post.kvLayerKBytes[l]!, pre.kvLayerKBytes[l]!)).toBe(0);
      expect(Buffer.compare(post.kvLayerVBytes[l]!, pre.kvLayerVBytes[l]!)).toBe(0);
    }

    if (pre.prefixLastLogitsBytes === null) {
      expect(post.prefixLastLogitsBytes).toBeNull();
    } else {
      expect(post.prefixLastLogitsBytes).not.toBeNull();
      expect(Buffer.compare(post.prefixLastLogitsBytes!, pre.prefixLastLogitsBytes)).toBe(0);
    }
  }
}

// ============================================================================
// LIGHTWEIGHT HEADLESS MOCK DOM HARNESS FOR POLISH & TOUR APP-SHELL TESTS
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
  blur(): void;
  getContext?: () => null;
  innerHTML: string;
}

function createMockDomHarness(): {
  readonly makeNode: (tag: string) => MockDomNode;
  readonly findByTestId: (rootNode: MockDomNode, id: string) => MockDomNode | null;
  readonly collectAllTextAndLabels: (rootNode: MockDomNode) => string[];
  readonly stubGlobalDocument: () => {
    readonly head: MockDomNode;
    readonly docObj: Record<string, unknown>;
  };
  readonly stubGlobalWindow: () => {
    readonly winObj: Record<string, unknown>;
    readonly dispatchKeydown: (key: string, target?: MockDomNode | null) => void;
  };
} {
  const nodesById = new Map<string, MockDomNode>();
  let activeEl: MockDomNode | null = null;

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
        activeEl = node;
      },
      blur(): void {
        if (activeEl === node) activeEl = null;
      },
      ...(tag.toLowerCase() === 'canvas' ? { getContext: () => null } : {}),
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
    findByTestId,
    collectAllTextAndLabels,
    stubGlobalDocument: () => {
      const head = buildNode('head');
      const body = buildNode('body');
      const docListeners = new Map<string, Set<(...args: unknown[]) => void>>();
      const docObj: Record<string, unknown> = {
        head,
        body,
        get activeElement(): MockDomNode | null {
          return activeEl;
        },
        set activeElement(el: MockDomNode | null) {
          activeEl = el;
        },
        createElement: (tag: string) => buildNode(tag),
        createElementNS: (_ns: string, tag: string) => buildNode(tag),
        getElementById: (id: string) => nodesById.get(id) ?? null,
        addEventListener: (type: string, fn: (...args: unknown[]) => void) => {
          let set = docListeners.get(type);
          if (!set) {
            set = new Set();
            docListeners.set(type, set);
          }
          set.add(fn);
        },
        removeEventListener: (type: string, fn: (...args: unknown[]) => void) => {
          docListeners.get(type)?.delete(fn);
        },
      };
      vi.stubGlobal('document', docObj);
      return { head, docObj };
    },
    stubGlobalWindow: () => {
      const winListeners = new Map<string, Set<(...args: unknown[]) => void>>();
      let nextRafId = 1;
      const rafMap = new Map<number, (nowMs: number) => void>();
      const winObj: Record<string, unknown> = {
        innerWidth: 1440,
        innerHeight: 900,
        devicePixelRatio: 1,
        location: { pathname: '/', search: '', hash: '' },
        matchMedia: () => ({
          matches: true,
          addEventListener: () => {},
          removeEventListener: () => {},
        }),
        addEventListener: (type: string, fn: (...args: unknown[]) => void) => {
          let set = winListeners.get(type);
          if (!set) {
            set = new Set();
            winListeners.set(type, set);
          }
          set.add(fn);
        },
        removeEventListener: (type: string, fn: (...args: unknown[]) => void) => {
          winListeners.get(type)?.delete(fn);
        },
        requestAnimationFrame: (cb: (nowMs: number) => void) => {
          const id = nextRafId;
          nextRafId += 1;
          rafMap.set(id, cb);
          return id;
        },
        cancelAnimationFrame: (id: number) => {
          rafMap.delete(id);
        },
      };
      vi.stubGlobal('window', winObj);
      vi.stubGlobal('requestAnimationFrame', winObj.requestAnimationFrame);
      vi.stubGlobal('cancelAnimationFrame', winObj.cancelAnimationFrame);
      return {
        winObj,
        dispatchKeydown: (key: string, target: MockDomNode | null = null) => {
          const set = winListeners.get('keydown');
          if (!set) return;
          const ev = {
            type: 'keydown',
            key,
            target,
            ctrlKey: false,
            metaKey: false,
            altKey: false,
            shiftKey: false,
            preventDefault: () => {},
            stopPropagation: () => {},
          };
          for (const fn of Array.from(set)) {
            fn(ev);
          }
        },
      };
    },
  };
}

// ============================================================================
// 1. `A-76` 20-BEAT GUIDED TOUR TESTS
// ============================================================================

describe('1. A-76 20-Beat Guided Tour (5 Acts, 3D/2D Traversal, V4->V7 Handoff & Isolation)', () => {
  it('defines exact 20 canonical beats across all 5 Acts (4 + 5 + 4 + 4 + 3 = 20) covering all 7 Hybrid C+ views', () => {
    expect(SIGMA_TOUR_TOTAL_BEATS).toBe(20);
    expect(SIGMA_TOUR_TOTAL_ACTS).toBe(5);
    expect(SIGMA_TOUR_ACTS).toHaveLength(5);
    expect(SIGMA_GUIDED_TOUR_BEATS).toHaveLength(20);

    const expectedActs: readonly {
      readonly id: SigmaTourActId;
      readonly actNumber: 1 | 2 | 3 | 4 | 5;
      readonly first: number;
      readonly last: number;
      readonly count: number;
      readonly views: readonly SigmaViewId[];
    }[] = [
      { id: 'act1_macro', actNumber: 1, first: 0, last: 3, count: 4, views: ['macro'] },
      { id: 'act2_representation', actNumber: 2, first: 4, last: 8, count: 5, views: ['representation'] },
      { id: 'act3_steering', actNumber: 3, first: 9, last: 12, count: 4, views: ['steering'] },
      { id: 'act4_masks_spec', actNumber: 4, first: 13, last: 16, count: 4, views: ['masks', 'spec_kv'] },
      { id: 'act5_formation_moded', actNumber: 5, first: 17, last: 19, count: 3, views: ['formation', 'mode_d'] },
    ];

    let totalBeatCount = 0;
    for (let i = 0; i < expectedActs.length; i += 1) {
      const exp = expectedActs[i]!;
      const act = SIGMA_TOUR_ACTS[i]!;
      expect(act.id).toBe(exp.id);
      expect(act.actNumber).toBe(exp.actNumber);
      expect(act.actIndex).toBe(i);
      expect(act.firstBeatIndex).toBe(exp.first);
      expect(act.lastBeatIndex).toBe(exp.last);
      expect(act.beatCount).toBe(exp.count);
      expect(act.views).toEqual(exp.views);
      expect(getSigmaTourActDescriptor(exp.id)).toBe(act);
      totalBeatCount += act.beatCount;

      for (let bIdx = exp.first; bIdx <= exp.last; bIdx += 1) {
        const beat = SIGMA_GUIDED_TOUR_BEATS[bIdx]!;
        expect(beat.beatIndex).toBe(bIdx);
        expect(beat.beatNumber).toBe(bIdx + 1);
        expect(beat.actId).toBe(exp.id);
        expect(beat.actNumber).toBe(exp.actNumber);
        expect(exp.views).toContain(beat.viewId);
        expect(getSigmaTourBeatSpec(bIdx)).toBe(beat);
      }
    }
    expect(totalBeatCount).toBe(20);

    // All 7 Hybrid C+ views must appear across the 20 beats
    const coveredViews = new Set(SIGMA_GUIDED_TOUR_BEATS.map((b) => b.viewId));
    expect(Array.from(coveredViews).sort()).toEqual([
      'formation',
      'macro',
      'masks',
      'mode_d',
      'representation',
      'spec_kv',
      'steering',
    ]);

    // Key canonical beat milestones per Audit §11.3
    expect(SIGMA_GUIDED_TOUR_BEATS[0]!.viewId).toBe('macro');
    expect(SIGMA_GUIDED_TOUR_BEATS[2]!.scale).toBe('8b'); // Beat 3: 3B <-> 8B morph
    expect(SIGMA_GUIDED_TOUR_BEATS[3]!.sceneOptions.ablateLayerIndex).toBe(26); // Beat 4: Layer-N_L ablation
    expect(SIGMA_GUIDED_TOUR_BEATS[5]!.sceneOptions.showA11Proof).toBe(true); // Beat 6: A-11
    expect(SIGMA_GUIDED_TOUR_BEATS[6]!.sceneOptions.stage).toBe('unfold'); // Beat 7: A-05 unfold
    expect(SIGMA_GUIDED_TOUR_BEATS[7]!.sceneOptions.stage).toBe('geometry'); // Beat 8: B^3 + A-06
    expect(SIGMA_GUIDED_TOUR_BEATS[8]!.sceneOptions.a68RegKind).toBe('ms_susreg'); // Beat 9: A-68
    expect(SIGMA_GUIDED_TOUR_BEATS[13]!.viewId).toBe('masks'); // Beat 14: View 5 M3
    expect(SIGMA_GUIDED_TOUR_BEATS[14]!.sceneOptions.commitStrideS).toBe(4); // Beat 15: A-46 S=4
    expect(SIGMA_GUIDED_TOUR_BEATS[15]!.viewId).toBe('spec_kv'); // Beat 16: View 6 Mode C
    expect(SIGMA_GUIDED_TOUR_BEATS[15]!.mode).toBe('C');
    expect(SIGMA_GUIDED_TOUR_BEATS[16]!.sceneOptions.specKvForcedScissorA).toBe(0); // Beat 17: A-54 a=0
    expect(SIGMA_GUIDED_TOUR_BEATS[17]!.viewId).toBe('formation'); // Beat 18: View 4 Formation
    expect(SIGMA_GUIDED_TOUR_BEATS[18]!.viewId).toBe('mode_d'); // Beat 19: View 7 Mode D handoff
    expect(SIGMA_GUIDED_TOUR_BEATS[18]!.mode).toBe('D');
    expect(SIGMA_GUIDED_TOUR_BEATS[18]!.handoffFromView4).toBe(true);
    expect(SIGMA_GUIDED_TOUR_BEATS[19]!.viewId).toBe('mode_d'); // Beat 20: A-67 T=65,536
    expect(SIGMA_GUIDED_TOUR_BEATS[19]!.sceneOptions.modeDScale).toBe('prod_65k');

    // Beat spec lookup clamps out-of-range indices safely
    expect(getSigmaTourBeatSpec(-99).beatIndex).toBe(0);
    expect(getSigmaTourBeatSpec(999).beatIndex).toBe(19);
    expect(getSigmaTourBeatSpec(Number.NaN).beatIndex).toBe(0);
  });

  it('steps through ALL 20 beats via createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene }) validating 3D scenes, <= 128 KiB/view atlas, 0 collisions, and exact Beat 18 -> Beat 19 Mode D handoff', () => {
    const controller = createSigmaGuidedTour({
      sceneDispatcher: buildSigmaSpatialScene,
    });
    expect(controller.getBeatList()).toHaveLength(20);
    expect(controller.getState().active).toBe(false);
    expect(controller.getTourSession()).toBeNull();

    let state = controller.start(undefined, 0);
    expect(state.active).toBe(true);
    expect(state.tourSession).not.toBeNull();

    const maxAtlasBy3DView = new Map<SigmaSpatial3DViewId, number>();
    let count3DBeats = 0;
    let count2DBeats = 0;
    let beat18CandidateIds: readonly number[] = [];
    let beat18CandidateTokens: readonly string[] = [];

    for (let idx = 0; idx < SIGMA_TOUR_TOTAL_BEATS; idx += 1) {
      if (idx > 0) {
        state = controller.nextBeat();
      }
      expect(state.beatIndex).toBe(idx);
      expect(state.currentBeat.beatIndex).toBe(idx);
      expect(state.currentBeat.beatNumber).toBe(idx + 1);
      expect(state.activeCoord).not.toBeNull();

      const viewId = state.currentBeat.viewId;
      if (isSigmaSpatial3DView(viewId)) {
        count3DBeats += 1;
        expect(state.lastScene, `Beat ${idx + 1} (${viewId}) must build a 3D scene`).not.toBeNull();
        const scene = state.lastScene!;
        expect(scene.viewId).toBe(viewId);

        // Full geometry & provenance validation
        const validation = validateSigmaSceneGeometry(scene);
        expect(
          validation.ok,
          `Beat ${idx + 1} (${viewId}) validation errors: ${validation.errors.join('; ')}`,
        ).toBe(true);
        expect(validation.errors).toEqual([]);
        expect(validation.stats.nonFiniteFloatCount).toBe(0);
        expect(validation.stats.causalMaskViolationCount).toBe(0);
        expect(validation.stats.forbiddenStringCount).toBe(0);
        expect(validation.stats.atlasByteLength).toBeGreaterThan(0);
        expect(validation.stats.atlasByteLength).toBeLessThanOrEqual(MAX_SINGLE_VIEW_ATLAS_BYTES);

        // Independent atlas layout audit: 0 collisions, 0 out-of-bounds, binary G in {0, 1}
        const atlasAudit = auditSigmaAtlasLayout(scene.atlas, scene.atlasAudit.regions);
        expect(atlasAudit.overlapCount).toBe(0);
        expect(atlasAudit.outOfBoundsCount).toBe(0);
        expect(atlasAudit.invalidMaskChannelCount).toBe(0);
        expect(atlasAudit.byteLength).toBeLessThanOrEqual(MAX_SINGLE_VIEW_ATLAS_BYTES);

        const prev = maxAtlasBy3DView.get(viewId) ?? 0;
        if (validation.stats.atlasByteLength > prev) {
          maxAtlasBy3DView.set(viewId, validation.stats.atlasByteLength);
        }

        // Beat 18 (`index 17`): capture exact View-4 generated candidate token IDs
        if (idx === 17) {
          expect(scene.viewData.kind).toBe('formation');
          expect(state.handoffCandidateIds).not.toBeNull();
          expect(state.handoffCandidateTokens).not.toBeNull();
          expect(state.handoffCandidateIds!.length).toBeGreaterThan(0);
          expect(state.handoffCandidateTokens!.length).toBe(state.handoffCandidateIds!.length);

          if (scene.viewData.kind === 'formation') {
            const view4TermIds = scene.viewData.stabilization.map((entry) => entry.terminalTokenId);
            expect(Array.from(state.handoffCandidateIds!)).toEqual(view4TermIds);
          }

          beat18CandidateIds = [...state.handoffCandidateIds!];
          beat18CandidateTokens = [...state.handoffCandidateTokens!];
        }
      } else {
        // Native-2D beats MUST leave WebGL2 idle (`lastScene === null`)
        count2DBeats += 1;
        expect(state.lastScene).toBeNull();

        // Beat 19 (`index 18`): exact View 4 -> View 7 Mode D handoff
        if (idx === 18) {
          expect(state.handoffCandidateIds).not.toBeNull();
          expect(Array.from(state.handoffCandidateIds!)).toEqual(beat18CandidateIds);
          expect(Array.from(state.handoffCandidateTokens!)).toEqual(beat18CandidateTokens);

          const modeD = state.lastModeDResult;
          expect(modeD).not.toBeNull();
          expect(Array.from(modeD!.candidateTokenIds)).toEqual(beat18CandidateIds);

          // Finite 3-term FP64 NELBO (L_prior + L_diff + L_rec === nelbo)
          expect(Number.isFinite(modeD!.lPrior)).toBe(true);
          expect(Number.isFinite(modeD!.lDiff)).toBe(true);
          expect(Number.isFinite(modeD!.lRec)).toBe(true);
          expect(Number.isFinite(modeD!.nelbo)).toBe(true);
          expect(Number.isFinite(modeD!.causalNll)).toBe(true);
          expect(modeD!.lPrior).toBeGreaterThanOrEqual(0);
          expect(Math.abs(modeD!.lPrior + modeD!.lDiff + modeD!.lRec - modeD!.nelbo)).toBeLessThan(
            1e-11,
          );

          // Guard #2 (finite gamma_0, sigma_0 > 0) & Mode-D exclusive SNR'(t)
          expect(modeD!.consumedSnrPrime).toBe(true);
          expect(Number.isFinite(modeD!.gamma0)).toBe(true);
          expect(Number.isFinite(modeD!.sigma0)).toBe(true);
          expect(modeD!.sigma0).toBeGreaterThan(0);

          // Bipolar per-token Delta_cross array (exact candidate length, all finite)
          expect(modeD!.perTokenBipolarDelta.length).toBe(beat18CandidateIds.length);
          for (let k = 0; k < modeD!.perTokenBipolarDelta.length; k += 1) {
            expect(Number.isFinite(modeD!.perTokenBipolarDelta[k]!)).toBe(true);
          }
        }

        // Beat 20 (`index 19`): retains Beat 19 Mode D handoff telemetry cleanly
        if (idx === 19) {
          expect(state.lastModeDResult).not.toBeNull();
          expect(Array.from(state.lastModeDResult!.candidateTokenIds)).toEqual(beat18CandidateIds);
        }
      }
    }

    expect(count3DBeats).toBe(14); // Act I (4) + Act II (5) + Act III (4) + Beat 18 (1)
    expect(count2DBeats).toBe(6);  // Act IV (4) + Beats 19-20 (2)
    expect(maxAtlasBy3DView.size).toBe(4);

    // Combined 4 distinct 3D views must stay <= 512 KiB
    let combined4ViewAtlasBytes = 0;
    for (const bytes of maxAtlasBy3DView.values()) {
      combined4ViewAtlasBytes += bytes;
    }
    expect(combined4ViewAtlasBytes).toBeLessThanOrEqual(SIGMA_MAX_TOTAL_ATLAS_BYTES);

    // Isolated tour session must obey <= 12 MiB cap and pass 6-way invariants on all 3 tour branches
    const tourSession = controller.getTourSession()!;
    const mem = tourSession.auditMemory();
    expect(mem.within12MiBCeiling).toBe(true);
    expect(tourSession.listBranches().length).toBeLessThanOrEqual(3);
    for (const branch of tourSession.listBranches()) {
      const inv = tourSession.auditBranchInvariants(branch.branchId);
      expect(inv.allPassed, `Branch ${branch.branchId} failed: ${inv.failedIds.join(', ')}`).toBe(
        true,
      );
    }

    controller.exit();
    expect(controller.getState().active).toBe(false);
    expect(controller.getTourSession()).toBeNull();
  });

  it('passes runSigmaWalkthroughVerification(buildSigmaSpatialScene) end-to-end with zero errors', () => {
    const report = runSigmaWalkthroughVerification(buildSigmaSpatialScene);
    expect(report.errors).toEqual([]);
    expect(report.ok).toBe(true);
    expect(report.totalBeatsVerified).toBe(20);
    expect(report.actsCovered).toHaveLength(5);
    expect(report.viewsCovered).toHaveLength(7);
    expect(report.maxSingleViewAtlasBytes).toBeLessThanOrEqual(MAX_SINGLE_VIEW_ATLAS_BYTES);
    expect(report.within512KiBAtlasBudget).toBe(true);
    expect(report.within12MiBSessionCap).toBe(true);
    expect(report.beat18CandidateIds.length).toBeGreaterThan(0);
    expect(report.beat18To19ExactTokenHandoff).toBe(true);
    expect(report.beat19ModeDNelbo).not.toBeNull();
    expect(Number.isFinite(report.beat19ModeDNelbo!)).toBe(true);
    expect(report.beat19ConsumedSnrPrime).toBe(true);
    expect(report.beat19Sigma0Positive).toBe(true);
    expect(report.beat19HasBipolarDeltaArray).toBe(true);
    expect(report.freeExploreRestoreExact).toBe(true);
    expect(report.escapeDeferralVerified).toBe(true);
    expect(report.forbiddenStringCount).toBe(0);
  });

  it('preserves an external Free-Explore SigmaSession AND restored SigmaFreeExploreRestoreState byte-for-byte across all 20 beats', () => {
    // 1. Build a rich non-default multi-branch external Free-Explore SigmaSession
    const externalSession = createSigmaSession({
      modelScale: '3b',
      mode: 'A',
      policy: SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
      initialBranchId: 'fe_root_3b',
      initialLabel: 'FE Root 3B Mode A',
      promptTokenIds: SAMPLE_EXTERNAL_PROMPT,
      crnSeed: 0x0fedcba9,
    });
    externalSession.stepModeA({
      branchId: 'fe_root_3b',
      numSteps: 4,
      blockSize: 8,
      commitStride: 4,
      guidanceScale: 2.35,
      scoreTemp: 0.62,
      sampler: 'U1_ddpm',
    });

    // Fork a second 8B Mode C branch with custom HF policy and step it so both scales + modes exist
    externalSession.forkBranch('fe_root_3b', 'FE Fork 8B Mode C', {
      branchId: 'fe_fork_8b_c',
      modelScale: '8b',
      mode: 'C',
      policy: SIGMA_POLICY_HF_SHIPPED,
      activate: true,
    });
    externalSession.stepModeC({
      branchId: 'fe_fork_8b_c',
      schedule: 'III-B',
      drafterMode: 'hf_zero_lora',
    });

    const activeExtBranch = externalSession.getActiveBranch();
    const freeExploreAppState: SigmaAppState = Object.freeze({
      ...createDefaultSigmaAppState(activeExtBranch.branchId),
      activeView: 'steering',
      modelScale: activeExtBranch.modelScale,
      mode: activeExtBranch.mode,
      policy: activeExtBranch.policy,
      representationStage: 'geometry',
      representationBasisMode: 'vocab_svd',
      representationShowA11: true,
      representationA68Reg: 'susreg',
      steeringSubtab: 'score_temp',
      steeringW: 2.85,
      steeringTau: 0.52,
      steeringSampler: 'U1_ddpm',
      formationAxis: 'stability',
      commitStrideS: 4,
      formationSource: 'ExactMiniature',
      masksKind: 'M4',
      masksLayerMode: 'layer_nl_eager',
      specKvBHistBytes: 4,
      modeDLCand: 16,
      modeDKappaFb: 1,
      modeDScale: 'prod_65k',
      drawerOpen: true,
      drawerTab: 'lawful_probes',
    });

    const freeExploreRestoreInput: SigmaFreeExploreRestoreState = {
      ...captureSigmaFreeExploreRestoreState(freeExploreAppState, externalSession),
      macroFocusLayerIndex: 21,
      macroAblateLayerIndex: 34,
      macroOpeningBeatMorph: 0.65,
      extraUiState: {
        customBookmark: 'steering-cone-check',
        selectedSlots: [1, 3, 5],
      },
    };

    const preRestoreBytes = Buffer.from(JSON.stringify(freeExploreRestoreInput), 'utf8');
    const preSessionSnapshot = captureSessionBinarySnapshot(externalSession);

    // 2. Start tour, run sequentially through ALL 20 beats + act jumps, then exit
    const controller = createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene });
    controller.start(freeExploreRestoreInput, 0);

    const tourSession = controller.getTourSession();
    expect(tourSession).not.toBeNull();
    expect(tourSession).not.toBe(externalSession);

    for (let idx = 1; idx < SIGMA_TOUR_TOTAL_BEATS; idx += 1) {
      const st = controller.nextBeat();
      expect(st.beatIndex).toBe(idx);
    }
    // Exercise act jumps and reverse step inside tour
    expect(controller.goToAct('act2_representation').beatIndex).toBe(4);
    expect(controller.goToAct('act5_formation_moded').beatIndex).toBe(17);
    expect(controller.nextBeat().beatIndex).toBe(18);
    expect(controller.prevBeat().beatIndex).toBe(17);

    const restored = controller.exit();
    expect(controller.getState().active).toBe(false);
    expect(controller.getTourSession()).toBeNull();

    // 3. Restored SigmaFreeExploreRestoreState matches byte-for-byte and is an independent clone
    expect(restored).not.toBeNull();
    expect(restored).not.toBe(freeExploreRestoreInput);
    const postRestoreBytes = Buffer.from(JSON.stringify(restored), 'utf8');
    expect(Buffer.compare(postRestoreBytes, preRestoreBytes)).toBe(0);
    expect(restored).toEqual(freeExploreRestoreInput);

    // 4. External Free-Explore SigmaSession matches byte-for-byte across ALL branches and ALL KV layer buffers
    const postSessionSnapshot = captureSessionBinarySnapshot(externalSession);
    assertSessionSnapshotsByteIdentical(preSessionSnapshot, postSessionSnapshot);
  });

  it('enforces Escape deferral (handleEscapeKey) and strict navigation bounds (goToBeat(-5) -> 0, goToBeat(99) -> 19)', () => {
    const controller = createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene });

    // Inactive tour returns 'noop' on Escape
    expect(controller.handleEscapeKey(true)).toBe('noop');
    expect(controller.handleEscapeKey(false)).toBe('noop');

    const snapshot: SigmaFreeExploreRestoreState = {
      activeView: 'masks',
      modelScale: '8b',
      mode: 'B',
      policy: SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
      activeBranchId: 'user_b0',
      kvMaterializedLen: 12,
      committedLen: 12,
    };

    // Start & test navigation bounds
    controller.start(snapshot, 5);
    expect(controller.getState().beatIndex).toBe(5);

    expect(controller.goToBeat(-5).beatIndex).toBe(0);
    expect(controller.goToBeat(-5).currentBeat.beatNumber).toBe(1);
    expect(controller.prevBeat().beatIndex).toBe(0);

    expect(controller.goToBeat(99).beatIndex).toBe(19);
    expect(controller.goToBeat(99).currentBeat.beatNumber).toBe(20);
    expect(controller.nextBeat().beatIndex).toBe(19);

    expect(controller.goToBeat(Number.NaN).beatIndex).toBe(0);
    expect(controller.goToBeat(Number.POSITIVE_INFINITY).beatIndex).toBe(0);

    // Act jump boundaries
    expect(controller.goToAct('act1_macro').beatIndex).toBe(0);
    expect(controller.goToAct('act2_representation').beatIndex).toBe(4);
    expect(controller.goToAct('act3_steering').beatIndex).toBe(9);
    expect(controller.goToAct('act4_masks_spec').beatIndex).toBe(13);
    expect(controller.goToAct('act5_formation_moded').beatIndex).toBe(17);

    // Escape while interactive control/popover is focused -> deferred (tour stays active!)
    expect(controller.handleEscapeKey(true)).toBe('deferred');
    expect(controller.getState().active).toBe(true);
    expect(controller.getState().beatIndex).toBe(17);
    expect(controller.getState().escapeDeferredCount).toBe(1);
    expect(controller.getTourSession()).not.toBeNull();

    // Repeated deferral increments counter cleanly
    expect(controller.handleEscapeKey(true)).toBe('deferred');
    expect(controller.getState().active).toBe(true);
    expect(controller.getState().escapeDeferredCount).toBe(2);

    // Escape when no control is focused -> exits cleanly
    expect(controller.handleEscapeKey(false)).toBe('exited');
    expect(controller.getState().active).toBe(false);
    expect(controller.getTourSession()).toBeNull();
    expect(controller.handleEscapeKey(false)).toBe('noop');

    // App-hook adapter (`adaptSigmaGuidedTourToAppHook`) round-trip
    let controlFocused = true;
    let restoredViaAdapter: SigmaFreeExploreRestoreState | null = null;
    const hook = adaptSigmaGuidedTourToAppHook(controller, {
      captureFreeExplore: () => snapshot,
      onRestoreFreeExplore: (r) => {
        restoredViaAdapter = r;
      },
      isControlFocused: () => controlFocused,
    });
    expect(hook.getBeatCount()).toBe(20);
    const beat0Snap = hook.start(0);
    expect(beat0Snap.beatIndex).toBe(0);
    expect(beat0Snap.totalBeats).toBe(20);
    expect(hook.isActive()).toBe(true);
    expect(hook.goToBeat(18).targetView).toBe('mode_d');
    expect(hook.handleEscape?.()).toBe(true); // deferred while focused
    expect(hook.isActive()).toBe(true);
    controlFocused = false;
    expect(hook.handleEscape?.()).toBe(false); // exited when unfocused
    expect(hook.isActive()).toBe(false);
    expect(restoredViaAdapter).toEqual(snapshot);

    // State patch helper maps beat options accurately
    const beat19Patch = buildSigmaAppStatePatchFromBeat(SIGMA_GUIDED_TOUR_BEATS[18]!);
    expect(beat19Patch.activeView).toBe('mode_d');
    expect(beat19Patch.mode).toBe('D');
    expect(beat19Patch.modeDLCand).toBe(8);
    expect(beat19Patch.modeDKappaFb).toBe(2);
  });

  it('wires Guided Tour end-to-end inside createSigmaSpatialApp (banner, Beat 18->19 handoff chip, Escape deferral & byte-for-byte restore)', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    const { dispatchKeydown } = harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'steering',
        initialScale: '3b',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      debug.setSteeringParams(2.8, 0.55);

      const preAppState = app.getState();
      const preSessionBinary = captureSessionBinarySnapshot(app.getSession());
      expect(preAppState.activeView).toBe('steering');
      expect(preAppState.steeringW).toBeCloseTo(2.8, 6);
      expect(preAppState.steeringTau).toBeCloseTo(0.55, 6);

      const tourBanner = harness.findByTestId(host, 'sigma-tour-banner')!;
      const beatCounter = harness.findByTestId(host, 'sigma-tour-beat-counter')!;
      const handoffChip = harness.findByTestId(host, 'sigma-tour-handoff-chip')!;
      expect(tourBanner.hidden).toBe(true);

      // Start Guided Tour at Beat 1 (View 1 Macro)
      debug.startTour(0);
      expect(app.getState().tourActive).toBe(true);
      expect(app.getState().activeView).toBe('macro');
      expect(tourBanner.hidden).toBe(false);
      expect(beatCounter.textContent).toBe('Beat 1 / 20');
      expect(handoffChip.hidden).toBe(true);

      // Jump to Beat 18 (View 4 Formation) -> Beat 19 (View 7 Mode D handoff)
      debug.goToTourBeat(17);
      expect(app.getState().activeView).toBe('formation');
      expect(beatCounter.textContent).toBe('Beat 18 / 20');

      debug.goToTourBeat(18);
      expect(app.getState().activeView).toBe('mode_d');
      expect(app.getState().mode).toBe('D');
      expect(beatCounter.textContent).toBe('Beat 19 / 20');
      expect(handoffChip.hidden).toBe(false);
      expect(handoffChip.textContent).toContain('V4 -> V7 Handoff');
      expect(handoffChip.textContent).toContain('FP64 NELBO');

      // Open drawer while in tour: first Escape defers tour exit and closes drawer instead!
      debug.openDrawer(true, 'polish');
      expect(app.getState().drawerOpen).toBe(true);
      dispatchKeydown('Escape');
      expect(app.getState().drawerOpen).toBe(false);
      expect(app.getState().tourActive).toBe(true); // deferred!

      // Second Escape (no control/drawer open) exits tour and restores Free-Explore byte-for-byte
      dispatchKeydown('Escape');
      expect(app.getState().tourActive).toBe(false);
      expect(tourBanner.hidden).toBe(true);
      expect(app.getState().activeView).toBe('steering');
      expect(app.getState().steeringW).toBeCloseTo(2.8, 6);
      expect(app.getState().steeringTau).toBeCloseTo(0.55, 6);

      const postSessionBinary = captureSessionBinarySnapshot(app.getSession());
      assertSessionSnapshotsByteIdentical(preSessionBinary, postSessionBinary);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('enforces strict Free-Explore SigmaSession isolation when Research Drawer controls (C-2 Policy, Fault Lab, Polish A-61) are opened or clicked during an active Guided Tour', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'macro',
        initialScale: '3b',
        initialMode: 'A',
      });
      const debug = app.getDebugHandle();
      const freeSession = app.getSession();

      // Ensure active Free-Explore branch starts with an unpopulated lastInvariantReport so any
      // accidental auditBranchInvariants() call during the tour is caught immediately.
      const preBranch = freeSession.getActiveBranch();
      preBranch.lastInvariantReport = undefined;
      const preSessionBinary = captureSessionBinarySnapshot(freeSession);
      const prePolicyJson = JSON.stringify(app.getState().policy);

      // Start Guided Tour (Beat 1)
      debug.startTour(0);
      expect(app.getState().tourActive).toBe(true);
      expect(app.getState().tourBeatIndex).toBe(0);

      // 1. Open Ledger tab during tour: C-2 Execution Behavior Preset buttons MUST be disabled & guarded
      debug.openDrawer(true, 'ledger');
      const btnPolicyPaper = harness.findByTestId(host, 'sigma-drawer-policy-paper')!;
      const btnPolicyHf = harness.findByTestId(host, 'sigma-drawer-policy-hf')!;
      expect(btnPolicyPaper.disabled).toBe(true);
      expect(btnPolicyHf.disabled).toBe(true);

      // Even synthetic click dispatch bypassing .disabled MUST NOT mutate Free-Explore session or tour state
      btnPolicyHf.dispatchEvent('click');
      btnPolicyPaper.dispatchEvent('click');
      expect(app.getState().tourActive).toBe(true);
      expect(app.getState().tourBeatIndex).toBe(0);
      assertSessionSnapshotsByteIdentical(preSessionBinary, captureSessionBinarySnapshot(freeSession));

      // 2. Open Fault Lab tab during tour: all 6 Fault Run buttons MUST be disabled & guarded,
      //    AND opening Fault Lab must NOT mutate Free-Explore branch.lastInvariantReport!
      debug.openDrawer(true, 'fault_lab');
      const faultList = harness.findByTestId(host, 'sigma-fault-breaker-list')!;
      const faultRunButtons = faultList.querySelectorAll('.sigma-fault-run-btn');
      expect(faultRunButtons).toHaveLength(6);
      for (const btn of faultRunButtons) {
        expect(btn.disabled).toBe(true);
        btn.dispatchEvent('click');
      }
      expect(freeSession.getActiveBranch().lastInvariantReport).toBeUndefined();
      assertSessionSnapshotsByteIdentical(preSessionBinary, captureSessionBinarySnapshot(freeSession));

      // 3. Open Polish tab during tour: A-61 X-Ray toggle MUST be disabled & guarded
      debug.openDrawer(true, 'polish');
      const a61Toggle = harness.findByTestId(host, 'sigma-polish-a61-toggle')!;
      expect(a61Toggle.disabled).toBe(true);
      a61Toggle.dispatchEvent('click');
      const btnMacroXRay = harness.findByTestId(host, 'sigma-macro-xray-btn')!;
      expect(btnMacroXRay.disabled).toBe(true);
      btnMacroXRay.dispatchEvent('click');

      // 4. Exit tour and verify Free-Explore session & policy remain 100% byte-identical
      debug.exitTour();
      expect(app.getState().tourActive).toBe(false);
      expect(JSON.stringify(app.getState().policy)).toBe(prePolicyJson);
      expect(freeSession.getActiveBranch().lastInvariantReport).toBeUndefined();
      assertSessionSnapshotsByteIdentical(preSessionBinary, captureSessionBinarySnapshot(freeSession));

      // 5. Standalone createSigmaResearchDrawer with options.session also stays non-mutating when tourActive=true
      const standaloneHost = harness.makeNode('div');
      const presetSpy = vi.fn();
      const faultSpy = vi.fn();
      const drawer = createSigmaResearchDrawer(
        standaloneHost as unknown as HTMLElement,
        {
          onToggleOpen: () => {},
          onSelectTab: () => {},
          onFilterLedgerGroup: () => {},
          onSelectLawfulProbe: () => {},
          onRunFaultBreaker: faultSpy,
          onClearFaultComparison: () => {},
          onSelectExecutionPreset: presetSpy,
        },
        { session: freeSession },
      );
      const tourAppState: SigmaAppState = Object.freeze({
        ...createDefaultSigmaAppState(preBranch.branchId),
        tourActive: true,
        drawerOpen: true,
        drawerTab: 'fault_lab',
      });
      drawer.update({
        open: true,
        activeTab: 'fault_lab',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: null,
        polishUnlocked: true,
        appState: tourAppState,
        coord: preBranch.lastCoord,
      });
      expect(freeSession.getActiveBranch().lastInvariantReport).toBeUndefined();
      const standalonePolicyHf = harness.findByTestId(standaloneHost, 'sigma-drawer-policy-hf')!;
      expect(standalonePolicyHf.disabled).toBe(true);
      standalonePolicyHf.dispatchEvent('click');
      expect(presetSpy).not.toHaveBeenCalled();
      const standaloneFaultBtns = harness
        .findByTestId(standaloneHost, 'sigma-fault-breaker-list')!
        .querySelectorAll('.sigma-fault-run-btn');
      for (const btn of standaloneFaultBtns) {
        expect(btn.disabled).toBe(true);
        btn.dispatchEvent('click');
      }
      expect(faultSpy).not.toHaveBeenCalled();
      assertSessionSnapshotsByteIdentical(preSessionBinary, captureSessionBinarySnapshot(freeSession));

      drawer.destroy();
      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('verifies canonical A-76 beat narration mathematical formulas match SIGMA0_ARCHITECTURE_AUDIT.md and live views (Beats 2, 6, 11, 13, 16, 17)', () => {
    const beat2 = SIGMA_GUIDED_TOUR_BEATS[1]!;
    expect(beat2.narration).toContain('x_in = z_t / sqrt(z_var)');
    expect(beat2.narration).toContain('z_var = alpha^2 / d_e + sigma^2');
    expect(beat2.narration).not.toContain('z_var = sqrt(1 /');

    const beat6 = SIGMA_GUIDED_TOUR_BEATS[5]!;
    expect(beat6.narration).toContain('softmax(c * l_head + l_prior) @ E_tilde');

    // Beat 11 formula must include the /tau denominator on lambda_u = (w - 1)/tau, matching live A-16 disk!
    const beat11 = SIGMA_GUIDED_TOUR_BEATS[10]!;
    expect(beat11.narration).toContain('e_hat = e_c + ((w - 1)/tau) u + (1/tau - 1) v');
    expect(beat11.narration).toContain('lambda_u = (w - 1)/tau');
    const tourCtrl = createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene });
    const beat11State = tourCtrl.start(undefined, 10);
    expect(beat11State.lastScene?.viewData.kind).toBe('steering');
    if (beat11State.lastScene?.viewData.kind === 'steering') {
      const expectedLambdaU = (2.5 - 1.0) / 0.7;
      expect(beat11State.lastScene.viewData.cone.lambdaU).toBeCloseTo(expectedLambdaU, 10);
      expect(beat11State.lastScene.viewData.cone.lambdaU.toFixed(2)).toBe('2.14');
    }
    tourCtrl.exit();

    // Beat 13 accurately distinguishes G2/G3 shape-independence from G1 learned gamma(t_i)
    const beat13 = SIGMA_GUIDED_TOUR_BEATS[12]!;
    expect(beat13.narration).toContain('G2');
    expect(beat13.narration).toContain('G3');
    expect(beat13.narration).toContain('gamma_tilde_psi');
    expect(beat13.narration).toContain('G1 evaluates through learned gamma(t_i)');

    // Beat 16 accurately states III-A (2 calls) vs III-B (3 decoupled calls)
    const beat16 = SIGMA_GUIDED_TOUR_BEATS[15]!;
    expect(beat16.narration).toContain('III-A (2 calls');
    expect(beat16.narration).toContain('III-B (3 decoupled calls');

    // Beat 17 explicitly distinguishes 2 * N_L * d_kv / d_e element ratio (3,328x / 4,352x) from b_hist byte ratio
    const beat17 = SIGMA_GUIDED_TOUR_BEATS[16]!;
    expect(beat17.narration).toContain('per-token KV-to-latent element ratio');
    expect(beat17.narration).toContain('2 * N_L * d_kv / d_e = 3,328x (3B) / 4,352x (8B)');
    expect(beat17.narration).toContain('b_hist-parameterized byte ratio');
    expect(beat17.narration).not.toContain('byte-ratio bar shows persistent O(T) KV dominating');
  });

  it('prevents Escape desync on an injected custom SigmaGuidedTourHook when drawer is open', () => {
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    const { dispatchKeydown } = harness.stubGlobalWindow();

    try {
      const host = harness.makeNode('div');
      const customController = createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene });
      // Intentionally omit isControlFocused so the hook itself does not know about app drawer state
      const customHook = adaptSigmaGuidedTourToAppHook(customController);
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'macro',
        tourHook: customHook,
      });
      const debug = app.getDebugHandle();

      debug.startTour(0);
      expect(app.getState().tourActive).toBe(true);
      expect(customController.getState().active).toBe(true);

      debug.openDrawer(true, 'ledger');
      expect(app.getState().drawerOpen).toBe(true);

      // First Escape MUST close drawer while keeping BOTH app tourActive AND custom controller active!
      dispatchKeydown('Escape');
      expect(app.getState().drawerOpen).toBe(false);
      expect(app.getState().tourActive).toBe(true);
      expect(customController.getState().active).toBe(true);

      // Second Escape exits BOTH custom controller AND app tour cleanly
      dispatchKeydown('Escape');
      expect(app.getState().tourActive).toBe(false);
      expect(customController.getState().active).toBe(false);

      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 2. ALL 8 TIER-2 LATE-WAVE DRAWER POLISH INSTRUMENTS (`drawerPolish.ts`)
// ============================================================================

describe('2. All 8 Tier-2 Late-Wave Drawer Polish Instruments (C-7 Unlocked)', () => {
  it('1. A-38: verifies U1 (-expm1(dGamma)) strictly > U2 (-expm1(dGamma/2)) for all dGamma < 0 and classifies all 3 regions', () => {
    const plane = computeA38SignFlipPlaneData({ sampleCount: 120 });
    expect(plane.strictBoundaryOrderingVerified).toBe(true);
    expect(plane.samples).toHaveLength(120);

    for (const s of plane.samples) {
      expect(s.dGamma).toBeLessThan(0);
      const expectedU1 = -Math.expm1(s.dGamma);
      const expectedU2 = -Math.expm1(s.dGamma / 2);
      expect(Math.abs(s.u1BoundaryTau - expectedU1)).toBeLessThan(1e-15);
      expect(Math.abs(s.u2BoundaryTau - expectedU2)).toBeLessThan(1e-15);
      expect(s.u2BoundaryTau).toBeGreaterThan(0);
      expect(s.u1BoundaryTau).toBeGreaterThan(s.u2BoundaryTau);
      expect(s.u1BoundaryTau).toBeLessThan(1);
    }

    // Explicit sweep from tiny (-1e-9) to steep (-10.0) negative dGamma
    for (const dGamma of [-1e-9, -1e-6, -0.05, -0.412125, -1.0, -2.5, -4.0, -10.0]) {
      const probe = computeA38SignFlipPlaneData({ dGammaCurr: dGamma, tauCurr: 0.5 });
      const u1 = probe.activePoint.u1BoundaryTau;
      const u2 = probe.activePoint.u2BoundaryTau;
      expect(Math.abs(u1 - -Math.expm1(dGamma))).toBeLessThan(1e-15);
      expect(Math.abs(u2 - -Math.expm1(dGamma / 2))).toBeLessThan(1e-15);
      expect(u1).toBeGreaterThan(u2);
      expect(u2).toBeGreaterThan(0);
    }

    // All 3 sign-flip regions separated cleanly at dGamma = -1.0 (kappa = 0.6321, eta = 0.3935)
    const regStable = computeA38SignFlipPlaneData({ dGammaCurr: -1.0, tauCurr: 0.85 });
    expect(regStable.activePoint.regionId).toBe('both_stable');
    expect(regStable.activePoint.u1Flips).toBe(false);
    expect(regStable.activePoint.u2Flips).toBe(false);

    const regSplit = computeA38SignFlipPlaneData({ dGammaCurr: -1.0, tauCurr: 0.5 });
    expect(regSplit.activePoint.regionId).toBe('u1_flips_u2_stable');
    expect(regSplit.activePoint.u1Flips).toBe(true);
    expect(regSplit.activePoint.u2Flips).toBe(false);

    const regBothFlip = computeA38SignFlipPlaneData({ dGammaCurr: -1.0, tauCurr: 0.2 });
    expect(regBothFlip.activePoint.regionId).toBe('both_flip');
    expect(regBothFlip.activePoint.u1Flips).toBe(true);
    expect(regBothFlip.activePoint.u2Flips).toBe(true);

    // DDIM-32 Sigma-unreg-3B reference point (arxiv.tex:4372-4374, eta ≈ 0.1862)
    expect(plane.ddim32Reference.u2BoundaryTau).toBeCloseTo(0.1862, 3);
    expect(plane.ddim32Reference.u1BoundaryTau).toBeGreaterThan(plane.ddim32Reference.u2BoundaryTau);

    const svg = buildA38SignFlipPlaneSvgMarkup(plane);
    expect(svg).toContain('data-testid="sigma-polish-a38-svg"');
    expect(svg).toContain('data-curve="u1_boundary"');
    expect(svg).toContain('data-curve="u2_boundary"');
    expect(findForbiddenSigmaString(svg)).toBeNull();
  });

  it('2. A-35: verifies Llama-4 query scale === 1.0 (0.000000 shift) for pos < 16,384, strictly > 1.0 for pos >= 16,384, AND prefix KV permutation delta === 0.000000', () => {
    const probePositions = [0, 1, 4096, 16383, 16384, 32768, 65536] as const;

    for (const scale of ['3b', '8b'] as const) {
      const res = computeA35UShiftProbe({ scale, positions: probePositions });
      expect(res.origMaxPos).toBe(16384);
      expect(res.allLt16384ExactUnity).toBe(true);
      expect(res.allGe16384BreakInvariance).toBe(true);
      expect(res.positionSamples).toHaveLength(probePositions.length);

      for (const s of res.positionSamples) {
        if (s.pos < 16384) {
          expect(s.llama4QueryScale).toBe(1.0);
          expect(s.shiftDelta).toBe(0.0);
          expect(s.shiftDelta.toFixed(6)).toBe('0.000000');
          expect(s.invariantRegime).toBe('invariant_lt_16384');
          expect(s.uBlockAttnDelta).toBeLessThan(1e-5);
        } else {
          expect(s.llama4QueryScale).toBeGreaterThan(1.0);
          expect(s.shiftDelta).toBeGreaterThan(0.0);
          expect(s.invariantRegime).toBe('break_ge_16384');
          expect(s.uBlockAttnDelta).toBeGreaterThan(1e-4);
        }
      }

      // Unordered prefix KV permutation commutativity === exact 0.000000 delta
      expect(res.permutationCheck.permutationMaxAbsDelta).toBe(0.0);
      expect(res.permutationCheck.permutationMaxAbsDelta.toFixed(6)).toBe('0.000000');
      expect(res.permutationCheck.exactZeroPermutationDelta).toBe(true);

      // Contrast: true baked-KV RoPE index relocation MUST break attention invariance
      expect(res.permutationCheck.relocationBreaksBakedKv).toBe(true);
      expect(res.permutationCheck.relocationMaxAbsDelta).toBeGreaterThan(1e-4);
    }
  });

  it('3. A-26/A-27: verifies 4-state compute table exact Pi_M pairs & FLOPs ordering across mini & prod (3B & 8B)', () => {
    for (const scale of ['3b', '8b'] as const) {
      const table = computeA26A27ComputeTable({
        scale,
        miniPromptLen: 16,
        miniPrefixLen: 32,
        miniCommitRows: 8,
        prodPromptLen: 512,
        prodPrefixLen: 2048,
        prodCommitRows: 32,
      });

      for (const spec of [table.mini, table.prod] as const) {
        expect(spec.rows).toHaveLength(4);
        expect(spec.rows.map((r) => r.stateId)).toEqual([
          'phase0_prefill_m1',
          'unguided_m2',
          'packed_cfg_m3',
          'fused_commit_m4',
        ]);

        const [m1, m2, m3, m4] = spec.rows;
        const tP = spec.promptLen;
        const tCached = spec.cachedPrefixLen;
        const k = spec.commitRows;
        const lPrime = spec.blockSize;

        // Exact closed-form Pi_M attention pair counts
        expect(m1!.attentionPairs).toBe((tP * (tP + 1)) / 2);
        expect(m2!.attentionPairs).toBe(lPrime * (tCached + lPrime));
        expect(m3!.attentionPairs).toBe(lPrime * (tCached + 2 * lPrime));
        expect(m4!.attentionPairs).toBe(
          k * tCached + (k * (k + 1)) / 2 + lPrime * (tCached + k + lPrime),
        );

        // Exact M3 1x prefix conservation savings vs M3-alt
        expect(spec.m3PrefixPairsSavedVsM3Alt).toBe(lPrime * tCached);

        // Exact Pi_M ordering (`M2 < M3 < M4` when `k = L'` and `T > L'`)
        expect(m2!.attentionPairs).toBeLessThan(m3!.attentionPairs);
        expect(m3!.attentionPairs).toBeLessThan(m4!.attentionPairs);

        // Exact FLOPs ordering
        expect(m1!.headFlops).toBe(0);
        expect(m2!.totalDenseFlopsEager).toBe(m2!.totalDenseFlopsPruned);
        expect(m3!.totalDenseFlopsEager).toBe(m3!.totalDenseFlopsPruned);
        expect(m3!.totalDenseFlopsEager).toBe(2 * m2!.totalDenseFlopsEager);
        expect(m3!.backboneDenseFlopsEager).toBe(2 * m2!.backboneDenseFlopsEager);

        // M4 pruned strictly beats M4 eager (both dense & attention), and sits above M2
        expect(m2!.totalDenseFlopsEager).toBeLessThan(m4!.totalDenseFlopsPruned);
        expect(m4!.totalDenseFlopsPruned).toBeLessThan(m4!.totalDenseFlopsEager);
        expect(m4!.backboneDenseFlopsPruned).toBeLessThan(m4!.backboneDenseFlopsEager);
        expect(m4!.attentionFlopsPruned).toBeLessThan(m4!.attentionFlopsEager);
        expect(m4!.layerNlDenseSavedFlops).toBeGreaterThan(0);
        expect(m4!.layerNlAttnSavedFlops).toBeGreaterThan(0);

        // Phase-0 M1 prefill pruning saves dead clean-row Layer-N_L compute
        expect(m1!.totalDenseFlopsPruned).toBeLessThan(m1!.totalDenseFlopsEager);
        expect(m1!.attentionFlopsPruned).toBeLessThan(m1!.attentionFlopsEager);
        expect(m1!.layerNlDenseSavedFlops).toBeGreaterThan(0);
        expect(m1!.layerNlAttnSavedFlops).toBeGreaterThan(0);

        // M2 and M3 have zero dead clean rows at Layer N_L
        expect(m2!.layerNlDenseSavedFlops).toBe(0);
        expect(m3!.layerNlDenseSavedFlops).toBe(0);
      }

      // Exact production Layer-N_L dead dense fractions: 35/37 (3B) & 25/26 (8B)
      if (scale === '3b') {
        expect(table.prod.layerNlDeadDenseNumerator).toBe(35);
        expect(table.prod.layerNlDeadDenseDenominator).toBe(37);
        expect(table.prod.layerNlDeadDensePct).toBeCloseTo(94.5946, 3);
      } else {
        expect(table.prod.layerNlDeadDenseNumerator).toBe(25);
        expect(table.prod.layerNlDeadDenseDenominator).toBe(26);
        expect(table.prod.layerNlDeadDensePct).toBeCloseTo(96.1538, 3);
      }
    }
  });

  it('4. A-55: verifies Pass 1 Row 0 (LoRA OFF, Layer-N_L LIVE) vs Draft (LoRA ON) vs Pass 2 (LoRA OFF) and III-A === III-B pair parity', () => {
    for (const scale of ['3b', '8b'] as const) {
      const paperAudit = computeA55PassConditionalAudit({
        scale,
        tCurr: 12,
        blockSize: 8,
        drafterMode: 'paper_lora',
        schedule: 'III-A',
      });

      const [row0, draft, verify] = paperAudit.lanes;

      // Pass 1 Row 0: clean y_bonus -> LoRA OFF, Layer-N_L LIVE (10/10 ops, NOT prunable!), ar_head
      expect(row0.id).toBe('call1_row0_bonus');
      expect(row0.callIndex).toBe(1);
      expect(row0.rowCount).toBe(1);
      expect(row0.streamBranch).toBe('R');
      expect(row0.qvLoraActive).toBe(false);
      expect(row0.qvLoraLabel).toContain('OFF');
      expect(row0.layerNlLive).toBe(true);
      expect(row0.layerNlStatusLabel).toContain('LIVE');
      expect(row0.readoutHead).toContain('ar_head');
      expect(paperAudit.row0All10OpsLive).toBe(true);

      // Pass 1 Rows 1..L' Draft: noisy z_1 -> Q,V LoRA ON (paper_lora), W_out,2^draft, Layer-N_L LIVE
      expect(draft.id).toBe('call1_rows_1_to_lprime_draft');
      expect(draft.callIndex).toBe(1);
      expect(draft.rowCount).toBe(8);
      expect(draft.streamBranch).toBe('C');
      expect(draft.qvLoraActive).toBe(true);
      expect(draft.qvLoraLabel).toContain('ON');
      expect(draft.layerNlLive).toBe(true);
      expect(draft.readoutHead).toContain('W_out,2^draft');

      // Pass 2 Rows 0..L'-1 Verify: M1 causal verify -> LoRA OFF, ar_head, Layer-N_L LIVE
      expect(verify.id).toBe('call2_rows_0_to_lprime_minus_1_verify');
      expect(verify.callIndex).toBe(2);
      expect(verify.rowCount).toBe(8);
      expect(verify.maskKind).toBe('M1');
      expect(verify.streamBranch).toBe('R');
      expect(verify.qvLoraActive).toBe(false);
      expect(verify.qvLoraLabel).toContain('OFF');
      expect(verify.layerNlLive).toBe(true);
      expect(verify.readoutHead).toContain('ar_head');

      // Exact III-A === III-B pair parity & 2*L' + 1 active rows
      expect(paperAudit.totalActiveRows).toBe(17);
      expect(paperAudit.pairParity.exactParity).toBe(true);
      expect(paperAudit.call1PairsMatchParity).toBe(true);
      expect(paperAudit.call2PairsMatchParity).toBe(true);

      // Contrast with HF Zero-LoRA drafter mode: Draft lane flips LoRA OFF & uses diffusion_head
      const hfAudit = computeA55PassConditionalAudit({
        scale,
        tCurr: 12,
        blockSize: 8,
        drafterMode: 'hf_zero_lora',
        schedule: 'III-B',
      });
      expect(hfAudit.lanes[0].qvLoraActive).toBe(false);
      expect(hfAudit.lanes[1].qvLoraActive).toBe(false);
      expect(hfAudit.lanes[1].readoutHead).toContain('diffusion_head');
      expect(hfAudit.lanes[2].qvLoraActive).toBe(false);
    }
  });

  it('5. A-39: verifies all 4 C-4 endpoint presets (3B, 8B, unreg-3B, HF Bug-A) satisfy alpha1^2 + sigma1^2 == 1 (< 1e-14) and L_prior >= 0', () => {
    const gauge = computeA39ResidualSignalGauge({
      activeScale: '3b',
      candidateLen: 8,
      latentDim: 16,
    });

    expect(gauge.presets).toHaveLength(4);
    expect(gauge.presets.map((p) => p.id)).toEqual([
      'ms_susreg_3b',
      'ms_susreg_8b',
      'sigma_unreg_3b',
      'hf_bug_a_fallback',
    ]);
    expect(gauge.allDeltaVarNonNegative).toBe(true);
    expect(gauge.allLPriorNonNegative).toBe(true);
    expect(gauge.maxUnitPowerErr).toBeLessThan(1e-14);

    for (const p of gauge.presets) {
      expect(Math.abs(p.alpha1 * p.alpha1 + p.sigma1 * p.sigma1 - 1.0)).toBeLessThan(1e-14);
      expect(Math.abs(p.alpha1Sq + p.sigma1Sq - 1.0)).toBeLessThan(1e-14);
      expect(p.unitPowerErr).toBeLessThan(1e-14);
      expect(p.alpha1Sq).toBeGreaterThan(0);
      expect(p.deltaVar).toBeGreaterThanOrEqual(0);
      expect(p.lPriorPerToken).toBeGreaterThanOrEqual(0);
      expect(p.lPriorBlock).toBeGreaterThanOrEqual(0);
      expect(Math.abs(p.lPriorBlock - 8 * p.lPriorPerToken)).toBeLessThan(1e-13);
    }

    const bugPreset = gauge.presets.find((p) => p.id === 'hf_bug_a_fallback')!;
    const canonical3b = gauge.presets.find((p) => p.id === 'ms_susreg_3b')!;
    expect(bugPreset.isBugFallback).toBe(true);
    expect(canonical3b.isBugFallback).toBe(false);
    expect(bugPreset.alpha1Sq).toBeLessThan(canonical3b.alpha1Sq);

    const svg = buildA39ResidualSignalGaugeSvgMarkup(gauge);
    expect(svg).toContain('data-testid="sigma-polish-a39-svg"');
    for (const p of gauge.presets) {
      expect(svg).toContain(`data-preset="${p.id}"`);
    }
    expect(findForbiddenSigmaString(svg)).toBeNull();
  });

  it('6. A-22: verifies Layer-0 zero-init e_fb = 0 contributes exact 0.000000 delta while non-zero e_fb proves A_c is live', () => {
    for (const scale of ['3b', '8b'] as const) {
      const res = computeA22Layer0ZeroInitCheck({ scale });
      expect(res.scale).toBe(scale);
      expect(res.maxAbsDiff).toBe(0.0);
      expect(res.maxAbsDiff.toFixed(6)).toBe('0.000000');
      expect(res.rmsDiff).toBe(0.0);
      expect(res.maxAbsCondVsUncond).toBe(0.0);
      expect(res.exactZeroProven).toBe(true);

      // Contrast with non-zero unit-sphere feedback e_fb != 0 proves A_c projection is genuinely active
      expect(res.nonZeroContrastMaxAbsDiff).toBeGreaterThan(1e-4);
      expect(res.acMatrixIsLive).toBe(true);
      expect(Number.isFinite(res.zVar) && res.zVar > 0).toBe(true);
    }
  });

  it('7. A-03: verifies strictly 2D Pythagorean identity rho_3(x) + complement(x) === 1.0 (< 1e-12) across default, custom, and liveNormFallback vectors', () => {
    for (const scale of ['3b', '8b'] as const) {
      const strip = computeA03ComplementStrip({ scale });
      expect(strip.isStrictly2D).toBe(true);
      expect(strip.allIdentitiesVerified).toBe(true);
      expect(strip.isotropicRho3Ref).toBeCloseTo(3 / 16, 15);
      expect(strip.isotropicComplementRef).toBeCloseTo(13 / 16, 15);
      expect(strip.rmsProjectedRadius).toBeCloseTo(Math.sqrt(3 / 16), 15);

      for (const vec of [strip.ec, strip.zt] as const) {
        expect(vec.pythagoreanVerified).toBe(true);
        expect(Math.abs(vec.rho3 + vec.complementFrac - 1.0)).toBeLessThan(1e-12);
        expect(vec.fractionSumErr).toBeLessThan(1e-12);
        expect(
          Math.abs(vec.projectedNormSq3D + vec.complementNormSq13D - vec.totalNormSq16D),
        ).toBeLessThan(1e-11 * Math.max(1.0, vec.totalNormSq16D));
      }

      const svg = buildA03ComplementStripSvgMarkup(strip);
      expect(svg).toContain('data-testid="sigma-polish-a03-svg"');
      expect(svg).toContain('3/16 = 18.75% iso ref');
      expect(findForbiddenSigmaString(svg)).toBeNull();
    }

    // Custom non-trivial 16D vectors
    const customEc = Float64Array.from(
      [0.3, -0.2, 0.15, 0.4, -0.1, 0.25, 0.05, -0.35, 0.2, 0.1, -0.15, 0.3, -0.25, 0.08, 0.12, -0.05],
    );
    const customZt = Float64Array.from(
      [-1.1, 0.7, 0.4, -0.9, 1.3, -0.2, 0.8, 0.5, -0.6, 1.0, 0.3, -0.8, 0.9, -0.4, 0.6, -1.2],
    );
    const customStrip = computeA03ComplementStrip({
      scale: '3b',
      eC: customEc,
      zT: customZt,
    });
    expect(customStrip.allIdentitiesVerified).toBe(true);
    expect(Math.abs(customStrip.ec.rho3 + customStrip.ec.complementFrac - 1.0)).toBeLessThan(1e-12);
    expect(Math.abs(customStrip.zt.rho3 + customStrip.zt.complementFrac - 1.0)).toBeLessThan(1e-12);

    // Live norm fallback path
    const fallbackStrip = computeA03ComplementStrip({
      scale: '3b',
      liveNormFallback: {
        ec16dNorm: 0.74,
        ec3dNorm: 0.41,
        zt16dNorm: 3.92,
        zt3dNorm: 1.68,
        basisMode: 'steering',
      },
    });
    expect(fallbackStrip.isStrictly2D).toBe(true);
    expect(fallbackStrip.allIdentitiesVerified).toBe(true);
    expect(Math.abs(fallbackStrip.ec.rho3 + fallbackStrip.ec.complementFrac - 1.0)).toBeLessThan(
      1e-12,
    );
    expect(Math.abs(fallbackStrip.zt.rho3 + fallbackStrip.zt.complementFrac - 1.0)).toBeLessThan(
      1e-12,
    );
  });

  it('8. A-61 & full 8-item Tier-2 Drawer Polish mount: mounts all 8 cards in §11.2 priority order and toggles View 1 X-Ray precision tint', () => {
    expect(SIGMA_DRAWER_POLISH_ITEM_ORDER).toEqual([
      'a38_sign_flip_plane',
      'a35_u_shift_probe',
      'a26_a27_phase0_table',
      'a55_mode_c_audit',
      'a39_alpha_gamma1_gauge',
      'a22_layer0_zero_init',
      'a03_complement_strip',
      'a61_xray_precision_tint',
    ]);

    const legendOff = computeA61XRayPrecisionLegend(false);
    expect(legendOff.enabled).toBe(false);
    expect(legendOff.tiers.map((t) => t.dtype)).toEqual(['FP64', 'FP32', 'BF16']);
    expect(legendOff.hfOnDiskSplitNote).toContain('3 F32');
    expect(legendOff.hfOnDiskSplitNote).toContain('3 BF16');
    expect(legendOff.stratigraphyRowCount).toBeGreaterThan(0);

    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();

    try {
      // Mount via renderTier2DrawerPolish directly
      const session = createSigmaSession({
        modelScale: '3b',
        mode: 'A',
        promptTokenIds: SAMPLE_EXTERNAL_PROMPT,
      });
      session.stepModeA({ numSteps: 4, blockSize: 8, commitStride: 4 });
      const activeBranch = session.getActiveBranch();
      const macroScene = buildSigmaSpatialScene('macro', session);

      const toggles: boolean[] = [];
      const host = harness.makeNode('div');
      const ctx: SigmaDrawerPolishContext = {
        state: createDefaultSigmaAppState(activeBranch.branchId),
        coord: activeBranch.lastCoord,
        activeScene: macroScene,
        onToggleXRayPrecisionTint: (enabled) => toggles.push(enabled),
      };

      const handle = renderTier2DrawerPolish(host as unknown as HTMLElement, ctx);
      expect(handle.itemIds).toEqual(SIGMA_DRAWER_POLISH_ITEM_ORDER);

      const cards = host.querySelectorAll('.sigma-drawer-card');
      expect(cards).toHaveLength(8);
      expect(cards.map((c) => c.dataset.polishItem)).toEqual([...SIGMA_DRAWER_POLISH_ITEM_ORDER]);
      expect(cards.map((c) => c.dataset.polishRank)).toEqual(['1', '2', '3', '4', '5', '6', '7', '8']);

      // Exercise A-26/27 Mini <-> Prod toggle inside mounted card
      const prodBtn = harness.findByTestId(host, 'sigma-polish-a26-regime-prod')!;
      const miniBtn = harness.findByTestId(host, 'sigma-polish-a26-regime-mini')!;
      expect(miniBtn.attributes['aria-pressed']).toBe('true');
      prodBtn.click();
      expect(prodBtn.attributes['aria-pressed']).toBe('true');
      expect(miniBtn.attributes['aria-pressed']).toBe('false');

      // Exercise A-61 1-click X-Ray precision tint toggle
      const a61Toggle = harness.findByTestId(host, 'sigma-polish-a61-toggle')!;
      expect(a61Toggle.dataset.enabled).toBe('false');
      expect(a61Toggle.attributes['aria-pressed']).toBe('false');
      a61Toggle.click();
      expect(a61Toggle.dataset.enabled).toBe('true');
      expect(a61Toggle.attributes['aria-pressed']).toBe('true');
      a61Toggle.click();
      expect(a61Toggle.dataset.enabled).toBe('false');
      expect(toggles).toEqual([true, false]);

      handle.destroy();

      // Verify createSigmaDrawerPolishPlugin inside createSigmaResearchDrawer
      const drawerHost = harness.makeNode('div');
      const pluginToggles: boolean[] = [];
      const plugin = createSigmaDrawerPolishPlugin({
        onToggleXRayPrecisionTint: (enabled) => pluginToggles.push(enabled),
      });
      const drawer = createSigmaResearchDrawer(
        drawerHost as unknown as HTMLElement,
        {
          onToggleOpen: () => {},
          onSelectTab: () => {},
          onFilterLedgerGroup: () => {},
          onSelectLawfulProbe: () => {},
          onRunFaultBreaker: () => {},
          onClearFaultComparison: () => {},
          onToggleXRayPrecisionTint: (enabled) => pluginToggles.push(enabled),
        },
        { session, polishPlugin: plugin },
      );
      drawer.update({
        open: true,
        activeTab: 'polish',
        ledgerGroupFilter: 'all',
        activeLawfulProbe: 'precision_stratigraphy',
        activeFaultId: null,
        lastInvariantReport: null,
        polishUnlocked: true,
        appState: createDefaultSigmaAppState(activeBranch.branchId),
        coord: activeBranch.lastCoord,
        activeScene: macroScene,
      });

      const polishPanel = harness.findByTestId(drawerHost, 'sigma-drawer-panel-polish')!;
      expect(polishPanel.hidden).toBe(false);
      expect(polishPanel.querySelectorAll('[data-polish-item]')).toHaveLength(8);
      const pluginA61Btn = harness.findByTestId(drawerHost, 'sigma-polish-a61-toggle')!;
      pluginA61Btn.click();
      expect(pluginToggles).toEqual([true]);
      drawer.destroy();

      // Verify A-61 toggle inside createSigmaSpatialApp updates View 1 Macro showXRayPrecisionTint
      const appHost = harness.makeNode('div');
      const app = createSigmaSpatialApp(appHost as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'macro',
      });
      const debug = app.getDebugHandle();
      const initialMacro = debug.getActiveScene();
      expect(initialMacro?.viewData.kind).toBe('macro');
      if (initialMacro?.viewData.kind === 'macro') {
        expect(initialMacro.viewData.showXRayPrecisionTint).toBe(false);
      }

      debug.openDrawer(true, 'polish');
      const appA61Toggle = harness.findByTestId(appHost, 'sigma-polish-a61-toggle')!;
      expect(appA61Toggle).not.toBeNull();
      appA61Toggle.click();

      const tintedMacro = debug.getActiveScene();
      expect(tintedMacro?.viewData.kind).toBe('macro');
      if (tintedMacro?.viewData.kind === 'macro') {
        expect(tintedMacro.viewData.showXRayPrecisionTint).toBe(true);
      }

      // Verify A-26/27 Mini/Prod toggle persists across unrelated Polish handle.update() calls
      const persistHost = harness.makeNode('div');
      const persistHandle = renderTier2DrawerPolish(persistHost as unknown as HTMLElement, ctx);
      const persistProdBtn = harness.findByTestId(persistHost, 'sigma-polish-a26-regime-prod')!;
      persistProdBtn.click();
      expect(persistProdBtn.attributes['aria-pressed']).toBe('true');
      persistHandle.update(ctx);
      const afterUpdateProdBtn = harness.findByTestId(persistHost, 'sigma-polish-a26-regime-prod')!;
      expect(afterUpdateProdBtn.attributes['aria-pressed']).toBe('true');
      persistHandle.destroy();

      // Verify A-61 off-Macro sync (toggling btnMacroXRay ON before ever opening Polish, then opening Polish on View 2)
      // and clean tour isolation (Beats 1-4 reset X-Ray to false and restore Free-Explore true on exit)
      const syncHost = harness.makeNode('div');
      const syncApp = createSigmaSpatialApp(syncHost as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'macro',
      });
      const syncDebug = syncApp.getDebugHandle();
      const btnMacroXRay = harness.findByTestId(syncHost, 'sigma-macro-xray-btn')!;
      btnMacroXRay.click();
      expect(btnMacroXRay.attributes['aria-pressed']).toBe('true');

      // Switch off Macro to View 2 BEFORE ever opening Polish
      syncDebug.setView('representation');
      syncDebug.openDrawer(true, 'polish');
      const offMacroA61 = harness.findByTestId(syncHost, 'sigma-polish-a61-toggle')!;
      expect(offMacroA61.dataset.enabled).toBe('true');
      expect(offMacroA61.attributes['aria-pressed']).toBe('true');

      // Single click turns it OFF cleanly (then turn back ON to verify tour isolation & restore)
      offMacroA61.click();
      expect(harness.findByTestId(syncHost, 'sigma-polish-a61-toggle')!.dataset.enabled).toBe('false');
      harness.findByTestId(syncHost, 'sigma-polish-a61-toggle')!.click();
      expect(harness.findByTestId(syncHost, 'sigma-polish-a61-toggle')!.dataset.enabled).toBe('true');

      // Start Guided Tour: Beat 1 Macro must NOT inherit Free-Explore X-Ray ON, and exit restores it!
      syncDebug.startTour(0);
      const tourBeat1Scene = syncDebug.getActiveScene();
      expect(tourBeat1Scene?.viewData.kind).toBe('macro');
      if (tourBeat1Scene?.viewData.kind === 'macro') {
        expect(tourBeat1Scene.viewData.showXRayPrecisionTint).toBe(false);
      }
      expect(harness.findByTestId(syncHost, 'sigma-macro-xray-btn')!.disabled).toBe(true);
      syncDebug.exitTour();
      syncDebug.setView('macro');
      const restoredMacroScene = syncDebug.getActiveScene();
      expect(restoredMacroScene?.viewData.kind).toBe('macro');
      if (restoredMacroScene?.viewData.kind === 'macro') {
        expect(restoredMacroScene.viewData.showXRayPrecisionTint).toBe(true);
      }

      // Verify registerDrawerPolishRenderer(null) destroys a previously registered custom polishPlugin
      const destroySpy = vi.fn();
      syncApp.registerDrawerPolishRenderer({
        unlockedInMilestone: 'SIGMA6',
        itemIds: SIGMA_DRAWER_POLISH_ITEM_ORDER,
        mount(h) {
          h.textContent = 'custom-polish';
        },
        update() {},
        destroy: destroySpy,
      });
      syncDebug.openDrawer(true, 'polish');
      syncApp.registerDrawerPolishRenderer(null);
      expect(destroySpy).toHaveBeenCalledTimes(1);

      syncApp.destroy();
      app.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

// ============================================================================
// 3. STATIC CSS/DOM CLASS COVERAGE & CLEAN-ROOM HYGIENE GUARD
// ============================================================================

describe('3. Static CSS/DOM Class Coverage & Clean-Room Hygiene Guard', () => {
  it('verifies every .sigma-tour-* and .sigma-polish-* class referenced in spatialApp.ts, drawerPolish.ts & researchDrawer.ts exists in src/sigma/app/spatial.css', () => {
    const spatialCssPath = resolve(SIGMA_APP_DIR, 'spatial.css');
    const spatialCss = readFileSync(spatialCssPath, 'utf8').replace(/\/\*[\s\S]*?\*\//g, '');

    expect(spatialCss).not.toMatch(/@import\b/i);
    expect(spatialCss).not.toMatch(/url\(\s*['"]?https?:/i);

    const definedCssClasses = new Set<string>();
    for (const match of spatialCss.matchAll(/\.([a-zA-Z0-9_-]+)/g)) {
      definedCssClasses.add(match[1]!);
    }

    const spatialAppClasses = extractEmittedClassesFromTs(resolve(SIGMA_APP_DIR, 'spatialApp.ts'));
    const drawerPolishClasses = extractEmittedClassesFromTs(resolve(SIGMA_APP_DIR, 'drawerPolish.ts'));
    const researchDrawerClasses = extractEmittedClassesFromTs(
      resolve(SIGMA_APP_DIR, 'researchDrawer.ts'),
    );

    // Collect every `.sigma-tour-*` and `.sigma-polish-*` class across all 3 modules
    const referencedTourClasses = new Set<string>();
    const referencedPolishClasses = new Set<string>();
    for (const cls of [
      ...spatialAppClasses,
      ...drawerPolishClasses,
      ...researchDrawerClasses,
    ]) {
      if (cls.startsWith('sigma-tour-')) {
        referencedTourClasses.add(cls);
      } else if (cls.startsWith('sigma-polish-')) {
        referencedPolishClasses.add(cls);
      }
    }

    expect(referencedTourClasses.size).toBeGreaterThanOrEqual(24);
    expect(referencedPolishClasses.size).toBeGreaterThanOrEqual(1);
    expect(referencedPolishClasses.has('sigma-polish-panel')).toBe(true);

    const missingTourClasses = Array.from(referencedTourClasses)
      .filter((cls) => !definedCssClasses.has(cls))
      .sort();
    const missingPolishClasses = Array.from(referencedPolishClasses)
      .filter((cls) => !definedCssClasses.has(cls))
      .sort();

    expect(missingTourClasses).toEqual([]);
    expect(missingPolishClasses).toEqual([]);

    // Every emitted class in drawerPolish.ts & spatialApp.ts must exist in spatial.css
    const missingDrawerPolishClasses = Array.from(drawerPolishClasses)
      .filter((cls) => !definedCssClasses.has(cls))
      .sort();
    const missingSpatialAppClasses = Array.from(spatialAppClasses)
      .filter((cls) => !definedCssClasses.has(cls))
      .sort();
    expect(missingDrawerPolishClasses).toEqual([]);
    expect(missingSpatialAppClasses).toEqual([]);

    // Confirm dedicated Tier-2 Polish zone & data-testid styling hooks exist in spatial.css
    expect(spatialCss).toContain("[data-zone='late_wave_polish']");
    expect(spatialCss).toContain('[data-polish-item]');
    expect(spatialCss).toContain("[data-testid='sigma-polish-stack']");
    expect(spatialCss).toContain("[data-testid='sigma-polish-banner']");
    expect(spatialCss).toContain("[data-testid='sigma-polish-a61-toggle']");
    expect(definedCssClasses.has('sigma-drawer-panel--polish')).toBe(true);
    expect(definedCssClasses.has('is-tour-active')).toBe(true);
    for (const cls of [
      'sigma-polish-panel',
      'sigma-polish-stack',
      'sigma-polish-banner',
      'sigma-polish-card',
      'sigma-polish-card-head',
      'sigma-polish-grid',
      'sigma-polish-svg',
      'sigma-polish-toggle',
    ]) {
      expect(definedCssClasses.has(cls), `Missing expected polish selector .${cls}`).toBe(true);
    }
  });

  it('guarantees ZERO literal Infinity, ∞, NaN, or undefined across all 20 tour beats, polish labels, SVGs, rendered DOM, and AST string literals', () => {
    // 1. Static tour copy & individual beat copy audits
    expect(auditAllSigmaTourCopy()).toEqual([]);
    for (const beat of SIGMA_GUIDED_TOUR_BEATS) {
      expect(auditSigmaTourBeatStrings(beat)).toBeNull();
    }

    // 2. All 8 polish instruments across 3B & 8B (metrics, notes, SVG markups)
    for (const scale of ['3b', '8b'] as const) {
      const audit = collectDrawerPolishTextAudit(scale);
      expect(audit.forbiddenHits).toEqual([]);
      expect(audit.clean).toBe(true);
      expect(audit.itemIds).toHaveLength(8);
      expect(audit.svgMarkups).toHaveLength(3);
      expect(audit.textSamples.length).toBeGreaterThan(20);
    }

    // 3. Every 3D scene produced across all 20 tour beats
    const controller = createSigmaGuidedTour({ sceneDispatcher: buildSigmaSpatialScene });
    let st = controller.start(undefined, 0);
    const sceneViolations: string[] = [];
    for (let idx = 0; idx < SIGMA_TOUR_TOTAL_BEATS; idx += 1) {
      if (idx > 0) st = controller.nextBeat();
      if (st.lastScene !== null) {
        for (const text of collectSceneUiStrings(st.lastScene)) {
          const hit = findForbiddenSigmaString(text);
          if (hit !== null) {
            sceneViolations.push(`Beat ${idx + 1}: forbidden "${hit}" in "${text.slice(0, 60)}"`);
          }
        }
      }
    }
    controller.exit();
    expect(sceneViolations).toEqual([]);

    // 4. Rendered DOM text/ARIA/title across mounted Tour Banner (all 20 beats) & mounted Tier-2 Polish tab
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();
    try {
      const host = harness.makeNode('div');
      const app = createSigmaSpatialApp(host as unknown as HTMLElement, {
        baseUrl: '/',
        initialView: 'macro',
      });
      const debug = app.getDebugHandle();
      const domViolations: string[] = [];

      // Inspect Polish tab rendered DOM
      debug.openDrawer(true, 'polish');
      const polishPanel = harness.findByTestId(host, 'sigma-drawer-panel-polish')!;
      for (const txt of harness.collectAllTextAndLabels(polishPanel)) {
        const hit = findForbiddenSigmaString(txt);
        if (hit !== null) {
          domViolations.push(`Polish DOM: forbidden "${hit}" in "${txt.slice(0, 80)}"`);
        }
      }
      debug.openDrawer(false);

      // Inspect Tour Banner rendered DOM across all 20 beats
      const tourBanner = harness.findByTestId(host, 'sigma-tour-banner')!;
      debug.startTour(0);
      for (let idx = 0; idx < SIGMA_TOUR_TOTAL_BEATS; idx += 1) {
        if (idx > 0) debug.goToTourBeat(idx);
        for (const txt of harness.collectAllTextAndLabels(tourBanner)) {
          const hit = findForbiddenSigmaString(txt);
          if (hit !== null) {
            domViolations.push(`Tour Banner Beat ${idx + 1}: forbidden "${hit}" in "${txt.slice(0, 80)}"`);
          }
        }
      }
      debug.exitTour();
      app.destroy();

      expect(domViolations).toEqual([]);
    } finally {
      vi.unstubAllGlobals();
    }

    // 5. Static AST scan of every string/template literal in src/sigma/story/*.ts & src/sigma/app/drawerPolish.ts
    const filesToScan = [
      ...collectTsFilesRecursive(SIGMA_STORY_DIR),
      resolve(SIGMA_APP_DIR, 'drawerPolish.ts'),
    ];
    const astViolations: string[] = [];
    for (const filePath of filesToScan) {
      const rel = toPosix(relative(REPO_ROOT, filePath));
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
          if (hit !== null) {
            const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
            astViolations.push(`${rel}:${line + 1} -> forbidden "${hit}" in ${JSON.stringify(node.text)}`);
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);
    }
    expect(astViolations).toEqual([]);
  });

  it('enforces ZERO sibling imports, ZERO sheetInspector, ZERO DOM/WebGL/Node built-ins in src/sigma/story/*, ZERO Math.random(), and ZERO edits to shared/5-way files', () => {
    const nodeBuiltinSet = new Set<string>([
      ...builtinModules,
      ...builtinModules.map((m) => (m.startsWith('node:') ? m.slice(5) : `node:${m}`)),
    ]);

    const siblingRe = /^src\/(?:twotower|diffusion|uni|dory)(?:\/|$)/i;
    const forbiddenCoreRe =
      /^src\/(?:main|scene\/sheetInspector|scene\/spine|ui\/.+|model\/.+|math\/.+|story\/.+)$/i;

    const allowedSigmaExternalModules = new Set<string>([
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

    // 1. Strict headless purity on src/sigma/story/*: ONLY intra-src/sigma imports, ZERO DOM/WebGL/Node globals
    const storyFiles = collectTsFilesRecursive(SIGMA_STORY_DIR);
    expect(storyFiles.map((f) => toPosix(relative(SIGMA_STORY_DIR, f)))).toEqual([
      'guidedTour.ts',
      'types.ts',
      'walkthrough.ts',
    ]);

    const bannedHeadlessGlobals = new Set<string>([
      'window',
      'document',
      'HTMLElement',
      'SVGElement',
      'HTMLCanvasElement',
      'WebGL2RenderingContext',
      'WebGLRenderingContext',
      'requestAnimationFrame',
      'cancelAnimationFrame',
      'localStorage',
      'sessionStorage',
      'navigator',
      'process',
      'Buffer',
      'require',
      '__dirname',
      '__filename',
    ]);

    const storyViolations: string[] = [];
    for (const filePath of storyFiles) {
      const rel = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');

      // Import boundary check
      for (const spec of extractTsModuleSpecifiers(raw, filePath)) {
        if (spec.startsWith('node:') || nodeBuiltinSet.has(spec)) {
          storyViolations.push(`${rel}: forbidden Node built-in import "${spec}"`);
          continue;
        }
        if (!spec.startsWith('.')) {
          storyViolations.push(`${rel}: forbidden external import "${spec}"`);
          continue;
        }
        const resolved = toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec))).replace(
          /\.(?:[cm]?ts|[cm]?js|tsx|jsx)$/i,
          '',
        );
        if (!resolved.startsWith('src/sigma/')) {
          storyViolations.push(`${rel}: src/sigma/story/* must stay strictly inside src/sigma/, found "${resolved}"`);
        }
      }

      // AST global DOM/WebGL/Node identifier check
      const sf = ts.createSourceFile(filePath, raw, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
      const visit = (node: ts.Node): void => {
        if (ts.isIdentifier(node) && bannedHeadlessGlobals.has(node.text)) {
          const parent = node.parent;
          const isPropertyName =
            (ts.isPropertyAccessExpression(parent) && parent.name === node) ||
            (ts.isPropertyAssignment(parent) && parent.name === node) ||
            (ts.isPropertySignature(parent) && parent.name === node);
          if (!isPropertyName) {
            const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
            storyViolations.push(`${rel}:${line + 1}: forbidden DOM/WebGL/Node identifier "${node.text}"`);
          }
        }
        ts.forEachChild(node, visit);
      };
      visit(sf);

      if (/\bMath\.random\s*\(/.test(stripComments(raw)) || findAstMathRandomAccesses(raw, filePath) > 0) {
        storyViolations.push(`${rel}: forbidden Math.random()`);
      }
    }
    expect(storyViolations).toEqual([]);

    // 2. Full src/sigma/** import & Math.random() hygiene check (including drawerPolish.ts)
    const allSigmaFiles = collectTsFilesRecursive(SIGMA_ROOT);
    const sigmaImportViolations: string[] = [];
    for (const filePath of allSigmaFiles) {
      const rel = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');
      for (const spec of extractTsModuleSpecifiers(raw, filePath)) {
        if (spec.startsWith('node:') || nodeBuiltinSet.has(spec)) {
          sigmaImportViolations.push(`${rel}: forbidden Node built-in import "${spec}"`);
          continue;
        }
        if (!spec.startsWith('.')) {
          sigmaImportViolations.push(`${rel}: forbidden external import "${spec}"`);
          continue;
        }
        const resolved = toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec)));
        const normalized = resolved.endsWith('.css')
          ? resolved
          : resolved.replace(/\.(?:[cm]?ts|[cm]?js|tsx|jsx)$/i, '');
        if (normalized.startsWith('src/sigma/')) continue;

        if (siblingRe.test(normalized)) {
          sigmaImportViolations.push(`${rel}: forbidden sibling import "${normalized}"`);
        } else if (forbiddenCoreRe.test(normalized)) {
          sigmaImportViolations.push(`${rel}: forbidden Nano/sheetInspector import "${normalized}"`);
        } else if (!allowedSigmaExternalModules.has(normalized)) {
          sigmaImportViolations.push(`${rel}: import "${normalized}" outside Sigma allowlist`);
        }
      }
      if (/\bMath\.random\s*\(/.test(stripComments(raw)) || findAstMathRandomAccesses(raw, filePath) > 0) {
        sigmaImportViolations.push(`${rel}: forbidden Math.random()`);
      }
    }
    expect(sigmaImportViolations).toEqual([]);

    // 3. Shared, render, scene, and sibling directories must remain 100% free of Sigma imports/edits
    const sharedLeakViolations: string[] = [];

    // 3a. src/render/* — permanently untouched by Sigma
    for (const filePath of collectTsFilesRecursive(resolve(REPO_ROOT, 'src/render'))) {
      const rel = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');
      if (/\bsigma\b/i.test(raw)) {
        sharedLeakViolations.push(`${rel}: unexpected sigma reference in frozen src/render/*`);
      }
      for (const spec of extractTsModuleSpecifiers(raw, filePath)) {
        if (spec.startsWith('.') && toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec))).startsWith('src/sigma/')) {
          sharedLeakViolations.push(`${rel}: forbidden import from src/sigma/`);
        }
      }
    }
    expect(readFileSync(resolve(REPO_ROOT, 'src/render/pick.ts'), 'utf8')).toContain(
      'readonly kvHeadIndex?: 0 | 1;',
    );

    // 3b. src/scene/* — permanently free of src/sigma/ imports or Nemotron-Labs-Sigma edits
    for (const filePath of collectTsFilesRecursive(resolve(REPO_ROOT, 'src/scene'))) {
      const rel = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');
      if (/Nemotron-Labs-Sigma|\bsrc\/sigma\b/i.test(raw)) {
        sharedLeakViolations.push(`${rel}: unexpected Sigma edit in src/scene/*`);
      }
      for (const spec of extractTsModuleSpecifiers(raw, filePath)) {
        if (spec.startsWith('.') && toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec))).startsWith('src/sigma/')) {
          sharedLeakViolations.push(`${rel}: forbidden import from src/sigma/`);
        }
      }
    }

    // 3c. src/shared/* (non-registry files permanently untouched)
    for (const entry of readdirSync(resolve(REPO_ROOT, 'src/shared'))) {
      const filePath = resolve(REPO_ROOT, 'src/shared', entry);
      if (!statSync(filePath).isFile()) continue;
      const rel = toPosix(relative(REPO_ROOT, filePath));
      const raw = readFileSync(filePath, 'utf8');
      if (entry.endsWith('.ts')) {
        for (const spec of extractTsModuleSpecifiers(raw, filePath)) {
          if (spec.startsWith('.') && toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec))).startsWith('src/sigma/')) {
            sharedLeakViolations.push(`${rel}: forbidden import from src/sigma/`);
          }
        }
      }
      if (entry !== 'modelRegistry.ts' && /sigma/i.test(raw)) {
        sharedLeakViolations.push(`${rel}: unexpected sigma edit in frozen src/shared/*`);
      }
    }

    // 3d. Sibling visualizers src/{twotower,diffusion,uni,dory}/* — zero src/sigma/ imports
    for (const sibling of ['twotower', 'diffusion', 'uni', 'dory'] as const) {
      const sibDir = resolve(REPO_ROOT, 'src', sibling);
      for (const filePath of collectTsFilesRecursive(sibDir)) {
        const rel = toPosix(relative(REPO_ROOT, filePath));
        const raw = readFileSync(filePath, 'utf8');
        for (const spec of extractTsModuleSpecifiers(raw, filePath)) {
          if (spec.startsWith('.') && toPosix(relative(REPO_ROOT, resolve(dirname(filePath), spec))).startsWith('src/sigma/')) {
            sharedLeakViolations.push(`${rel}: sibling visualizer imports src/sigma/`);
          }
        }
      }
    }

    // 3e. Pre-SIGMA7 5-way MPA lock: until sigma/index.html is wired in SIGMA7,
    //     MODEL_REGISTRY, vite.config.ts & scripts/verify_bundle_isolation.mjs remain 100% 5-way untouched!
    const isSigma7Wired = existsSync(resolve(REPO_ROOT, 'sigma/index.html'));
    if (!isSigma7Wired) {
      expect(MODEL_REGISTRY).toHaveLength(5);
      expect(MODEL_REGISTRY.map((e) => e.id as string)).not.toContain('sigma');

      for (const rel5Way of [
        'src/shared/modelRegistry.ts',
        'vite.config.ts',
        'scripts/verify_bundle_isolation.mjs',
      ] as const) {
        const raw = readFileSync(resolve(REPO_ROOT, rel5Way), 'utf8');
        if (/sigma/i.test(raw)) {
          sharedLeakViolations.push(`${rel5Way}: pre-SIGMA7 5-way file contains unexpected sigma edit`);
        }
      }
    }

    expect(sharedLeakViolations).toEqual([]);
  });
});

describe('4. UI-Charts audit fixes (SIGMA-V37 Polish memoization, SIGMA-V45 A-55 hf_eager & A-03 Illustrative)', () => {
  it('SIGMA-V37: memoizes pure Polish compute helpers and avoids full DOM teardown on unchanged or w-only steering updates', () => {
    // Pure compute helper memoization returns identical frozen instances for repeat calls
    const a35a = computeA35UShiftProbe({ scale: '3b' });
    const a35b = computeA35UShiftProbe({ scale: '3b' });
    const a35c = computeA35UShiftProbe({ scale: '8b' });
    expect(a35b).toBe(a35a);
    expect(a35c).not.toBe(a35a);

    const a22a = computeA22Layer0ZeroInitCheck({ scale: '3b' });
    const a22b = computeA22Layer0ZeroInitCheck({ scale: '3b' });
    expect(a22b).toBe(a22a);

    const a26a = computeA26A27ComputeTable({ scale: '3b', miniPrefixLen: 32, miniCommitRows: 4 });
    const a26b = computeA26A27ComputeTable({ scale: '3b', miniPrefixLen: 32, miniCommitRows: 4 });
    expect(a26b).toBe(a26a);

    const a55a = computeA55PassConditionalAudit({ scale: '3b', tCurr: 8, drafterMode: 'paper_lora', schedule: 'III-A' });
    const a55b = computeA55PassConditionalAudit({ scale: '3b', tCurr: 8, drafterMode: 'paper_lora', schedule: 'III-A' });
    expect(a55b).toBe(a55a);

    const a39a = computeA39ResidualSignalGauge({ activeScale: '3b', candidateLen: 8 });
    const a39b = computeA39ResidualSignalGauge({ activeScale: '3b', candidateLen: 8 });
    expect(a39b).toBe(a39a);

    // Keyed DOM preservation in renderTier2DrawerPolish
    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();
    try {
      const session = createSigmaSession({ modelScale: '3b', mode: 'A' });
      session.stepModeA({ numSteps: 2, guidanceScale: 1.5 });
      const steeringScene1 = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: 1.5,
        tau: 0.7,
        samplerKind: 'U2_ddim',
      });
      const baseState = Object.freeze({
        ...createDefaultSigmaAppState(session.activeBranchId),
        activeView: 'steering' as const,
        steeringW: 1.5,
        steeringTau: 0.7,
      });
      const ctx1: SigmaDrawerPolishContext = {
        state: baseState,
        coord: session.getActiveBranch().lastCoord,
        activeScene: steeringScene1,
      };

      const host = harness.makeNode('div');
      const handle = renderTier2DrawerPolish(host as unknown as HTMLElement, ctx1);
      const initialCards = host.querySelectorAll('[data-polish-item]');
      expect(initialCards).toHaveLength(8);

      // Track innerHTML wipes on polish stack root
      const stackRoot = harness.findByTestId(host, 'sigma-polish-stack')!;
      let rootInnerHtmlWrites = 0;
      const origDesc = Object.getOwnPropertyDescriptor(stackRoot, 'innerHTML')!;
      Object.defineProperty(stackRoot, 'innerHTML', {
        get: () => origDesc.get!.call(stackRoot),
        set: (v: string) => {
          rootInnerHtmlWrites += 1;
          origDesc.set!.call(stackRoot, v);
        },
        configurable: true,
      });

      // 1. Exact same ctx -> 0 DOM wipes and identical 8 card nodes
      handle.update(ctx1);
      expect(rootInnerHtmlWrites).toBe(0);
      const afterSame = host.querySelectorAll('[data-polish-item]');
      for (let i = 0; i < 8; i += 1) {
        expect(afterSame[i]).toBe(initialCards[i]);
      }

      // 2. Pure steeringW change (1.5 -> 3.0) with same tau -> scale/invariant cards (A-38, A-35, A-26/27, A-55, A-39, A-22, A-61) stay untouched!
      const steeringScene2 = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: 3.0,
        tau: 0.7,
        samplerKind: 'U2_ddim',
      });
      handle.update({
        ...ctx1,
        state: Object.freeze({ ...baseState, steeringW: 3.0 }),
        activeScene: steeringScene2,
      });
      const afterWDrag = host.querySelectorAll('[data-polish-item]');
      for (const idx of [0, 1, 2, 3, 4, 5, 7]) {
        expect(afterWDrag[idx]).toBe(initialCards[idx]);
      }

      // 3. steeringTau change (0.7 -> 0.45) replaces A-38 (idx 0) while preserving unchanged Cards 1..5 & 7!
      const steeringScene3 = buildSigmaSpatialScene('steering', session, {
        subtab: 'cfg',
        w: 3.0,
        tau: 0.45,
        samplerKind: 'U2_ddim',
      });
      handle.update({
        ...ctx1,
        state: Object.freeze({ ...baseState, steeringW: 3.0, steeringTau: 0.45 }),
        activeScene: steeringScene3,
      });
      const afterTauDrag = host.querySelectorAll('[data-polish-item]');
      expect(afterTauDrag[0]).not.toBe(initialCards[0]);
      for (const idx of [1, 2, 3, 4, 5, 7]) {
        expect(afterTauDrag[idx]).toBe(initialCards[idx]);
      }

      handle.destroy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('SIGMA-V45: A-55 branches cleanly for hf_eager 3-call schedule and A-03 labels off-view fallback as Illustrative', () => {
    // Part A: A-55 hf_eager
    const eager = computeA55PassConditionalAudit({
      scale: '3b',
      tCurr: 10,
      drafterMode: 'hf_zero_lora',
      schedule: 'hf_eager',
    });
    expect(eager.schedule).toBe('hf_eager');
    expect(eager.lanes.map((l) => l.callIndex)).toEqual([1, 2, 3]);
    expect(eager.lanes.map((l) => l.maskKind)).toEqual(['M1', 'M2', 'M1']);
    expect(eager.lanes[0].kvLifecycleLabel).toContain('k_pend=0');
    expect(eager.lanes[0].kvLifecycleLabel).toContain('3 NFE/round');
    expect(eager.lanes[0].kvLifecycleLabel).not.toContain('+1 pending bonus KV');

    // Part B: A-03 illustrative fallback vs live scene
    const fallbackA03 = computeA03ComplementStrip({ scale: '3b' });
    expect(fallbackA03.isIllustrativeFallback).toBe(true);
    expect(fallbackA03.allIdentitiesVerified).toBe(true);

    const liveA03 = computeA03ComplementStrip({
      scale: '3b',
      liveNormFallback: { ec16dNorm: 0.85, ec3dNorm: 0.52, zt16dNorm: 1.4, zt3dNorm: 0.61, basisMode: 'trajectory' },
    });
    expect(liveA03.isIllustrativeFallback).toBe(false);

    const harness = createMockDomHarness();
    harness.stubGlobalDocument();
    harness.stubGlobalWindow();
    try {
      const a55Card = renderA55PassConditionalAuditCard(eager);
      const a55Text = harness.collectAllTextAndLabels(a55Card as unknown as MockDomNode).join(' | ');
      expect(a55Text).toContain('HF EAGER · 3 NFE (k_pend=0)');
      expect(a55Text).toContain('Call 1 Eager Bonus (M1)');
      expect(a55Text).toContain("Call 2 Draft (M2, 1..L')");
      expect(a55Text).toContain("Call 3 Verify (M1, 0..L'-1)");
      expect(a55Text).not.toContain('M_III_A');
      expect(findForbiddenSigmaString(a55Text)).toBeNull();

      const fallbackCard = renderA03ComplementStripCard(fallbackA03);
      const fallbackText = harness.collectAllTextAndLabels(fallbackCard as unknown as MockDomNode).join(' | ');
      expect(fallbackText).toContain('ILLUSTRATIVE · STRICTLY 2D');
      expect(fallbackText).toContain('Illustrative sample decomposition');
      expect(fallbackText).not.toContain('shown live');
      expect(findForbiddenSigmaString(fallbackText)).toBeNull();

      const liveCard = renderA03ComplementStripCard(liveA03);
      const liveText = harness.collectAllTextAndLabels(liveCard as unknown as MockDomNode).join(' | ');
      expect(liveText).toContain('shown live');
      expect(findForbiddenSigmaString(liveText)).toBeNull();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

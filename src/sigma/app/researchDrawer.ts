/**
 * Tier-1 Core v1.0 Slim Collapsible Research Drawer & `SIGMA6` Tier-2 Polish Plugin Host
 * (`src/sigma/app/researchDrawer.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§7.1, §7.2, §7.3, §8, §11.2, §12, §14.2).
 *
 * Architectural Guarantees:
 *   - Closed by default (`drawerOpen: false`), slim collapsible right panel (`~400px` wide),
 *     keyboard `Escape` closes cleanly, full WAI-ARIA `aria-expanded` & roving tablist focus
 *     management via `src/shared/a11y.ts`.
 *   - Strictly implements Tier-1 Core v1.0 across 4 tabs plus an optional `SIGMA6` Tier-2
 *     `SigmaDrawerPolishPlugin` slot (strictly hidden & disabled unless registered and unlocked):
 *       1. `Ledger (S1–S30)`: Filterable `S1–S30` ledger + `C-4` Schedule Endpoint Presets +
 *          `C-2` Paper-Optimal vs. Shipped HF quick toggle strip.
 *       2. `Lawful Probes` (calm slate/teal — STRICTLY SEPARATED from crimson Fault Lab!):
 *          §7.1 Precision Stratigraphy Matrix (App. C `1495` vs. HF `3 F32 + 3 BF16` + Bug E),
 *          `N1–N11` 4-Category Numerical-Cliff Oscilloscope, `A-62` 2-layer GB200-TC `BF16`
 *          tie-flip (`d=24, d_ff=48, +12*2^-24`), `A-64` dual `0.0` vs. `10^-8` `< 10^-6` `U`-repair
 *          (`C-5` arithmetic/spherical toggle, refuting false `0/0` non-finite claim), `A-10`
 *          `V = 1,920` (`30 x 64`) online tiling (`<= 1 ULP`), `A-17` zero-halving truth table,
 *          and `A-68` standalone high-`d_e` sphere packing probe (`d_e in {4, 8, 16}`).
 *       3. `Fault Lab` (distinct crimson styling & warning banner): all 6 iconic boundary fault
 *          breakers auto-forked against Healthy Oracle via `session.runFaultBreakerComparison(...)`
 *          + live post-step 6-invariant `assertSpecInvariants()` wire-audit strip.
 *       4. `Training` (permanently badged `READ-ONLY · NO GRADIENTS`): `A-69` 5-stage freeze &
 *          Draft-Modifier-only Mode B AR lock matrix + `A-71` `[1..min(a+1, L')]` acceptance
 *          supervision spotlight (`tau_LK = 3`, top-200 each, exponential TV mixing, `128`-token KL).
 *   - Zero literal `Infinity`, `∞`, `NaN`, or `undefined` in any rendered DOM text, SVG, or ARIA label.
 *
 * 100% clean-room original TypeScript — zero runtime deps, zero sibling imports.
 */

import {
  getFocusableElements,
  handleTablistKeydown,
  restoreFocusIfConnected,
  syncRovingTabindex,
} from '../../shared/a11y';
import { formatBytesAdaptive } from '../../shared/format';
import type { OverlayRect } from '../../shared/overlayLayout';
import {
  evaluateA71SupervisionWindow,
  READ_ONLY_TRAINING_BADGE,
  SIGMA_A69_TRAINING_FREEZE_MATRIX,
  SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD,
} from '../archReadouts';
import {
  buildA10LargeVocabFixture,
  buildA62FixtureParams,
  LAWFUL_PROBE_BADGE,
  runA10LargeVocabDiagnostic,
  runA62Bf16TieFlipProbe,
  runA64URepairProbe,
  runA68PackingProbe,
  runN1ToN11CliffOscilloscope,
  type SigmaA10LargeVocabDiagnosticResult,
  type SigmaA10LargeVocabFixture,
  type SigmaA62FixtureParams,
  type SigmaA62TieFlipProbeResult,
  type SigmaA64URepairProbeResult,
  type SigmaA68PackingProbeResult,
  type SigmaA68RegKind,
  type SigmaN1ToN11OscilloscopeResult,
} from '../fixtures';
import {
  getSigmaLedgerByGroup,
  SIGMA_LEDGER_COUNTS,
  SIGMA_LEDGER_ENTRIES,
} from '../ledger';
import { getDefaultCoResidentSigmaWeights } from '../parameters';
import {
  findForbiddenSigmaString,
  formatSigmaFixed,
  formatSigmaSigned,
} from '../scene/provenance';
import {
  assertSpecInvariants,
  createSigmaSession,
  SIGMA_FAULT_BREAKER_LIST,
  type SigmaFaultBreakerId,
  type SigmaFaultComparisonResult,
  type SigmaInvariantAuditReport,
  type SigmaSession,
} from '../session';
import {
  buildSigmaA17RowContracts,
  SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
  SIGMA_POLICY_HF_SHIPPED,
  SIGMA_POLICY_HF_DECEMBER,
  SIGMA_PRECISION_STRATIGRAPHY,
  SIGMA_SCHEDULE_PRESETS,
} from '../spec';
import type {
  SigmaExecutionPolicy,
  SigmaLedgerEntry,
  SigmaLedgerGroup,
  SigmaModelScale,
  SigmaRepairMeanKind,
  SigmaSchedulePresetId,
} from '../types';
import {
  renderTier2DrawerPolish,
  type SigmaTier2DrawerPolishHandle,
} from './drawerPolish';
import {
  SIGMA_DRAWER_TABS,
  type SigmaDrawerPolishContext,
  type SigmaDrawerPolishPlugin,
  type SigmaDrawerTabDescriptor,
  type SigmaDrawerTabId,
  type SigmaLawfulProbeId,
  type SigmaResearchDrawerCallbacks,
  type SigmaResearchDrawerHandle,
  type SigmaResearchDrawerState,
  type SigmaSpatialScene,
} from './types';

// ============================================================================
// EXTENDED STATE, CALLBACKS & OPTIONS (100% COMPATIBLE WITH `./types`)
// ============================================================================

export interface SigmaResearchDrawerStateEx extends SigmaResearchDrawerState {
  /** Optional host-managed `C-4` schedule endpoint preset selection. */
  readonly activeSchedulePresetId?: SigmaSchedulePresetId;
  /** Optional pre-computed Fault Lab comparison supplied by host app. */
  readonly activeFaultComparison?: SigmaFaultComparisonResult | null;
  /** Optional active 3D scene passed into `SIGMA6` Tier-2 Polish plugin context. */
  readonly activeScene?: SigmaSpatialScene | null;
  /** Optional host-managed `A-61` View 1 X-Ray Precision Tint flag (keeps off-Macro Polish in sync). */
  readonly macroShowXRayTint?: boolean;
}

export interface SigmaResearchDrawerCallbacksEx
  extends Omit<SigmaResearchDrawerCallbacks, 'onRunFaultBreaker'> {
  readonly onRunFaultBreaker: (
    faultId: SigmaFaultBreakerId,
    comparison?: SigmaFaultComparisonResult,
  ) => void;
  /** Optional `C-4` Schedule Endpoint Preset selector callback. */
  readonly onSelectSchedulePreset?: (presetId: SigmaSchedulePresetId) => void;
  /** Optional `C-2` Paper-Optimal vs. Shipped HF quick preset toggle callback. */
  readonly onSelectExecutionPreset?: (
    preset: 'paper_optimal' | 'hf_shipped' | 'hf_december',
    policy: SigmaExecutionPolicy,
  ) => void;
}

export type SigmaDrawerPolishRendererFn = (
  host: HTMLElement,
  context: SigmaDrawerPolishContext,
) => void;

export interface SigmaResearchDrawerOptions {
  /** Live `SigmaSession` used for isolated Fault Lab comparisons, `A-64` weights & live invariants. */
  readonly session?: SigmaSession;
  /** Dynamic active-session resolver (e.g., returns isolated tour session during an active Guided Tour). */
  readonly getSession?: () => SigmaSession;
  /** Optional external trigger element whose `aria-expanded` stays synced with drawer open state. */
  readonly triggerElement?: HTMLElement | null;
  /** Optional `SIGMA6` Tier-2 Late-Wave Polish plugin (hidden/disabled if omitted). */
  readonly polishPlugin?: SigmaDrawerPolishPlugin;
  /** Optional pluggable `SIGMA6` Tier-2 Late-Wave Polish renderer hook (plugin object or render fn). */
  readonly polishRenderer?: SigmaDrawerPolishPlugin | SigmaDrawerPolishRendererFn;
  /** Optional provider returning the current active `SigmaSpatialScene` for polish plugins. */
  readonly getActiveScene?: () => SigmaSpatialScene | null;
}

export interface SigmaResearchDrawerHandleEx extends SigmaResearchDrawerHandle {
  update(state: SigmaResearchDrawerStateEx): void;
  registerPolishPlugin(plugin: SigmaDrawerPolishPlugin | null): void;
  /** Measure current drawer footprint when open (`null` when collapsed/hidden) for overlay avoidance. */
  getBoundingRect(hostOriginX?: number, hostOriginY?: number): OverlayRect | null;
}

// ============================================================================
// CONSTANTS & CLEAN-STRING UTILITIES
// ============================================================================

const SCHEDULE_PRESET_ORDER: readonly SigmaSchedulePresetId[] = Object.freeze([
  'ms_susreg_3b',
  'ms_susreg_8b',
  'sigma_unreg_3b',
  'hf_bug_a_fallback',
]);

const LAWFUL_PROBE_OPTIONS: readonly {
  readonly id: SigmaLawfulProbeId;
  readonly shortLabel: string;
  readonly title: string;
}[] = Object.freeze([
  { id: 'precision_stratigraphy', shortLabel: '§7.1 Stratigraphy', title: 'Multi-Precision Stratigraphy Matrix' },
  { id: 'n1_n11_cliffs', shortLabel: 'N1-N11 Cliffs', title: '4-Category Numerical-Cliff Oscilloscope' },
  { id: 'a62_bf16_tie_flip', shortLabel: 'A-62 BF16 Flip', title: '2L GB200-TC BF16 Tie-Flip Probe' },
  { id: 'a64_u_repair', shortLabel: 'A-64 U-Repair', title: 'Dual 0.0 vs 1e-8 <1e-6 U-Repair' },
  { id: 'a10_tiled_v1920', shortLabel: 'A-10 V=1920', title: 'V=1,920 (30x64) Online Tiling' },
  { id: 'a17_zero_halving', shortLabel: 'A-17 Table', title: 'Zero-Halving Contraction Truth Table' },
  { id: 'a68_sphere_packing', shortLabel: 'A-68 Packing', title: 'High-d_e Constellation Packing Probe' },
]);

const LEDGER_FILTER_OPTIONS: readonly {
  readonly id: SigmaLedgerGroup | 'all';
  readonly label: string;
  readonly count: number;
}[] = Object.freeze([
  { id: 'all', label: 'All', count: SIGMA_LEDGER_COUNTS.total },
  { id: 'resolved_unspecified', label: 'S1-S9', count: SIGMA_LEDGER_COUNTS.resolved_unspecified },
  { id: 'paper_vs_hf_divergence', label: 'Paper vs HF', count: SIGMA_LEDGER_COUNTS.paper_vs_hf_divergence },
  { id: 'hf_release_bug', label: 'HF Bugs', count: SIGMA_LEDGER_COUNTS.hf_release_bug },
  { id: 'open_switch_errata', label: 'Open / Errata', count: SIGMA_LEDGER_COUNTS.open_switch_errata },
]);

function sanitizeUiText(raw: string): string {
  if (findForbiddenSigmaString(raw) === null) {
    return raw;
  }
  return raw
    .replace(/Infinity/gi, 'unbounded')
    .replace(/∞/g, 'unbounded')
    .replace(/\bNaN\b/g, 'not-a-number')
    .replace(/\bundefined\b/g, 'n/a');
}

function formatSciSafe(val: number, digits = 2): string {
  if (!Number.isFinite(val)) return '0-norm / indeterminate';
  if (val === 0) return '0.00';
  const abs = Math.abs(val);
  if (abs >= 1e-3 && abs < 1e4) {
    return formatSigmaFixed(val, Math.max(digits, 4));
  }
  return sanitizeUiText(val.toExponential(digits));
}

function makeEl<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = sanitizeUiText(text);
  return el;
}

function makeSvgEl<K extends keyof SVGElementTagNameMap>(tag: K): SVGElementTagNameMap[K] {
  return document.createElementNS('http://www.w3.org/2000/svg', tag);
}

function policiesEqual(a: SigmaExecutionPolicy, b: SigmaExecutionPolicy): boolean {
  return (
    a.hfRevision === b.hfRevision &&
    a.usePackedM3 === b.usePackedM3 &&
    a.useFusedM4 === b.useFusedM4 &&
    a.pruneLayerNL === b.pruneLayerNL &&
    a.terminalMapBypass === b.terminalMapBypass &&
    a.modeCSchedule === b.modeCSchedule &&
    a.modeCDrafter === b.modeCDrafter &&
    a.dmdVariant === b.dmdVariant &&
    Boolean(a.disableOutputPrior) === Boolean(b.disableOutputPrior) &&
    a.dmdSelfCondFlag === b.dmdSelfCondFlag &&
    a.nativeNfe === b.nativeNfe
  );
}

function detectExecutionPreset(policy: SigmaExecutionPolicy): 'paper_optimal' | 'hf_shipped' | 'hf_december' | 'custom' {
  if (policiesEqual(policy, SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL)) return 'paper_optimal';
  if (policiesEqual(policy, SIGMA_POLICY_HF_SHIPPED)) return 'hf_shipped';
  if (policiesEqual(policy, SIGMA_POLICY_HF_DECEMBER)) return 'hf_december';
  return 'custom';
}

function buildCompactSparklineSvg(
  series: readonly { readonly values: readonly number[]; readonly stroke: string; readonly label: string }[],
  width: number,
  height: number,
  zeroLine = false,
): SVGSVGElement {
  const svg = makeSvgEl('svg');
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.setAttribute('class', 'sigma-drawer-spark-svg');
  svg.setAttribute('role', 'img');
  svg.setAttribute(
    'aria-label',
    sanitizeUiText(series.map((s) => s.label).join(' vs ')),
  );

  let minV = Number.POSITIVE_INFINITY;
  let maxV = Number.NEGATIVE_INFINITY;
  let maxLen = 1;
  for (let s = 0; s < series.length; s += 1) {
    const vals = series[s]!.values;
    if (vals.length > maxLen) maxLen = vals.length;
    for (let i = 0; i < vals.length; i += 1) {
      const v = vals[i]!;
      if (Number.isFinite(v)) {
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
    }
  }
  if (!Number.isFinite(minV) || !Number.isFinite(maxV)) {
    minV = 0;
    maxV = 1;
  }
  if (zeroLine) {
    if (minV > 0) minV = 0;
    if (maxV < 0) maxV = 0;
  }
  const span = Math.max(1e-9, maxV - minV);
  const padX = 8;
  const padY = 8;
  const plotW = Math.max(1, width - padX * 2);
  const plotH = Math.max(1, height - padY * 2);

  const mapY = (v: number): number => {
    const clamped = Number.isFinite(v) ? v : minV;
    return padY + (1 - (clamped - minV) / span) * plotH;
  };

  if (zeroLine) {
    const zy = mapY(0);
    const zLine = makeSvgEl('line');
    zLine.setAttribute('x1', String(padX));
    zLine.setAttribute('x2', String(width - padX));
    zLine.setAttribute('y1', zy.toFixed(1));
    zLine.setAttribute('y2', zy.toFixed(1));
    zLine.setAttribute('stroke', '#94A3B8');
    zLine.setAttribute('stroke-dasharray', '3 3');
    zLine.setAttribute('stroke-width', '1');
    svg.appendChild(zLine);
  }

  for (let s = 0; s < series.length; s += 1) {
    const item = series[s]!;
    if (item.values.length === 0) continue;
    const pts: string[] = [];
    const denom = Math.max(1, item.values.length - 1);
    for (let i = 0; i < item.values.length; i += 1) {
      const x = padX + (i / denom) * plotW;
      const y = mapY(item.values[i]!);
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    const poly = makeSvgEl('polyline');
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', item.stroke);
    poly.setAttribute('stroke-width', '1.8');
    poly.setAttribute('stroke-linejoin', 'round');
    poly.setAttribute('stroke-linecap', 'round');
    poly.setAttribute('points', pts.join(' '));
    svg.appendChild(poly);
  }

  return svg;
}

// ============================================================================
// MAIN FACTORY: `createSigmaResearchDrawer`
// ============================================================================

function normalizePolishPlugin(
  input: SigmaDrawerPolishPlugin | SigmaDrawerPolishRendererFn | undefined,
): SigmaDrawerPolishPlugin | null {
  if (!input) return null;
  if (typeof input === 'function') {
    let mountedHost: HTMLElement | null = null;
    return {
      unlockedInMilestone: 'SIGMA6',
      itemIds: Object.freeze([]),
      mount(hostEl: HTMLElement, context: SigmaDrawerPolishContext): void {
        mountedHost = hostEl;
        input(hostEl, context);
      },
      update(context: SigmaDrawerPolishContext): void {
        if (mountedHost) {
          input(mountedHost, context);
        }
      },
      destroy(): void {
        if (mountedHost) {
          mountedHost.innerHTML = '';
          mountedHost = null;
        }
      },
    };
  }
  return input;
}

export function createSigmaResearchDrawer(
  host: HTMLElement,
  callbacks: SigmaResearchDrawerCallbacksEx,
  options?: SigmaResearchDrawerOptions,
): SigmaResearchDrawerHandleEx {
  // --------------------------------------------------------------------------
  // 1. Drawer Shell (Closed by Default, ~400px Slim Right Panel)
  // --------------------------------------------------------------------------
  const root = makeEl('aside', 'sigma-research-drawer');
  root.dataset.testid = 'sigma-research-drawer';
  root.dataset.open = 'false';
  root.dataset.zone = 'neutral';
  root.setAttribute('role', 'complementary');
  root.setAttribute('aria-label', 'Sigma Research Drawer');
  root.hidden = true;

  // Header
  const header = makeEl('div', 'sigma-drawer-header');
  const titleWrap = makeEl('div', 'sigma-drawer-title-wrap');
  const titleEl = makeEl('h2', 'sigma-drawer-title', 'Research Drawer');
  const zoneBadgeEl = makeEl('span', 'sigma-drawer-zone-badge', 'PAPER VS HF');
  zoneBadgeEl.dataset.testid = 'sigma-drawer-zone-badge';
  titleWrap.append(titleEl, zoneBadgeEl);

  const closeBtn = makeEl('button', 'sigma-drawer-close-btn', 'Close');
  closeBtn.type = 'button';
  closeBtn.dataset.testid = 'sigma-drawer-close-btn';
  closeBtn.setAttribute('aria-label', 'Close Research Drawer');
  closeBtn.setAttribute('aria-expanded', 'false');
  header.append(titleWrap, closeBtn);

  // Tablist (4 Tier-1 Core tabs + optional SIGMA6 Polish tab hidden unless registered/unlocked)
  const tablist = makeEl('div', 'sigma-drawer-tablist');
  tablist.setAttribute('role', 'tablist');
  tablist.setAttribute('aria-label', 'Research Drawer sections');

  const tabButtons: HTMLButtonElement[] = [];
  const tabButtonById = new Map<SigmaDrawerTabId, HTMLButtonElement>();
  const tabDescriptorById = new Map<SigmaDrawerTabId, SigmaDrawerTabDescriptor>();

  for (let i = 0; i < SIGMA_DRAWER_TABS.length; i += 1) {
    const desc = SIGMA_DRAWER_TABS[i]!;
    tabDescriptorById.set(desc.id, desc);
    const btn = makeEl('button', 'sigma-drawer-tab', desc.shortLabel);
    btn.type = 'button';
    btn.setAttribute('role', 'tab');
    btn.id = `sigma-drawer-tab-${desc.id}`;
    btn.setAttribute('aria-controls', `sigma-drawer-panel-${desc.id}`);
    btn.dataset.tabId = desc.id;
    btn.dataset.zone = desc.zone;
    btn.dataset.tier = desc.tier;
    btn.dataset.testid = `sigma-drawer-tab-${desc.id}`;
    btn.title = sanitizeUiText(desc.description);
    if (desc.id === 'polish') {
      btn.hidden = true;
      btn.disabled = true;
    }
    tabButtons.push(btn);
    tabButtonById.set(desc.id, btn);
    tablist.appendChild(btn);
  }

  // Scrollable Tab Panels Body
  const body = makeEl('div', 'sigma-drawer-body');

  const panelLedger = makeEl('section', 'sigma-drawer-panel sigma-drawer-panel--ledger');
  panelLedger.id = 'sigma-drawer-panel-ledger';
  panelLedger.setAttribute('role', 'tabpanel');
  panelLedger.setAttribute('aria-labelledby', 'sigma-drawer-tab-ledger');
  panelLedger.dataset.testid = 'sigma-drawer-panel-ledger';

  const panelProbes = makeEl('section', 'sigma-drawer-panel sigma-drawer-panel--probes');
  panelProbes.id = 'sigma-drawer-panel-lawful_probes';
  panelProbes.setAttribute('role', 'tabpanel');
  panelProbes.setAttribute('aria-labelledby', 'sigma-drawer-tab-lawful_probes');
  panelProbes.dataset.testid = 'sigma-drawer-panel-lawful_probes';
  panelProbes.dataset.zone = 'lawful_probe';
  panelProbes.hidden = true;

  const panelFaultLab = makeEl('section', 'sigma-drawer-panel sigma-drawer-panel--faults');
  panelFaultLab.id = 'sigma-drawer-panel-fault_lab';
  panelFaultLab.setAttribute('role', 'tabpanel');
  panelFaultLab.setAttribute('aria-labelledby', 'sigma-drawer-tab-fault_lab');
  panelFaultLab.dataset.testid = 'sigma-drawer-panel-fault_lab';
  panelFaultLab.dataset.zone = 'crimson_fault_lab';
  panelFaultLab.hidden = true;

  const panelTraining = makeEl('section', 'sigma-drawer-panel sigma-drawer-panel--training');
  panelTraining.id = 'sigma-drawer-panel-training_cards';
  panelTraining.setAttribute('role', 'tabpanel');
  panelTraining.setAttribute('aria-labelledby', 'sigma-drawer-tab-training_cards');
  panelTraining.dataset.testid = 'sigma-drawer-panel-training_cards';
  panelTraining.dataset.zone = 'readonly_training';
  panelTraining.hidden = true;

  const panelPolish = makeEl(
    'section',
    'sigma-drawer-panel sigma-drawer-panel--polish sigma-polish-panel',
  );
  panelPolish.id = 'sigma-drawer-panel-polish';
  panelPolish.setAttribute('role', 'tabpanel');
  panelPolish.setAttribute('aria-labelledby', 'sigma-drawer-tab-polish');
  panelPolish.dataset.testid = 'sigma-drawer-panel-polish';
  panelPolish.dataset.zone = 'late_wave_polish';
  panelPolish.hidden = true;

  body.append(panelLedger, panelProbes, panelFaultLab, panelTraining, panelPolish);
  root.append(header, tablist, body);
  host.appendChild(root);

  // --------------------------------------------------------------------------
  // 2. Internal State & Lazy Probe Caches
  // --------------------------------------------------------------------------
  let destroyed = false;
  let lastState: SigmaResearchDrawerStateEx | null = null;
  let isOpen = false;
  let previousFocusEl: HTMLElement | null = null;
  let polishPlugin: SigmaDrawerPolishPlugin | null = normalizePolishPlugin(
    options?.polishPlugin ?? options?.polishRenderer,
  );
  let polishMounted = false;
  let builtinPolishHandle: SigmaTier2DrawerPolishHandle | null = null;

  // Local interactive states (in-place controls — never destroyed on state update)
  let localSchedulePresetId: SigmaSchedulePresetId = 'ms_susreg_3b';
  let ledgerSearchQuery = '';
  let cachedCliffs: SigmaN1ToN11OscilloscopeResult | null = null;
  let cachedA62Fixture: SigmaA62FixtureParams | null = null;
  let cachedA62Result: SigmaA62TieFlipProbeResult | null = null;
  let a64Mode: SigmaRepairMeanKind = 'arithmetic';
  let cachedA64Result: SigmaA64URepairProbeResult | null = null;
  let cachedA10Fixture: SigmaA10LargeVocabFixture | null = null;
  let cachedA10Result: SigmaA10LargeVocabDiagnosticResult | null = null;
  let a17BlockSize: 8 | 32 = 8;
  let a68De: 4 | 8 | 16 = 16;
  let a68Reg: SigmaA68RegKind = 'ms_susreg';
  let cachedA68Result: SigmaA68PackingProbeResult | null = null;
  let a71AcceptedCount = 4;
  let isDraggingA71 = false;
  let localFaultSource: object | undefined;
  let localFaultRevision: number | undefined;
  let localFaultComparison: SigmaFaultComparisonResult | null = null;
  let fallbackSession: SigmaSession | null = null;

  function resolveConfiguredSession(): SigmaSession | undefined {
    return options?.getSession?.() ?? options?.session;
  }

  function resolveSession(): SigmaSession {
    const configured = resolveConfiguredSession();
    if (configured) return configured;
    if (!fallbackSession) {
      fallbackSession = createSigmaSession({
        modelScale: lastState?.appState.modelScale ?? '3b',
        mode: lastState?.appState.mode ?? 'A',
      });
    }
    return fallbackSession;
  }

  // --------------------------------------------------------------------------
  // 3. TAB 1 — LEDGER (`S1–S30`) + `C-2` POLICY STRIP + `C-4` SCHEDULE PRESETS
  // --------------------------------------------------------------------------

  // C-2 Paper-Optimal vs Shipped HF quick toggle strip
  const c2Card = makeEl('div', 'sigma-drawer-card sigma-c2-card');
  c2Card.dataset.testid = 'sigma-drawer-c2-policy-card';
  const c2Header = makeEl('div', 'sigma-drawer-card-head');
  c2Header.append(
    makeEl('span', 'sigma-drawer-card-title', 'C-2 Execution Behavior Preset'),
    makeEl('span', 'sigma-drawer-chip sigma-drawer-chip--neutral', 'PAPER VS HF'),
  );
  const c2BtnRow = makeEl('div', 'sigma-drawer-seg');
  const btnPolicyPaper = makeEl('button', 'sigma-drawer-seg-btn', 'Paper-Optimal (C-2)');
  btnPolicyPaper.type = 'button';
  btnPolicyPaper.dataset.testid = 'sigma-drawer-policy-paper';
  const btnPolicyHf = makeEl('button', 'sigma-drawer-seg-btn', 'November HF (eager)');
  btnPolicyHf.type = 'button';
  btnPolicyHf.dataset.testid = 'sigma-drawer-policy-hf';
  const dec = makeEl('button', 'sigma-drawer-seg-btn', 'December HF (lazy)');
  dec.type = 'button';
  dec.dataset.testid = 'sigma-drawer-policy-december';
  dec.addEventListener('click', () => {
    if (!destroyed && !lastState?.appState.tourActive)
      callbacks.onSelectExecutionPreset?.('hf_december', SIGMA_POLICY_HF_DECEMBER);
  });
  c2BtnRow.append(btnPolicyPaper, btnPolicyHf, dec);
  const c2StatusEl = makeEl('div', 'sigma-c2-diff-grid');
  c2Card.append(c2Header, c2BtnRow, c2StatusEl);

  // C-4 Schedule Endpoint Preset Reference Inspector (read-only FP64 endpoints)
  const c4Card = makeEl('div', 'sigma-drawer-card sigma-c4-card');
  c4Card.dataset.testid = 'sigma-drawer-c4-schedule-card';
  const c4Header = makeEl('div', 'sigma-drawer-card-head');
  c4Header.append(
    makeEl('span', 'sigma-drawer-card-title', 'C-4 Schedule Endpoint Presets'),
    makeEl('span', 'sigma-drawer-chip sigma-drawer-chip--canonical', 'FP64 REF INSPECTOR'),
  );
  const c4Subtitle = makeEl(
    'p',
    'sigma-drawer-note',
    'Read-only FP64 endpoint reference inspector (active branch retains its scale canonical gammaBounds).',
  );
  const c4BtnGrid = makeEl('div', 'sigma-c4-preset-grid');
  const c4Buttons = new Map<SigmaSchedulePresetId, HTMLButtonElement>();
  const c4ShortLabels: Readonly<Record<SigmaSchedulePresetId, string>> = Object.freeze({
    ms_susreg_3b: '3B MS-SUSReg [-5.4150, 4.8549]',
    ms_susreg_8b: '8B MS-SUSReg [-5.0565, 4.9070]',
    sigma_unreg_3b: 'Sigma-unreg-3B [-8.188, 5.000]',
    hf_bug_a_fallback: 'HF Bug-A [-3.0, 6.0]',
  });
  for (let i = 0; i < SCHEDULE_PRESET_ORDER.length; i += 1) {
    const pid = SCHEDULE_PRESET_ORDER[i]!;
    const btn = makeEl('button', 'sigma-c4-preset-btn', c4ShortLabels[pid]);
    btn.type = 'button';
    btn.dataset.presetId = pid;
    btn.dataset.testid = `sigma-schedule-preset-${pid}`;
    if (pid === 'hf_bug_a_fallback') {
      btn.classList.add('is-bug-preset');
    }
    btn.addEventListener('click', () => {
      if (destroyed) return;
      localSchedulePresetId = pid;
      renderSchedulePresetCard();
      callbacks.onSelectSchedulePreset?.(pid);
    });
    c4Buttons.set(pid, btn);
    c4BtnGrid.appendChild(btn);
  }
  const c4Readout = makeEl('div', 'sigma-c4-readout');
  c4Readout.dataset.testid = 'sigma-schedule-preset-readout';
  c4Card.append(c4Header, c4Subtitle, c4BtnGrid, c4Readout);

  // S1-S30 Filter Bar + Persistent Search Input + List
  const ledgerControls = makeEl('div', 'sigma-ledger-controls');
  const ledgerFilterRow = makeEl('div', 'sigma-ledger-filter-row');
  const ledgerFilterBtns = new Map<SigmaLedgerGroup | 'all', HTMLButtonElement>();
  for (let i = 0; i < LEDGER_FILTER_OPTIONS.length; i += 1) {
    const opt = LEDGER_FILTER_OPTIONS[i]!;
    const btn = makeEl('button', 'sigma-ledger-filter-btn', `${opt.label} (${opt.count})`);
    btn.type = 'button';
    btn.dataset.group = opt.id;
    btn.dataset.testid = `sigma-ledger-filter-${opt.id}`;
    btn.addEventListener('click', () => {
      if (destroyed) return;
      renderLedgerList(opt.id);
      callbacks.onFilterLedgerGroup(opt.id);
    });
    ledgerFilterBtns.set(opt.id, btn);
    ledgerFilterRow.appendChild(btn);
  }

  const ledgerSearchInput = makeEl('input', 'sigma-ledger-search');
  ledgerSearchInput.type = 'search';
  ledgerSearchInput.placeholder = 'Filter S1-S30 by ID, Bug A-G, citation, or keyword...';
  ledgerSearchInput.dataset.testid = 'sigma-ledger-search';
  ledgerSearchInput.setAttribute('aria-label', 'Filter S1 to S30 ledger entries');
  ledgerSearchInput.addEventListener('input', () => {
    ledgerSearchQuery = ledgerSearchInput.value.trim().toLowerCase();
    renderLedgerList(lastState?.ledgerGroupFilter ?? 'all');
  });

  const ledgerCountNote = makeEl('div', 'sigma-ledger-count-note', 'Showing 30 / 30 entries');
  ledgerControls.append(ledgerFilterRow, ledgerSearchInput, ledgerCountNote);

  const ledgerListEl = makeEl('div', 'sigma-ledger-list');
  ledgerListEl.dataset.testid = 'sigma-ledger-list';

  panelLedger.append(c2Card, c4Card, ledgerControls, ledgerListEl);

  function renderPolicyCard(policy: SigmaExecutionPolicy, tourActive = false): void {
    const activePreset = detectExecutionPreset(policy);
    btnPolicyPaper.disabled = tourActive;
    btnPolicyPaper.classList.toggle('is-active', activePreset === 'paper_optimal');
    btnPolicyPaper.setAttribute('aria-pressed', activePreset === 'paper_optimal' ? 'true' : 'false');
    btnPolicyHf.disabled = dec.disabled = tourActive;
    dec.classList.toggle('is-active', activePreset === 'hf_december');
    dec.setAttribute('aria-pressed', String(activePreset === 'hf_december'));
    btnPolicyHf.classList.toggle('is-active', activePreset === 'hf_shipped');
    btnPolicyHf.setAttribute('aria-pressed', activePreset === 'hf_shipped' ? 'true' : 'false');

    c2StatusEl.innerHTML = '';
    const rows: readonly { readonly k: string; readonly v: string; readonly isPaper: boolean }[] = [
      { k: 'M3 CFG', v: policy.usePackedM3 ? 'Packed 1x prefix' : 'HF 2-pass seq', isPaper: policy.usePackedM3 },
      { k: 'M4 Commit', v: policy.useFusedM4 ? 'Fused M4' : 'HF separate', isPaper: policy.useFusedM4 },
      { k: 'Layer-N_L', v: policy.pruneLayerNL ? 'Pruned (0 delta)' : 'HF eager', isPaper: policy.pruneLayerNL },
      { k: 'MAP Bypass', v: policy.terminalMapBypass ? 'Shutter ON' : 'HF eager p@E', isPaper: policy.terminalMapBypass },
      { k: 'Mode C', v: policy.modeCSchedule === 'III-A' ? 'III-A (k_pend=1)' : policy.modeCSchedule === 'III-B' ? 'III-B (k_pend=1)' : 'HF eager (k=0)', isPaper: policy.modeCSchedule !== 'hf_eager' },
      { k: 'Drafter', v: policy.modeCDrafter === 'paper_lora' ? 'Paper Q,V LoRA' : 'HF Zero-LoRA', isPaper: policy.modeCDrafter === 'paper_lora' },
      { k: 'U3 DMD', v: policy.dmdVariant === 'paper_alg3_M' ? 'Paper Alg.3 (M)' : policy.hfRevision === 'december' ? 'Dec NFE ' + policy.nativeNfe + ' + MAP, [-3,6]' : 'Nov HF (M+1)', isPaper: policy.dmdVariant === 'paper_alg3_M' },
    ];
    for (let i = 0; i < rows.length; i += 1) {
      const r = rows[i]!;
      const pill = makeEl('div', 'sigma-c2-kv-pill');
      pill.dataset.mode = r.isPaper ? 'paper' : 'hf';
      pill.append(
        makeEl('span', 'sigma-c2-k', r.k),
        makeEl('span', 'sigma-c2-v', r.v),
      );
      c2StatusEl.appendChild(pill);
    }
  }

  btnPolicyPaper.addEventListener('click', () => {
    if (destroyed || lastState?.appState.tourActive) return;
    callbacks.onSelectExecutionPreset?.('paper_optimal', SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL);
  });
  btnPolicyHf.addEventListener('click', () => {
    if (destroyed || lastState?.appState.tourActive) return;
    callbacks.onSelectExecutionPreset?.('hf_shipped', SIGMA_POLICY_HF_SHIPPED);
  });

  function renderSchedulePresetCard(): void {
    const preset = SIGMA_SCHEDULE_PRESETS[localSchedulePresetId];
    for (const [pid, btn] of c4Buttons.entries()) {
      const active = pid === localSchedulePresetId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }

    c4Readout.innerHTML = '';
    const metricsRow = makeEl('div', 'sigma-kv-grid');
    const items: readonly [string, string][] = [
      ['gamma_0', formatSigmaFixed(preset.gammaMin, 4)],
      ['gamma_1', formatSigmaFixed(preset.gammaMax, 4)],
      ['sigma_0', formatSigmaFixed(preset.sigma0, 4)],
      ['alpha_0', formatSigmaFixed(preset.alpha0, 4)],
      ['sigma_1', formatSigmaFixed(preset.sigma1, 4)],
      ['alpha_1', formatSigmaFixed(preset.alpha1, 4)],
    ];
    for (let i = 0; i < items.length; i += 1) {
      const [k, v] = items[i]!;
      const cell = makeEl('div', 'sigma-kv-cell');
      cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
      metricsRow.appendChild(cell);
    }
    const provEl = makeEl('p', 'sigma-drawer-note', preset.provenance);
    if (preset.isBugFallback) {
      const warn = makeEl(
        'div',
        'sigma-drawer-warn-amber',
        'HF BUG A FALLBACK (S17): Base/instruct config.json omits schedule_parameterization -> sigma_0 inflates to 0.2178.',
      );
      c4Readout.append(warn, metricsRow, provEl);
    } else {
      c4Readout.append(metricsRow, provEl);
    }
  }

  let lastLedgerRenderKey = '';

  function renderLedgerList(groupFilter: SigmaLedgerGroup | 'all'): void {
    for (const [gid, btn] of ledgerFilterBtns.entries()) {
      const active = gid === groupFilter;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }

    const renderKey = `${groupFilter}|${ledgerSearchQuery}`;
    if (renderKey === lastLedgerRenderKey) return;
    lastLedgerRenderKey = renderKey;

    const baseList: readonly SigmaLedgerEntry[] =
      groupFilter === 'all' ? SIGMA_LEDGER_ENTRIES : getSigmaLedgerByGroup(groupFilter);

    const filtered =
      ledgerSearchQuery.length === 0
        ? baseList
        : baseList.filter((entry) => {
            const hay =
              `${entry.id} ${entry.title} ${entry.uiBadge} ${entry.paperBehavior} ${entry.hfBehavior} ${entry.texCitation} ${entry.hfCitation} ${entry.impact}`.toLowerCase();
            return hay.includes(ledgerSearchQuery);
          });

    ledgerCountNote.textContent = sanitizeUiText(
      `Showing ${filtered.length} / ${SIGMA_LEDGER_ENTRIES.length} entries`,
    );
    ledgerListEl.innerHTML = '';

    if (filtered.length === 0) {
      ledgerListEl.appendChild(
        makeEl('div', 'sigma-drawer-empty', 'No S1-S30 ledger entries match this filter.'),
      );
      return;
    }

    for (let i = 0; i < filtered.length; i += 1) {
      const e = filtered[i]!;
      const card = makeEl('article', 'sigma-ledger-item');
      card.dataset.ledgerId = e.id;
      card.dataset.group = e.group;
      card.dataset.tag = e.tag;

      const head = makeEl('div', 'sigma-ledger-item-head');
      head.append(
        makeEl('span', 'sigma-ledger-id', e.id),
        makeEl('span', 'sigma-ledger-badge', e.uiBadge),
      );

      const title = makeEl('h3', 'sigma-ledger-item-title', e.title);

      const comp = makeEl('div', 'sigma-ledger-comp');
      const paperBox = makeEl('div', 'sigma-ledger-side');
      paperBox.append(
        makeEl('span', 'sigma-ledger-side-lbl', 'Paper'),
        makeEl('span', 'sigma-ledger-side-txt', e.paperBehavior),
      );
      const hfBox = makeEl('div', 'sigma-ledger-side');
      hfBox.append(
        makeEl('span', 'sigma-ledger-side-lbl', 'Shipped HF'),
        makeEl('span', 'sigma-ledger-side-txt', e.hfBehavior),
      );
      comp.append(paperBox, hfBox);

      const foot = makeEl('div', 'sigma-ledger-foot');
      foot.append(
        makeEl('span', 'sigma-ledger-cite', `TeX: ${e.texCitation}`),
        makeEl('span', 'sigma-ledger-cite', `HF: ${e.hfCitation}`),
      );

      card.append(head, title, comp, foot);
      ledgerListEl.appendChild(card);
    }
  }

  // --------------------------------------------------------------------------
  // 4. TAB 2 — LAWFUL PROBES (CALM SLATE/TEAL — STRICTLY SEPARATED FROM FAULT LAB)
  // --------------------------------------------------------------------------
  const probesBanner = makeEl('div', 'sigma-lawful-banner');
  probesBanner.dataset.testid = 'sigma-lawful-probes-banner';
  probesBanner.append(
    makeEl('span', 'sigma-lawful-pill', LAWFUL_PROBE_BADGE),
    makeEl(
      'p',
      'sigma-lawful-sub',
      'Authentic hardware/FP arithmetic probes in calm slate/teal — strictly separated from crimson Fault Lab invariant breakers.',
    ),
  );

  const probeNav = makeEl('div', 'sigma-probe-nav');
  probeNav.setAttribute('role', 'group');
  probeNav.setAttribute('aria-label', 'Lawful numerical probes');
  const probeNavBtns = new Map<SigmaLawfulProbeId, HTMLButtonElement>();
  for (let i = 0; i < LAWFUL_PROBE_OPTIONS.length; i += 1) {
    const opt = LAWFUL_PROBE_OPTIONS[i]!;
    const btn = makeEl('button', 'sigma-probe-pill', opt.shortLabel);
    btn.type = 'button';
    btn.dataset.probeId = opt.id;
    btn.dataset.testid = `sigma-lawful-probe-btn-${opt.id}`;
    btn.title = sanitizeUiText(opt.title);
    btn.addEventListener('click', () => {
      if (destroyed) return;
      renderActiveLawfulProbe(opt.id, false);
      callbacks.onSelectLawfulProbe(opt.id);
    });
    probeNavBtns.set(opt.id, btn);
    probeNav.appendChild(btn);
  }

  const probeContentHost = makeEl('div', 'sigma-probe-content');
  probeContentHost.dataset.testid = 'sigma-lawful-probe-content';

  panelProbes.append(probesBanner, probeNav, probeContentHost);

  let renderedProbeId: SigmaLawfulProbeId | null = null;
  let renderedProbeScale: SigmaModelScale | null = null;

  function renderPrecisionStratigraphy(hostEl: HTMLElement): void {
    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-precision-stratigraphy';

    card.append(
      makeEl('h3', 'sigma-probe-title', '§7.1 Multi-Precision Stratigraphy Matrix'),
      makeEl(
        'p',
        'sigma-drawer-note',
        'Authoritative precision spec lives in Appendix C (arxiv.tex:1495), NOT §5.1 (ODE Sampler). Zero fabricated BF16 trajectory-divergence claims.',
      ),
    );

    // Prominent Bug E warning callout
    const bugEWarn = makeEl('div', 'sigma-drawer-warn-amber');
    bugEWarn.dataset.testid = 'sigma-probe-bug-e-warning';
    bugEWarn.append(
      makeEl('strong', undefined, 'HF Bug E & On-Disk 3 F32 + 3 BF16 Split (S21): '),
      makeEl(
        'span',
        undefined,
        'All 42/42 HF shards store only 3 aux tensors (E, increment_values, endpoint_values = 2,097,186 params) in F32 while storing A_z, A_c, A_t in BF16. Calling README .to(torch.bfloat16) downcasts those 3 F32 tensors before runtime .float() upcast.',
      ),
    );
    card.appendChild(bugEWarn);

    const tableWrap = makeEl('div', 'sigma-table-wrap');
    const table = makeEl('table', 'sigma-drawer-table');
    const thead = makeEl('thead');
    const headRow = makeEl('tr');
    for (const h of ['Operator Group', 'App. C MS-SUSReg', 'HF 42-Shard / modeling.py']) {
      headRow.appendChild(makeEl('th', undefined, h));
    }
    thead.appendChild(headRow);
    const tbody = makeEl('tbody');

    for (let i = 0; i < SIGMA_PRECISION_STRATIGRAPHY.length; i += 1) {
      const row = SIGMA_PRECISION_STRATIGRAPHY[i]!;
      const tr = makeEl('tr');
      tr.dataset.tag = row.tag;
      const tdOp = makeEl('td');
      tdOp.append(
        makeEl('div', 'sigma-td-strong', row.operatorGroup),
        makeEl('div', 'sigma-td-cite', row.citation),
      );
      const tdPaper = makeEl('td', undefined, `${row.paperMsSusReg} (unreg: ${row.paperUnregPreg})`);
      const tdHf = makeEl('td', undefined, row.hfSafetensorsAndModeling);
      tr.append(tdOp, tdPaper, tdHf);
      tbody.appendChild(tr);
    }

    table.append(thead, tbody);
    tableWrap.appendChild(table);
    card.appendChild(tableWrap);
    hostEl.appendChild(card);
  }

  function renderN1ToN11Cliffs(hostEl: HTMLElement): void {
    if (!cachedCliffs) {
      cachedCliffs = runN1ToN11CliffOscilloscope();
    }
    const res = cachedCliffs;

    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-n1-n11';

    const head = makeEl('div', 'sigma-drawer-card-head');
    head.append(
      makeEl('h3', 'sigma-probe-title', 'N1-N11 4-Category Numerical-Cliff Oscilloscope'),
    );
    const rerunBtn = makeEl('button', 'sigma-drawer-btn-sm', 'Re-run');
    rerunBtn.type = 'button';
    rerunBtn.addEventListener('click', () => {
      cachedCliffs = runN1ToN11CliffOscilloscope();
      renderActiveLawfulProbe('n1_n11_cliffs', true);
    });
    head.appendChild(rerunBtn);
    card.appendChild(head);

    // Category 1: Schedule Cancellation
    const cat1 = makeEl('div', 'sigma-cliff-section');
    cat1.append(
      makeEl('div', 'sigma-cliff-title', `1. ${res.cat1ScheduleCancellation.title}`),
      makeEl(
        'div',
        'sigma-cliff-metrics',
        `sigma_s at gamma=-17: naive FP32 = ${formatSciSafe(res.cat1ScheduleCancellation.sigmaAtMinus17.naiveFp32)} (collapsed: ${res.cat1ScheduleCancellation.sigmaAtMinus17.collapsedToZero ? 'YES' : 'NO'}) vs FP64 = ${formatSciSafe(res.cat1ScheduleCancellation.sigmaAtMinus17.exactFp64)} · kappa at dGamma=-1e-8: naive = ${formatSciSafe(res.cat1ScheduleCancellation.kappaAtMinus1e8.naiveFp32)} vs FP64 = ${formatSciSafe(res.cat1ScheduleCancellation.kappaAtMinus1e8.exactFp64)}`,
      ),
      buildCompactSparklineSvg(
        [
          {
            label: 'Exact FP64 sigma_s',
            stroke: '#0F766E',
            values: res.cat1ScheduleCancellation.sigmaSamples.map((s) => s.exactFp64),
          },
          {
            label: 'Naive FP32 sqrt(1-alpha^2)',
            stroke: '#C67D1E',
            values: res.cat1ScheduleCancellation.sigmaSamples.map((s) => s.naiveFp32),
          },
        ],
        340,
        56,
        true,
      ),
    );

    // Category 2: Non-Sterbenz FP32 Delta_var(gamma_1)
    const cat2 = makeEl('div', 'sigma-cliff-section');
    const c7843 = res.cat2NonSterbenzDeltaVar.cliff7843OrderB;
    const c7866 = res.cat2NonSterbenzDeltaVar.cliff7866OrderD;
    const c7971 = res.cat2NonSterbenzDeltaVar.cliff7971OrderC;
    cat2.append(
      makeEl('div', 'sigma-cliff-title', `2. ${res.cat2NonSterbenzDeltaVar.title}`),
      makeEl(
        'div',
        'sigma-cliff-metrics',
        `Order B @ 7.843: ${formatSciSafe(c7843.orderBFp32)} (<0) · Order D @ 7.866: ${formatSciSafe(c7866.orderDFp32)} (<0) · Order C @ 7.971: ${formatSciSafe(c7971.orderCFp32)} (=0) · FP64 >= 0 always: ${res.cat2NonSterbenzDeltaVar.fp64AlwaysNonNegative ? 'PASS' : 'FAIL'}`,
      ),
      buildCompactSparklineSvg(
        [
          {
            label: 'Exact FP64 Delta_var',
            stroke: '#0F766E',
            values: res.cat2NonSterbenzDeltaVar.samples.map((s) => s.exactFp64),
          },
          {
            label: 'Non-Sterbenz FP32 Order B',
            stroke: '#C24135',
            values: res.cat2NonSterbenzDeltaVar.samples.map((s) => s.orderBFp32),
          },
        ],
        340,
        56,
        true,
      ),
    );

    // Category 3: P_B=32 Bernstein vs De Casteljau
    const cat3 = makeEl('div', 'sigma-cliff-section');
    cat3.append(
      makeEl('div', 'sigma-cliff-title', `3. ${res.cat3BernsteinPowerBasis.title}`),
      makeEl(
        'div',
        'sigma-cliff-metrics',
        `C(32,16) = ${res.cat3BernsteinPowerBasis.binomialC32_16Exact.toLocaleString('en-US')} (> 2^24 FP32 int cap) · FP32 monomial min = ${formatSigmaFixed(res.cat3BernsteinPowerBasis.minMonomialFp32Val, 1)} · FP64 monomial max err = ${formatSciSafe(res.cat3BernsteinPowerBasis.maxMonomialFp64Err)} · FP64 De Casteljau max err = ${formatSciSafe(res.cat3BernsteinPowerBasis.maxDeCasteljauErr)}`,
      ),
    );

    // Category 4: p = 257 BF16 RoPE Snap
    const cat4 = makeEl('div', 'sigma-cliff-section');
    const p257 = res.cat4Bf16RopeSnap257.probeAt257;
    cat4.append(
      makeEl('div', 'sigma-cliff-title', `4. ${res.cat4Bf16RopeSnap257.title}`),
      makeEl(
        'div',
        'sigma-cliff-metrics',
        `bf16(${p257.position}) = ${formatSigmaFixed(p257.snappedPosition, 1)} · Phase jump = ${formatSigmaSigned(p257.deltaAngleRad, 4)} rad (${formatSigmaSigned(p257.deltaAngleDeg, 2)} deg) · Adjacent cos(1) = ${formatSigmaFixed(res.cat4Bf16RopeSnap257.exactAdjacentRelativeCos, 4)} -> snapped cos(0) = ${formatSigmaFixed(res.cat4Bf16RopeSnap257.snappedAdjacentRelativeCos, 4)}`,
      ),
    );

    card.append(cat1, cat2, cat3, cat4);
    hostEl.appendChild(card);
  }

  function renderA62TieFlip(hostEl: HTMLElement): void {
    if (!cachedA62Fixture) {
      cachedA62Fixture = buildA62FixtureParams();
    }
    if (!cachedA62Result) {
      cachedA62Result = runA62Bf16TieFlipProbe(cachedA62Fixture);
    }
    const res = cachedA62Result;

    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-a62';

    const head = makeEl('div', 'sigma-drawer-card-head');
    head.append(
      makeEl('h3', 'sigma-probe-title', 'A-62 2L GB200-TC BF16 Tie-Flip Probe'),
    );
    const runBtn = makeEl('button', 'sigma-drawer-btn-primary', 'Run Live Probe');
    runBtn.type = 'button';
    runBtn.dataset.testid = 'sigma-probe-a62-run';
    runBtn.addEventListener('click', () => {
      if (!cachedA62Fixture) {
        cachedA62Fixture = buildA62FixtureParams();
      }
      cachedA62Result = runA62Bf16TieFlipProbe(cachedA62Fixture);
      renderActiveLawfulProbe('a62_bf16_tie_flip', true);
    });
    head.appendChild(runBtn);

    const statusBar = makeEl('div', 'sigma-probe-status-bar');
    statusBar.dataset.status = res.deterministicFlip0To1 ? 'confirmed' : 'info';
    statusBar.append(
      makeEl(
        'span',
        'sigma-probe-status-badge',
        res.deterministicFlip0To1
          ? '0 <-> 1 TIE-FLIP CONFIRMED'
          : `ARGMAX: ${res.gemv.argmaxTokenId} vs ${res.gemm.argmaxTokenId}`,
      ),
      makeEl(
        'span',
        'sigma-probe-elapsed',
        `Elapsed: ${formatSigmaFixed(res.elapsedMs, 3)} ms · d=${res.hiddenSize}, d_ff=${res.intermediateSize}, +${res.offsetUlps}*2^-24 (<=35 ULP: ${res.within35UlpBound ? 'YES' : 'NO'})`,
      ),
    );

    const compareGrid = makeEl('div', 'sigma-compare-2col');

    const gemvBox = makeEl('div', 'sigma-compare-col');
    gemvBox.append(
      makeEl('div', 'sigma-compare-col-title', 'Width-1 Sequential GEMV'),
      makeEl('div', 'sigma-kv-line', `L0 acc FP32: ${formatSigmaFixed(res.gemv.layer0Coord0AccFp32, 7)}`),
      makeEl('div', 'sigma-kv-line', `L0 out BF16: ${formatSigmaFixed(res.gemv.layer0Coord0OutBf16, 7)}`),
      makeEl('div', 'sigma-kv-line', `logit[0]: ${formatSigmaFixed(res.gemv.logitV0, 4)} · logit[1]: ${formatSigmaFixed(res.gemv.logitV1, 4)}`),
      makeEl('div', 'sigma-kv-line sigma-kv-line--bold', `argmax = ${res.gemv.argmaxTokenId} (margin +${formatSigmaFixed(res.marginGemv, 4)})`),
    );

    const gemmBox = makeEl('div', 'sigma-compare-col');
    gemmBox.append(
      makeEl('div', 'sigma-compare-col-title', '4-Way Split-K Width-8 GEMM'),
      makeEl('div', 'sigma-kv-line', `L0 acc FP32: ${formatSigmaFixed(res.gemm.layer0Coord0AccFp32, 7)}`),
      makeEl('div', 'sigma-kv-line', `L0 out BF16: ${formatSigmaFixed(res.gemm.layer0Coord0OutBf16, 7)}`),
      makeEl('div', 'sigma-kv-line', `logit[0]: ${formatSigmaFixed(res.gemm.logitV0, 4)} · logit[1]: ${formatSigmaFixed(res.gemm.logitV1, 4)}`),
      makeEl('div', 'sigma-kv-line sigma-kv-line--bold', `argmax = ${res.gemm.argmaxTokenId} (margin +${formatSigmaFixed(res.marginGemm, 4)})`),
    );

    compareGrid.append(gemvBox, gemmBox);

    card.append(
      head,
      statusBar,
      compareGrid,
      makeEl('p', 'sigma-drawer-note', res.summary),
    );
    hostEl.appendChild(card);
  }

  function computeA64Probe(): SigmaA64URepairProbeResult {
    const configured = resolveConfiguredSession();
    const weights = configured
      ? configured.getActiveWeights()
      : lastState?.appState.modelScale === '8b'
        ? getDefaultCoResidentSigmaWeights().c2
        : getDefaultCoResidentSigmaWeights().c1;
    return runA64URepairProbe(weights.embedTokens, a64Mode, {
      vocabSize: weights.config.vocabSize,
      dim: weights.config.hiddenSize,
    });
  }

  function renderA64URepair(hostEl: HTMLElement): void {
    const configured = resolveConfiguredSession();
    const expectedDim = configured
      ? configured.getActiveWeights().config.hiddenSize
      : lastState?.appState.modelScale === '8b'
        ? 32
        : 24;
    if (
      !cachedA64Result ||
      cachedA64Result.mode !== a64Mode ||
      cachedA64Result.dim !== expectedDim
    ) {
      cachedA64Result = computeA64Probe();
    }
    const res = cachedA64Result;

    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-a64';

    const head = makeEl('div', 'sigma-drawer-card-head');
    head.append(makeEl('h3', 'sigma-probe-title', 'A-64 Dual 0.0 vs 1e-8 < 1e-6 U-Repair (C-5)'));
    card.appendChild(head);

    // Arithmetic (C-5 Default) vs Spherical mean toggle
    const toggleRow = makeEl('div', 'sigma-drawer-seg');
    const btnArith = makeEl('button', 'sigma-drawer-seg-btn', 'Arithmetic Mean (C-5 Default)');
    btnArith.type = 'button';
    btnArith.dataset.testid = 'sigma-probe-a64-arithmetic';
    btnArith.classList.toggle('is-active', a64Mode === 'arithmetic');
    btnArith.setAttribute('aria-pressed', a64Mode === 'arithmetic' ? 'true' : 'false');
    btnArith.addEventListener('click', () => {
      if (a64Mode === 'arithmetic') return;
      a64Mode = 'arithmetic';
      cachedA64Result = computeA64Probe();
      renderActiveLawfulProbe('a64_u_repair', true);
    });

    const btnSph = makeEl('button', 'sigma-drawer-seg-btn', 'Spherical Mean (Karcher)');
    btnSph.type = 'button';
    btnSph.dataset.testid = 'sigma-probe-a64-spherical';
    btnSph.classList.toggle('is-active', a64Mode === 'spherical');
    btnSph.setAttribute('aria-pressed', a64Mode === 'spherical' ? 'true' : 'false');
    btnSph.addEventListener('click', () => {
      if (a64Mode === 'spherical') return;
      a64Mode = 'spherical';
      cachedA64Result = computeA64Probe();
      renderActiveLawfulProbe('a64_u_repair', true);
    });
    toggleRow.append(btnArith, btnSph);
    card.appendChild(toggleRow);

    // Explicit refutation banner (strictly ZERO literal forbidden tokens!)
    const refuteBanner = makeEl('div', 'sigma-probe-refute-box');
    refuteBanner.dataset.testid = 'sigma-probe-a64-refutation';
    refuteBanner.append(
      makeEl(
        'strong',
        undefined,
        res.refutesFalseNanClaim
          ? 'FALSE 0/0 NON-FINITE CLAIM REFUTED: '
          : 'DUAL NORM CHECK: ',
      ),
      makeEl(
        'span',
        undefined,
        `Under m / (||m|| + 1e-8), exact 0.0 row -> norm ${formatSigmaFixed(res.zeroRowNorm, 6)} (finite: ${res.zeroRowFinite ? 'YES' : 'NO'}) and 1e-8 row -> norm ${formatSigmaFixed(res.epsRowNorm, 6)} (finite: ${res.epsRowFinite ? 'YES' : 'NO'}). Genuine issue is unit-sphere loss & 1e8x initial gradient transient on special AR rows IDs 10 & 11.`,
      ),
    );
    card.appendChild(refuteBanner);

    const grid = makeEl('div', 'sigma-kv-grid');
    const summaryItems: readonly [string, string][] = [
      ['Repair Mode', res.mode === 'arithmetic' ? 'Arithmetic (C-5)' : 'Spherical'],
      ['Healthy Rows', `${res.healthyRowCount} / ${res.vocabSize}`],
      ['Max Unit Err', formatSciSafe(res.maxRepairedUnitNormError)],
      ['Arith vs Sph', `${formatSigmaFixed((res.angleBetweenArithmeticAndSphericalRad * 180) / Math.PI, 2)} deg`],
    ];
    for (let i = 0; i < summaryItems.length; i += 1) {
      const [k, v] = summaryItems[i]!;
      const cell = makeEl('div', 'sigma-kv-cell');
      cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
      grid.appendChild(cell);
    }
    card.appendChild(grid);

    // Special rows table (ID 10 <|im_start|>, ID 11 <|im_end|>)
    const table = makeEl('table', 'sigma-drawer-table');
    const thead = makeEl('thead');
    const hr = makeEl('tr');
    for (const col of ['Token', 'Raw ||m||', 'Pre-Repair', 'Post-Repair', 'Grad Scale']) {
      hr.appendChild(makeEl('th', undefined, col));
    }
    thead.appendChild(hr);
    const tbody = makeEl('tbody');
    for (let i = 0; i < res.specialRowReports.length; i += 1) {
      const r = res.specialRowReports[i]!;
      const tr = makeEl('tr');
      tr.append(
        makeEl('td', 'sigma-td-strong', `#${r.tokenId} ${r.tokenText}`),
        makeEl('td', undefined, formatSciSafe(r.syntheticRawNorm)),
        makeEl('td', undefined, formatSigmaFixed(r.normalizedBeforeRepairNorm, 4)),
        makeEl('td', undefined, formatSigmaFixed(r.repairedNorm, 6)),
        makeEl(
          'td',
          undefined,
          `${formatSciSafe(r.gradScaleBeforeRepair)} -> ${formatSigmaFixed(r.gradScaleAfterRepair, 4)}`,
        ),
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    card.appendChild(table);
    card.appendChild(makeEl('p', 'sigma-drawer-note', res.summary));
    hostEl.appendChild(card);
  }

  function renderA10TiledV1920(hostEl: HTMLElement): void {
    if (!cachedA10Fixture) {
      cachedA10Fixture = buildA10LargeVocabFixture();
    }
    if (!cachedA10Result) {
      cachedA10Result = runA10LargeVocabDiagnostic(cachedA10Fixture);
    }
    const res = cachedA10Result;

    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-a10';

    const head = makeEl('div', 'sigma-drawer-card-head');
    head.append(makeEl('h3', 'sigma-probe-title', 'A-10 V = 1,920 (30 x 64) Online Tiling'));
    const runBtn = makeEl('button', 'sigma-drawer-btn-primary', 'Re-run Tiling');
    runBtn.type = 'button';
    runBtn.dataset.testid = 'sigma-probe-a10-run';
    runBtn.addEventListener('click', () => {
      if (!cachedA10Fixture) cachedA10Fixture = buildA10LargeVocabFixture();
      cachedA10Result = runA10LargeVocabDiagnostic(cachedA10Fixture);
      renderActiveLawfulProbe('a10_tiled_v1920', true);
    });
    head.appendChild(runBtn);

    const status = makeEl('div', 'sigma-probe-status-bar');
    status.dataset.status = res.passesUlpGate ? 'confirmed' : 'warn';
    status.append(
      makeEl(
        'span',
        'sigma-probe-status-badge',
        res.passesUlpGate
          ? `<= 1 ULP GATE PASS (${res.maxUlpErr} ULP)`
          : `ULP GATE DELTA (${res.maxUlpErr} ULP)`,
      ),
      makeEl(
        'span',
        'sigma-probe-elapsed',
        `Argmax Match: ${res.argmaxExactMatch ? 'EXACT' : 'DIFF'} · ${formatSigmaFixed(res.writebackReductionRatio, 1)}x writeback reduction`,
      ),
    );

    const grid = makeEl('div', 'sigma-kv-grid');
    const items: readonly [string, string][] = [
      ['Grid', `${res.tileCount} x ${res.tileSize} = ${res.vocabSize}`],
      ['Max Abs Err', formatSciSafe(res.maxAbsErr)],
      ['Max ULP Err', `${res.maxUlpErr} ULP`],
      ['Dense O(nV)', formatBytesAdaptive(res.denseWritebackBytes)],
      ['Tiled O(nd_e)', formatBytesAdaptive(res.tiledWritebackBytes)],
      ['Peak Scratch', formatBytesAdaptive(res.peakTileBufferBytes)],
      ['Dense Time', `${formatSigmaFixed(res.denseElapsedMs, 2)} ms`],
      ['Tiled Time', `${formatSigmaFixed(res.tiledElapsedMs, 2)} ms`],
    ];
    for (let i = 0; i < items.length; i += 1) {
      const [k, v] = items[i]!;
      const cell = makeEl('div', 'sigma-kv-cell');
      cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
      grid.appendChild(cell);
    }

    card.append(head, status, grid, makeEl('p', 'sigma-drawer-note', res.complexityNote));
    hostEl.appendChild(card);
  }

  function renderA17ZeroHalving(hostEl: HTMLElement): void {
    const contracts = buildSigmaA17RowContracts(a17BlockSize);
    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-a17';

    const head = makeEl('div', 'sigma-drawer-card-head');
    head.append(makeEl('h3', 'sigma-probe-title', 'A-17 Zero-Halving Contraction Truth Table'));
    const toggle = makeEl('div', 'sigma-drawer-seg');
    for (const bSize of [8, 32] as const) {
      const btn = makeEl('button', 'sigma-drawer-seg-btn', bSize === 8 ? "Mini L'=8" : "Prod L'=32");
      btn.type = 'button';
      btn.classList.toggle('is-active', a17BlockSize === bSize);
      btn.addEventListener('click', () => {
        if (a17BlockSize === bSize) return;
        a17BlockSize = bSize;
        renderActiveLawfulProbe('a17_zero_halving', true);
      });
      toggle.appendChild(btn);
    }
    head.appendChild(toggle);
    card.appendChild(head);

    card.appendChild(
      makeEl(
        'p',
        'sigma-drawer-note',
        "Under active unsteered self-conditioning (e_fb <- e_c), LCFG w/ SC still requires 2L' contraction rows (ZERO halving) and LT w/ SC doubles to 2L' vs. ST's 1L'.",
      ),
    );

    const table = makeEl('table', 'sigma-drawer-table');
    const thead = makeEl('thead');
    const hr = makeEl('tr');
    for (const col of ['Steering Regimen', 'No SC', 'With SC', 'Note']) {
      hr.appendChild(makeEl('th', undefined, col));
    }
    thead.appendChild(hr);
    const tbody = makeEl('tbody');

    for (let i = 0; i < contracts.length; i += 1) {
      const c = contracts[i]!;
      const tr = makeEl('tr');
      if (c.id === 'prenorm_lcfg' || c.id === 'prenorm_lt') {
        tr.classList.add('is-highlight-row');
      }
      tr.append(
        makeEl('td', 'sigma-td-strong', c.label),
        makeEl('td', undefined, `${c.rowsWithoutScMultiplier}L' (${c.rowsWithoutSc})`),
        makeEl('td', 'sigma-td-strong', `${c.rowsWithScMultiplier}L' (${c.rowsWithSc})`),
        makeEl('td', undefined, `${c.composabilityNote} [${c.citation}]`),
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    card.appendChild(table);
    hostEl.appendChild(card);
  }

  function runA68Current(): SigmaA68PackingProbeResult {
    return runA68PackingProbe({
      de: a68De,
      vocabCount: 64,
      regKind: a68Reg,
      steps: 12,
      lr: 0.15,
      seed: 0x0a680001,
    });
  }

  function renderA68Packing(hostEl: HTMLElement): void {
    if (!cachedA68Result || cachedA68Result.de !== a68De || cachedA68Result.regKind !== a68Reg) {
      cachedA68Result = runA68Current();
    }
    const res = cachedA68Result;
    const lastStep = res.history[res.history.length - 1]!;

    const card = makeEl('div', 'sigma-drawer-card sigma-probe-card');
    card.dataset.testid = 'sigma-probe-a68';

    card.appendChild(makeEl('h3', 'sigma-probe-title', 'A-68 Packing: single-frequency surrogate per scale (1/√β), not paper quadrature'));

    // Controls: d_e in {4, 8, 16} + Reg in {zero_reg, susreg, ms_susreg}
    const ctrlRow = makeEl('div', 'sigma-a68-controls');
    const deSeg = makeEl('div', 'sigma-drawer-seg');
    for (const dVal of [4, 8, 16] as const) {
      const btn = makeEl('button', 'sigma-drawer-seg-btn', `d_e=${dVal}`);
      btn.type = 'button';
      btn.dataset.testid = `sigma-probe-a68-de-${dVal}`;
      btn.classList.toggle('is-active', a68De === dVal);
      btn.addEventListener('click', () => {
        if (a68De === dVal) return;
        a68De = dVal;
        cachedA68Result = runA68Current();
        renderActiveLawfulProbe('a68_sphere_packing', true);
      });
      deSeg.appendChild(btn);
    }

    const regSeg = makeEl('div', 'sigma-drawer-seg');
    const regChoices: readonly { readonly id: SigmaA68RegKind; readonly label: string }[] = [
      { id: 'zero_reg', label: 'Zero-Reg' },
      { id: 'susreg', label: 'SUSReg' },
      { id: 'ms_susreg', label: 'MS-SUSReg' },
    ];
    for (let i = 0; i < regChoices.length; i += 1) {
      const r = regChoices[i]!;
      const btn = makeEl('button', 'sigma-drawer-seg-btn', r.label);
      btn.type = 'button';
      btn.dataset.testid = `sigma-probe-a68-reg-${r.id}`;
      btn.classList.toggle('is-active', a68Reg === r.id);
      btn.addEventListener('click', () => {
        if (a68Reg === r.id) return;
        a68Reg = r.id;
        cachedA68Result = runA68Current();
        renderActiveLawfulProbe('a68_sphere_packing', true);
      });
      regSeg.appendChild(btn);
    }
    ctrlRow.append(deSeg, regSeg);
    card.appendChild(ctrlRow);

    const grid = makeEl('div', 'sigma-kv-grid');
    const items: readonly [string, string][] = [
      ['Eff. Rank', `${formatSigmaFixed(res.finalEffectiveRank, 2)} / ${res.de}`],
      ['Min Chord Dist', formatSigmaFixed(res.finalMinPairwiseDist, 4)],
      ['Mean Cosine', formatSigmaSigned(res.finalMeanPairwiseCosine, 4)],
      ['Max Unit Err', formatSciSafe(res.maxUnitNormErrorAcrossRun)],
      ['Tangent Orth', formatSciSafe(lastStep.maxTangentOrthogonalityError)],
      ['Anchors / Steps', `V=${res.vocabCount} · ${res.steps} steps`],
    ];
    for (let i = 0; i < items.length; i += 1) {
      const [k, v] = items[i]!;
      const cell = makeEl('div', 'sigma-kv-cell');
      cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
      grid.appendChild(cell);
    }
    card.appendChild(grid);

    card.appendChild(
      buildCompactSparklineSvg(
        [
          {
            label: 'Effective Rank',
            stroke: '#0F766E',
            values: res.history.map((h) => h.effectiveRank / res.de),
          },
          {
            label: 'Min Pairwise Distance',
            stroke: '#2B5B84',
            values: res.history.map((h) => h.minPairwiseDist / 2.0),
          },
        ],
        340,
        58,
        false,
      ),
    );

    card.appendChild(
      makeEl(
        'p',
        'sigma-drawer-note',
        'Tangent-projected gradient descent on S^(d_e-1) with mandatory unit-sphere retraction after every step (| ||e_v||_2 - 1 | <= 1e-6).',
      ),
    );
    hostEl.appendChild(card);
  }

  function renderActiveLawfulProbe(probeId: SigmaLawfulProbeId, force = false): void {
    for (const [pid, btn] of probeNavBtns.entries()) {
      const active = pid === probeId;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    const configured = resolveConfiguredSession();
    const activeScale: SigmaModelScale = configured
      ? configured.getActiveBranch().modelScale
      : lastState?.appState.modelScale ?? '3b';
    if (!force && renderedProbeId === probeId && renderedProbeScale === activeScale) return;
    renderedProbeId = probeId;
    renderedProbeScale = activeScale;
    probeContentHost.innerHTML = '';

    switch (probeId) {
      case 'precision_stratigraphy':
        renderPrecisionStratigraphy(probeContentHost);
        break;
      case 'n1_n11_cliffs':
        renderN1ToN11Cliffs(probeContentHost);
        break;
      case 'a62_bf16_tie_flip':
        renderA62TieFlip(probeContentHost);
        break;
      case 'a64_u_repair':
        renderA64URepair(probeContentHost);
        break;
      case 'a10_tiled_v1920':
        renderA10TiledV1920(probeContentHost);
        break;
      case 'a17_zero_halving':
        renderA17ZeroHalving(probeContentHost);
        break;
      case 'a68_sphere_packing':
        renderA68Packing(probeContentHost);
        break;
    }
  }

  // --------------------------------------------------------------------------
  // 5. TAB 3 — CRIMSON FAULT LAB (6 ICONIC BREAKERS + ORACLE + 6-WAY INVARIANTS)
  // --------------------------------------------------------------------------
  const faultBanner = makeEl('div', 'sigma-fault-banner');
  faultBanner.dataset.testid = 'sigma-fault-lab-banner';
  faultBanner.append(
    makeEl('span', 'sigma-fault-banner-pill', 'CRIMSON FAULT LAB · ISOLATED CLONES ONLY'),
    makeEl(
      'p',
      'sigma-fault-banner-sub',
      'Every breaker executes on an isolated cloned fault branch alongside a Healthy Oracle. Your live Healthy session branch stays 100% unmutated.',
    ),
  );

  // Live 6-Invariant Wire-Audit Strip (`assertSpecInvariants()`)
  const invariantStripCard = makeEl('div', 'sigma-drawer-card sigma-invariant-card');
  invariantStripCard.dataset.testid = 'sigma-invariant-audit-strip';
  const invariantHead = makeEl('div', 'sigma-drawer-card-head');
  const invariantTitle = makeEl('h3', 'sigma-probe-title', 'assertSpecInvariants() 6-Way Wire Audit');
  const invariantBadge = makeEl('span', 'sigma-invariant-summary-badge', '6 / 6 PASS');
  invariantBadge.dataset.testid = 'sigma-invariant-summary-badge';
  invariantHead.append(invariantTitle, invariantBadge);
  const invariantRowsEl = makeEl('div', 'sigma-invariant-rows');
  invariantStripCard.append(invariantHead, invariantRowsEl);

  // Active Oracle vs Fault Comparison Result Panel
  const faultCompPanel = makeEl('div', 'sigma-drawer-card sigma-fault-comp-panel');
  faultCompPanel.dataset.testid = 'sigma-fault-comparison-panel';
  faultCompPanel.hidden = true;

  // All 6 Iconic Boundary Fault Breakers Catalog
  const faultListEl = makeEl('div', 'sigma-fault-list');
  faultListEl.dataset.testid = 'sigma-fault-breaker-list';
  const faultRunBtns = new Map<SigmaFaultBreakerId, HTMLButtonElement>();
  const faultCards = new Map<SigmaFaultBreakerId, HTMLElement>();

  for (let i = 0; i < SIGMA_FAULT_BREAKER_LIST.length; i += 1) {
    const spec = SIGMA_FAULT_BREAKER_LIST[i]!;
    const card = makeEl('article', 'sigma-fault-card');
    card.dataset.faultId = spec.id;

    const topRow = makeEl('div', 'sigma-fault-card-head');
    topRow.append(
      makeEl('span', 'sigma-fault-ordinal', `#${spec.ordinal}`),
      makeEl('span', 'sigma-fault-warn-badge', spec.warningBadge),
    );
    const title = makeEl('h4', 'sigma-fault-card-title', spec.title);
    const broken = makeEl('p', 'sigma-fault-desc', `Fault: ${spec.brokenMechanism}`);
    const healthy = makeEl('p', 'sigma-fault-oracle-desc', `Healthy Oracle: ${spec.healthyOracleMechanism}`);

    const foot = makeEl('div', 'sigma-fault-card-foot');
    foot.appendChild(makeEl('span', 'sigma-td-cite', spec.auditCitation));

    const runBtn = makeEl('button', 'sigma-fault-run-btn', 'Run Fault vs Oracle');
    runBtn.type = 'button';
    runBtn.dataset.faultId = spec.id;
    runBtn.dataset.testid = `sigma-fault-run-${spec.id}`;
    runBtn.addEventListener('click', () => {
      if (destroyed || lastState?.appState.tourActive || lastState?.appState.modeDRunning) return;
      const sess = resolveSession();
      localFaultSource = sess.getActiveBranch();
      localFaultRevision = sess.getActiveBranch().revision;
      localFaultComparison = sess.runFaultBreakerComparison(spec.id);
      renderFaultComparison(localFaultComparison);
      renderInvariantStrip(localFaultComparison.invariantReport, 'Fault Clone');
      callbacks.onRunFaultBreaker(spec.id, localFaultComparison);
    });
    foot.appendChild(runBtn);

    card.append(topRow, title, broken, healthy, foot);
    faultRunBtns.set(spec.id, runBtn);
    faultCards.set(spec.id, card);
    faultListEl.appendChild(card);
  }

  panelFaultLab.append(faultBanner, invariantStripCard, faultCompPanel, faultListEl);

  function renderInvariantStrip(
    report: SigmaInvariantAuditReport | null,
    scopeLabel = 'Healthy Branch',
  ): void {
    invariantRowsEl.innerHTML = '';
    if (!report) {
      invariantBadge.textContent = 'PENDING AUDIT';
      invariantBadge.dataset.status = 'pending';
      invariantRowsEl.appendChild(
        makeEl('div', 'sigma-drawer-note', 'Step the session or run a Fault Lab breaker to populate the 6-way wire audit.'),
      );
      return;
    }

    invariantBadge.textContent = sanitizeUiText(
      `${scopeLabel}: ${report.passCount}/${report.totalCount} ${report.allPassed ? 'PASS' : 'VIOLATED'}`,
    );
    invariantBadge.dataset.status = report.allPassed ? 'pass' : 'fail';

    for (let i = 0; i < report.checks.length; i += 1) {
      const chk = report.checks[i]!;
      const row = makeEl('div', 'sigma-invariant-row');
      row.dataset.passed = chk.passed ? 'true' : 'false';
      row.dataset.invariantId = chk.id;
      const top = makeEl('div', 'sigma-invariant-row-top');
      top.append(
        makeEl('span', 'sigma-inv-pill', chk.passed ? 'PASS' : 'FAIL'),
        makeEl('span', 'sigma-inv-label', chk.label),
        makeEl(
          'span',
          'sigma-inv-val',
          `${formatSciSafe(chk.measuredValue)} <= ${formatSciSafe(chk.threshold)}`,
        ),
      );
      row.append(top, makeEl('div', 'sigma-inv-summary', chk.summary));
      invariantRowsEl.appendChild(row);
    }
  }

  function renderFaultComparison(comp: SigmaFaultComparisonResult | null): void {
    for (const [fid, card] of faultCards.entries()) {
      card.classList.toggle('is-active', comp !== null && comp.faultId === fid);
    }

    if (!comp) {
      faultCompPanel.hidden = true;
      faultCompPanel.innerHTML = '';
      return;
    }

    faultCompPanel.hidden = false;
    faultCompPanel.innerHTML = '';

    const head = makeEl('div', 'sigma-drawer-card-head');
    head.append(
      makeEl('h3', 'sigma-fault-comp-title', `Active Comparison: #${comp.breaker.ordinal} ${comp.breaker.title}`),
    );
    const clearBtn = makeEl('button', 'sigma-drawer-btn-sm', 'Clear');
    clearBtn.type = 'button';
    clearBtn.dataset.testid = 'sigma-fault-clear';
    clearBtn.addEventListener('click', () => {
      if (destroyed) return;
      localFaultComparison = null;
      renderFaultComparison(null);
      renderInvariantStrip(lastState?.lastInvariantReport ?? null, 'Healthy Branch');
      callbacks.onClearFaultComparison();
    });
    head.appendChild(clearBtn);

    const sourceBranch = resolveSession().getBranch(comp.sourceBranchId) ?? comp.oracleBranch;
    const scaleLabel = comp.oracleBranch.modelScale.toUpperCase();
    const modeLabel = comp.oracleBranch.mode === 'A_prime' ? "A'" : comp.oracleBranch.mode;
    const branchLabel = sourceBranch.label || comp.sourceBranchId;

    const sealRow = makeEl('div', 'sigma-fault-seal-row');
    sealRow.append(
      makeEl(
        'span',
        'sigma-fault-delta-chip',
        `Delta Magnitude: ${formatSciSafe(comp.deltaMagnitude)}`,
      ),
      makeEl(
        'span',
        'sigma-fault-violated-chip',
        `Violated: ${comp.violatedInvariants.length > 0 ? comp.violatedInvariants.join(', ') : 'none'}`,
      ),
      makeEl(
        'span',
        'sigma-fault-safe-chip',
        `Source: ${scaleLabel} · ${branchLabel} · Mode ${modeLabel} · KV ${comp.oracleSnapshot.kvMaterializedLen}`,
      ),
      makeEl(
        'span',
        'sigma-fault-safe-chip',
        comp.sourceBranchUnmutated ? 'Source Branch Unmutated' : 'Isolated Clone',
      ),
    );

    const sideGrid = makeEl('div', 'sigma-compare-2col');

    const oracleCol = makeEl('div', 'sigma-compare-col sigma-compare-col--oracle');
    oracleCol.append(
      makeEl('div', 'sigma-compare-col-title', `Healthy Oracle (${comp.oracleInvariantReport.passCount}/6 PASS)`),
      makeEl(
        'div',
        'sigma-kv-line',
        `KV: ${comp.oracleSnapshot.kvMaterializedLen} · Committed: ${comp.oracleSnapshot.committedLen} · Pairs: ${comp.oracleSnapshot.pairCount}`,
      ),
      makeEl('p', 'sigma-drawer-note', comp.oracleSnapshot.summary),
    );

    const faultCol = makeEl('div', 'sigma-compare-col sigma-compare-col--fault');
    faultCol.append(
      makeEl('div', 'sigma-compare-col-title', `Fault Clone (${comp.invariantReport.passCount}/6 PASS)`),
      makeEl(
        'div',
        'sigma-kv-line',
        `KV: ${comp.faultSnapshot.kvMaterializedLen} · Committed: ${comp.faultSnapshot.committedLen} · Pairs: ${comp.faultSnapshot.pairCount}`,
      ),
      makeEl('p', 'sigma-drawer-note', comp.faultSnapshot.summary),
    );

    sideGrid.append(oracleCol, faultCol);

    // Side-by-side metric delta table
    const metricKeys = Array.from(
      new Set([
        ...Object.keys(comp.oracleSnapshot.metrics),
        ...Object.keys(comp.faultSnapshot.metrics),
      ]),
    );
    const table = makeEl('table', 'sigma-drawer-table');
    const thead = makeEl('thead');
    const hr = makeEl('tr');
    for (const c of ['Metric', 'Healthy Oracle', 'Fault Clone', 'Delta']) {
      hr.appendChild(makeEl('th', undefined, c));
    }
    thead.appendChild(hr);
    const tbody = makeEl('tbody');
    for (let i = 0; i < metricKeys.length; i += 1) {
      const k = metricKeys[i]!;
      const ov = comp.oracleSnapshot.metrics[k];
      const fv = comp.faultSnapshot.metrics[k];
      const delta =
        ov !== undefined && fv !== undefined && Number.isFinite(ov) && Number.isFinite(fv)
          ? fv - ov
          : null;
      const tr = makeEl('tr');
      tr.append(
        makeEl('td', 'sigma-td-strong', k),
        makeEl('td', undefined, ov !== undefined ? formatSciSafe(ov) : 'n/a'),
        makeEl('td', undefined, fv !== undefined ? formatSciSafe(fv) : 'n/a'),
        makeEl('td', 'sigma-td-strong', delta !== null ? formatSigmaSigned(delta, 4) : 'n/a'),
      );
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);

    faultCompPanel.append(head, sealRow, sideGrid, table);
  }

  // --------------------------------------------------------------------------
  // 6. TAB 4 — TRAINING CARDS (PERMANENTLY BADGED `READ-ONLY · NO GRADIENTS`)
  // --------------------------------------------------------------------------
  const trainingBanner = makeEl('div', 'sigma-readonly-banner');
  trainingBanner.dataset.testid = 'sigma-training-readonly-banner';
  trainingBanner.append(
    makeEl('span', 'sigma-readonly-pill', READ_ONLY_TRAINING_BADGE),
    makeEl(
      'p',
      'sigma-readonly-sub',
      'Strictly read-only architectural specifications from arxiv.tex. Zero gradients, zero optimizer state, zero training loops.',
    ),
  );

  // Card 1: A-69 5-Stage Training Freeze & Mode B AR Preservation Matrix
  const a69Card = makeEl('div', 'sigma-drawer-card sigma-a69-card');
  a69Card.dataset.testid = 'sigma-training-a69-matrix';

  const a69Head = makeEl('div', 'sigma-drawer-card-head');
  a69Head.append(
    makeEl('h3', 'sigma-probe-title', 'A-69 5-Stage Training Freeze & Mode B AR Lock'),
    makeEl('span', 'sigma-readonly-mini-badge', READ_ONLY_TRAINING_BADGE),
  );

  const a69LockCallout = makeEl('div', 'sigma-a69-lock-callout');
  a69LockCallout.dataset.testid = 'sigma-a69-ar-lock-callout';
  a69LockCallout.append(
    makeEl('strong', undefined, 'HARD FACTUAL LOCK — DRAFT-MODIFIER ONLY: '),
    makeEl('span', undefined, SIGMA_A69_TRAINING_FREEZE_MATRIX.hardFactualLockSummary),
  );

  const a69List = makeEl('div', 'sigma-a69-stage-list');
  for (let i = 0; i < SIGMA_A69_TRAINING_FREEZE_MATRIX.stages.length; i += 1) {
    const st = SIGMA_A69_TRAINING_FREEZE_MATRIX.stages[i]!;
    const item = makeEl('article', 'sigma-a69-stage');
    item.dataset.stageId = st.id;
    item.dataset.preservesAr = st.preservesExactModeBAr ? 'true' : 'false';

    const stHead = makeEl('div', 'sigma-a69-stage-head');
    stHead.append(
      makeEl('span', 'sigma-a69-stage-num', `Stage ${st.stageIndex} · ${st.stageName}`),
      makeEl(
        'span',
        st.preservesExactModeBAr ? 'sigma-ar-lock-badge is-exact' : 'sigma-ar-lock-badge is-not-exact',
        st.preservesExactModeBAr ? 'EXACT MODE B AR LOCK' : 'AR NOT EXACT',
      ),
    );
    const obj = makeEl('p', 'sigma-drawer-note', st.objectiveSummary);
    const trLine = makeEl('div', 'sigma-a69-param-line', `Trainable: ${st.trainableParams.join('; ')}`);
    const frLine = makeEl('div', 'sigma-a69-param-line', `Frozen: ${st.frozenParams.join('; ')}`);
    const verd = makeEl('div', 'sigma-a69-verdict', `${st.arPreservationVerdict} (${st.empiricalEvidenceNote})`);
    const cite = makeEl('div', 'sigma-td-cite', st.citation);

    item.append(stHead, obj, trLine, frLine, verd, cite);
    a69List.appendChild(item);
  }
  a69Card.append(a69Head, a69LockCallout, a69List);

  // Card 2: A-71 Acceptance-Supervision Spotlight (Interactive Read-Only Slider Built ONCE)
  const a71Card = makeEl('div', 'sigma-drawer-card sigma-a71-card');
  a71Card.dataset.testid = 'sigma-training-a71-spotlight';

  const a71Head = makeEl('div', 'sigma-drawer-card-head');
  a71Head.append(
    makeEl('h3', 'sigma-probe-title', SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.title),
    makeEl('span', 'sigma-readonly-mini-badge', READ_ONLY_TRAINING_BADGE),
  );

  const a71ParamsGrid = makeEl('div', 'sigma-kv-grid');
  const a71Meta: readonly [string, string][] = [
    ['Window', SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.supervisionWindowFormula],
    ['tau_LK', String(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.tauLK)],
    ['Per distribution', `top-${SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.topKPerDistribution}`],
    ['TV exponent scale', formatSigmaFixed(SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.tvStopGradientScale, 1)],
    ['Retention KL', `${SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlTotalTokens} tok (${SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlContextTokens} ctx + ${SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlDraftTokens} draft)`],
    ['Citation', SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.citation],
  ];
  for (let i = 0; i < a71Meta.length; i += 1) {
    const [k, v] = a71Meta[i]!;
    const cell = makeEl('div', 'sigma-kv-cell');
    cell.append(makeEl('span', 'sigma-kv-k', k), makeEl('span', 'sigma-kv-v', v));
    a71ParamsGrid.appendChild(cell);
  }

  // Persistent A-71 accepted-count slider (NEVER destroyed mid-drag!)
  const a71SliderWrap = makeEl('div', 'sigma-a71-slider-row');
  const a71SliderLbl = makeEl('label', 'sigma-a71-slider-lbl', 'Accepted drafts a = 4 -> Supervise [1..5]');
  a71SliderLbl.htmlFor = 'sigma-a71-a-slider';
  const a71Slider = makeEl('input', 'sigma-dock-slider sigma-a71-slider');
  a71Slider.id = 'sigma-a71-a-slider';
  a71Slider.type = 'range';
  a71Slider.min = '0';
  a71Slider.max = '32';
  a71Slider.step = '1';
  a71Slider.value = String(a71AcceptedCount);
  a71Slider.dataset.testid = 'sigma-a71-accepted-slider';
  a71Slider.setAttribute('aria-label', 'Read-only accepted draft count a for A-71 supervision window');
  a71SliderWrap.append(a71SliderLbl, a71Slider);

  // Pre-allocated 32-slot visual supervision strip (updated in-place!)
  const a71Strip = makeEl('div', 'sigma-a71-slot-strip');
  a71Strip.dataset.testid = 'sigma-a71-slot-strip';
  const a71SlotEls: HTMLSpanElement[] = [];
  for (let j = 1; j <= 32; j += 1) {
    const cell = makeEl('span', 'sigma-a71-slot-cell', String(j));
    cell.dataset.slot = String(j);
    a71SlotEls.push(cell);
    a71Strip.appendChild(cell);
  }

  const a71Legend = makeEl(
    'div',
    'sigma-a71-legend',
    'Teal = Accepted [1..a] · Ochre = First Mismatch (a+1) · Slate = Unsupervised Tail',
  );
  const a71Formulas = makeEl('div', 'sigma-a71-formulas');
  a71Formulas.append(
    makeEl('code', 'sigma-formula-code', SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.lkHybridLossFormula),
    makeEl('code', 'sigma-formula-code', SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.retentionKlFormula),
  );

  a71Card.append(
    a71Head,
    a71ParamsGrid,
    a71SliderWrap,
    a71Strip,
    a71Legend,
    a71Formulas,
    makeEl('p', 'sigma-drawer-note', SIGMA_A71_ACCEPTANCE_SUPERVISION_CARD.scopeNote),
  );

  panelTraining.append(trainingBanner, a69Card, a71Card);

  function renderA71StripInPlace(aCount: number): void {
    const evalWin = evaluateA71SupervisionWindow(aCount, 32);
    a71SliderLbl.textContent = sanitizeUiText(
      `Accepted drafts a = ${evalWin.acceptedCount} -> Supervise [1..${evalWin.supervisedCount}] of L'=32`,
    );
    if (!isDraggingA71 && a71Slider.value !== String(evalWin.acceptedCount)) {
      a71Slider.value = String(evalWin.acceptedCount);
    }
    for (let idx = 0; idx < a71SlotEls.length; idx += 1) {
      const slotOneBased = idx + 1;
      const cell = a71SlotEls[idx]!;
      let role: 'accepted' | 'first_reject' | 'masked_tail';
      if (slotOneBased <= evalWin.acceptedCount) {
        role = 'accepted';
      } else if (slotOneBased === evalWin.supervisedCount) {
        role = 'first_reject';
      } else {
        role = 'masked_tail';
      }
      cell.dataset.role = role;
    }
  }
  renderA71StripInPlace(a71AcceptedCount);

  const onA71PointerDown = (): void => {
    isDraggingA71 = true;
  };
  const onA71PointerUp = (): void => {
    isDraggingA71 = false;
  };
  const onA71Input = (): void => {
    const parsed = Number.parseInt(a71Slider.value, 10);
    if (Number.isFinite(parsed)) {
      a71AcceptedCount = Math.max(0, Math.min(32, parsed));
      renderA71StripInPlace(a71AcceptedCount);
    }
  };
  const onA71Change = (): void => {
    isDraggingA71 = false;
    onA71Input();
  };
  const onA71Blur = (): void => {
    isDraggingA71 = false;
  };
  a71Slider.addEventListener('pointerdown', onA71PointerDown);
  a71Slider.addEventListener('input', onA71Input);
  a71Slider.addEventListener('change', onA71Change);
  a71Slider.addEventListener('blur', onA71Blur);

  // --------------------------------------------------------------------------
  // 7. TAB SELECTION, `SIGMA6` POLISH PLUGIN LIFECYCLE & A11Y KEYBOARD SUPPORT
  // --------------------------------------------------------------------------
  function syncPolishTabAvailability(state: SigmaResearchDrawerStateEx | null): boolean {
    const unlocked = Boolean(state?.polishUnlocked === true);
    const polishBtn = tabButtonById.get('polish');
    if (polishBtn) {
      polishBtn.hidden = !unlocked;
      polishBtn.disabled = !unlocked;
    }
    return unlocked;
  }

  function buildPolishContext(
    state: SigmaResearchDrawerStateEx,
  ): SigmaDrawerPolishContext & { readonly macroShowXRayTint?: boolean } {
    return {
      state: state.appState,
      coord: state.coord,
      activeScene: state.activeScene ?? options?.getActiveScene?.() ?? null,
      onToggleXRayPrecisionTint: callbacks.onToggleXRayPrecisionTint,
      ...(state.macroShowXRayTint !== undefined
        ? { macroShowXRayTint: state.macroShowXRayTint }
        : {}),
    };
  }

  function syncTourLockedDrawerControls(state: SigmaResearchDrawerStateEx): void {
    const tourActive = state.appState.tourActive;
    btnPolicyPaper.disabled = tourActive;
    btnPolicyHf.disabled = dec.disabled = tourActive;
    const disableFaultRuns = state.appState.modeDRunning || tourActive;
    for (const btn of faultRunBtns.values()) {
      btn.disabled = disableFaultRuns;
    }
  }

  function syncActiveTabUI(requestedTab: SigmaDrawerTabId, state: SigmaResearchDrawerStateEx): void {
    const polishAvailable = syncPolishTabAvailability(state);
    const effectiveTab: SigmaDrawerTabId =
      requestedTab === 'polish' && !polishAvailable ? 'ledger' : requestedTab;

    const desc = tabDescriptorById.get(effectiveTab) ?? SIGMA_DRAWER_TABS[0]!;
    root.dataset.zone = desc.zone;
    root.dataset.activeTab = effectiveTab;
    const badgeLabel =
      effectiveTab === 'polish' && polishAvailable ? 'TIER-2 POLISH · C-7 UNLOCKED' : desc.badge;
    zoneBadgeEl.textContent = sanitizeUiText(badgeLabel);
    zoneBadgeEl.dataset.zone = desc.zone;

    const activeIdx = SIGMA_DRAWER_TABS.findIndex((t) => t.id === effectiveTab);
    syncRovingTabindex(tabButtons, activeIdx >= 0 ? activeIdx : 0);
    for (let i = 0; i < tabButtons.length; i += 1) {
      const btn = tabButtons[i]!;
      btn.classList.toggle('is-active', btn.dataset.tabId === effectiveTab);
    }

    panelLedger.hidden = effectiveTab !== 'ledger';
    panelProbes.hidden = effectiveTab !== 'lawful_probes';
    panelFaultLab.hidden = effectiveTab !== 'fault_lab';
    panelTraining.hidden = effectiveTab !== 'training_cards';
    panelPolish.hidden = effectiveTab !== 'polish';

    if (effectiveTab === 'ledger') {
      renderPolicyCard(state.appState.policy, state.appState.tourActive);
      renderSchedulePresetCard();
      renderLedgerList(state.ledgerGroupFilter);
    } else if (effectiveTab === 'lawful_probes') {
      renderActiveLawfulProbe(state.activeLawfulProbe, false);
    } else if (effectiveTab === 'fault_lab') {
      const tourActive = state.appState.tourActive;
      const disableFaultRuns = state.appState.modeDRunning || tourActive;
      for (const btn of faultRunBtns.values()) {
        btn.disabled = disableFaultRuns;
      }
      const source = resolveSession().getActiveBranch();
      if (localFaultSource !== source || localFaultRevision !== source.revision) {
        localFaultComparison = null;
        localFaultSource = source;
        localFaultRevision = source.revision;
      }
      // Never silently rerun Fault Lab when context changes; only display an explicitly
      // supplied comparison or a local comparison captured on this exact branch + revision.
      const comp = tourActive
        ? null
        : state.activeFaultComparison !== undefined
          ? state.activeFaultComparison
          : state.activeFaultId !== null && localFaultComparison?.faultId === state.activeFaultId
            ? localFaultComparison
            : null;
      renderFaultComparison(comp);
      if (comp) {
        renderInvariantStrip(comp.invariantReport, 'Fault Clone');
      } else {
        const configuredSession = resolveConfiguredSession();
        const liveReport =
          state.lastInvariantReport ??
          (configuredSession
            ? tourActive
              ? assertSpecInvariants(
                  configuredSession.getActiveBranch(),
                  configuredSession.getActiveWeights(),
                )
              : configuredSession.auditBranchInvariants()
            : null);
        renderInvariantStrip(
          liveReport,
          tourActive ? 'Tour Branch (Read-Only)' : 'Healthy Branch',
        );
      }
    } else if (effectiveTab === 'polish' && polishAvailable) {
      const ctx = buildPolishContext(state);
      if (polishPlugin) {
        if (builtinPolishHandle) {
          builtinPolishHandle.destroy();
          builtinPolishHandle = null;
        }
        if (!polishMounted) {
          panelPolish.innerHTML = '';
          polishPlugin.mount(panelPolish, ctx);
          polishMounted = true;
        } else {
          polishPlugin.update(ctx);
        }
      } else {
        const polishCallbacks = {
          onToggleXRayPrecisionTint: callbacks.onToggleXRayPrecisionTint,
          ...(state.macroShowXRayTint !== undefined
            ? { xrayEnabled: state.macroShowXRayTint }
            : {}),
        };
        if (!builtinPolishHandle) {
          builtinPolishHandle = renderTier2DrawerPolish(panelPolish, ctx, polishCallbacks);
        } else {
          builtinPolishHandle.update(ctx, polishCallbacks);
        }
      }
    }
  }

  // Tablist click & roving keyboard navigation (`src/shared/a11y.ts`)
  const tabClickRemovers: Array<() => void> = [];
  for (let i = 0; i < tabButtons.length; i += 1) {
    const btn = tabButtons[i]!;
    const tabId = btn.dataset.tabId as SigmaDrawerTabId;
    const onClick = (): void => {
      if (destroyed || btn.disabled) return;
      callbacks.onSelectTab(tabId);
    };
    btn.addEventListener('click', onClick);
    tabClickRemovers.push(() => btn.removeEventListener('click', onClick));
  }

  const onTablistKeydown = (ev: KeyboardEvent): void => {
    if (destroyed) return;
    handleTablistKeydown(tabButtons, ev, (tab) => {
      const tabId = tab.dataset.tabId as SigmaDrawerTabId | undefined;
      if (tabId) {
        callbacks.onSelectTab(tabId);
      }
    });
  };
  tablist.addEventListener('keydown', onTablistKeydown);

  const onCloseClick = (): void => {
    if (destroyed) return;
    syncOpenState(false);
    callbacks.onToggleOpen(false);
  };
  closeBtn.addEventListener('click', onCloseClick);

  // Global Escape closes drawer cleanly & restores focus via `src/shared/a11y.ts`
  // (yields precedence to Guided Tour Escape hook while a tour is active).
  const onDocumentKeydown = (ev: KeyboardEvent): void => {
    if (destroyed || !isOpen) return;
    if (ev.key === 'Escape') {
      if (lastState?.appState.tourActive) return;
      ev.preventDefault();
      ev.stopPropagation();
      syncOpenState(false);
      callbacks.onToggleOpen(false);
    }
  };
  if (typeof document !== 'undefined') {
    document.addEventListener('keydown', onDocumentKeydown);
  }
  if (typeof window !== 'undefined') {
    window.addEventListener('pointerup', onA71PointerUp);
    window.addEventListener('pointercancel', onA71PointerUp);
  }

  // --------------------------------------------------------------------------
  // 8. PUBLIC HANDLE METHODS
  // --------------------------------------------------------------------------
  function syncOpenState(nextOpen: boolean): void {
    const wasOpen = isOpen;
    isOpen = nextOpen;
    root.hidden = !nextOpen;
    root.dataset.open = nextOpen ? 'true' : 'false';
    root.classList.toggle('is-open', nextOpen);
    closeBtn.setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
    if (options?.triggerElement) {
      options.triggerElement.setAttribute('aria-expanded', nextOpen ? 'true' : 'false');
    }

    if (nextOpen && !wasOpen) {
      previousFocusEl =
        typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
      const focusables = getFocusableElements(root);
      if (focusables.length > 0 && typeof focusables[0]!.focus === 'function') {
        focusables[0]!.focus();
      }
    } else if (!nextOpen && wasOpen) {
      const toRestore = previousFocusEl ?? options?.triggerElement ?? null;
      previousFocusEl = null;
      restoreFocusIfConnected(toRestore);
    }
  }

  function update(state: SigmaResearchDrawerStateEx): void {
    if (destroyed) return;
    lastState = state;
    if (state.activeSchedulePresetId !== undefined) {
      localSchedulePresetId = state.activeSchedulePresetId;
    }
    syncOpenState(state.open);
    syncTourLockedDrawerControls(state);
    // Keep tab availability synchronized even when closed; render active tab content when open
    syncPolishTabAvailability(state);
    if (state.open) {
      syncActiveTabUI(state.activeTab, state);
    }
  }

  function registerPolishPlugin(plugin: SigmaDrawerPolishPlugin | null): void {
    if (destroyed) return;
    if (builtinPolishHandle) {
      builtinPolishHandle.destroy();
      builtinPolishHandle = null;
    }
    if (polishPlugin && polishMounted) {
      polishPlugin.destroy();
      polishMounted = false;
    }
    polishPlugin = plugin;
    panelPolish.innerHTML = '';
    if (lastState) {
      syncPolishTabAvailability(lastState);
      if (lastState.open && lastState.activeTab === 'polish' && plugin !== null) {
        syncActiveTabUI('polish', lastState);
      }
    }
  }

  function getBoundingRect(hostOriginX = 0, hostOriginY = 0): OverlayRect | null {
    if (destroyed || !isOpen || root.hidden) return null;
    const r = root.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return {
      x0: r.left - hostOriginX,
      y0: r.top - hostOriginY,
      x1: r.right - hostOriginX,
      y1: r.bottom - hostOriginY,
    };
  }

  function destroy(): void {
    if (destroyed) return;
    destroyed = true;
    if (builtinPolishHandle) {
      builtinPolishHandle.destroy();
      builtinPolishHandle = null;
    }
    if (polishPlugin && polishMounted) {
      polishPlugin.destroy();
      polishMounted = false;
    }
    tablist.removeEventListener('keydown', onTablistKeydown);
    closeBtn.removeEventListener('click', onCloseClick);
    a71Slider.removeEventListener('pointerdown', onA71PointerDown);
    a71Slider.removeEventListener('input', onA71Input);
    a71Slider.removeEventListener('change', onA71Change);
    a71Slider.removeEventListener('blur', onA71Blur);
    for (let i = 0; i < tabClickRemovers.length; i += 1) {
      tabClickRemovers[i]!();
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('keydown', onDocumentKeydown);
    }
    if (typeof window !== 'undefined') {
      window.removeEventListener('pointerup', onA71PointerUp);
      window.removeEventListener('pointercancel', onA71PointerUp);
    }
    root.remove();
  }

  // Initial Schedule Preset render so DOM is immediately well-formed if inspected before first open
  renderSchedulePresetCard();

  return {
    root,
    update,
    registerPolishPlugin,
    getBoundingRect,
    destroy,
  };
}

/** Convenience alias matching `mount*` naming conventions across the app shell. */
export const mountSigmaResearchDrawer = createSigmaResearchDrawer;

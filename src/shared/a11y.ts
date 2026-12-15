/**
 * Shared Pure WAI-ARIA Accessibility & Keyboard Helpers (`src/shared/a11y.ts`)
 *
 * Strictly zero dependencies on any model, scene, render, or UI module.
 * Node-testable roving `tabindex`, horizontal tablist keyboard navigation,
 * global shortcut deferral (interactive activation vs. editable inputs),
 * modal focus trapping, focus restoration, and reduced-motion detection.
 */

export interface RovingTabLike {
  tabIndex: number;
  setAttribute(k: string, v: string): void;
}

export interface FocusableTabLike extends RovingTabLike {
  focus(): void;
}

export interface KeydownEventLike {
  key: string;
  target?: EventTarget | null;
  defaultPrevented?: boolean;
  stopPropagation?(): void;
  preventDefault(): void;
}

export interface EditableShortcutTargetLike {
  tagName?: string;
  isContentEditable?: boolean;
  getAttribute?: (k: string) => string | null;
}

/**
 * Interactive controls that must retain native Space/Enter activation instead of being
 * intercepted by global canvas/tour shortcuts.
 */
export const INTERACTIVE_ACTIVATION_SELECTOR =
  'button, a[href], [role="button"], [role="tab"], summary, [tabindex]:not([tabindex="-1"]):not(#gl-canvas)';

export const FOCUSABLE_SELECTOR =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])';

/**
 * Returns true when a global `Space`/`Enter` shortcut should defer without calling
 * `preventDefault()` so native keyboard activation operates on focused interactive controls.
 * `Escape` and `?` remain global (return false).
 */
export function shouldDeferActivationKey(
  key: string,
  target: EventTarget | null,
): boolean {
  if (key !== ' ' && key !== 'Enter') return false;
  if (!target || typeof target !== 'object') return false;
  const el = target as Partial<HTMLElement>;
  if (typeof el.closest === 'function') {
    return el.closest(INTERACTIVE_ACTIVATION_SELECTOR) !== null;
  }
  let cur: Partial<HTMLElement> | null = el;
  while (cur) {
    const tag = (cur.tagName ?? '').toUpperCase();
    const role = typeof cur.getAttribute === 'function' ? cur.getAttribute('role') : null;
    const href = typeof cur.getAttribute === 'function' ? cur.getAttribute('href') : null;
    const tabindex = typeof cur.getAttribute === 'function' ? cur.getAttribute('tabindex') : null;
    const id = cur.id ?? '';
    if (
      tag === 'BUTTON' ||
      tag === 'SUMMARY' ||
      (tag === 'A' && href !== null) ||
      role === 'button' ||
      role === 'tab' ||
      (tabindex !== null && tabindex !== '-1' && id !== 'gl-canvas')
    ) {
      return true;
    }
    cur = (cur.parentNode as Partial<HTMLElement> | null) ?? null;
  }
  return false;
}

/**
 * Returns `true` when global single-key shortcuts must defer to editable form inputs
 * (`INPUT`, `TEXTAREA`, `SELECT`), `contenteditable` regions, or `role="textbox"` /
 * `role="combobox"` widgets.
 */
export function isEditableShortcutTarget(
  target: EditableShortcutTargetLike | null,
): boolean {
  if (!target || typeof target !== 'object') return false;
  const tag = typeof target.tagName === 'string' ? target.tagName.toUpperCase() : '';
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
    return true;
  }
  if (target.isContentEditable === true) {
    return true;
  }
  if (typeof target.getAttribute === 'function') {
    const contentEditable = target.getAttribute('contenteditable');
    if (contentEditable === 'true' || contentEditable === '') {
      return true;
    }
    const role = target.getAttribute('role');
    if (role === 'textbox' || role === 'combobox') {
      return true;
    }
  }
  return false;
}

// Also works with the lightweight headless controls used by indexed tablists.
function available(control: RovingTabLike): boolean {
  const el = control as Partial<HTMLButtonElement>;
  for (let node: Partial<HTMLButtonElement> | null | undefined = el; node; node = node.parentElement) {
    if (node.disabled || node.hidden || node.inert || node.getAttribute?.('aria-disabled') === 'true'
      || node.getAttribute?.('aria-hidden') === 'true') return false;
  }
  return !el.matches?.(':disabled');
}

function eligible(control: RovingTabLike): boolean {
  const el = control as Partial<HTMLButtonElement>;
  return available(control) && (!el.isConnected || el.checkVisibility?.({ visibilityProperty: true }) !== false);
}

export function getFocusableElements(container: HTMLElement): HTMLElement[] {
  if (typeof container.querySelectorAll !== 'function') return [];
  const nodes = Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR));
  return nodes.filter(eligible);
}

/**
 * Trap `Tab` / `Shift+Tab` inside an open modal dialog (`aria-modal="true"`),
 * cycling cleanly between the first and last visible focusable descendants.
 */
export function handleModalTabTrap(
  container: HTMLElement,
  ev: Pick<KeyboardEvent, 'key' | 'shiftKey' | 'preventDefault'>,
  activeElement: Element | null = typeof document !== 'undefined' ? document.activeElement : null,
): boolean {
  if (ev.key !== 'Tab') return false;
  const focusables = getFocusableElements(container);
  if (focusables.length === 0) {
    ev.preventDefault();
    if (typeof container.focus === 'function') container.focus();
    return true;
  }
  const first = focusables[0];
  const last = focusables[focusables.length - 1];
  const activeIdx = activeElement ? focusables.indexOf(activeElement as HTMLElement) : -1;

  if (ev.shiftKey) {
    if (activeIdx <= 0) {
      ev.preventDefault();
      if (typeof last.focus === 'function') last.focus();
      return true;
    }
  } else {
    if (activeIdx === -1 || activeIdx >= focusables.length - 1) {
      ev.preventDefault();
      if (typeof first.focus === 'function') first.focus();
      return true;
    }
  }
  return false;
}

/** Restore focus to a previously focused element when closing a modal (if still connected). */
export function restoreFocusIfConnected(el: HTMLElement | null): boolean {
  if (!el) return false;
  const connected = typeof el.isConnected === 'boolean' ? el.isConnected : true;
  if (!connected || !eligible(el)) return false;
  if (typeof el.focus === 'function') {
    el.focus();
    return true;
  }
  return false;
}

/**
 * Synchronize WAI-ARIA roving `tabindex` (`0` on active tab, `-1` on others) and
 * `aria-selected` (`"true"` vs `"false"`) across a tablist strip.
 */
export function syncRovingTabindex(
  tabs: readonly RovingTabLike[],
  activeIndex: number,
): void {
  const clamped = Math.max(0, Math.min(tabs.length - 1, Math.trunc(activeIndex)));
  syncGroup(tabs, clamped, 'aria-selected');
}

function syncGroup(tabs: readonly RovingTabLike[], active: number, attr: 'aria-selected' | 'aria-checked') {
  // Preserve selection & tab stop across responsive CSS display:none containers (e.g. mobile -> desktop).
  const canPick = tabs.some(eligible) ? eligible : available;
  const stop = tabs[active] && canPick(tabs[active]) ? active : tabs.findIndex(canPick);
  tabs.forEach((tab, i) => {
    tab.tabIndex = i === stop ? 0 : -1;
    tab.setAttribute('tabindex', String(tab.tabIndex));
    // A fallback tab stop need not be the checked radio.
    tab.setAttribute(attr, String(i === stop && (attr === 'aria-selected' || i === active)));
  });
}

/** Only consume keys owned by this group. Plain descendants (e.g. icons)
 * delegate to their button, not a nested editor, menu or other widget. */
function move(
  tabs: readonly FocusableTabLike[],
  ev: KeydownEventLike,
  active: number,
  radio = false,
): number {
  const { key, target } = ev;
  if (!tabs.length || ev.defaultPrevented) return -1;
  const forward = key === 'ArrowRight' || (radio && key === 'ArrowDown');
  const backward = key === 'ArrowLeft' || (radio && key === 'ArrowUp');
  if (!forward && !backward && key !== 'Home' && key !== 'End' && !(radio && key === ' ')) return -1;
  if (target) {
    let node: HTMLElement | null = target as HTMLElement;
    while (node && !tabs.includes(node)) {
      if (isEditableShortcutTarget(node) || node.matches?.('button,a,[role],[tabindex]')) return -1;
      node = node.parentElement;
    }
    if (!node || !eligible(node)) return -1;
    active = tabs.indexOf(node);
  }
  const step = backward || key === 'End' ? -1 : 1;
  if (key === 'Home') active = -1;
  if (key === 'End') active = 0;
  for (let i = 0; i < tabs.length; i++) {
    if (key !== ' ') active = (active + step + tabs.length) % tabs.length;
    if (!eligible(tabs[active])) continue;
    ev.preventDefault();
    ev.stopPropagation?.();
    return active;
  }
  return -1;
}

export function handleTablistKeydown(
  tabs: readonly HTMLButtonElement[],
  ev: Pick<KeyboardEvent, 'key' | 'target' | 'preventDefault' | 'stopPropagation'>,
  onSelect: (tab: HTMLButtonElement, tabIndexInAll: number) => void,
): boolean {
  const selected = ev.target ? -1 : tabs.findIndex(t => t.getAttribute('aria-selected') === 'true');
  return handleIndexedTablistKeydown(ev, tabs, Math.max(0, selected), i => onSelect(tabs[i], i));
}

/** Horizontal tablist, including index-driven headless callers. */
export function handleIndexedTablistKeydown(
  event: KeydownEventLike,
  tabs: readonly FocusableTabLike[],
  activeIndex: number,
  onSelect: (nextIndex: number) => void,
): boolean {
  const cur = Math.max(0, Math.min(tabs.length - 1, Math.trunc(activeIndex)));
  const next = move(tabs, event, cur);
  if (next < 0) return false;
  syncRovingTabindex(tabs, next);
  tabs[next].focus();
  onSelect(next);
  return true;
}

/** For custom role=radio controls inside a radiogroup, not native input elements. */
export function syncRadioGroup(radios: readonly RovingTabLike[], checked: number): void {
  syncGroup(radios, checked, 'aria-checked');
}

export function handleRadioGroupKeydown(
  radios: readonly HTMLButtonElement[],
  ev: KeydownEventLike,
  onSelect: (radio: HTMLButtonElement, index: number) => void,
): boolean {
  if (!ev.target) return false;
  const next = move(radios, ev, 0, true);
  if (next < 0) return false;
  syncRadioGroup(radios, next);
  radios[next].focus();
  onSelect(radios[next], next);
  return true;
}

/**
 * Create a WAI-ARIA modal focus trap cycling `Tab` / `Shift+Tab` inside `container`,
 * calling `onEscape` on `Escape`, and restoring previous focus on `deactivate()`.
 */
export function createFocusTrap(
  container: HTMLElement,
  onEscape?: () => void,
): {
  activate(): void;
  deactivate(): void;
  handleKeydown(event: KeyboardEvent): boolean;
} {
  let active = false;
  let previousFocus: HTMLElement | null = null;

  function activate(): void {
    previousFocus =
      typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
    active = true;
    const focusables = getFocusableElements(container);
    if (focusables.length > 0) {
      const first = focusables[0]!;
      if (typeof first.focus === 'function') first.focus();
    } else if (typeof container.focus === 'function') {
      container.focus();
    }
  }

  function deactivate(): void {
    if (!active) return;
    active = false;
    const toRestore = previousFocus;
    previousFocus = null;
    restoreFocusIfConnected(toRestore);
  }

  function handleKeydown(event: KeyboardEvent): boolean {
    if (!active) return false;

    if (event.key === 'Escape') {
      if (typeof event.preventDefault === 'function') event.preventDefault();
      if (typeof onEscape === 'function') onEscape();
      return true;
    }

    return handleModalTabTrap(container, event);
  }

  return {
    activate,
    deactivate,
    handleKeydown,
  };
}

/**
 * Headless-safe `prefers-reduced-motion: reduce` detector supporting injectable `Window.matchMedia`.
 */
export function isReducedMotionPreferred(
  win?: Pick<Window, 'matchMedia'> | null,
): boolean {
  try {
    const targetWin =
      win !== undefined ? win : typeof window !== 'undefined' ? window : null;
    if (!targetWin || typeof targetWin.matchMedia !== 'function') {
      return false;
    }
    return Boolean(targetWin.matchMedia('(prefers-reduced-motion: reduce)')?.matches);
  } catch {
    return false;
  }
}

import { describe, expect, it, vi } from 'vitest';
import {
  handleIndexedTablistKeydown, handleRadioGroupKeydown, handleTablistKeydown,
  restoreFocusIfConnected, syncRadioGroup, syncRovingTabindex,
} from '../src/shared/a11y';
import { fmtSigned } from '../src/shared/format';
import { pickPopoverPlacement } from '../src/shared/overlayLayout';

function button(initial: Partial<HTMLButtonElement> = {}) {
  const attrs = new Map<string, string>();
  return {
    tabIndex: -1, focus: vi.fn(), ...initial,
    setAttribute(k: string, value: string) { attrs.set(k, value); },
    getAttribute(k: string) { return attrs.get(k) ?? null; },
  } as HTMLButtonElement;
}

function key(key: string, target: HTMLElement) {
  return { key, target, preventDefault: vi.fn(), stopPropagation: vi.fn() };
}

describe('Local keyboard ownership', () => {
  it('uses eligible stops in both tab helpers, preserving original indices and wrap', () => {
    const group = [
      button({ disabled: true }), button(), button({ hidden: true }),
      button({ parentElement: button({ inert: true }) }), button(),
      button({ isConnected: true, checkVisibility: () => false }), button(),
    ];
    group[6].setAttribute('aria-disabled', 'true');
    syncRovingTabindex(group, 3);
    expect(group.map(b => b.tabIndex)).toEqual([-1, 0, -1, -1, -1, -1, -1]);
    const select = vi.fn();
    const arrow = key('ArrowRight', group[1]);
    expect(handleTablistKeydown(group, arrow, select)).toBe(true);
    expect(select).toHaveBeenCalledWith(group[4], 4);
    expect(group[4].focus).toHaveBeenCalledOnce();
    expect(arrow.stopPropagation).toHaveBeenCalledOnce();
    expect(arrow.preventDefault).toHaveBeenCalledOnce();
    expect(handleIndexedTablistKeydown(key('Home', group[4]), group, 4, select)).toBe(true);
    expect(select).toHaveBeenLastCalledWith(1);
    expect(handleIndexedTablistKeydown(key('ArrowLeft', group[1]), group, 1, select)).toBe(true);
    expect(select).toHaveBeenLastCalledWith(4);
    expect(group[4].getAttribute('aria-selected')).toBe('true');
    expect(handleTablistKeydown(group, key('End', group[1]), select)).toBe(true);
    expect(select).toHaveBeenLastCalledWith(group[4], 4);
  });

  it('does not consume input from other widgets or restore focus into an inert ancestor', () => {
    const a = button(), b = button(), select = vi.fn();
    for (const target of [button(), button({ tagName: 'INPUT', parentElement: a }),
      button({ parentElement: a, matches: () => true })]) {
      const event = key('ArrowRight', target);
      expect(handleTablistKeydown([a, b], event, select)).toBe(false);
      expect(event.preventDefault).not.toHaveBeenCalled();
    }
    expect(handleTablistKeydown([a, b], key('ArrowRight', button({ parentElement: a })), select)).toBe(true);
    expect(select).toHaveBeenCalledOnce();
    expect(restoreFocusIfConnected(button({ parentElement: button({ inert: true }) }))).toBe(false);
  });

  it('preserves active aria-selected and tab stop when an entire responsive tablist is CSS-hidden', () => {
    const tabs = [
      button({ isConnected: true, checkVisibility: () => false }),
      button({ isConnected: true, checkVisibility: () => false }),
      button({ isConnected: true, disabled: true, checkVisibility: () => false }),
    ];
    syncRovingTabindex(tabs, 1);
    expect(tabs.map(t => t.tabIndex)).toEqual([-1, 0, -1]);
    expect(tabs.map(t => t.getAttribute('aria-selected'))).toEqual(['false', 'true', 'false']);
    // Live keydown still ignores CSS-hidden buttons while hidden.
    const ev = key('ArrowRight', tabs[1]);
    expect(handleTablistKeydown(tabs, ev, vi.fn())).toBe(false);
    expect(ev.preventDefault).not.toHaveBeenCalled();
  });

  it('leaves no tab stops and consumes nothing when every option is unavailable', () => {
    const parent = button();
    parent.setAttribute('aria-hidden', 'true');
    const tabs = [button({ parentElement: parent }), button({ inert: true })];
    syncRovingTabindex(tabs, 0);
    expect(tabs.map(t => t.tabIndex)).toEqual([-1, -1]);
    const ev = key('Home', tabs[0]);
    expect(handleTablistKeydown(tabs, ev, vi.fn())).toBe(false);
    expect(ev.stopPropagation).not.toHaveBeenCalled();
  });

  it('uses checked, never selected, and keeps vertical arrows and Space local to custom radios', () => {
    const radios = [button(), button({ disabled: true }), button()];
    syncRadioGroup(radios, -1);
    expect(radios.map(r => r.tabIndex)).toEqual([0, -1, -1]);
    expect(radios.every(r => r.getAttribute('aria-checked') === 'false')).toBe(true);
    const select = vi.fn();
    for (const [name, from, to] of [
      ['ArrowDown', 0, 2], ['ArrowRight', 2, 0], ['ArrowUp', 0, 2], [' ', 2, 2],
    ] as const) {
      const ev = key(name, radios[from]);
      expect(handleRadioGroupKeydown(radios, ev, select)).toBe(true);
      expect(ev.stopPropagation).toHaveBeenCalledOnce();
      expect(select).toHaveBeenLastCalledWith(radios[to], to);
      expect(radios[to].tabIndex).toBe(0);
      expect(radios[to].getAttribute('aria-checked')).toBe('true');
      expect(radios.every(r => r.getAttribute('aria-selected') === null)).toBe(true);
    }
    expect(handleRadioGroupKeydown(radios, key('Tab', radios[0]), select)).toBe(false);
    expect(handleTablistKeydown(radios, key('ArrowDown', radios[0]), select)).toBe(false);
  });
});

it('uses a neutral unavailable glyph without changing signed limits or rounded zero', () => {
  expect(fmtSigned(NaN)).toBe('—');
  expect([Infinity, -Infinity, 0, -0, -0.0004, -0.001].map(n => fmtSigned(n)))
    .toEqual(['+∞', '−∞', '+0.000', '+0.000', '+0.000', '−0.001']);
});

it('opts into full-size placement with hard exclusions without changing existing callers', () => {
  const input = { anchorX: 300, anchorY: 200, width: 120, height: 80, hostWidth: 600, minY: 0, maxY: 400 };
  const legacy = pickPopoverPlacement(input);
  const rect = (pt: { x: number; y: number }) => ({
    x0: pt.x, y0: pt.y, x1: pt.x + input.width, y1: pt.y + input.height,
  });
  expect(pickPopoverPlacement(input, [])).toEqual(legacy);
  const alt = pickPopoverPlacement(input, [rect(legacy)]);
  expect(alt).not.toBeNull();
  const a = rect(alt!), b = rect(legacy);
  expect(a.x1 <= b.x0 || b.x1 <= a.x0 || a.y1 <= b.y0 || b.y1 <= a.y0).toBe(true);
  expect(pickPopoverPlacement(input, [{ x0: 0, y0: 0, x1: 600, y1: 400 }])).toBeNull();
  expect(pickPopoverPlacement({ ...input, maxY: 30 }, [])).toBeNull();
  expect(pickPopoverPlacement({ ...input, maxY: 30 }).height).toBe(30);
});

import { execFileSync, spawnSync } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';

interface EntryDef {
  key: string;
  label: string;
  shortCode: string;
  camelKey: string;
  pascalKey: string;
  htmlRelPath: string;
  usesNanoHybridMath: boolean;
}

interface EntryGzipBudgetResult {
  gzipBudgetBytes: number;
  gzipBytes: number;
  gzipHeadroomBytes: number;
  gzipWithinBudget: boolean;
}

interface EvaluateGzipBudgetsResult {
  entryGzipBudgets: Record<string, EntryGzipBudgetResult>;
  allWithinBudget: boolean;
  violations: string[];
}

interface VerifyBundleIsolationModule {
  ENTRIES: readonly EntryDef[];
  ENTRY_GZIP_BUDGET_BYTES: Readonly<Record<string, number>>;
  NANO_GZIP_BUDGET_BYTES: number;
  evaluateGzipBudgets: (
    entryTotals: Record<string, { rawBytes?: number; gzipBytes: number }>,
    budgets?: Readonly<Record<string, number>>,
    entries?: readonly EntryDef[],
  ) => EvaluateGzipBudgetsResult;
}

interface IsolationReport {
  status: 'PASS' | 'FAIL';
  entryCount: number;
  gates: {
    allGzipBudgetsWithinBudget: boolean;
    entryGzipBudgets: Record<string, EntryGzipBudgetResult>;
    nanoGzipBudgetBytes: number;
    nanoGzipBytes: number;
    nanoGzipHeadroomBytes: number;
    nanoGzipWithinBudget: boolean;
    [key: string]: unknown;
  };
  totals: Record<string, unknown>;
  chunks: {
    all: Array<{ scope: string; kind: string; rawBytes: number; gzipBytes: number; file: string }>;
  };
  violations: string[];
}

const ROOT = resolve(import.meta.dirname, '..');
const SCRIPT_PATH = resolve(ROOT, 'scripts/verify_bundle_isolation.mjs');
const VITE_BIN = resolve(ROOT, 'node_modules/vite/bin/vite.js');

const EXPECTED_BUDGETS: Record<string, number> = {
  nano: 215 * 1024,
  twotower: 380 * 1024,
  diffusion: 195 * 1024,
  uni: 220 * 1024,
  dory: 265 * 1024,
  sigma: 350 * 1024,
  tt209m: 305 * 1024,
};

function parseJsonReport(stdout: string): IsolationReport {
  const marker = '--- JSON REPORT ---';
  const idx = stdout.indexOf(marker);
  if (idx === -1) {
    throw new Error(`Missing "${marker}" in verify_bundle_isolation stdout:\n${stdout}`);
  }
  return JSON.parse(stdout.slice(idx + marker.length).trim()) as IsolationReport;
}

function deterministicHexPayload(length: number): string {
  let state = 0x9e3779b9;
  const hex = '0123456789abcdef';
  const out = new Array<string>(length);
  for (let i = 0; i < length; i++) {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    out[i] = hex[(state >>> 0) & 0x0f];
  }
  return out.join('');
}

let isoMod: VerifyBundleIsolationModule;

beforeAll(async () => {
  isoMod = (await import(
    /* @vite-ignore */ pathToFileURL(SCRIPT_PATH).href
  )) as VerifyBundleIsolationModule;
});

describe('verify_bundle_isolation per-app gzip budgets', () => {
  it('defines explicit positive finite budgets for all 7 entries with strict Nano 220,160 B cap', () => {
    expect(isoMod.ENTRIES).toHaveLength(7);
    expect(isoMod.NANO_GZIP_BUDGET_BYTES).toBe(220160);
    expect(isoMod.ENTRY_GZIP_BUDGET_BYTES.nano).toBe(220160);

    const entryKeys = isoMod.ENTRIES.map((e) => e.key);
    expect(Object.keys(isoMod.ENTRY_GZIP_BUDGET_BYTES).sort()).toEqual([...entryKeys].sort());
    expect(Object.keys(EXPECTED_BUDGETS).sort()).toEqual([...entryKeys].sort());

    for (const entry of isoMod.ENTRIES) {
      const budget = isoMod.ENTRY_GZIP_BUDGET_BYTES[entry.key];
      expect(typeof budget).toBe('number');
      expect(Number.isFinite(budget)).toBe(true);
      expect(budget).toBeGreaterThan(0);
      expect(budget).toBe(EXPECTED_BUDGETS[entry.key]);
    }
  });

  it('passes exact budget boundaries and fails synthetic over-budget or invalid entries', () => {
    const atLimitTotals: Record<string, { gzipBytes: number }> = {};
    for (const entry of isoMod.ENTRIES) {
      atLimitTotals[entry.key] = { gzipBytes: isoMod.ENTRY_GZIP_BUDGET_BYTES[entry.key] };
    }
    const atLimit = isoMod.evaluateGzipBudgets(atLimitTotals);
    expect(atLimit.allWithinBudget).toBe(true);
    expect(atLimit.violations).toEqual([]);
    for (const entry of isoMod.ENTRIES) {
      expect(atLimit.entryGzipBudgets[entry.key]).toEqual({
        gzipBudgetBytes: EXPECTED_BUDGETS[entry.key],
        gzipBytes: EXPECTED_BUDGETS[entry.key],
        gzipHeadroomBytes: 0,
        gzipWithinBudget: true,
      });
    }

    const overTotals: Record<string, { gzipBytes: number }> = {};
    for (const entry of isoMod.ENTRIES) {
      overTotals[entry.key] = { gzipBytes: isoMod.ENTRY_GZIP_BUDGET_BYTES[entry.key] - 1024 };
    }
    overTotals.diffusion = { gzipBytes: EXPECTED_BUDGETS.diffusion + 512 };
    overTotals.sigma = { gzipBytes: EXPECTED_BUDGETS.sigma + 1 };

    const overResult = isoMod.evaluateGzipBudgets(overTotals);
    expect(overResult.allWithinBudget).toBe(false);
    expect(overResult.violations).toHaveLength(2);
    expect(overResult.violations[0]).toContain('Gate 7 [Diffusion Payload Budget]');
    expect(overResult.violations[0]).toContain('by 512 B');
    expect(overResult.violations[1]).toContain('Gate 7 [Sigma Payload Budget]');
    expect(overResult.violations[1]).toContain('by 1 B');
    expect(overResult.entryGzipBudgets.diffusion).toEqual({
      gzipBudgetBytes: EXPECTED_BUDGETS.diffusion,
      gzipBytes: EXPECTED_BUDGETS.diffusion + 512,
      gzipHeadroomBytes: -512,
      gzipWithinBudget: false,
    });
    expect(overResult.entryGzipBudgets.sigma.gzipWithinBudget).toBe(false);
    expect(overResult.entryGzipBudgets.nano.gzipWithinBudget).toBe(true);

    const missingBudget = isoMod.evaluateGzipBudgets(
      atLimitTotals,
      { ...isoMod.ENTRY_GZIP_BUDGET_BYTES, uni: Number.NaN },
      isoMod.ENTRIES,
    );
    expect(missingBudget.allWithinBudget).toBe(false);
    expect(missingBudget.violations).toHaveLength(1);
    expect(missingBudget.violations[0]).toContain('Gate 7 [Uni Payload Budget]');
  });

  describe('real isolated Vite build integration', () => {
    let tempRoot = '';
    let distDir = '';
    let tamperedDir = '';

    beforeAll(() => {
      tempRoot = mkdtempSync(join(tmpdir(), 'gw-budget-test-'));
      distDir = join(tempRoot, 'dist');
      tamperedDir = join(tempRoot, 'dist-tampered');
      execFileSync(process.execPath, [VITE_BIN, 'build', '--outDir', distDir, '--emptyOutDir'], {
        cwd: ROOT,
        stdio: 'pipe',
      });
    }, 30_000);

    afterAll(() => {
      if (tempRoot) {
        rmSync(tempRoot, { recursive: true, force: true });
      }
    });

    it('exits 0 with all 7 entries within budget and backwards-compatible Nano fields', () => {
      const res = spawnSync(process.execPath, [SCRIPT_PATH, '--dir', distDir], {
        cwd: ROOT,
        encoding: 'utf8',
      });
      expect(res.status, res.stderr || res.stdout).toBe(0);
      expect(res.stdout).toContain('Gzip budgets      : ALL PASS |');

      const report = parseJsonReport(res.stdout);
      expect(report.status).toBe('PASS');
      expect(report.violations).toEqual([]);
      expect(report.gates.allGzipBudgetsWithinBudget).toBe(true);

      for (const entry of isoMod.ENTRIES) {
        const b = report.gates.entryGzipBudgets[entry.key];
        expect(b, `missing entryGzipBudgets.${entry.key}`).toBeDefined();
        expect(b.gzipBudgetBytes).toBe(EXPECTED_BUDGETS[entry.key]);
        expect(b.gzipBytes).toBeGreaterThan(0);
        expect(b.gzipHeadroomBytes).toBe(b.gzipBudgetBytes - b.gzipBytes);
        expect(b.gzipWithinBudget).toBe(true);
        expect(res.stdout).toContain(`${entry.shortCode}=`);
      }

      const nanoBudget = report.gates.entryGzipBudgets.nano;
      expect(report.gates.nanoGzipBudgetBytes).toBe(220160);
      expect(report.gates.nanoGzipBytes).toBe(nanoBudget.gzipBytes);
      expect(report.gates.nanoGzipHeadroomBytes).toBe(nanoBudget.gzipHeadroomBytes);
      expect(report.gates.nanoGzipWithinBudget).toBe(true);
    });

    it('exits non-zero on a real build when a non-Nano entry exceeds its gzip budget', () => {
      const baselineRes = spawnSync(process.execPath, [SCRIPT_PATH, '--dir', distDir], {
        cwd: ROOT,
        encoding: 'utf8',
      });
      expect(baselineRes.status).toBe(0);
      const baselineReport = parseJsonReport(baselineRes.stdout);
      const diffChunk = baselineReport.chunks.all.find(
        (c) => c.scope === 'diffusion-only' && c.kind === 'js',
      );
      expect(diffChunk).toBeDefined();

      cpSync(distDir, tamperedDir, { recursive: true });
      const targetPath = resolve(tamperedDir, diffChunk!.file);
      const original = readFileSync(targetPath, 'utf8');
      writeFileSync(targetPath, `/*${deterministicHexPayload(120_000)}*/\n${original}`, 'utf8');

      const failRes = spawnSync(process.execPath, [SCRIPT_PATH, '--dir', tamperedDir], {
        cwd: ROOT,
        encoding: 'utf8',
      });
      expect(failRes.status).toBe(1);
      expect(failRes.stdout).toContain('Gzip budgets      : FAIL |');
      expect(failRes.stderr).toContain('Gate 7 [Diffusion Payload Budget]');

      const failReport = parseJsonReport(failRes.stdout);
      expect(failReport.status).toBe('FAIL');
      expect(failReport.gates.allGzipBudgetsWithinBudget).toBe(false);
      expect(failReport.gates.entryGzipBudgets.diffusion.gzipWithinBudget).toBe(false);
      expect(failReport.gates.entryGzipBudgets.diffusion.gzipHeadroomBytes).toBeLessThan(0);
      expect(failReport.gates.nanoGzipWithinBudget).toBe(true);
      expect(
        failReport.violations.some((v) => v.includes('Gate 7 [Diffusion Payload Budget]')),
      ).toBe(true);
    });
  });
});

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { MODEL_REGISTRY } from '../src/shared/modelRegistry';
// @ts-expect-error ESM script without .d.ts declaration
import { stripDeploySourcemaps } from '../scripts/strip_deploy_sourcemaps.mjs';

const ROOT = resolve(import.meta.dirname, '..');

function readPngDimensions(filePath: string): { width: number; height: number } {
  const buf = readFileSync(filePath);
  expect(buf.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]))).toBe(true);
  return {
    width: buf.readUInt32BE(16),
    height: buf.readUInt32BE(20),
  };
}

describe('GitHub Pages deploy hygiene, OG preview cards, SEO & 404 page', () => {
  it('strips *.map files and trailing sourceMappingURL directives without altering code', () => {
    const dir = mkdtempSync(join(tmpdir(), 'gw-strip-map-'));
    try {
      const assets = join(dir, 'assets');
      writeFileSync(join(dir, 'index.html'), '<!doctype html><html></html>', 'utf8');
      mkdirSync(assets, { recursive: true });
      writeFileSync(join(assets, 'app.js'), 'console.log("ok");\n//# sourceMappingURL=app.js.map\n', 'utf8');
      writeFileSync(join(assets, 'app.js.map'), '{"version":3,"sources":["src/a.ts"]}', 'utf8');
      writeFileSync(join(assets, 'app.css'), 'body{color:red}\n/*# sourceMappingURL=app.css.map */\n', 'utf8');
      writeFileSync(join(assets, 'app.css.map'), '{"version":3,"sources":["src/a.css"]}', 'utf8');

      const res = stripDeploySourcemaps(dir);
      expect(res.removedMaps).toBe(2);
      expect(res.removedBytes).toBeGreaterThan(0);
      expect(res.cleanedAssets).toBe(2);
      expect(existsSync(join(assets, 'app.js.map'))).toBe(false);
      expect(existsSync(join(assets, 'app.css.map'))).toBe(false);
      expect(readFileSync(join(assets, 'app.js'), 'utf8')).toBe('console.log("ok");\n');
      expect(readFileSync(join(assets, 'app.css'), 'utf8')).toBe('body{color:red}\n');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('orders deploy.yml as verify:isolation -> strip_deploy_sourcemaps -> upload-pages-artifact', () => {
    const yml = readFileSync(resolve(ROOT, '.github/workflows/deploy.yml'), 'utf8');
    const idxVerify = yml.indexOf('npm run verify:isolation');
    const idxStrip = yml.indexOf('scripts/strip_deploy_sourcemaps.mjs');
    const idxUpload = yml.indexOf('actions/upload-pages-artifact');
    expect(idxVerify).toBeGreaterThan(0);
    expect(idxStrip).toBeGreaterThan(idxVerify);
    expect(idxUpload).toBeGreaterThan(idxStrip);
  });

  it('gives all 7 HTML entrypoints complete OG/Twitter cards, 1200x630 PNGs, canonical URLs, and <noscript>', () => {
    const siteBase = 'https://12ohan.github.io/glassweights/';
    for (const entry of MODEL_REGISTRY) {
      const htmlPath = resolve(ROOT, entry.pathSuffix ? `${entry.pathSuffix}index.html` : 'index.html');
      const html = readFileSync(htmlPath, 'utf8');
      const expectedUrl = `${siteBase}${entry.pathSuffix}`;
      const expectedOgImg = `${siteBase}og/${entry.id}.png`;

      expect(html, `${entry.id}: og:type`).toContain('property="og:type" content="website"');
      expect(html, `${entry.id}: og:url`).toContain(`property="og:url" content="${expectedUrl}"`);
      expect(html, `${entry.id}: og:image`).toContain(`property="og:image" content="${expectedOgImg}"`);
      expect(html, `${entry.id}: twitter:card`).toContain('name="twitter:card" content="summary_large_image"');
      expect(html, `${entry.id}: twitter:image`).toContain(`name="twitter:image" content="${expectedOgImg}"`);
      expect(html, `${entry.id}: canonical`).toContain(`rel="canonical" href="${expectedUrl}"`);
      expect(html, `${entry.id}: theme-color`).toContain('name="theme-color"');
      expect(html, `${entry.id}: noscript`).toContain('<noscript>');

      const pngPath = resolve(ROOT, `public/og/${entry.id}.png`);
      expect(existsSync(pngPath), `Missing OG preview PNG: ${pngPath}`).toBe(true);
      expect(readPngDimensions(pngPath)).toEqual({ width: 1200, height: 630 });
    }
  });

  it('ships branded public/404.html, robots.txt, and sitemap.xml covering all 7 routes', () => {
    const html404 = readFileSync(resolve(ROOT, 'public/404.html'), 'utf8');
    const robots = readFileSync(resolve(ROOT, 'public/robots.txt'), 'utf8');
    const sitemap = readFileSync(resolve(ROOT, 'public/sitemap.xml'), 'utf8');

    expect(robots).toContain('https://12ohan.github.io/glassweights/sitemap.xml');
    for (const entry of MODEL_REGISTRY) {
      expect(html404).toContain(`data-path="${entry.pathSuffix}"`);
      expect(sitemap).toContain(`<loc>https://12ohan.github.io/glassweights/${entry.pathSuffix}</loc>`);
    }
  });
});

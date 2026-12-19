#!/usr/bin/env node
/**
 * Strips `*.map` files and trailing `sourceMappingURL` comments from a built static
 * output directory (default `dist`) AFTER `scripts/verify_bundle_isolation.mjs` has
 * verified every chunk sourcemap.
 *
 * Cuts ~13–15 MB of public GitHub Pages deploy bloat while keeping CI isolation gates
 * intact and preventing DevTools 404 warnings for missing `.map` files.
 */
import { readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const JS_SOURCE_MAP_RE = /\r?\n\/\/[#@]\s*sourceMappingURL=\S+\s*$/;
const CSS_SOURCE_MAP_RE = /\r?\n\/\*[#@]\s*sourceMappingURL=\S+\s*\*\/\s*$/;

export function stripDeploySourcemaps(outDirInput = 'dist') {
  const outDir = resolve(outDirInput);
  let removedMaps = 0;
  let removedBytes = 0;
  let cleanedAssets = 0;

  function walk(dir) {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const fullPath = join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(fullPath);
        continue;
      }
      if (!entry.isFile()) continue;

      if (entry.name.endsWith('.map')) {
        removedBytes += statSync(fullPath).size;
        rmSync(fullPath, { force: true });
        removedMaps += 1;
        continue;
      }

      const ext = extname(entry.name).toLowerCase();
      if (ext === '.js' || ext === '.mjs' || ext === '.cjs' || ext === '.css') {
        const raw = readFileSync(fullPath, 'utf8');
        const stripped =
          ext === '.css'
            ? raw.replace(CSS_SOURCE_MAP_RE, '\n')
            : raw.replace(JS_SOURCE_MAP_RE, '\n');
        if (stripped !== raw) {
          writeFileSync(fullPath, stripped, 'utf8');
          cleanedAssets += 1;
        }
      }
    }
  }

  walk(outDir);
  return { outDir, removedMaps, removedBytes, cleanedAssets };
}

const isCli =
  process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));

if (isCli) {
  const target = process.argv[2] || 'dist';
  const result = stripDeploySourcemaps(target);
  const mb = (result.removedBytes / (1024 * 1024)).toFixed(2);
  console.log(
    `Stripped ${result.removedMaps} sourcemap(s) (${mb} MiB) and cleaned ${result.cleanedAssets} asset reference(s) in ${result.outDir}`,
  );
}

import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

const __dirname = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  base: process.env.VITE_BASE_PATH ?? '/',
  publicDir: 'public',
  css: {
    postcss: {
      plugins: [],
    },
  },
  server: {
    port: 3000,
    host: '0.0.0.0',
  },
  preview: {
    port: 3000,
    host: '0.0.0.0',
  },
  build: {
    outDir: 'dist',
    sourcemap: true,
    // Sigma's self-contained single-chunk bundle is ~870 kB raw (~262 kB gz, 0 runtime deps);
    // raising the advisory limit suppresses spurious Vite 8 >500 kB chunk warnings without adding waterfalls.
    chunkSizeWarningLimit: 950,
    rollupOptions: {
      // Keep Nano’s existing shared chunk stable when an entry opts out of matte passes.
      output: {
        codeSplitting: {
          groups: [{
            name: 'overlayLayout',
            test: /modulepreload-polyfill|\/src\/(?:render\/(?:camera|device|glassCamera|linePacking|lines|sheetFrame|pick|ribbons|sheets|solids)|scene\/atlasPacker|shared\/(?:a11y|format|modelRegistry|modelSwitcher|overlayLayout|playback))\.ts$/,
          }],
        },
      },
      input: {
        nano: resolve(__dirname, 'index.html'),
        twotower: resolve(__dirname, 'twotower/index.html'),
        diffusion: resolve(__dirname, 'diffusion/index.html'),
        uni: resolve(__dirname, 'uni/index.html'),
        dory: resolve(__dirname, 'dory/index.html'),
        sigma: resolve(__dirname, 'sigma/index.html'),
        tt209m: resolve(__dirname, 'tt209m/index.html'),
      },
    },
  },
  test: {
    include: ['tests/**/*.test.ts'],
    exclude: ['tests/e2e/**', '**/node_modules/**', '**/dist/**'],
    environment: 'node',
    testTimeout: 15_000,
  },
});

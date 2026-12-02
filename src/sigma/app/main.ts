/**
 * Standalone Browser Entry for NVIDIA Nemotron-Labs-Sigma (3B / 8B)
 * (`src/sigma/app/main.ts`).
 *
 * Imports the shared light-theme model switcher stylesheet (`../../shared/modelSwitcher.css`)
 * and Sigma's `#F7F8FA` editorial drafting-table stylesheet (`./spatial.css`), locates
 * `#sigma-app-root` (or `#app`), mounts `createSigmaSpatialApp`, and exports `mountSigmaApp`.
 *
 * 100% clean-room original TypeScript — zero runtime deps, zero sibling-app imports,
 * zero edits to `src/render/*`, `src/shared/*`, or `src/scene/*`.
 */

import '../../shared/modelSwitcher.css';
import './spatial.css';
import {
  createSigmaSpatialApp,
  type SigmaAppShellOptions,
  type SigmaSpatialAppHandleEx,
} from './spatialApp';

export { createSigmaSpatialApp };

let mountedApp: SigmaSpatialAppHandleEx | null = null;

/**
 * Idempotently mounts the full 7-View Hybrid C+ Sigma application onto `#sigma-app-root`
 * (or `#app`, creating `#sigma-app-root` on `document.body` if absent). Headless-safe when
 * `document` is undefined.
 */
export function mountSigmaApp(
  options?: SigmaAppShellOptions & { readonly host?: HTMLElement },
): SigmaSpatialAppHandleEx | null {
  if (typeof document === 'undefined') {
    return null;
  }
  if (mountedApp) {
    return mountedApp;
  }

  let root: HTMLElement | null =
    options?.host ??
    document.getElementById('sigma-app-root') ??
    document.getElementById('app');

  if (!root) {
    root = document.createElement('div');
    root.id = 'sigma-app-root';
    document.body.appendChild(root);
  }
  if (!root.dataset.testid) {
    root.dataset.testid = 'sigma-app-root';
  }

  const baseUrl = (
    options?.baseUrl ??
    import.meta.env?.BASE_URL ??
    '../'
  ).replace(/\/?$/, '/');

  const rawApp = createSigmaSpatialApp(root, {
    ...options,
    baseUrl,
  });

  const onBeforeUnload = (): void => {
    mountedApp?.destroy();
  };

  const wrappedDestroy = (): void => {
    if (typeof window !== 'undefined') {
      window.removeEventListener('beforeunload', onBeforeUnload);
    }
    rawApp.destroy();
    if (mountedApp === wrappedApp) {
      mountedApp = null;
    }
  };

  const wrappedApp: SigmaSpatialAppHandleEx = {
    ...rawApp,
    destroy: wrappedDestroy,
    dispose: wrappedDestroy,
  };
  mountedApp = wrappedApp;

  if (typeof window !== 'undefined') {
    window.addEventListener('beforeunload', onBeforeUnload, { once: true });
  }

  return mountedApp;
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') {
    document.addEventListener(
      'DOMContentLoaded',
      () => {
        mountSigmaApp();
      },
      { once: true },
    );
  } else {
    mountSigmaApp();
  }
}

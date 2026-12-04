/**
 * Standalone Browser Entry for Small TwoTower 209M (4+2 Arms)
 * (`src/tt209m/app/main.ts`).
 */

import '../../shared/modelSwitcher.css';
import './spatial.css';
import { createTt209mSpatialApp } from './spatialApp';
import type { Tt209mAppMountOptions, Tt209mSpatialAppHandle } from './types';

export { createTt209mSpatialApp };

let mountedApp: Tt209mSpatialAppHandle | null = null;

export function mountTt209mApp(
  options?: Tt209mAppMountOptions & { readonly host?: HTMLElement },
): Tt209mSpatialAppHandle | null {
  if (typeof document === 'undefined') {
    return null;
  }
  if (mountedApp) {
    return mountedApp;
  }

  let root: HTMLElement | null =
    options?.host ??
    document.getElementById('tt209m-app-root') ??
    document.getElementById('app');

  if (!root) {
    root = document.createElement('div');
    root.id = 'tt209m-app-root';
    document.body.appendChild(root);
  }
  if (!root.dataset.testid) {
    root.dataset.testid = 'tt209m-app-root';
  }

  const baseUrl = (
    options?.baseUrl ??
    import.meta.env?.BASE_URL ??
    '../'
  ).replace(/\/?$/, '/');

  const rawApp = createTt209mSpatialApp(root, {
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

  const wrappedApp: Tt209mSpatialAppHandle = {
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
        mountTt209mApp();
      },
      { once: true },
    );
  } else {
    mountTt209mApp();
  }
}

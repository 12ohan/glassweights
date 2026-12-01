/**
 * Unified 4-View Headless 3D Spatial Scene Barrel & Validated Dispatcher for
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/scene/index.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§10.4, §11.1, §12, §15 SIGMA4).
 *
 * Re-exports the complete headless spatial scene foundation (`types`, `provenance`) and all
 * 4 True-3D WebGL2 Hero scene builders (`macroScene`, `representationScene`, `steeringScene`,
 * `formationScene`), and provides the validated `buildSigmaSpatialScene(...)` dispatcher
 * enforcing `validateSigmaSceneGeometry(scene)` on every returned 5-pass payload:
 *   - View 1 `macro`          (`128x128` = `131,072 B`)
 *   - View 2 `representation` (`128x128` = `131,072 B`)
 *   - View 3 `steering`       (`128x64`  =  `65,536 B`)
 *   - View 4 `formation`      (`128x64`  =  `65,536 B`)
 *   - Combined 4-View `RG32F` atlas total = `393,216 B` (`384.00 KiB <= 512.00 KiB`).
 *
 * Strictly 100% clean-room headless TypeScript:
 *   - ZERO DOM, WebGL execution, Node built-ins, or ambient RNG.
 *   - ZERO edits to `src/render/*`, `src/shared/*`, or `src/scene/*`.
 *   - ZERO sibling-app imports (`twotower`, `diffusion`, `uni`, `dory`) or `sheetInspector.ts`.
 */

import type { SigmaSession } from '../session';
import { buildSigmaFormationScene } from './formationScene';
import { buildSigmaMacroScene } from './macroScene';
import { validateSigmaSceneGeometry } from './provenance';
import { buildSigmaRepresentationScene } from './representationScene';
import { buildSigmaSteeringScene } from './steeringScene';
import type {
  SigmaFormationSceneOptions,
  SigmaMacroSceneOptions,
  SigmaRepresentationSceneOptions,
  SigmaSceneBuilderRegistry,
  SigmaSceneOptionsByView,
  SigmaSceneValidationOptions,
  SigmaSpatial3DViewId,
  SigmaSpatialScene,
  SigmaSteeringSceneOptions,
} from './types';

// Re-export all spatial scene contracts, provenance primitives, and 4 Hero 3D scene builders.
export * from './types';
export * from './provenance';
export * from './macroScene';
export * from './representationScene';
export * from './steeringScene';
export * from './formationScene';

/**
 * Frozen exhaustive 4-view True-3D scene builder registry matching `SigmaSceneBuilderRegistry`
 * (`View 1 macro`, `View 2 representation`, `View 3 steering`, `View 4 formation`).
 */
export const SIGMA_SCENE_BUILDERS: SigmaSceneBuilderRegistry = Object.freeze({
  macro: buildSigmaMacroScene,
  representation: buildSigmaRepresentationScene,
  steering: buildSigmaSteeringScene,
  formation: buildSigmaFormationScene,
});

/**
 * Unified 4-view True-3D spatial scene dispatcher for NVIDIA Nemotron-Labs-Sigma (3B / 8B).
 *
 * Routes cleanly to the corresponding Hero 3D scene builder (`macro`, `representation`,
 * `steering`, `formation`) and runs `validateSigmaSceneGeometry(scene)` to certify:
 *   - `0` non-finite floats across all 5 frozen passes (`solids`, `lines`, `ribbons`,
 *     `flatFlowVertices`, `sheets`, `sheetBasis`, `sheetReveal`) and the `RG32F` atlas,
 *   - valid `flatFlowIndices`, exact buffer strides, and live `RG32F` causal-mask binding
 *     (`SigmaCausalMaskError` hard guard on any `sheetKind in {1, 2}` plate),
 *   - `0` atlas overlaps, `0` OOB texels, strictly binary `G in {0.0, 1.0}`, and per-view
 *     budget compliance (`128 KiB` for Views 1–2; `64 KiB` for Views 3–4),
 *   - `0` forbidden UI/scene strings (`Infinity`, `∞`, `NaN`, `undefined`).
 */
export function buildSigmaSpatialScene<TView extends SigmaSpatial3DViewId>(
  viewId: TView,
  session: SigmaSession,
  options?: Partial<SigmaSceneOptionsByView[TView]>,
  validationOptions?: SigmaSceneValidationOptions,
): SigmaSpatialScene {
  let scene: SigmaSpatialScene;
  switch (viewId) {
    case 'macro':
      scene = buildSigmaMacroScene(
        session,
        options as Partial<SigmaMacroSceneOptions> | undefined,
      );
      break;
    case 'representation':
      scene = buildSigmaRepresentationScene(
        session,
        options as Partial<SigmaRepresentationSceneOptions> | undefined,
      );
      break;
    case 'steering':
      scene = buildSigmaSteeringScene(
        session,
        options as Partial<SigmaSteeringSceneOptions> | undefined,
      );
      break;
    case 'formation':
      scene = buildSigmaFormationScene(
        session,
        options as Partial<SigmaFormationSceneOptions> | undefined,
      );
      break;
    default: {
      const unreachable: never = viewId;
      throw new RangeError(
        `Unknown Sigma 3D spatial viewId '${String(unreachable)}': expected 'macro' | 'representation' | 'steering' | 'formation'.`,
      );
    }
  }

  const validation = validateSigmaSceneGeometry(scene, validationOptions);
  if (!validation.ok) {
    throw new Error(
      `Sigma spatial scene validation failed for view '${scene.viewId}': ${validation.errors.join('; ')}`,
    );
  }
  return scene;
}

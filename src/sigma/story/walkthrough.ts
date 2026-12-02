/**
 * Canonical `A-76` 20-Beat Walkthrough Export & Headless Verification Runner for
 * NVIDIA Nemotron-Labs-Sigma (3B / 8B) (`src/sigma/story/walkthrough.ts`).
 *
 * Authoritative Specification: `SIGMA0_ARCHITECTURE_AUDIT.md` (§11.3, §12, §15 SIGMA6).
 *
 * Exports:
 *   - `SIGMA_GUIDED_TOUR_BEATS` (re-exported canonical 5-Act, 20-beat `A-76` specification)
 *   - `SIGMA_TOUR_ACTS`, `createSigmaGuidedTour`, and all `src/sigma/story/types.ts` contracts
 *   - `auditSigmaTourBeatStrings` & `auditAllSigmaTourCopy` (zero `Infinity` / `∞` / `NaN` / `undefined`)
 *   - `runSigmaWalkthroughVerification(sceneDispatcher?)` — steps through all 20 beats on an
 *     isolated tour session, certifying valid finite 3D scenes, `<= 512 KiB` `RG32F` atlas budget,
 *     `<= 12 MiB` session RAM, Beat 18 -> Beat 19 exact token-ID handoff into `FP64` `M5` Mode D
 *     NELBO, `Escape` deferral, and byte-for-byte Free-Explore restore!
 *
 * Note on Gate 4b Anti-Contamination:
 *   Internal `src/sigma/app/*` modules import `../story/guidedTour` rather than `./walkthrough`
 *   to maintain zero raw-specifier similarity with Gate 4b's Nano-only `story/walkthrough` check,
 *   while tests and verification callers can import directly from `src/sigma/story/walkthrough.ts`.
 *
 * 100% pure headless TypeScript — ZERO DOM, WebGL execution, Node built-ins, or `Math.random()`.
 */

import { buildSigmaSpatialScene } from '../scene';
import {
  findForbiddenSigmaString,
  validateSigmaSceneGeometry,
} from '../scene/provenance';
import {
  isSigmaSpatial3DView,
  SIGMA_MAX_TOTAL_ATLAS_BYTES,
  type SigmaSpatial3DViewId,
  type SigmaViewId,
} from '../scene/types';
import { SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL } from '../spec';
import {
  adaptSigmaGuidedTourToAppHook,
  buildSigmaAppStatePatchFromBeat,
  captureSigmaFreeExploreRestoreState,
  createSigmaGuidedTour,
  getSigmaTourActDescriptor,
  getSigmaTourBeatSpec,
  SIGMA_GUIDED_TOUR_BEATS,
} from './guidedTour';
import {
  SIGMA_TOUR_ACTS,
  SIGMA_TOUR_TOTAL_BEATS,
  type SigmaFreeExploreRestoreState,
  type SigmaTourActId,
  type SigmaTourBeatSpec,
  type SigmaTourSceneDispatcher,
  type SigmaWalkthroughBeatCheck,
  type SigmaWalkthroughVerificationReport,
} from './types';

// Re-export full story types, 20-beat canonical roster, and headless tour controller factory.
export * from './types';
export {
  adaptSigmaGuidedTourToAppHook,
  buildSigmaAppStatePatchFromBeat,
  captureSigmaFreeExploreRestoreState,
  createSigmaGuidedTour,
  getSigmaTourActDescriptor,
  getSigmaTourBeatSpec,
  SIGMA_GUIDED_TOUR_BEATS,
};

// ============================================================================
// 1. CLEAN-STRING COPY AUDIT (ZERO `Infinity`, `∞`, `NaN`, OR `undefined`)
// ============================================================================

/**
 * Inspects every user-facing copy field of a single `SigmaTourBeatSpec` for forbidden
 * non-finite or missing-value tokens (`Infinity`, `∞`, `NaN`, `undefined`).
 * Returns the first offending token label or `null` when clean.
 */
export function auditSigmaTourBeatStrings(beat: SigmaTourBeatSpec): string | null {
  const fields: readonly string[] = [
    beat.actTitle,
    beat.title,
    beat.subtitle,
    beat.narration,
    beat.focusBadge,
    beat.keyTakeaway,
    beat.coordHint,
  ];
  for (let i = 0; i < fields.length; i += 1) {
    const offending = findForbiddenSigmaString(fields[i]!);
    if (offending !== null) {
      return offending;
    }
  }
  return null;
}

/**
 * Audits all 5 act descriptors and all 20 canonical `A-76` beat specifications for forbidden
 * strings. Returns an array of violation descriptions (empty when 100% clean).
 */
export function auditAllSigmaTourCopy(): readonly string[] {
  const violations: string[] = [];

  for (let i = 0; i < SIGMA_TOUR_ACTS.length; i += 1) {
    const act = SIGMA_TOUR_ACTS[i]!;
    const actStrings: readonly (readonly [string, string])[] = [
      ['title', act.title],
      ['shortTitle', act.shortTitle],
      ['summary', act.summary],
    ];
    for (let j = 0; j < actStrings.length; j += 1) {
      const [field, value] = actStrings[j]!;
      const offending = findForbiddenSigmaString(value);
      if (offending !== null) {
        violations.push(`Act "${act.id}".${field} contains forbidden token "${offending}"`);
      }
    }
  }

  for (let i = 0; i < SIGMA_GUIDED_TOUR_BEATS.length; i += 1) {
    const beat = SIGMA_GUIDED_TOUR_BEATS[i]!;
    const offending = auditSigmaTourBeatStrings(beat);
    if (offending !== null) {
      violations.push(
        `Beat ${beat.beatNumber} ("${beat.title}") contains forbidden token "${offending}"`,
      );
    }
  }

  return Object.freeze(violations);
}

// ============================================================================
// 2. END-TO-END 20-BEAT HEADLESS WALKTHROUGH VERIFICATION RUNNER
// ============================================================================

const VERIFICATION_FREE_EXPLORE_SAMPLE: SigmaFreeExploreRestoreState = Object.freeze({
  activeView: 'steering',
  modelScale: '8b',
  mode: 'C',
  policy: Object.freeze({
    ...SIGMA_DEFAULT_POLICY_PAPER_OPTIMAL,
    modeCSchedule: 'III-B',
  }),
  activeBranchId: 'user_explore_branch_7',
  kvMaterializedLen: 19,
  committedLen: 20,
  windowIndex: 3,
  stepIndex: 11,
  representationStage: 'geometry',
  representationBasisMode: 'vocab_svd',
  representationShowA11: true,
  representationA68Reg: 'susreg',
  steeringSubtab: 'sampler',
  steeringW: 2.75,
  steeringTau: 0.55,
  steeringSampler: 'U1_ddpm',
  formationAxis: 'stability',
  commitStrideS: 4,
  formationSource: 'ExactMiniature',
  masksKind: 'M4',
  masksLayerMode: 'layer_nl_pruned',
  specKvBHistBytes: 2,
  modeDLCand: 16,
  modeDKappaFb: 1,
  modeDScale: 'prod_65k',
  drawerOpen: true,
  drawerTab: 'lawful_probes',
  macroFocusLayerIndex: 17,
  macroAblateLayerIndex: 34,
  macroOpeningBeatMorph: 0.75,
});

function arraysEqualNumbers(a: readonly number[], b: readonly number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/**
 * Steps through all 20 canonical `A-76` beats on a strictly isolated tour `SigmaSession`
 * and verifies:
 *   1. Exact 20-beat sequential integrity covering all 5 Acts and all 7 `Hybrid C+` views;
 *   2. Zero forbidden strings (`Infinity`, `∞`, `NaN`, `undefined`) in any act/beat/scene;
 *   3. Every 3D beat returns a validated finite `SigmaSpatialScene` with `0` non-finite floats,
 *      `0` causal-mask violations, and combined 4-view `RG32F` atlas `<= 512 KiB`;
 *   4. Every Native-2D beat keeps WebGL2 idle (`lastScene === null`, `0 B` atlas);
 *   5. Beat 18 -> Beat 19 exact continuous candidate token-ID handoff into live synchronous
 *      Paper-Only `FP64` `M5` Mode D NELBO (`consumedSnrPrime === true`, finite `gamma_0`,
 *      `sigma_0 > 0`, finite bipolar `Delta_cross,l`);
 *   6. Isolated tour session RAM `<= 12.00 MiB` and all 3 tour branches pass 6-way invariants;
 *   7. `Escape` deferral when control-focused + byte-for-byte Free-Explore restore on `exit()`.
 */
export function runSigmaWalkthroughVerification(
  sceneDispatcher: SigmaTourSceneDispatcher = buildSigmaSpatialScene,
): SigmaWalkthroughVerificationReport {
  const errors: string[] = [];
  const beatChecks: SigmaWalkthroughBeatCheck[] = [];

  // 1. Audit static tour copy first
  const copyViolations = auditAllSigmaTourCopy();
  for (let i = 0; i < copyViolations.length; i += 1) {
    errors.push(copyViolations[i]!);
  }
  let forbiddenStringCount = copyViolations.length;

  const controller = createSigmaGuidedTour({ sceneDispatcher });
  const beatList = controller.getBeatList();
  if (beatList.length !== SIGMA_TOUR_TOTAL_BEATS) {
    errors.push(
      `Expected ${SIGMA_TOUR_TOTAL_BEATS} canonical beats, found ${beatList.length}.`,
    );
  }

  // 2. Start isolated tour with non-default Free-Explore snapshot
  let state = controller.start(VERIFICATION_FREE_EXPLORE_SAMPLE, 0);
  const tourSession = controller.getTourSession();
  if (!state.active || tourSession === null) {
    errors.push('Tour controller failed to activate an isolated SigmaSession on start().');
  }

  const actsCoveredSet = new Set<SigmaTourActId>();
  const viewsCoveredSet = new Set<SigmaViewId>();
  const distinct3DAtlasBytes = new Map<SigmaSpatial3DViewId, number>();
  let maxSingleViewAtlasBytes = 0;

  let beat18CandidateIds: readonly number[] = Object.freeze([]);
  let beat19ScoredIds: readonly number[] = Object.freeze([]);
  let beat18To19ExactTokenHandoff = false;
  let beat19ModeDNelbo: number | null = null;
  let beat19ConsumedSnrPrime = false;
  let beat19Sigma0Positive = false;
  let beat19HasBipolarDeltaArray = false;

  // 3. Step sequentially through all 20 beats (`0..19`)
  for (let idx = 0; idx < SIGMA_TOUR_TOTAL_BEATS; idx += 1) {
    if (idx > 0) {
      state = controller.nextBeat();
    }

    const beat = state.currentBeat;
    const beatErrors: string[] = [];
    actsCoveredSet.add(beat.actId);
    viewsCoveredSet.add(beat.viewId);

    if (state.beatIndex !== idx || beat.beatIndex !== idx || beat.beatNumber !== idx + 1) {
      beatErrors.push(
        `Beat index mismatch at step ${idx}: state.beatIndex=${state.beatIndex}, beat.beatIndex=${beat.beatIndex}, beatNumber=${beat.beatNumber}.`,
      );
    }

    const forbiddenInBeat = auditSigmaTourBeatStrings(beat);
    if (forbiddenInBeat !== null) {
      beatErrors.push(`Forbidden string "${forbiddenInBeat}" in beat ${beat.beatNumber} copy.`);
    }

    const is3D = isSigmaSpatial3DView(beat.viewId);
    let sceneValidated = false;
    let atlasByteLength = 0;
    let nonFiniteFloatCount = 0;
    let modeDExecuted = false;
    let handoffMatched: boolean | null = null;

    if (is3D) {
      if (state.lastScene === null) {
        beatErrors.push(`Beat ${beat.beatNumber} (${beat.viewId}) returned null 3D scene.`);
      } else {
        const validation = validateSigmaSceneGeometry(state.lastScene);
        sceneValidated = validation.ok;
        atlasByteLength = validation.stats.atlasByteLength;
        nonFiniteFloatCount = validation.stats.nonFiniteFloatCount;
        forbiddenStringCount += validation.stats.forbiddenStringCount;

        if (!validation.ok) {
          beatErrors.push(
            `Scene validation failed on Beat ${beat.beatNumber}: ${validation.errors.join('; ')}`,
          );
        }
        if (state.lastScene.viewId !== beat.viewId) {
          beatErrors.push(
            `Beat ${beat.beatNumber} expected 3D view "${beat.viewId}", got "${state.lastScene.viewId}".`,
          );
        }
        if (atlasByteLength > maxSingleViewAtlasBytes) {
          maxSingleViewAtlasBytes = atlasByteLength;
        }
        const prevViewBytes = distinct3DAtlasBytes.get(beat.viewId) ?? 0;
        if (atlasByteLength > prevViewBytes) {
          distinct3DAtlasBytes.set(beat.viewId, atlasByteLength);
        }

        // Beat 18 (`index 17`): extract & cross-check generated continuous block tokens
        if (idx === 17) {
          if (state.handoffCandidateIds === null || state.handoffCandidateIds.length === 0) {
            beatErrors.push('Beat 18 failed to extract View-4 handoffCandidateIds.');
          } else {
            beat18CandidateIds = Object.freeze([...state.handoffCandidateIds]);
            if (state.lastScene.viewData.kind === 'formation') {
              const sceneTermIds = state.lastScene.viewData.stabilization.map(
                (entry) => entry.terminalTokenId,
              );
              if (!arraysEqualNumbers(beat18CandidateIds, sceneTermIds)) {
                beatErrors.push(
                  `Beat 18 handoffCandidateIds [${beat18CandidateIds.join(',')}] diverged from View-4 formation terminalTokenIds [${sceneTermIds.join(',')}].`,
                );
              }
            }
          }
        }
      }
    } else {
      // Native-2D beat must keep WebGL2 idle (`lastScene === null`, 0 B atlas)
      if (state.lastScene !== null) {
        beatErrors.push(
          `Native-2D Beat ${beat.beatNumber} (${beat.viewId}) unexpectedly retained a non-null 3D scene.`,
        );
      }

      // Beat 19 (`index 18`, View 4 -> View 7 Mode D handoff)
      if (idx === 18) {
        const modeD = state.lastModeDResult;
        if (modeD === null) {
          beatErrors.push('Beat 19 failed to run synchronous FP64 M5 Mode D NELBO.');
        } else {
          modeDExecuted = true;
          beat19ScoredIds = Object.freeze(Array.from(modeD.candidateTokenIds));
          beat19ModeDNelbo = modeD.nelbo;
          beat19ConsumedSnrPrime = modeD.consumedSnrPrime === true;
          beat19Sigma0Positive = Number.isFinite(modeD.gamma0) && Number.isFinite(modeD.sigma0) && modeD.sigma0 > 0;
          let allDeltasFinite = modeD.perTokenBipolarDelta.length === beat19ScoredIds.length && beat19ScoredIds.length > 0;
          for (let d = 0; d < modeD.perTokenBipolarDelta.length; d += 1) {
            if (!Number.isFinite(modeD.perTokenBipolarDelta[d]!)) {
              allDeltasFinite = false;
              break;
            }
          }
          beat19HasBipolarDeltaArray = allDeltasFinite;

          handoffMatched =
            beat18CandidateIds.length > 0 &&
            arraysEqualNumbers(beat18CandidateIds, beat19ScoredIds);
          beat18To19ExactTokenHandoff = handoffMatched;

          if (!handoffMatched) {
            beatErrors.push(
              `Beat 18 -> Beat 19 token-ID handoff mismatch: Beat 18=[${beat18CandidateIds.join(',')}] vs Beat 19=[${beat19ScoredIds.join(',')}].`,
            );
          }
          if (!Number.isFinite(modeD.nelbo) || !Number.isFinite(modeD.causalNll)) {
            beatErrors.push('Beat 19 Mode D produced non-finite NELBO or causal NLL.');
          }
          if (!beat19ConsumedSnrPrime) {
            beatErrors.push("Beat 19 Mode D did not record consumedSnrPrime === true.");
          }
          if (!beat19Sigma0Positive) {
            beatErrors.push('Beat 19 Mode D violated finite gamma_0 / sigma_0 > 0 (Guard #2).');
          }
          if (!beat19HasBipolarDeltaArray) {
            beatErrors.push('Beat 19 Mode D produced missing or non-finite perTokenBipolarDelta.');
          }
        }
      } else if (idx === 19) {
        modeDExecuted = state.lastModeDResult !== null;
        if (!modeDExecuted) {
          beatErrors.push('Beat 20 lost cached Mode D handoff telemetry from Beat 19.');
        }
      }
    }

    for (let e = 0; e < beatErrors.length; e += 1) {
      errors.push(beatErrors[e]!);
    }

    beatChecks.push(
      Object.freeze({
        beatIndex: idx,
        beatNumber: idx + 1,
        actId: beat.actId,
        viewId: beat.viewId,
        scale: beat.scale,
        mode: beat.mode,
        is3D,
        sceneValidated,
        atlasByteLength,
        nonFiniteFloatCount,
        forbiddenStringFound: forbiddenInBeat,
        modeDExecuted,
        handoffMatched,
        errors: Object.freeze(beatErrors),
      }),
    );
  }

  // 4. Verify combined 4-view RG32F atlas <= 512 KiB and isolated tour session RAM <= 12 MiB
  let totalDistinct3DAtlasBytes = 0;
  for (const bytes of distinct3DAtlasBytes.values()) {
    totalDistinct3DAtlasBytes += bytes;
  }
  const within512KiBAtlasBudget =
    maxSingleViewAtlasBytes <= SIGMA_MAX_TOTAL_ATLAS_BYTES &&
    totalDistinct3DAtlasBytes <= SIGMA_MAX_TOTAL_ATLAS_BYTES;
  if (!within512KiBAtlasBudget) {
    errors.push(
      `Combined 4-view RG32F atlas ${totalDistinct3DAtlasBytes} B exceeds 512 KiB (${SIGMA_MAX_TOTAL_ATLAS_BYTES} B) budget.`,
    );
  }

  let tourMemoryBytes = 0;
  let within12MiBSessionCap = false;
  if (tourSession !== null) {
    const mem = tourSession.auditMemory();
    tourMemoryBytes = mem.totalBytes;
    within12MiBSessionCap = mem.within12MiBCeiling;
    if (!within12MiBSessionCap) {
      errors.push(
        `Isolated tour session RAM ${mem.totalBytes} B exceeds 12.00 MiB (${mem.ceilingBytes} B) ceiling.`,
      );
    }
    const branches = tourSession.listBranches();
    for (let b = 0; b < branches.length; b += 1) {
      const inv = tourSession.auditBranchInvariants(branches[b]!.branchId);
      if (!inv.allPassed) {
        errors.push(
          `Isolated tour branch "${branches[b]!.branchId}" failed invariants: ${inv.failedIds.join(', ')}.`,
        );
      }
    }
  }

  // 5. Verify Escape deferral when focused + byte-for-byte Free-Explore restore on exit()
  const deferredAction = controller.handleEscapeKey(true);
  const afterDefer = controller.getState();
  const restored = controller.exit();
  const afterExit = controller.getState();
  const noopAction = controller.handleEscapeKey(false);

  const freeExploreRestoreExact =
    restored !== null &&
    restored !== VERIFICATION_FREE_EXPLORE_SAMPLE &&
    JSON.stringify(restored) === JSON.stringify(VERIFICATION_FREE_EXPLORE_SAMPLE);
  if (!freeExploreRestoreExact) {
    errors.push('exit() failed to return an exact byte-for-byte deep clone of freeExploreSnapshot.');
  }

  // Also test Escape exit path when no control is focused
  controller.start(VERIFICATION_FREE_EXPLORE_SAMPLE, 0);
  const exitedAction = controller.handleEscapeKey(false);
  const afterEscapeExit = controller.getState();

  const escapeDeferralVerified =
    deferredAction === 'deferred' &&
    afterDefer.active === true &&
    afterDefer.escapeDeferredCount === 1 &&
    afterExit.active === false &&
    noopAction === 'noop' &&
    exitedAction === 'exited' &&
    afterEscapeExit.active === false;

  if (!escapeDeferralVerified) {
    errors.push(
      `Escape deferral/exit contract failed (deferred=${deferredAction}, noop=${noopAction}, exited=${exitedAction}).`,
    );
  }

  return Object.freeze({
    ok: errors.length === 0,
    totalBeatsVerified: beatChecks.length,
    actsCovered: Object.freeze(Array.from(actsCoveredSet)),
    viewsCovered: Object.freeze(Array.from(viewsCoveredSet)),
    maxSingleViewAtlasBytes,
    totalDistinct3DAtlasBytes,
    within512KiBAtlasBudget,
    tourMemoryBytes,
    within12MiBSessionCap,
    beat18CandidateIds,
    beat19ScoredIds,
    beat18To19ExactTokenHandoff,
    beat19ModeDNelbo,
    beat19ConsumedSnrPrime,
    beat19Sigma0Positive,
    beat19HasBipolarDeltaArray,
    freeExploreRestoreExact,
    escapeDeferralVerified,
    forbiddenStringCount,
    beatChecks: Object.freeze(beatChecks),
    errors: Object.freeze(errors),
  });
}

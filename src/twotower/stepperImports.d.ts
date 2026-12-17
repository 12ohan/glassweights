// Vite gives the route-specific step builders their own module identities.
// Tree-shaking keeps these presentation helpers out of Nano's shared chunks.
// The simulator and cutaway builders continue to use their ordinary imports.
declare module '*/moeSim?twoTowerSteps' {
  export const describeRouterPrecision: typeof import('../math/moeSim').describeRouterPrecision;
  export const moeStepperSteps: typeof import('../math/moeSim').moeStepperSteps;
}

declare module '*/outputCutaway?twoTowerSteps' {
  export const outputStepperSteps: typeof import('../scene/outputCutaway').outputStepperSteps;
}

interface Disposable {
  dispose(): void;
}

/** Publish one complete generation. Each pass owns its internal allocations. */
export function ownTwoTowerResources<T>(build: (own: <R extends Disposable>(pass: R) => R) => T) {
  const stack: Disposable[] = [];
  const dispose = () => {
    while (stack.length) stack.pop()!.dispose();
  };
  try {
    const value = build(pass => {
      stack.push(pass);
      return pass;
    });
    return { value, dispose };
  } catch (error) {
    dispose();
    throw error;
  }
}

import { describe, expect, it } from 'vitest';
import { ownTwoTowerResources } from '../src/twotower/app/resources';

describe('TwoTower GPU resource ownership', () => {
  it.each([0, 1, 4, 7])('unwinds every completed pass in reverse on failure at %i', failAt => {
    const disposed: number[] = [];
    expect(() => ownTwoTowerResources(own => {
      for (let i = 0; i < 8; i++) {
        if (i === failAt) throw new Error('setup failed');
        own({ dispose() { disposed.push(i); } });
      }
    })).toThrow('setup failed');
    expect(disposed).toEqual(Array.from({ length: failAt }, (_, i) => failAt - i - 1));
  });

  it('publishes only a complete set and releases it once', () => {
    const disposed: string[] = [];
    const owner = ownTwoTowerResources(own => ({
      first: own({ dispose() { disposed.push('first'); } }),
      last: own({ dispose() { disposed.push('last'); } }),
    }));
    expect(owner.value.first).toBeDefined();
    expect(disposed).toEqual([]);
    owner.dispose();
    owner.dispose();
    expect(disposed).toEqual(['last', 'first']);
  });
});

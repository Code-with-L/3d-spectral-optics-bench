import { describe, expect, it } from 'vitest';
import { PRESETS, loadPresetState } from './presets';
import { decodeSceneFromJson, encodeSceneToJson } from './serialize';

function fileWith(scene: unknown): string {
  return JSON.stringify({ version: 1, scene });
}

function minimalScene(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  const base = loadPresetState('prism-rainbow');
  return {
    v: 1,
    pr: base.presetId,
    p: base.parts.map((p) => ({ id: p.id, kind: p.kind })),
    c: base.camera,
    s: {},
    ...overrides,
  };
}

describe('serialize: JSON scene files', () => {
  it('round-trips every preset through the versioned envelope', () => {
    for (const preset of PRESETS) {
      const scene = loadPresetState(preset.id);
      const decoded = decodeSceneFromJson(encodeSceneToJson(scene));
      expect(decoded, `preset ${preset.id}`).not.toBeNull();
      expect(decoded!.presetId).toBe(scene.presetId);
      expect(decoded!.parts).toEqual(scene.parts);
      expect(decoded!.camera).toEqual(scene.camera);
    }
  });

  it('writes a versioned envelope', () => {
    const parsed = JSON.parse(encodeSceneToJson(loadPresetState('prism-rainbow')));
    expect(parsed.version).toBe(1);
    expect(parsed.scene.v).toBe(1);
    expect(Array.isArray(parsed.scene.p)).toBe(true);
  });

  it('rejects malformed documents', () => {
    const cases = [
      '',
      'not json',
      '{}',
      '[]',
      'null',
      '{"version":2,"scene":{}}',
      '{"version":1}',
      '{"version":1,"scene":null}',
      fileWith({ v: 2, p: [], c: {}, s: {} }),
      fileWith('nope'),
    ];
    for (const c of cases) expect(decodeSceneFromJson(c), JSON.stringify(c)).toBeNull();
  });

  it('shares the strict validation of the hash decoder', () => {
    const base = loadPresetState('prism-rainbow');
    const cases = [
      minimalScene({ p: [] }),
      minimalScene({ p: [{ id: 'x', kind: 'flux-capacitor' }] }),
      minimalScene({ p: [{ kind: 'screen' }] }),
      minimalScene({ p: [{ id: 'x', kind: 'screen', x: null }] }),
      minimalScene({ c: { ...base.camera, target: [0, 1] } }),
      minimalScene({ c: { ...base.camera, yaw: null } }),
      minimalScene({ s: { exposureEV: null } }),
    ];
    for (const c of cases) expect(decodeSceneFromJson(fileWith(c)), JSON.stringify(c)).toBeNull();
  });

  it('accepts a valid minimal scene', () => {
    const decoded = decodeSceneFromJson(fileWith(minimalScene()));
    expect(decoded).not.toBeNull();
    expect(decoded!.parts.length).toBeGreaterThan(0);
  });
});

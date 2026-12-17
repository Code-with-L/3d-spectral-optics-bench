import { describe, expect, it } from 'vitest';
import { PcgRng } from './rng';
import { decodeSceneFromHash, encodeSceneToHash } from './serialize';
import { createPart, loadPresetState, nextPartId, PART_KINDS, PRESETS } from './presets';
import type { SceneState } from './types';

function encodePayload(payload: unknown): string {
  const json = JSON.stringify(payload);
  const b64 = btoa(json).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
  return `#s=${b64}`;
}

function minimalPayload(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  const scene = loadPresetState('prism-rainbow');
  return {
    v: 1,
    pr: scene.presetId,
    p: scene.parts.map((p) => ({ id: p.id, kind: p.kind })),
    c: scene.camera,
    s: {},
    ...overrides,
  };
}

function isStructurallyValid(scene: SceneState | null): boolean {
  if (!scene) return false;
  return (
    typeof scene.presetId === 'string' &&
    Array.isArray(scene.parts) &&
    scene.parts.every((p) => typeof p.id === 'string' && PART_KINDS.includes(p.kind)) &&
    typeof scene.camera === 'object' &&
    Array.isArray(scene.camera.target) &&
    scene.camera.target.length === 3 &&
    typeof scene.settings === 'object'
  );
}

describe('serialize: round-trips', () => {
  it('round-trips every preset losslessly (parts + camera + preset id)', () => {
    for (const preset of PRESETS) {
      const scene = loadPresetState(preset.id);
      const decoded = decodeSceneFromHash(encodeSceneToHash(scene));
      expect(decoded, `preset ${preset.id}`).not.toBeNull();
      expect(decoded!.presetId).toBe(scene.presetId);
      expect(decoded!.parts).toEqual(scene.parts);
      expect(decoded!.camera).toEqual(scene.camera);
    }
  });

  it('preserves URL-unsafe characters in part names', () => {
    const scene = loadPresetState('prism-rainbow');
    scene.parts[0].name = 'Source ⚡ + / % ? # & = ünïcode "quoted"';
    const decoded = decodeSceneFromHash(encodeSceneToHash(scene));
    expect(decoded!.parts[0].name).toBe(scene.parts[0].name);
  });

  it('round-trips a maximal 24-part scene and clamps larger ones', () => {
    const base = loadPresetState('prism-rainbow');
    const parts = Array.from({ length: 24 }, (_, i) => createPart(PART_KINDS[i % PART_KINDS.length]));
    const decoded = decodeSceneFromHash(encodeSceneToHash({ ...base, parts }));
    expect(decoded!.parts.length).toBe(24);

    const oversized = Array.from({ length: 30 }, (_, i) => createPart(PART_KINDS[i % PART_KINDS.length]));
    const clamped = decodeSceneFromHash(encodeSceneToHash({ ...base, parts: oversized }));
    expect(clamped!.parts.length).toBe(24);
  });
});

describe('serialize: invalid payloads return null', () => {
  it('rejects unparseable hashes', () => {
    const cases = ['', '#', '#garbage', '#s=', '#s=!!!', '#s=abc', encodePayload('not an object'), encodePayload(42)];
    for (const c of cases) {
      expect(decodeSceneFromHash(c), JSON.stringify(c)).toBeNull();
    }
  });

  it('rejects wrong version, missing fields, unknown kinds only, and empty parts', () => {
    const cases = [
      minimalPayload({ v: 2 }),
      minimalPayload({ p: 'nope' }),
      minimalPayload({ p: [] }),
      minimalPayload({ p: [{ id: 'x', kind: 'flux-capacitor' }] }),
      minimalPayload({ p: [{ kind: 'screen' }] }), // missing id
    ];
    for (const c of cases) expect(decodeSceneFromHash(encodePayload(c))).toBeNull();
  });

  it('rejects invalid cameras', () => {
    const scene = loadPresetState('prism-rainbow');
    const cases = [
      minimalPayload({ c: undefined }),
      minimalPayload({ c: { ...scene.camera, target: [0, 1] } }),
      minimalPayload({ c: { ...scene.camera, target: [0, null, 0] } }),
      minimalPayload({ c: { ...scene.camera, yaw: null } }),
      minimalPayload({ c: { ...scene.camera, pitch: 'abc' } }),
    ];
    for (const c of cases) expect(decodeSceneFromHash(encodePayload(c))).toBeNull();
  });

  it('rejects null/non-finite numbers in parts and settings', () => {
    const scene = loadPresetState('prism-rainbow');
    const badPart = minimalPayload({ p: [{ id: 'x', kind: 'screen', x: null }] });
    const badCoating = minimalPayload({
      p: [{ id: 'x', kind: 'soap-film', coating: { type: 'custom-film', thicknessNm: null } }],
    });
    const badSettings = minimalPayload({ s: { exposureEV: null } });
    expect(decodeSceneFromHash(encodePayload(badPart))).toBeNull();
    expect(decodeSceneFromHash(encodePayload(badCoating))).toBeNull();
    expect(decodeSceneFromHash(encodePayload(badSettings))).toBeNull();
    expect(decodeSceneFromHash(encodeSceneToHash(scene))).not.toBeNull();
  });

  it('drops unknown kinds but keeps the rest of the scene', () => {
    const scene = loadPresetState('prism-rainbow');
    const payload = minimalPayload({
      p: [
        { id: 'ok', kind: 'screen' },
        { id: 'bad', kind: 'flux-capacitor' },
      ],
    });
    const decoded = decodeSceneFromHash(encodePayload(payload));
    expect(decoded).not.toBeNull();
    expect(decoded!.parts.length).toBe(1);
    expect(decoded!.parts[0].id).toBe('ok');
    expect(decoded!.presetId).toBe(scene.presetId);
  });
});

describe('serialize: deterministic fuzz', () => {
  it('never throws and only returns null or a structurally valid scene (200 seeded cases)', () => {
    const rng = new PcgRng(0xc0ffee);
    const alphabet = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_=#/{}[]"\\:,. ';
    for (let i = 0; i < 200; i++) {
      let s = '#s=';
      const len = Math.floor(rng.next() * 40);
      for (let j = 0; j < len; j++) s += alphabet[Math.floor(rng.next() * alphabet.length)];
      let out: SceneState | null = null;
      expect(() => {
        out = decodeSceneFromHash(s);
      }).not.toThrow();
      if (out !== null) expect(isStructurallyValid(out)).toBe(true);
    }
  });
});

describe('presets: integrity', () => {
  it('every preset has a source, a receiver, and unique part ids', () => {
    expect(PART_KINDS.length).toBe(14);
    for (const preset of PRESETS) {
      const ids = preset.parts.map((p) => p.id);
      expect(new Set(ids).size, `preset ${preset.id} has duplicate ids`).toBe(ids.length);
      expect(
        preset.parts.some((p) => p.kind === 'collimated-source' || p.kind === 'point-source'),
        `preset ${preset.id} has no source`,
      ).toBe(true);
      expect(
        preset.parts.some((p) => p.kind === 'screen'),
        `preset ${preset.id} has no receiver`,
      ).toBe(true);
    }
  });

  it('never issues an id that collides with a decoded scene (p-zz regression)', () => {
    const collidingId = 'p-zz'; // base36 1295, ahead of the current counter
    const scene = loadPresetState('prism-rainbow');
    scene.parts[0].id = collidingId;
    const decoded = decodeSceneFromHash(encodeSceneToHash(scene));
    expect(decoded!.parts[0].id).toBe(collidingId);
    for (let i = 0; i < 2000; i++) {
      expect(nextPartId('p')).not.toBe(collidingId);
    }
  });
});

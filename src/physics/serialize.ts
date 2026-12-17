import { createDefaultSettings, createPart, PART_KINDS, reservePartIds } from './presets';
import type { CameraState, OpticalPart, PartKind, RenderSettings, SceneState } from './types';

interface CompactScene {
  v: 1;
  pr: string;
  p: Partial<OpticalPart>[];
  c: CameraState;
  s: Partial<RenderSettings>;
}

/** Versioned envelope written by `encodeSceneToJson` and accepted by `decodeSceneFromJson`. */
export interface SceneFile {
  version: 1;
  scene: CompactScene;
}

const DEFAULT_KEYS: (keyof OpticalPart)[] = [
  'name',
  'enabled',
  'x',
  'y',
  'z',
  'yaw',
  'tilt',
  'spectrum',
  'power',
  'beamWidth',
  'beamHeight',
  'beamShape',
  'halfAngle',
  'importanceSample',
  'slitWidth',
  'slitHeight',
  'outerSize',
  'size',
  'height',
  'width',
  'apexAngle',
  'r1',
  'r2',
  'thickness',
  'diameter',
  'glass',
  'absorptionScale',
  'metal',
];

const KNOWN_KINDS = new Set<string>(PART_KINDS);

function stripPart(part: OpticalPart): Partial<OpticalPart> {
  const def = createPart(part.kind, { id: part.id });
  const out: Record<string, unknown> = { id: part.id, kind: part.kind };
  for (const k of DEFAULT_KEYS) {
    if (part[k] !== def[k]) out[k] = part[k];
  }
  if (
    part.coating.type !== def.coating.type ||
    part.coating.thicknessNm !== def.coating.thicknessNm ||
    part.coating.index !== def.coating.index ||
    (part.coating.gradientNm ?? 0) !== (def.coating.gradientNm ?? 0)
  ) {
    out.coating = part.coating;
  }
  return out as Partial<OpticalPart>;
}

function toCompact(scene: SceneState): CompactScene {
  return {
    v: 1,
    pr: scene.presetId,
    p: scene.parts.map(stripPart),
    c: scene.camera,
    s: {
      seed: scene.settings.seed,
      maxDepth: scene.settings.maxDepth,
      exposureEV: scene.settings.exposureEV,
      ambientLevel: scene.settings.ambientLevel,
      gamutMap: scene.settings.gamutMap,
      toneMap: scene.settings.toneMap,
      showRays: scene.settings.showRays,
      rayDensity: scene.settings.rayDensity,
      splitRgb: scene.settings.splitRgb,
      splitPos: scene.settings.splitPos,
    },
  };
}

function toBase64Url(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(b64: string): string {
  const pad = b64.length % 4 === 0 ? '' : '='.repeat(4 - (b64.length % 4));
  const bin = atob(b64.replace(/-/g, '+').replace(/_/g, '/') + pad);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

/** True when a JSON payload contains a null or non-finite number anywhere (JSON turns NaN/Infinity into null). */
function hasBadValues(obj: Record<string, unknown>): boolean {
  for (const value of Object.values(obj)) {
    if (value === null) return true;
    if (typeof value === 'number' && !Number.isFinite(value)) return true;
    if (Array.isArray(value)) {
      if (value.some((item) => typeof item !== 'number' || !Number.isFinite(item))) return true;
    } else if (typeof value === 'object' && hasBadValues(value as Record<string, unknown>)) {
      return true;
    }
  }
  return false;
}

function isValidCamera(c: unknown): c is CameraState {
  if (!c || typeof c !== 'object') return false;
  const cam = c as Record<string, unknown>;
  if (!Array.isArray(cam.target) || cam.target.length !== 3) return false;
  for (const [key, value] of Object.entries(cam)) {
    if (key === 'target') {
      if (!cam.target.every((n) => typeof n === 'number' && Number.isFinite(n))) return false;
    } else if (typeof value !== 'number' || !Number.isFinite(value)) {
      return false;
    }
  }
  return true;
}

/**
 * Shared validation + reconstruction for every serialized scene (URL hash or JSON file).
 *
 * Contract: returns `null` for any invalid payload (wrong version, missing fields, invalid
 * camera, null/non-finite numbers). Parts with an unknown kind are dropped; if no parts
 * survive, returns `null`. Never throws.
 */
function decodeCompact(raw: unknown): SceneState | null {
  try {
    const payload = raw as CompactScene;
    if (!payload || payload.v !== 1 || !Array.isArray(payload.p) || !isValidCamera(payload.c)) return null;
    if (payload.s && typeof payload.s === 'object' && hasBadValues(payload.s as unknown as Record<string, unknown>)) {
      return null;
    }
    const items = payload.p.filter((item): item is Partial<OpticalPart> & { kind: PartKind } => {
      if (typeof item?.kind !== 'string' || !KNOWN_KINDS.has(item.kind)) return false;
      if (typeof item.id !== 'string') return false;
      return !hasBadValues(item as unknown as Record<string, unknown>);
    });
    const parts: OpticalPart[] = items.slice(0, 24).map((item) => createPart(item.kind, item));
    if (parts.length === 0) return null;
    reservePartIds(parts.map((p) => p.id));
    const settings: RenderSettings = { ...createDefaultSettings(), ...(payload.s ?? {}) };
    return {
      presetId: payload.pr || 'custom',
      parts,
      camera: payload.c,
      settings,
    };
  } catch {
    return null;
  }
}

export function encodeSceneToHash(scene: SceneState): string {
  return `#s=${toBase64Url(JSON.stringify(toCompact(scene)))}`;
}

/**
 * Decode a scene from a URL hash.
 *
 * Contract: returns `null` for any invalid payload (bad base64/JSON, wrong version,
 * invalid camera, null/non-finite numbers). Parts with an unknown kind are dropped;
 * if no parts survive, returns `null`. Never throws.
 */
export function decodeSceneFromHash(hash: string): SceneState | null {
  try {
    const m = hash.match(/s=([A-Za-z0-9_-]+)/);
    if (!m) return null;
    return decodeCompact(JSON.parse(fromBase64Url(m[1])));
  } catch {
    return null;
  }
}

/** Serialize a scene to the versioned JSON file format (same payload subset as the URL hash). */
export function encodeSceneToJson(scene: SceneState): string {
  const file: SceneFile = { version: 1, scene: toCompact(scene) };
  return JSON.stringify(file, null, 2);
}

/**
 * Decode a scene JSON file. Same contract as `decodeSceneFromHash`: `null` for anything
 * invalid, never throws.
 */
export function decodeSceneFromJson(text: string): SceneState | null {
  try {
    const file = JSON.parse(text) as SceneFile;
    if (!file || file.version !== 1 || !file.scene) return null;
    return decodeCompact(file.scene);
  } catch {
    return null;
  }
}

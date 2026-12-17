import { createDefaultSettings, createPart, loadPresetState } from './presets';
import type { CameraState, OpticalPart, RenderSettings, SceneState } from './types';

interface CompactScene {
  v: 1;
  pr: string;
  p: Partial<OpticalPart>[];
  c: CameraState;
  s: Partial<RenderSettings>;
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

export function encodeSceneToHash(scene: SceneState): string {
  const payload: CompactScene = {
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
  return `#s=${toBase64Url(JSON.stringify(payload))}`;
}

export function decodeSceneFromHash(hash: string): SceneState | null {
  try {
    const m = hash.match(/s=([A-Za-z0-9_-]+)/);
    if (!m) return null;
    const raw = JSON.parse(fromBase64Url(m[1])) as CompactScene;
    if (!raw || raw.v !== 1 || !Array.isArray(raw.p)) return null;
    const parts: OpticalPart[] = raw.p
      .filter((item): item is Partial<OpticalPart> & { kind: OpticalPart['kind'] } => typeof item?.kind === 'string')
      .slice(0, 24)
      .map((item) => createPart(item.kind, item));
    const fallback = loadPresetState(raw.pr || 'prism-rainbow');
    const settings: RenderSettings = { ...createDefaultSettings(), ...(raw.s ?? {}) };
    const camera: CameraState =
      raw.c && Array.isArray(raw.c.target) && raw.c.target.length === 3 ? raw.c : fallback.camera;
    return {
      presetId: raw.pr || 'custom',
      parts: parts.length > 0 ? parts : fallback.parts,
      camera,
      settings,
    };
  } catch {
    return null;
  }
}

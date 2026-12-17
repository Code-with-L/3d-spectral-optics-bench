import type { CameraState, OpticalPart, PartKind, PresetDefinition, RenderSettings, SceneState } from './types';

let idCounter = 100;
const issuedIds = new Set<string>();
export function nextPartId(prefix = 'p'): string {
  let id: string;
  do {
    idCounter += 1;
    id = `${prefix}-${idCounter.toString(36)}`;
  } while (issuedIds.has(id));
  issuedIds.add(id);
  return id;
}

/** Register ids from decoded/imported scenes so future ids can never collide with them. */
export function reservePartIds(ids: Iterable<string>): void {
  for (const id of ids) issuedIds.add(id);
}

export function createDefaultSettings(): RenderSettings {
  return {
    seed: 1337,
    maxDepth: 16,
    exposureEV: 0.4,
    ambientLevel: 0.22,
    photonsPerFrame: 65536,
    gamutMap: 'desaturate',
    toneMap: 'reinhard',
    showRays: true,
    rayDensity: 3,
    splitRgb: false,
    splitPos: 0.5,
    snapMm: 1,
    backendPref: 'auto',
    paused: false,
    screenGrid: true,
  };
}

export function createPart(kind: PartKind, overrides: Partial<OpticalPart> = {}): OpticalPart {
  const base: OpticalPart = {
    id: overrides.id ?? nextPartId(kind.slice(0, 3)),
    name: partDefaultName(kind),
    kind,
    enabled: true,
    x: 250,
    y: 65,
    z: 0,
    yaw: 0,
    tilt: 0,
    spectrum: 'd65',
    power: 1.0,
    beamWidth: 16,
    beamHeight: 16,
    beamShape: 'circle',
    halfAngle: 0,
    importanceSample: true,
    slitWidth: 2.0,
    slitHeight: 28.0,
    outerSize: 64,
    size: 56,
    height: 60,
    width: 170,
    apexAngle: 60,
    r1: 120,
    r2: -120,
    thickness: 8,
    diameter: 46,
    glass: 'nbk7',
    absorptionScale: 1.0,
    metal: 'aluminum',
    coating: { type: 'none', thicknessNm: 420, index: 1.333, gradientNm: 0 },
  };

  switch (kind) {
    case 'collimated-source':
      Object.assign(base, { x: 60, beamWidth: 18, beamHeight: 18, beamShape: 'circle', spectrum: 'd65', halfAngle: 0 });
      break;
    case 'point-source':
      Object.assign(base, {
        x: 60,
        beamWidth: 4,
        beamHeight: 4,
        halfAngle: 26,
        spectrum: 'd65',
        importanceSample: true,
      });
      break;
    case 'slit':
      Object.assign(base, { x: 130, slitWidth: 2.0, slitHeight: 34, outerSize: 70 });
      break;
    case 'aperture-stop':
      Object.assign(base, { x: 150, diameter: 20, outerSize: 68 });
      break;
    case 'equilateral-prism':
      Object.assign(base, { x: 215, size: 60, height: 64, apexAngle: 60, glass: 'nbk7', yaw: 199.32 });
      break;
    case 'right-angle-prism':
      Object.assign(base, { x: 240, size: 46, height: 56, glass: 'nbk7', yaw: 180 });
      break;
    case 'biconvex-lens':
      Object.assign(base, { x: 200, r1: 120, r2: -120, thickness: 9, diameter: 48, glass: 'nbk7' });
      break;
    case 'plano-convex-lens':
      Object.assign(base, { x: 200, r1: 50, r2: 0, thickness: 7, diameter: 40, glass: 'nbk7' });
      break;
    case 'concave-lens':
      Object.assign(base, { x: 260, r1: -120, r2: 120, thickness: 4, diameter: 46, glass: 'nsf11' });
      break;
    case 'ball-lens':
      Object.assign(base, { x: 220, diameter: 42, glass: 'nbk7' });
      break;
    case 'flat-mirror':
      Object.assign(base, { x: 360, diameter: 54, metal: 'silver', yaw: 45 });
      break;
    case 'concave-mirror':
      Object.assign(base, { x: 420, r1: 200, diameter: 74, metal: 'aluminum', yaw: 0 });
      break;
    case 'soap-film':
      Object.assign(base, {
        x: 220,
        diameter: 66,
        yaw: -35,
        coating: { type: 'custom-film', thicknessNm: 520, index: 1.333, gradientNm: 380 },
      });
      break;
    case 'screen':
      Object.assign(base, { x: 420, width: 160, height: 96 });
      break;
  }

  return {
    ...base,
    ...overrides,
    coating: { ...base.coating, ...(overrides.coating ?? {}) },
  };
}

export function partDefaultName(kind: PartKind): string {
  switch (kind) {
    case 'collimated-source':
      return 'Collimated Source';
    case 'point-source':
      return 'Point Source';
    case 'slit':
      return 'Precision Slit';
    case 'aperture-stop':
      return 'Aperture Stop';
    case 'equilateral-prism':
      return 'Equilateral Prism';
    case 'right-angle-prism':
      return 'Right-Angle Prism';
    case 'biconvex-lens':
      return 'Biconvex Lens';
    case 'plano-convex-lens':
      return 'Plano-Convex Lens';
    case 'concave-lens':
      return 'Concave Lens';
    case 'ball-lens':
      return 'Ball Lens';
    case 'flat-mirror':
      return 'Flat Mirror';
    case 'concave-mirror':
      return 'Concave Mirror';
    case 'soap-film':
      return 'Soap Film';
    case 'screen':
      return 'Measurement Screen';
  }
}

export const PART_CATEGORIES: { label: string; items: PartKind[] }[] = [
  { label: 'Sources', items: ['collimated-source', 'point-source'] },
  { label: 'Prisms', items: ['equilateral-prism', 'right-angle-prism'] },
  { label: 'Lenses', items: ['biconvex-lens', 'plano-convex-lens', 'concave-lens', 'ball-lens'] },
  { label: 'Mirrors & Films', items: ['flat-mirror', 'concave-mirror', 'soap-film'] },
  { label: 'Stops & Detectors', items: ['slit', 'aperture-stop', 'screen'] },
];

/** Every part kind, derived from the UI categories (single source of truth). */
export const PART_KINDS: PartKind[] = PART_CATEGORIES.flatMap((c) => c.items);

export const PRESETS: PresetDefinition[] = [
  {
    id: 'prism-rainbow',
    name: 'Prism Rainbow',
    shortDesc: '60° N-SF11 prism at minimum deviation (δ_d = 66.34°) splitting D65 light into a continuous spectrum.',
    exposureEV: 0.4,
    showRays: true,
    rayDensity: 1,
    camera: {
      target: [210, 56, -58],
      yaw: -0.32,
      pitch: 0.42,
      distance: 435,
      fov: 39,
    },
    parts: [
      createPart('collimated-source', {
        id: 'pr-src',
        name: 'D65 Xenon Collimator',
        x: 52,
        y: 65,
        z: 0,
        spectrum: 'd65',
        power: 120,
        beamShape: 'rect',
        beamWidth: 3.4,
        beamHeight: 38,
      }),
      createPart('slit', {
        id: 'pr-slit',
        name: 'Entrance Slit',
        x: 122,
        y: 65,
        z: 0,
        slitWidth: 3.0,
        slitHeight: 38,
        outerSize: 72,
      }),
      createPart('equilateral-prism', {
        id: 'pr-prism',
        name: 'N-SF11 60° Prism',
        x: 205,
        y: 65,
        z: -14,
        size: 64,
        height: 68,
        apexAngle: 60,
        glass: 'nsf11',
        // Minimum deviation at d-line (587.56 nm): i_min = 63.17 deg -> yaw = 180 + 33.17 = 213.17 deg.
        // Slight lateral offset z = -14 mm centers the +X beam squarely on the steep entrance face.
        yaw: 213.17,
      }),
      createPart('screen', {
        id: 'pr-screen',
        name: 'Spectrum Screen',
        x: 280,
        y: 65,
        z: -186,
        // Deflected fan spans ~64.5 deg (720 nm red) to ~75.5 deg (400 nm violet); aim screen at ~69 deg (cyan-green center).
        yaw: 69.0,
        width: 145,
        height: 82,
      }),
    ],
  },
  {
    id: 'chromatic-aberration',
    name: 'Chromatic Aberration',
    shortDesc:
      'Single N-SF11 biconvex singlet showing strong longitudinal colour dispersion between blue and red foci.',
    exposureEV: 0.25,
    showRays: true,
    rayDensity: 5,
    camera: {
      target: [245, 58, 0],
      yaw: -0.52,
      pitch: 0.34,
      distance: 395,
      fov: 38,
    },
    parts: [
      createPart('collimated-source', {
        id: 'ca-src',
        name: 'Equal-Energy Source',
        x: 55,
        y: 65,
        z: 0,
        spectrum: 'equal-energy',
        power: 5,
        beamShape: 'circle',
        beamWidth: 34,
        beamHeight: 34,
      }),
      createPart('biconvex-lens', {
        id: 'ca-lens',
        name: 'N-SF11 Singlet',
        x: 185,
        y: 65,
        z: 0,
        r1: 180,
        r2: -180,
        thickness: 9,
        diameter: 46,
        glass: 'nsf11',
      }),
      createPart('screen', {
        id: 'ca-screen',
        name: 'Focus Screen',
        x: 318,
        y: 65,
        z: 0,
        yaw: 0,
        width: 110,
        height: 90,
      }),
    ],
  },
  {
    id: 'spherical-aberration',
    name: 'Spherical Aberration',
    shortDesc: 'Fast plano-convex N-BK7 lens with an iris stop — narrow the aperture to tighten the caustic core.',
    exposureEV: 0.2,
    showRays: true,
    rayDensity: 5,
    camera: {
      target: [225, 58, 0],
      yaw: -0.52,
      pitch: 0.32,
      distance: 375,
      fov: 38,
    },
    parts: [
      createPart('collimated-source', {
        id: 'sa-src',
        name: '532 nm Laser',
        x: 50,
        y: 65,
        z: 0,
        spectrum: 'laser-532',
        power: 2.0,
        beamShape: 'circle',
        beamWidth: 44,
        beamHeight: 44,
      }),
      createPart('aperture-stop', {
        id: 'sa-stop',
        name: 'Iris Stop',
        x: 138,
        y: 65,
        z: 0,
        diameter: 42,
        outerSize: 76,
      }),
      createPart('plano-convex-lens', {
        id: 'sa-lens',
        name: 'N-BK7 Fast PCX (R=55)',
        x: 195,
        y: 65,
        z: 0,
        r1: 55,
        r2: 0,
        thickness: 12,
        diameter: 50,
        glass: 'nbk7',
        yaw: 180, // plano side first exaggerates classic spherical aberration!
      }),
      createPart('screen', {
        id: 'sa-screen',
        name: 'Circle of Least Confusion',
        x: 282,
        y: 65,
        z: 0,
        yaw: 0,
        width: 100,
        height: 86,
      }),
    ],
  },
  {
    id: 'mirror-caustic',
    name: 'Mirror Caustic',
    shortDesc:
      'Concave spherical Al mirror (R = 200 mm) projecting a sharp cusp-shaped catacaustic with paraxial focus at R/2.',
    exposureEV: 0.35,
    showRays: true,
    rayDensity: 7,
    camera: {
      target: [295, 50, 0],
      yaw: -0.35,
      pitch: 0.72,
      distance: 390,
      fov: 40,
    },
    parts: [
      createPart('collimated-source', {
        id: 'mc-src',
        name: '3200 K Tungsten Lamp',
        x: 65,
        y: 66,
        z: 0,
        spectrum: 'blackbody-3200k',
        power: 160,
        beamShape: 'rect',
        beamWidth: 78,
        beamHeight: 14,
        tilt: 0,
      }),
      createPart('concave-mirror', {
        id: 'mc-mirror',
        name: 'Concave Al Mirror (R=200)',
        x: 410,
        y: 52,
        z: 0,
        r1: 200,
        diameter: 96,
        metal: 'aluminum',
        yaw: 0,
      }),
      createPart('screen', {
        id: 'mc-screen',
        name: 'Horizontal Caustic Card',
        x: 292,
        y: 44,
        z: 0,
        // Tilted flat upward (+Y): front normal -bx = (-cos yaw*cos tilt, -sin tilt, ...) -> tilt = -90 gives +Y!
        yaw: 0,
        tilt: -90,
        width: 130,
        height: 190,
      }),
    ],
  },
  {
    id: 'achromatic-doublet',
    name: 'Achromatic Doublet',
    shortDesc:
      'Matched N-BK7 crown + N-SF11 flint doublet (f ≈ 200 mm) bringing F (486 nm) and C (656 nm) to a common focus.',
    exposureEV: 0.2,
    showRays: true,
    rayDensity: 5,
    camera: {
      target: [275, 58, 0],
      yaw: -0.52,
      pitch: 0.34,
      distance: 420,
      fov: 38,
    },
    parts: [
      createPart('collimated-source', {
        id: 'ad-src',
        name: 'D65 Collimator',
        x: 55,
        y: 65,
        z: 0,
        spectrum: 'd65',
        power: 3.0,
        beamShape: 'circle',
        beamWidth: 32,
        beamHeight: 32,
      }),
      createPart('biconvex-lens', {
        id: 'ad-crown',
        name: 'N-BK7 Crown Element',
        x: 185,
        y: 65,
        z: 0,
        r1: 124.0,
        r2: -124.0,
        thickness: 9.0,
        diameter: 46,
        glass: 'nbk7',
        coating: { type: 'mgf2-550', thicknessNm: 99.64, index: 1.38 },
      }),
      createPart('concave-lens', {
        id: 'ad-flint',
        name: 'N-SF11 Flint Element',
        x: 192.05, // touches right behind crown with 0.05 mm air gap (4.5 + 0.05 + 2.5 = 7.05)
        y: 65,
        z: 0,
        r1: -124.0,
        r2: -262.2,
        thickness: 5.0,
        diameter: 46,
        glass: 'nsf11',
        coating: { type: 'mgf2-550', thicknessNm: 99.64, index: 1.38 },
      }),
      createPart('screen', {
        id: 'ad-screen',
        name: 'Achromatic Focus Screen',
        x: 382,
        y: 65,
        z: 0,
        yaw: 0,
        width: 110,
        height: 90,
      }),
    ],
  },
  {
    id: 'soap-film',
    name: 'Soap Film Interference',
    shortDesc:
      'Freestanding thin film (Airy s/p interference) projecting reflected & complementary transmitted fringes.',
    exposureEV: 0.4,
    showRays: true,
    rayDensity: 3,
    camera: {
      target: [230, 58, -42],
      yaw: -0.06,
      pitch: 0.38,
      distance: 425,
      fov: 39,
    },
    parts: [
      createPart('collimated-source', {
        id: 'sf-src',
        name: 'D65 White Source',
        x: 55,
        y: 65,
        z: 0,
        spectrum: 'd65',
        power: 160,
        beamShape: 'rect',
        beamWidth: 26,
        beamHeight: 54,
      }),
      createPart('soap-film', {
        id: 'sf-film',
        name: 'Soap Film Ring',
        x: 220,
        y: 65,
        z: 0,
        diameter: 74,
        // Normal -bx facing (-cos yaw, 0, +sin yaw). yaw = +32 tilts normal toward (-0.848, 0, +0.530)?
        // Wait: to reflect +X toward -Z (back-left), normal must point toward (-X, 0, -Z) -> yaw = -32!
        yaw: -32,
        coating: { type: 'custom-film', thicknessNm: 540, index: 1.333, gradientNm: 520 },
      }),
      createPart('screen', {
        id: 'sf-refl',
        name: 'Reflected Fringes',
        x: 155,
        y: 65,
        z: -130,
        // Reflected ray goes along (cos(180-64), 0, -sin(64)) = (-0.438, 0, -0.899) -> yaw = 116 deg!
        yaw: 116,
        width: 140,
        height: 96,
      }),
      createPart('screen', {
        id: 'sf-trans',
        name: 'Transmitted Fringes',
        x: 395,
        y: 65,
        z: 0,
        yaw: 0,
        width: 110,
        height: 92,
      }),
    ],
  },
];

export function cloneCamera(c: CameraState): CameraState {
  return { ...c, target: [c.target[0], c.target[1], c.target[2]] };
}

export function clonePart(p: OpticalPart): OpticalPart {
  return { ...p, coating: { ...p.coating } };
}

export function cloneSceneState(s: SceneState): SceneState {
  return {
    presetId: s.presetId,
    parts: s.parts.map(clonePart),
    camera: cloneCamera(s.camera),
    settings: { ...s.settings },
  };
}

export function loadPresetState(presetId: string, prevSettings?: Partial<RenderSettings>): SceneState {
  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];
  const settings = createDefaultSettings();
  if (prevSettings) {
    Object.assign(settings, prevSettings);
  }
  if (preset.exposureEV !== undefined) settings.exposureEV = preset.exposureEV;
  if (preset.showRays !== undefined) settings.showRays = preset.showRays;
  if (preset.rayDensity !== undefined) settings.rayDensity = preset.rayDensity;
  if (preset.splitRgb !== undefined) settings.splitRgb = preset.splitRgb;
  return {
    presetId: preset.id,
    parts: preset.parts.map(clonePart),
    camera: cloneCamera(preset.camera),
    settings,
  };
}

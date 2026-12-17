import { runClosedCavityEnergyTest, traceDeterministicRay } from './cpuTracer';
import { fresnelDielectric, fresnelThinFilm } from './fresnel';
import {
  GLASS_BY_ID,
  MGF2_INDEX,
  MGF2_QW_550_NM,
  abbeNumberVd,
  glassIndexOfRefraction,
  sellmeierN,
} from './materials';
import { RAD2DEG, dot3 } from './math3d';
import { createPart } from './presets';
import type { GlassId, OpticalPart, ValidationRow } from './types';

export interface GpuParityResult {
  tested: boolean;
  backend: string;
  cpuUvU: number;
  gpuUvU: number;
  errorMm: number;
  note: string;
}

/** Measure 60-degree prism minimum deviation by actual 3D CPU ray tracing (never the shortcut formula). */
export function measurePrismMinDeviationDeg(glass: GlassId, lambdaNm: number): {
  measuredDeg: number;
  expectedDeg: number;
} {
  const n = glassIndexOfRefraction(glass, lambdaNm);
  const iMinRad = Math.asin(n * Math.sin(Math.PI / 6)); // A = 60 deg -> A/2 = 30 deg
  const expectedDeg = (2 * iMinRad - Math.PI / 3) * RAD2DEG;
  const iMinDeg = iMinRad * RAD2DEG;

  // At yaw = 0, left face normal is (-cos 30, 0, -sin 30).
  // Rotating by yaw = -(iMinDeg - 30) gives -d.n = cos(iMinDeg) for +X ray.
  const size = 80;
  const yawDeg = -(iMinDeg - 30);
  const prism: OpticalPart = createPart('equilateral-prism', {
    x: 0,
    y: 0,
    z: 0,
    size,
    height: 80,
    apexAngle: 60,
    glass,
    yaw: yawDeg,
    tilt: 0,
    absorptionScale: 0,
  });

  // Aim horizontally at the midpoint of the entrance face so high-index glasses (e.g. N-SF11, i_min > 60 deg)
  // enter cleanly through the left optical face rather than the base face.
  const yawRad = (yawDeg * Math.PI) / 180;
  const midLocalX = -size * 0.25;
  const midLocalZ = -(size * Math.sqrt(3)) / 12;
  const midWorldZ = -midLocalX * Math.sin(yawRad) + midLocalZ * Math.cos(yawRad);

  const res = traceDeterministicRay(
    { origin: [-150, 0, midWorldZ], dir: [1, 0, 0] },
    [prism],
    lambdaNm,
    { maxDepth: 8, includeBench: false, branchReflections: false }
  );
  const cosDev = Math.max(-1, Math.min(1, dot3([1, 0, 0], res.exitDir)));
  return { measuredDeg: Math.acos(cosDev) * RAD2DEG, expectedDeg };
}

/** Measure paraxial back focal length of a thin plano-convex N-BK7 lens (R = 50 mm) via 3D CSG ray trace. */
export function measureThinPcxFocusMm(lambdaNm: number): { measuredMm: number; expectedMm: number } {
  const R = 50.0;
  const n = glassIndexOfRefraction('nbk7', lambdaNm);
  const expectedMm = R / (n - 1.0);
  const tc = 0.05; // 50 um thin lens so principal plane offset is ~0.017 mm
  const yParax = 0.05; // 50 um off-axis paraxial ray

  const lens: OpticalPart = createPart('plano-convex-lens', {
    x: 0,
    y: 0,
    z: 0,
    r1: R,
    r2: 0,
    thickness: tc,
    diameter: 30,
    glass: 'nbk7',
    yaw: 0,
    tilt: 0,
    absorptionScale: 0,
  });

  const res = traceDeterministicRay(
    { origin: [-50, yParax, 0], dir: [1, 0, 0] },
    [lens],
    lambdaNm,
    { maxDepth: 8, includeBench: false, branchReflections: false }
  );
  // Find X intercept where ray crosses y = 0, measured from front vertex (principal plane H2 = tc/2 - tc/n ≈ -0.008)
  const tCross = -res.exitOrigin[1] / res.exitDir[1];
  const xCross = res.exitOrigin[0] + res.exitDir[0] * tCross;
  // Principal plane H2 for curved-first PCX lens lies near the curved vertex x = -tc/2
  const measuredMm = xCross - (-tc * 0.5);
  return { measuredMm, expectedMm };
}

/** Measure concave spherical mirror (R = 200 mm) paraxial focus & marginal caustic shift. */
export function measureConcaveMirrorFocus(): {
  paraxialMm: number;
  expectedMm: number;
  marginalMm: number;
  hasCuspShift: boolean;
} {
  const R = 200.0;
  const mirror: OpticalPart = createPart('concave-mirror', {
    x: 0,
    y: 0,
    z: 0,
    r1: R,
    diameter: 120,
    metal: 'ideal',
    yaw: 0,
    tilt: 0,
  });

  const traceAt = (y: number) => {
    const res = traceDeterministicRay(
      { origin: [-250, y, 0], dir: [1, 0, 0] },
      [mirror],
      550,
      { maxDepth: 4, includeBench: false, branchReflections: false }
    );
    const tCross = -res.exitOrigin[1] / res.exitDir[1];
    const xCross = res.exitOrigin[0] + res.exitDir[0] * tCross;
    return -xCross; // distance in front of vertex x = 0
  };

  const paraxialMm = traceAt(0.05);
  const marginalMm = traceAt(45.0);
  // Exact spherical aberration longitudinal formula: f(y) = R * (1 - 1 / (2 * cos theta)), sin theta = y / R
  return {
    paraxialMm,
    expectedMm: R * 0.5,
    marginalMm,
    hasCuspShift: marginalMm < paraxialMm - 2.0,
  };
}

/** Build the deterministic single-prism scene used for GPU-vs-CPU photon centroid parity checks. */
export function buildGpuParityScene(): { parts: OpticalPart[]; expectedCpuU: number } {
  const n = glassIndexOfRefraction('nsf11', 532.0);
  const iMinDeg = Math.asin(n * 0.5) * RAD2DEG;
  const yawDeg = 180 + (iMinDeg - 30);
  const parts: OpticalPart[] = [
    createPart('collimated-source', {
      id: 'val-src',
      x: 50,
      y: 65,
      z: 0,
      spectrum: 'laser-532',
      power: 10,
      beamShape: 'rect',
      beamWidth: 2,
      beamHeight: 8,
    }),
    createPart('equilateral-prism', {
      id: 'val-prism',
      x: 205,
      y: 65,
      z: -14,
      size: 64,
      height: 64,
      apexAngle: 60,
      glass: 'nsf11',
      yaw: yawDeg,
      absorptionScale: 0,
    }),
    createPart('screen', {
      id: 'val-screen',
      x: 288,
      y: 65,
      z: -175,
      yaw: 67.5,
      width: 200,
      height: 80,
    }),
  ];
  const res = traceDeterministicRay(
    { origin: [50.1, 65, 0], dir: [1, 0, 0] },
    parts,
    532.0,
    { maxDepth: 8, includeBench: false, branchReflections: false }
  );
  return { parts, expectedCpuU: res.hitScreen ? res.screenUv[0] : 0.5 };
}

export function runValidationSuite(gpuParity?: GpuParityResult): ValidationRow[] {
  const rows: ValidationRow[] = [];

  // 1. Sellmeier n_d & Abbe V_d
  const nbk7 = GLASS_BY_ID.nbk7;
  const nbk7Nd = sellmeierN(nbk7, 587.5618);
  const nbk7Vd = abbeNumberVd(nbk7);
  rows.push({
    id: 'nbk7-nd',
    category: 'Dispersion',
    label: 'N-BK7 index n_d (587.56 nm)',
    expected: '1.5168',
    measured: nbk7Nd.toFixed(5),
    error: `${((nbk7Nd - 1.5168) * 1e4 >= 0 ? '+' : '') + ((nbk7Nd - 1.5168) * 1e4).toFixed(2)}e-4`,
    tolerance: '±0.0001',
    status: Math.abs(nbk7Nd - 1.5168) <= 0.0001 ? 'pass' : 'fail',
  });
  rows.push({
    id: 'nbk7-vd',
    category: 'Dispersion',
    label: 'N-BK7 Abbe number V_d',
    expected: '64.17',
    measured: nbk7Vd.toFixed(3),
    error: `${(nbk7Vd - 64.17 >= 0 ? '+' : '') + (nbk7Vd - 64.17).toFixed(3)}`,
    tolerance: '±0.02',
    status: Math.abs(nbk7Vd - 64.17) <= 0.02 ? 'pass' : 'fail',
  });

  const nsf11 = GLASS_BY_ID.nsf11;
  const nsf11Nd = sellmeierN(nsf11, 587.5618);
  const nsf11Vd = abbeNumberVd(nsf11);
  rows.push({
    id: 'nsf11-nd',
    category: 'Dispersion',
    label: 'N-SF11 index n_d (587.56 nm)',
    expected: '1.7847',
    measured: nsf11Nd.toFixed(5),
    error: `${((nsf11Nd - 1.7847) * 1e4 >= 0 ? '+' : '') + ((nsf11Nd - 1.7847) * 1e4).toFixed(2)}e-4`,
    tolerance: '±0.0001',
    status: Math.abs(nsf11Nd - 1.7847) <= 0.0001 ? 'pass' : 'fail',
  });
  rows.push({
    id: 'nsf11-vd',
    category: 'Dispersion',
    label: 'N-SF11 Abbe number V_d',
    expected: '25.68',
    measured: nsf11Vd.toFixed(3),
    error: `${(nsf11Vd - 25.68 >= 0 ? '+' : '') + (nsf11Vd - 25.68).toFixed(3)}`,
    tolerance: '±0.02',
    status: Math.abs(nsf11Vd - 25.68) <= 0.02 ? 'pass' : 'fail',
  });

  // 2. 60-degree prism minimum deviation
  const prismCases: [GlassId, string, number, number][] = [
    ['nbk7', 'N-BK7', 486.13, 39.14],
    ['nbk7', 'N-BK7', 587.56, 38.65],
    ['nbk7', 'N-BK7', 656.27, 38.43],
    ['nsf11', 'N-SF11', 486.13, 69.18],
    ['nsf11', 'N-SF11', 587.56, 66.34],
    ['nsf11', 'N-SF11', 656.27, 65.24],
  ];
  for (const [glass, name, nm, refDeg] of prismCases) {
    const { measuredDeg } = measurePrismMinDeviationDeg(glass, nm);
    const err = measuredDeg - refDeg;
    rows.push({
      id: `prism-${glass}-${nm}`,
      category: 'Prism',
      label: `60° ${name} δ_min @ ${nm} nm`,
      expected: `${refDeg.toFixed(2)}°`,
      measured: `${measuredDeg.toFixed(3)}°`,
      error: `${(err >= 0 ? '+' : '') + err.toFixed(3)}°`,
      tolerance: '±0.02°',
      status: Math.abs(err) <= 0.02 ? 'pass' : 'fail',
    });
  }

  // 3. Thin plano-convex N-BK7 lens R = 50 mm
  const lensCases: [number, number][] = [
    [486.13, 95.72],
    [587.56, 96.75],
    [656.27, 97.22],
  ];
  for (const [nm, refMm] of lensCases) {
    const { measuredMm } = measureThinPcxFocusMm(nm);
    const err = measuredMm - refMm;
    rows.push({
      id: `lens-pcx-${nm}`,
      category: 'Lens',
      label: `PCX N-BK7 R=50 f @ ${nm} nm`,
      expected: `${refMm.toFixed(2)} mm`,
      measured: `${measuredMm.toFixed(3)} mm`,
      error: `${(err >= 0 ? '+' : '') + err.toFixed(3)} mm`,
      tolerance: '±0.05 mm',
      status: Math.abs(err) <= 0.05 ? 'pass' : 'fail',
    });
  }

  // 4. Reflectance at 550 nm normal incidence
  const n550 = glassIndexOfRefraction('nbk7', 550);
  const rBare = fresnelDielectric(1.0, 1.0, n550) * 100;
  rows.push({
    id: 'refl-bare-nbk7',
    category: 'Thin Film & Fresnel',
    label: 'Bare N-BK7 R @ 550 nm (0°)',
    expected: '4.24%',
    measured: `${rBare.toFixed(3)}%`,
    error: `${(rBare - 4.24 >= 0 ? '+' : '') + (rBare - 4.24).toFixed(3)}%`,
    tolerance: '±0.02%',
    status: Math.abs(rBare - 4.24) <= 0.02 ? 'pass' : 'fail',
  });
  const rMgf2 = fresnelThinFilm(1.0, 1.0, MGF2_INDEX, MGF2_QW_550_NM, n550, 0, 550) * 100;
  rows.push({
    id: 'refl-mgf2-nbk7',
    category: 'Thin Film & Fresnel',
    label: 'MgF₂ λ/4 (n=1.38) R @ 550 nm',
    expected: '1.27%',
    measured: `${rMgf2.toFixed(3)}%`,
    error: `${(rMgf2 - 1.27 >= 0 ? '+' : '') + (rMgf2 - 1.27).toFixed(3)}%`,
    tolerance: '±0.02%',
    status: Math.abs(rMgf2 - 1.27) <= 0.02 ? 'pass' : 'fail',
  });

  // 5. Concave spherical mirror R = 200 mm
  const mir = measureConcaveMirrorFocus();
  const mirErr = mir.paraxialMm - mir.expectedMm;
  rows.push({
    id: 'mirror-paraxial',
    category: 'Mirror',
    label: 'Concave mirror (R=200) f = R/2',
    expected: '100.00 mm',
    measured: `${mir.paraxialMm.toFixed(3)} mm`,
    error: `${(mirErr >= 0 ? '+' : '') + mirErr.toFixed(3)} mm`,
    tolerance: '±0.05 mm',
    status: Math.abs(mirErr) <= 0.05 ? 'pass' : 'fail',
    note: `Marginal ray (y=45 mm) crosses at ${mir.marginalMm.toFixed(2)} mm (longitudinal spherical aberration / cusp caustic).`,
  });
  rows.push({
    id: 'mirror-cusp',
    category: 'Mirror',
    label: 'Concave mirror cusp caustic',
    expected: 'f_marg < R/2',
    measured: `${mir.marginalMm.toFixed(2)} mm`,
    error: `${(mir.marginalMm - mir.paraxialMm).toFixed(2)} mm`,
    tolerance: 'Δ < -2.0 mm',
    status: mir.hasCuspShift ? 'pass' : 'fail',
  });

  // 6. Closed lossless cavity energy conservation
  const energy = runClosedCavityEnergyTest(12000, 42, 48);
  const pctErr = (energy.ratio - 1.0) * 100;
  rows.push({
    id: 'energy-conservation',
    category: 'Conservation',
    label: 'Closed lossless cavity flux ratio',
    expected: '100.00%',
    measured: `${(energy.ratio * 100).toFixed(3)}%`,
    error: `${(pctErr >= 0 ? '+' : '') + pctErr.toFixed(3)}%`,
    tolerance: '±0.50%',
    status: Math.abs(pctErr) <= 0.5 ? 'pass' : 'fail',
    note: `12,000 photons through MgF₂-coated lossless N-SF11 ball; ${energy.lostToDepth} hit depth cap.`,
  });

  // 7. GPU vs CPU parity (never faked — explicitly marked unverified unless executed)
  if (gpuParity && gpuParity.tested) {
    rows.push({
      id: 'gpu-cpu-parity',
      category: 'GPU Parity',
      label: `GPU (${gpuParity.backend}) vs CPU prism spot`,
      expected: `u = ${gpuParity.cpuUvU.toFixed(4)}`,
      measured: `u = ${gpuParity.gpuUvU.toFixed(4)}`,
      error: `${gpuParity.errorMm >= 0 ? '+' : ''}${gpuParity.errorMm.toFixed(2)} mm`,
      tolerance: '±1.50 mm',
      status: Math.abs(gpuParity.errorMm) <= 1.5 ? 'pass' : 'fail',
      note: gpuParity.note,
    });
  } else {
    rows.push({
      id: 'gpu-cpu-parity',
      category: 'GPU Parity',
      label: 'GPU vs CPU prism spot parity',
      expected: 'Run on GPU',
      measured: 'Not run yet',
      error: '—',
      tolerance: '±1.50 mm',
      status: 'unverified',
      note: gpuParity?.note ?? 'Click "Run GPU Check" on a WebGPU/WebGL2 browser to compare live GPU photon centroid against CPU reference.',
    });
  }

  return rows;
}

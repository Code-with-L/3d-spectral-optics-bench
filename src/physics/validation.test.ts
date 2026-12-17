import { describe, expect, it } from 'vitest';
import {
  CIE_Y_INTEGRAL,
  LAMBDA_MIN,
  LAMBDA_SPAN,
  evaluateSpectrumPdf,
  sampleSpectrum,
  wavelengthToCieXYZ,
  xyzToLinearSrgb,
} from './color';
import { runClosedCavityEnergyTest, traceDeterministicRay } from './cpuTracer';
import { fresnelConductor, fresnelDielectric, fresnelThinFilm } from './fresnel';
import {
  GLASS_BY_ID,
  MGF2_INDEX,
  MGF2_QW_550_NM,
  abbeNumberVd,
  glassIndexOfRefraction,
  metalComplexIndex,
  sellmeierN,
} from './materials';
import { PRESETS, loadPresetState } from './presets';
import { PcgRng } from './rng';
import { decodeSceneFromHash, encodeSceneToHash } from './serialize';
import {
  buildGpuParityScene,
  measureConcaveMirrorFocus,
  measurePrismMinDeviationDeg,
  measureThinPcxFocusMm,
  runValidationSuite,
} from './validation';

describe('Spectral Bench — Physics Verification (Milestone 1)', () => {
  it('computes exact Sellmeier n_d and Abbe V_d for N-BK7 and N-SF11', () => {
    expect(sellmeierN(GLASS_BY_ID.nbk7, 587.5618)).toBeCloseTo(1.5168, 4);
    expect(abbeNumberVd(GLASS_BY_ID.nbk7)).toBeCloseTo(64.17, 2);
    expect(sellmeierN(GLASS_BY_ID.nsf11, 587.5618)).toBeCloseTo(1.7847, 4);
    expect(abbeNumberVd(GLASS_BY_ID.nsf11)).toBeCloseTo(25.68, 2);
    expect(sellmeierN(GLASS_BY_ID['fused-silica'], 587.5618)).toBeCloseTo(1.4585, 4);
    expect(sellmeierN(GLASS_BY_ID.sapphire, 587.5618)).toBeCloseTo(1.7682, 3);
  });

  it('traces 60-deg N-BK7 and N-SF11 prisms at minimum deviation within 0.02 deg', () => {
    const cases: ['nbk7' | 'nsf11', number, number][] = [
      ['nbk7', 486.13, 39.14],
      ['nbk7', 587.56, 38.65],
      ['nbk7', 656.27, 38.43],
      ['nsf11', 486.13, 69.18],
      ['nsf11', 587.56, 66.34],
      ['nsf11', 656.27, 65.24],
    ];
    for (const [glass, nm, ref] of cases) {
      const { measuredDeg, expectedDeg } = measurePrismMinDeviationDeg(glass, nm);
      expect(Math.abs(measuredDeg - expectedDeg)).toBeLessThan(1e-4);
      expect(Math.abs(measuredDeg - ref)).toBeLessThanOrEqual(0.02);
    }
  });

  it('traces thin plano-convex N-BK7 lens (R=50 mm) paraxial focus matching f = R/(n-1)', () => {
    const cases: [number, number][] = [
      [486.13, 95.72],
      [587.56, 96.75],
      [656.27, 97.22],
    ];
    for (const [nm, ref] of cases) {
      const { measuredMm } = measureThinPcxFocusMm(nm);
      expect(Math.abs(measuredMm - ref)).toBeLessThanOrEqual(0.03);
    }
  });

  it('computes exact Fresnel & Airy thin-film reflectance at 550 nm', () => {
    const n550 = glassIndexOfRefraction('nbk7', 550);
    expect(fresnelDielectric(1.0, 1.0, n550) * 100).toBeCloseTo(4.241, 2);
    expect(fresnelThinFilm(1.0, 1.0, MGF2_INDEX, MGF2_QW_550_NM, n550, 0, 550) * 100).toBeCloseTo(1.271, 2);

    // Reverse traversal (glass -> MgF2 -> air) must equal forward traversal by reciprocity
    const cosG = Math.sqrt(1 - Math.pow(Math.sin(0.4) / n550, 2));
    const rFwd = fresnelThinFilm(Math.cos(0.4), 1.0, MGF2_INDEX, MGF2_QW_550_NM, n550, 0, 550);
    const rRev = fresnelThinFilm(cosG, n550, MGF2_INDEX, MGF2_QW_550_NM, 1.0, 0, 550);
    expect(rRev).toBeCloseTo(rFwd, 5);

    // Total internal reflection past critical angle in N-SF11
    expect(fresnelDielectric(Math.cos(0.8), 1.78, 1.0)).toBe(1.0);
    expect(fresnelThinFilm(Math.cos(0.8), 1.78, MGF2_INDEX, MGF2_QW_550_NM, 1.0, 0, 550)).toBeCloseTo(1.0, 6);

    // Soap film Newton black film limit (d -> 0 => R -> 0) and constructive peak
    expect(fresnelThinFilm(1.0, 1.0, 1.333, 0.01, 1.0, 0, 550)).toBeLessThan(1e-6);
    const rSoapPeak = fresnelThinFilm(1.0, 1.0, 1.333, 550 / (4 * 1.333), 1.0, 0, 550);
    expect(rSoapPeak).toBeGreaterThan(0.075);
    expect(rSoapPeak).toBeLessThan(0.085);

    // Metal reflectances at 550 nm (Al ~ 91.5%, Ag ~ 97-99%, ideal = 100%)
    const al = metalComplexIndex('aluminum', 550);
    const ag = metalComplexIndex('silver', 550);
    const rAl = fresnelConductor(1.0, 1.0, al.n, al.k);
    const rAg = fresnelConductor(1.0, 1.0, ag.n, ag.k);
    expect(rAl).toBeGreaterThan(0.89);
    expect(rAl).toBeLessThan(0.94);
    expect(rAg).toBeGreaterThan(0.96);
    expect(rAg).toBeLessThan(1.0);
    expect(fresnelConductor(1.0, 1.0, 0, 1e6)).toBe(1.0);
  });

  it('traces concave spherical mirror paraxial focus at R/2 with cusp caustic shift', () => {
    const mir = measureConcaveMirrorFocus();
    expect(Math.abs(mir.paraxialMm - 100.0)).toBeLessThan(0.01);
    expect(mir.hasCuspShift).toBe(true);
    expect(mir.marginalMm).toBeLessThan(98.0);
  });

  it('conserves energy within 0.5% inside a closed lossless cavity', () => {
    const res = runClosedCavityEnergyTest(12000, 42, 48);
    expect(Math.abs(res.ratio - 1.0)).toBeLessThan(0.005);
  });

  it('normalizes CIE 1931 XYZ and source spectra consistently', () => {
    expect(CIE_Y_INTEGRAL).toBeGreaterThan(105);
    expect(CIE_Y_INTEGRAL).toBeLessThan(108.5);
    // D65 maps close to neutral white (R ≈ G ≈ B) in linear sRGB
    let X = 0,
      Y = 0,
      Z = 0;
    const n = 4000;
    const dl = LAMBDA_SPAN / n;
    for (let i = 0; i < n; i++) {
      const l = LAMBDA_MIN + (i + 0.5) * dl;
      const p = evaluateSpectrumPdf('d65', l);
      const [x, y, z] = wavelengthToCieXYZ(l);
      X += p * x * dl;
      Y += p * y * dl;
      Z += p * z * dl;
    }
    const [r, g, b] = xyzToLinearSrgb(X / Y, 1, Z / Y);
    expect(r).toBeCloseTo(1.0, 1);
    expect(g).toBeCloseTo(1.0, 1);
    expect(b).toBeCloseTo(1.0, 1);

    // Sampling D65 has E[weight] ≈ 1
    let sumW = 0;
    for (let i = 0; i < 4000; i++) {
      sumW += sampleSpectrum('d65', (i + 0.5) / 4000, 0.5).weight;
    }
    expect(sumW / 4000).toBeCloseTo(1.0, 2);
  });

  it('has deterministic PCG32 and lossless URL scene serialization', () => {
    const a = new PcgRng(123456);
    const b = new PcgRng(123456);
    for (let i = 0; i < 100; i++) expect(a.nextU32()).toBe(b.nextU32());

    const scene = loadPresetState('prism-rainbow');
    scene.parts[2].yaw = 152.5;
    const hash = encodeSceneToHash(scene);
    const decoded = decodeSceneFromHash(hash);
    expect(decoded).not.toBeNull();
    expect(decoded!.parts.length).toBe(scene.parts.length);
    expect(decoded!.parts[2].yaw).toBeCloseTo(152.5, 5);
  });

  it('passes all CPU rows in the app Validation Panel suite', () => {
    const rows = runValidationSuite();
    for (const r of rows) {
      if (r.category !== 'GPU Parity') {
        expect(r.status, `${r.label}: expected ${r.expected}, got ${r.measured}`).toBe('pass');
      }
    }
  });

  it('routes primary beams cleanly onto the measurement screens in presets', () => {
    // Check Prism Rainbow preset across F, d, C lines
    const prism = PRESETS.find((p) => p.id === 'prism-rainbow')!;
    for (const nm of [486.13, 587.56, 656.27]) {
      const res = traceDeterministicRay({ origin: [52.2, 65, 0], dir: [1, 0, 0] }, prism.parts, nm);
      expect(
        res.hitScreen,
        `prism-rainbow @ ${nm} nm missed screen (exitDir=${res.exitDir.map((v) => v.toFixed(3))})`,
      ).toBe(true);
      expect(res.screenUv[0]).toBeGreaterThan(0.1);
      expect(res.screenUv[0]).toBeLessThan(0.9);
    }

    // Check all other presets land rays cleanly on their measurement screen
    const soap = PRESETS.find((p) => p.id === 'soap-film')!;
    const soapRes = traceDeterministicRay({ origin: [55.2, 65, 0], dir: [1, 0, 0] }, soap.parts, 550, {
      branchReflections: true,
    });
    expect(soapRes.hitScreen).toBe(true);
    // Reflected branch hits screen 0 around (155, 65, -130)
    const reflHit = soapRes.segments.some((s) => s.isReflected && s.to[2] < -110);
    expect(reflHit, 'soap-film reflected branch should reach reflected screen').toBe(true);

    const mirror = PRESETS.find((p) => p.id === 'mirror-caustic')!;
    const mcRes = traceDeterministicRay({ origin: [65.2, 64, 15], dir: [1, 0, 0] }, mirror.parts, 580);
    expect(mcRes.hitScreen, 'mirror-caustic reflected ray should land on horizontal caustic card').toBe(true);

    for (const id of ['chromatic-aberration', 'spherical-aberration', 'achromatic-doublet']) {
      const pr = PRESETS.find((p) => p.id === id)!;
      const r = traceDeterministicRay({ origin: [56, 65, 8], dir: [1, 0, 0] }, pr.parts, 550);
      expect(r.hitScreen, `${id} should hit screen`).toBe(true);
    }

    // Check GPU parity scene hits screen cleanly
    const parity = buildGpuParityScene();
    expect(parity.expectedCpuU).toBeGreaterThan(0.1);
    expect(parity.expectedCpuU).toBeLessThan(0.9);
  });
});

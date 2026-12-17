import { clamp } from './math3d';
import type { GamutMapMode, SpectrumType, ToneMapMode, Vec3 } from './types';

export const LAMBDA_MIN = 380.0; // nm
export const LAMBDA_MAX = 780.0; // nm
export const LAMBDA_SPAN = LAMBDA_MAX - LAMBDA_MIN; // 400 nm

/**
 * Exact naive 3-wavelength RGB approximation channels used ONLY in the
 * clearly-labelled "RGB Approximation" half of the Spectral vs RGB split view.
 */
export const RGB_APPROX_WAVELENGTHS: [number, number, number] = [630.0, 532.0, 465.0];

/**
 * Wyman, Sloan, and Shirley (2013) multi-lobe piecewise Gaussian analytic fit
 * to the CIE 1931 2-degree standard observer colour matching functions.
 * "Simple Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT 2(2).
 */
export function cieXBar(lambdaNm: number): number {
  const t1 = (lambdaNm - 442.0) * (lambdaNm < 442.0 ? 0.0624 : 0.0374);
  const t2 = (lambdaNm - 599.8) * (lambdaNm < 599.8 ? 0.0264 : 0.0323);
  const t3 = (lambdaNm - 501.1) * (lambdaNm < 501.1 ? 0.049 : 0.0382);
  return 0.362 * Math.exp(-0.5 * t1 * t1) + 1.056 * Math.exp(-0.5 * t2 * t2) - 0.065 * Math.exp(-0.5 * t3 * t3);
}

export function cieYBar(lambdaNm: number): number {
  const t1 = (lambdaNm - 568.8) * (lambdaNm < 568.8 ? 0.0213 : 0.0247);
  const t2 = (lambdaNm - 530.9) * (lambdaNm < 530.9 ? 0.0613 : 0.0322);
  return 0.821 * Math.exp(-0.5 * t1 * t1) + 0.286 * Math.exp(-0.5 * t2 * t2);
}

export function cieZBar(lambdaNm: number): number {
  const t1 = (lambdaNm - 437.0) * (lambdaNm < 437.0 ? 0.0845 : 0.0278);
  const t2 = (lambdaNm - 459.0) * (lambdaNm < 459.0 ? 0.0385 : 0.0725);
  return 1.217 * Math.exp(-0.5 * t1 * t1) + 0.681 * Math.exp(-0.5 * t2 * t2);
}

export function wavelengthToCieXYZ(lambdaNm: number): Vec3 {
  if (lambdaNm < LAMBDA_MIN || lambdaNm > LAMBDA_MAX) return [0, 0, 0];
  return [Math.max(0, cieXBar(lambdaNm)), Math.max(0, cieYBar(lambdaNm)), Math.max(0, cieZBar(lambdaNm))];
}

/** Compute exact numerical integral of yBar over [380, 780] nm using Simpson's rule (units: nm). */
function integrateYBar(): number {
  const n = 4000;
  const h = LAMBDA_SPAN / n;
  let sum = cieYBar(LAMBDA_MIN) + cieYBar(LAMBDA_MAX);
  for (let i = 1; i < n; i++) {
    sum += (i % 2 === 0 ? 2 : 4) * cieYBar(LAMBDA_MIN + i * h);
  }
  return (sum * h) / 3;
}

/** Integral of yBar(lambda) over [380, 780] nm (~106.8569 nm). Used for exact photometric normalization. */
export const CIE_Y_INTEGRAL = integrateYBar();

/**
 * Conversion multiplier from a photon carrying normalized flux (W) to CIE XYZ tristimulus.
 * For 1 W/mm^2 of equal-energy white (380-780 nm), Y evaluates to exactly 1.0.
 */
export const XYZ_PHOTON_NORM = LAMBDA_SPAN / CIE_Y_INTEGRAL;

/**
 * CIE Standard Illuminant D65 relative SPD (ISO/CIE 11664-2),
 * 380 nm to 780 nm in 5 nm increments (81 samples, normalized at 560 nm = 100).
 */
export const D65_RAW_5NM = new Float32Array([
  49.9755, 52.3118, 54.6482, 68.7015, 82.7549, 87.1204, 91.486, 92.4589, 93.4318, 90.057, 86.6823, 95.7736, 104.865,
  110.936, 117.008, 117.41, 117.812, 116.336, 114.861, 115.392, 115.923, 112.367, 108.811, 109.082, 109.354, 108.578,
  107.802, 106.296, 104.79, 106.239, 107.689, 106.047, 104.405, 104.225, 104.046, 102.023, 100.0, 98.1671, 96.3342,
  96.0611, 95.788, 92.2368, 88.6856, 89.3459, 90.0062, 89.8026, 89.5991, 88.6489, 87.6987, 85.4936, 83.2886, 83.4939,
  83.6992, 81.863, 80.0268, 80.1207, 80.2146, 81.2462, 82.2778, 80.281, 78.2842, 74.0027, 69.7213, 70.6652, 71.6091,
  72.979, 74.349, 67.9765, 61.604, 65.7448, 69.8856, 72.4863, 75.087, 69.3398, 63.5927, 55.0054, 46.4182, 56.6118,
  66.8054, 65.0941, 63.3828,
]);

/** Downsampled 21-point (20 nm step) normalized D65 density table for compact GPU upload */
export const D65_INTEGRAL = (() => {
  let s = 0;
  for (let i = 0; i < D65_RAW_5NM.length - 1; i++) {
    s += 0.5 * (D65_RAW_5NM[i] + D65_RAW_5NM[i + 1]) * 5.0;
  }
  return s;
})();

/** Second radiation constant c2 = h*c / k_B in nm * K (CODATA 2018 exact) */
export const PLANCK_C2_NM_K = 14387768.775;

function planckUnnorm(lambdaNm: number, tempK: number): number {
  const l = lambdaNm * 1e-3; // um (keeps magnitude around O(1))
  const exponent = PLANCK_C2_NM_K / (lambdaNm * tempK);
  if (exponent > 80) return 0;
  return 1.0 / (l * l * l * l * l * Math.expm1(exponent));
}

export const BB3200_INTEGRAL = (() => {
  const n = 2000;
  const h = LAMBDA_SPAN / n;
  let s = 0.5 * (planckUnnorm(LAMBDA_MIN, 3200) + planckUnnorm(LAMBDA_MAX, 3200));
  for (let i = 1; i < n; i++) s += planckUnnorm(LAMBDA_MIN + i * h, 3200);
  return s * h;
})();

/** Precomputed 81-element (5 nm step) normalized PDF S(lambda) * LAMBDA_SPAN for D65 and 3200 K */
export const D65_PDF_81 = (() => {
  const out = new Float32Array(81);
  for (let i = 0; i < 81; i++) {
    out[i] = (D65_RAW_5NM[i] / D65_INTEGRAL) * LAMBDA_SPAN;
  }
  return out;
})();

export const BB3200_PDF_81 = (() => {
  const out = new Float32Array(81);
  for (let i = 0; i < 81; i++) {
    out[i] = (planckUnnorm(LAMBDA_MIN + i * 5, 3200) / BB3200_INTEGRAL) * LAMBDA_SPAN;
  }
  return out;
})();

/** Normalized relative SPD S(lambda) with integral_{380}^{780} S(lambda) dlambda = 1 (units: nm^-1). */
export function evaluateSpectrumPdf(spectrum: SpectrumType, lambdaNm: number): number {
  if (lambdaNm < LAMBDA_MIN || lambdaNm > LAMBDA_MAX) return 0;
  switch (spectrum) {
    case 'equal-energy':
      return 1.0 / LAMBDA_SPAN;
    case 'd65': {
      const f = ((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN) * 80;
      const i0 = Math.min(79, Math.max(0, Math.floor(f)));
      const t = f - i0;
      const v = D65_RAW_5NM[i0] * (1 - t) + D65_RAW_5NM[i0 + 1] * t;
      return v / D65_INTEGRAL;
    }
    case 'blackbody-3200k':
      return planckUnnorm(lambdaNm, 3200) / BB3200_INTEGRAL;
    case 'laser-450':
    case 'laser-532':
    case 'laser-650': {
      const center = spectrum === 'laser-450' ? 450 : spectrum === 'laser-532' ? 532 : 650;
      const sigma = 0.25; // nm narrow line
      const z = (lambdaNm - center) / sigma;
      return Math.exp(-0.5 * z * z) / (sigma * Math.sqrt(2 * Math.PI));
    }
  }
}

export function spectrumToIndex(s: SpectrumType): number {
  switch (s) {
    case 'equal-energy':
      return 0;
    case 'd65':
      return 1;
    case 'blackbody-3200k':
      return 2;
    case 'laser-450':
      return 3;
    case 'laser-532':
      return 4;
    case 'laser-650':
      return 5;
  }
}

export function spectrumLabel(s: SpectrumType): string {
  switch (s) {
    case 'equal-energy':
      return 'Equal-Energy (E)';
    case 'd65':
      return 'CIE D65 Daylight';
    case 'blackbody-3200k':
      return '3200 K Blackbody';
    case 'laser-450':
      return 'Laser 450 nm (Blue)';
    case 'laser-532':
      return 'Laser 532 nm (Green)';
    case 'laser-650':
      return 'Laser 650 nm (Red)';
  }
}

/**
 * Sample a continuous wavelength in [380, 780] nm for a source spectrum.
 * Returns { lambdaNm, weight } where weight = S(lambda) / pdf(lambda) is dimensionless
 * (E[weight] = 1).
 */
export function sampleSpectrum(
  spectrum: SpectrumType,
  uStratified: number,
  uAux: number,
  rgbApprox = false,
): { lambdaNm: number; weight: number } {
  if (spectrum === 'laser-450' || spectrum === 'laser-532' || spectrum === 'laser-650') {
    const center = spectrum === 'laser-450' ? 450 : spectrum === 'laser-532' ? 532 : 650;
    const sigma = 0.2;
    const r = Math.sqrt(-2 * Math.log(Math.max(1e-7, uStratified)));
    const theta = 2 * Math.PI * uAux;
    const lambdaNm = clamp(center + sigma * r * Math.cos(theta), LAMBDA_MIN, LAMBDA_MAX);
    return { lambdaNm, weight: 1.0 };
  }

  if (rgbApprox) {
    // Deliberately coarse 3-wavelength sampling for the "RGB Approximation" comparison view
    const idx = Math.min(2, Math.floor(uStratified * 3));
    const lambdaNm = RGB_APPROX_WAVELENGTHS[idx];
    const w = evaluateSpectrumPdf(spectrum, lambdaNm) * LAMBDA_SPAN;
    return { lambdaNm, weight: w };
  }

  // Continuous uniform stratified sampling over [380, 780] nm
  const lambdaNm = LAMBDA_MIN + clamp(uStratified, 0, 0.999999) * LAMBDA_SPAN;
  const pdf = 1.0 / LAMBDA_SPAN;
  const weight = evaluateSpectrumPdf(spectrum, lambdaNm) / pdf;
  return { lambdaNm, weight };
}

/** CIE 1931 XYZ (D65 reference white) -> linear sRGB (IEC 61966-2-1) */
export function xyzToLinearSrgb(x: number, y: number, z: number): Vec3 {
  return [
    3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
    -0.969266 * x + 1.8760108 * y + 0.041556 * z,
    0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
  ];
}

/** IEC 61966-2-1 sRGB OETF (linear -> encoded [0, 1]) */
export function linearToSrgbChannel(c: number): number {
  const v = clamp(c, 0, 1);
  return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

/**
 * Full colour pipeline: linear CIE XYZ -> linear sRGB -> out-of-gamut mapping -> exposure -> tonemap -> sRGB.
 * Out-of-gamut handling:
 *  - 'desaturate': moves negative-channel spectral colours linearly toward achromatic (Y, Y, Y)
 *    until min(R,G,B) = 0, strictly preserving CIE luminance Y and dominant hue toward D65.
 *  - 'clamp': naive max(rgb, 0) clipping (kept available for inspection).
 */
export function xyzToDisplaySrgb(
  x: number,
  y: number,
  z: number,
  exposureEV: number,
  gamutMap: GamutMapMode = 'desaturate',
  toneMap: ToneMapMode = 'reinhard',
): Vec3 {
  const exp = Math.pow(2, exposureEV);
  let [r, g, b] = xyzToLinearSrgb(x * exp, y * exp, z * exp);
  const lum = Math.max(0, y * exp);

  if (gamutMap === 'desaturate') {
    const minC = Math.min(r, g, b);
    if (minC < 0 && lum > 1e-8) {
      const t = lum / (lum - minC);
      r = lum + t * (r - lum);
      g = lum + t * (g - lum);
      b = lum + t * (b - lum);
    } else if (minC < 0) {
      r = Math.max(0, r);
      g = Math.max(0, g);
      b = Math.max(0, b);
    }
  } else {
    r = Math.max(0, r);
    g = Math.max(0, g);
    b = Math.max(0, b);
  }

  if (toneMap === 'reinhard') {
    const maxC = Math.max(r, g, b);
    if (maxC > 1e-8) {
      // Extended Reinhard on max channel preserves ratios and smoothly highlights bright caustics
      const scale = 1.0 / (1.0 + maxC);
      // Soft desaturation for very intense caustic cores above linear 4.0
      const knee = maxC > 2.5 ? clamp((maxC - 2.5) / 14.0, 0, 0.72) : 0;
      const mappedMax = maxC * scale;
      r = r * scale * (1 - knee) + mappedMax * knee;
      g = g * scale * (1 - knee) + mappedMax * knee;
      b = b * scale * (1 - knee) + mappedMax * knee;
    }
  }

  return [linearToSrgbChannel(r), linearToSrgbChannel(g), linearToSrgbChannel(b)];
}

/** Display CSS rgb() string for a monochromatic wavelength (computed via CIE 1931 XYZ). */
export function wavelengthToCss(lambdaNm: number, boostEV = 0.25): string {
  const [x, y, z] = wavelengthToCieXYZ(lambdaNm);
  // Normalize peak visibility so violet (405 nm) and deep red (680 nm) remain crisp in overlay/plots
  const [r0, g0, b0] = xyzToLinearSrgb(x, y, z);
  const peak = Math.max(r0, g0, b0, 1e-4);
  const scale = Math.pow(2, boostEV) / peak;
  const [r, g, b] = xyzToDisplaySrgb(x * scale, y * scale, z * scale, 0, 'desaturate', 'linear');
  return `rgb(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)})`;
}

/** Inferno perceptually uniform false-colour colormap for the Screen Inspector (t in [0, 1]). */
const INFERNO_STOPS: [number, number, number][] = [
  [0.001, 0.0, 0.014],
  [0.145, 0.046, 0.303],
  [0.391, 0.088, 0.44],
  [0.643, 0.174, 0.377],
  [0.858, 0.312, 0.228],
  [0.978, 0.556, 0.06],
  [0.968, 0.818, 0.22],
  [0.988, 0.998, 0.645],
];

export function infernoColormap(t: number): [number, number, number] {
  const u = clamp(t, 0, 1) * (INFERNO_STOPS.length - 1);
  const i = Math.min(INFERNO_STOPS.length - 2, Math.floor(u));
  const f = u - i;
  const a = INFERNO_STOPS[i];
  const b = INFERNO_STOPS[i + 1];
  return [
    Math.round((a[0] + (b[0] - a[0]) * f) * 255),
    Math.round((a[1] + (b[1] - a[1]) * f) * 255),
    Math.round((a[2] + (b[2] - a[2]) * f) * 255),
  ];
}

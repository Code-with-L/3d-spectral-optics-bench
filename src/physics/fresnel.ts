import { clamp } from './math3d';

interface Complex {
  re: number;
  im: number;
}

function cAdd(a: Complex, b: Complex): Complex {
  return { re: a.re + b.re, im: a.im + b.im };
}
function cSub(a: Complex, b: Complex): Complex {
  return { re: a.re - b.re, im: a.im - b.im };
}
function cMul(a: Complex, b: Complex): Complex {
  return { re: a.re * b.re - a.im * b.im, im: a.re * b.im + a.im * b.re };
}
function cDiv(a: Complex, b: Complex): Complex {
  const d = b.re * b.re + b.im * b.im;
  if (d < 1e-24) return { re: 0, im: 0 };
  return { re: (a.re * b.re + a.im * b.im) / d, im: (a.im * b.re - a.re * b.im) / d };
}
function cAbs2(a: Complex): number {
  return a.re * a.re + a.im * a.im;
}
/** Principal square root with im >= 0 (ensures decaying evanescent wave for n = n + i*k, k >= 0). */
function cSqrt(z: Complex): Complex {
  const r = Math.hypot(z.re, z.im);
  const re = Math.sqrt(Math.max(0, 0.5 * (r + z.re)));
  let im = Math.sqrt(Math.max(0, 0.5 * (r - z.re)));
  if (z.im < 0) im = -im;
  if (im < 0) return { re: -re, im: -im };
  return { re, im };
}

/**
 * Exact unpolarised dielectric Fresnel reflectance R = 0.5 * (R_s + R_p).
 * Returns 1.0 under total internal reflection (TIR).
 * @param cosThetaI Cosine of angle of incidence (positive, |dot(d, n)|)
 * @param nI Refractive index of incident medium
 * @param nT Refractive index of transmitted medium
 */
export function fresnelDielectric(cosThetaI: number, nI: number, nT: number): number {
  const ci = clamp(cosThetaI, 0, 1);
  const sin2I = Math.max(0, 1 - ci * ci);
  const eta = nI / nT;
  const sin2T = eta * eta * sin2I;
  if (sin2T >= 1.0) return 1.0; // Total internal reflection
  const ct = Math.sqrt(Math.max(0, 1 - sin2T));
  const rs = (nI * ci - nT * ct) / (nI * ci + nT * ct);
  const rp = (nT * ci - nI * ct) / (nT * ci + nI * ct);
  return 0.5 * (rs * rs + rp * rp);
}

/**
 * Exact unpolarised Fresnel reflectance at a dielectric (nI) -> conductor (nT + i*kT) interface.
 */
export function fresnelConductor(cosThetaI: number, nI: number, nT: number, kT: number): number {
  const ci = clamp(cosThetaI, 0, 1);
  if (kT > 1e4) return 1.0; // Ideal mirror
  const sin2I = Math.max(0, 1 - ci * ci);
  const etaI: Complex = { re: nI, im: 0 };
  const etaT: Complex = { re: nT, im: kT };
  const c0: Complex = { re: ci, im: 0 };
  const ratio = cDiv(etaI, etaT);
  const sin2T = cMul(cMul(ratio, ratio), { re: sin2I, im: 0 });
  const cT = cSqrt(cSub({ re: 1, im: 0 }, sin2T));

  const n0c0 = cMul(etaI, c0);
  const n1c1 = cMul(etaT, cT);
  const rs = cDiv(cSub(n0c0, n1c1), cAdd(n0c0, n1c1));

  const n1c0 = cMul(etaT, c0);
  const n0c1 = cMul(etaI, cT);
  const rp = cDiv(cSub(n1c0, n0c1), cAdd(n1c0, n0c1));

  return clamp(0.5 * (cAbs2(rs) + cAbs2(rp)), 0, 1);
}

/**
 * Exact per-wavelength Airy thin-film reflectance for dielectric medium n0 ->
 * lossless dielectric film (n1, thicknessNm) -> substrate (n2 + i*k2).
 * Handles s and p polarisations separately then averages, arbitrary incidence angle,
 * reverse traversal (glass -> coating -> air), TIR at either interface, and metallic substrates.
 */
export function fresnelThinFilm(
  cosTheta0: number,
  n0: number,
  n1: number,
  thicknessNm: number,
  n2: number,
  k2: number,
  lambdaNm: number,
): number {
  const c0v = clamp(cosTheta0, 0, 1);
  const sin2_0 = Math.max(0, 1 - c0v * c0v);
  if (thicknessNm <= 1e-4) {
    return k2 > 0 ? fresnelConductor(c0v, n0, n2, k2) : fresnelDielectric(c0v, n0, n2);
  }
  if (k2 > 1e4) return 1.0;

  const eta0: Complex = { re: n0, im: 0 };
  const eta1: Complex = { re: n1, im: 0 };
  const eta2: Complex = { re: n2, im: k2 };
  const c0: Complex = { re: c0v, im: 0 };

  // Check TIR at first interface n0 -> n1
  const sin2_1 = (n0 / n1) * (n0 / n1) * sin2_0;
  if (sin2_1 >= 1.0) return 1.0;
  const c1v = Math.sqrt(Math.max(0, 1 - sin2_1));
  const c1: Complex = { re: c1v, im: 0 };

  // Complex cos(theta_2) covers both dielectric TIR and absorbing conductors
  const r02 = cDiv(eta0, eta2);
  const sin2_2 = cMul(cMul(r02, r02), { re: sin2_0, im: 0 });
  const c2 = cSqrt(cSub({ re: 1, im: 0 }, sin2_2));

  // Round-trip optical phase 2*beta = 4*pi*n1*d*cos(theta_1) / lambda
  const twoBeta = (4.0 * Math.PI * n1 * thicknessNm * c1v) / lambdaNm;
  const phase: Complex = { re: Math.cos(twoBeta), im: Math.sin(twoBeta) };

  // s-polarisation
  const r01s = cDiv(cSub(cMul(eta0, c0), cMul(eta1, c1)), cAdd(cMul(eta0, c0), cMul(eta1, c1)));
  const r12s = cDiv(cSub(cMul(eta1, c1), cMul(eta2, c2)), cAdd(cMul(eta1, c1), cMul(eta2, c2)));
  const r12sP = cMul(r12s, phase);
  const rs = cDiv(cAdd(r01s, r12sP), cAdd({ re: 1, im: 0 }, cMul(r01s, r12sP)));

  // p-polarisation
  const r01p = cDiv(cSub(cMul(eta1, c0), cMul(eta0, c1)), cAdd(cMul(eta1, c0), cMul(eta0, c1)));
  const r12p = cDiv(cSub(cMul(eta2, c1), cMul(eta1, c2)), cAdd(cMul(eta2, c1), cMul(eta1, c2)));
  const r12pP = cMul(r12p, phase);
  const rp = cDiv(cAdd(r01p, r12pP), cAdd({ re: 1, im: 0 }, cMul(r01p, r12pP)));

  return clamp(0.5 * (cAbs2(rs) + cAbs2(rp)), 0, 1);
}

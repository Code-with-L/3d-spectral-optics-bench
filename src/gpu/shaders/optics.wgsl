// ============================================================================
// Spectral Bench — Fresnel, Airy thin-film interference, and spectrum sampling
// ============================================================================

fn cMul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cDiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let d = max(1e-20, b.x * b.x + b.y * b.y);
  return vec2<f32>((a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d);
}

fn cAbs2(a: vec2<f32>) -> f32 {
  return a.x * a.x + a.y * a.y;
}

// Principal square root with Im >= 0 (decaying evanescent wave for n = n + i*k, k >= 0).
fn cSqrt(z: vec2<f32>) -> vec2<f32> {
  let r = length(z);
  var re = sqrt(max(0.0, 0.5 * (r + z.x)));
  var im = sqrt(max(0.0, 0.5 * (r - z.x)));
  if (z.y < 0.0) { im = -im; }
  if (im < 0.0) { re = -re; im = -im; }
  return vec2<f32>(re, im);
}

fn fresnelDielectric(cosThetaI: f32, nI: f32, nT: f32) -> f32 {
  let ci = clamp(cosThetaI, 0.0, 1.0);
  let sin2I = max(0.0, 1.0 - ci * ci);
  let eta = nI / nT;
  let sin2T = eta * eta * sin2I;
  if (sin2T >= 1.0) { return 1.0; }
  let ct = sqrt(max(0.0, 1.0 - sin2T));
  let rs = (nI * ci - nT * ct) / (nI * ci + nT * ct);
  let rp = (nT * ci - nI * ct) / (nT * ci + nI * ct);
  return 0.5 * (rs * rs + rp * rp);
}

fn fresnelConductor(cosThetaI: f32, nI: f32, nT: f32, kT: f32) -> f32 {
  if (kT > 1e4) { return 1.0; }
  let ci = clamp(cosThetaI, 0.0, 1.0);
  let sin2I = max(0.0, 1.0 - ci * ci);
  let etaI = vec2<f32>(nI, 0.0);
  let etaT = vec2<f32>(nT, kT);
  let c0 = vec2<f32>(ci, 0.0);
  let ratio = cDiv(etaI, etaT);
  let sin2T = cMul(ratio, ratio) * sin2I;
  let cT = cSqrt(vec2<f32>(1.0, 0.0) - sin2T);
  let n0c0 = cMul(etaI, c0);
  let n1c1 = cMul(etaT, cT);
  let rs = cDiv(n0c0 - n1c1, n0c0 + n1c1);
  let n1c0 = cMul(etaT, c0);
  let n0c1 = cMul(etaI, cT);
  let rp = cDiv(n1c0 - n0c1, n1c0 + n0c1);
  return clamp(0.5 * (cAbs2(rs) + cAbs2(rp)), 0.0, 1.0);
}

// Exact per-wavelength Airy thin-film reflectance (s & p averaged, arbitrary angle, TIR & conductor safe).
fn fresnelThinFilm(
  cosTheta0: f32,
  n0: f32,
  n1: f32,
  thicknessNm: f32,
  n2: f32,
  k2: f32,
  lambdaNm: f32
) -> f32 {
  let c0v = clamp(cosTheta0, 0.0, 1.0);
  if (thicknessNm <= 1e-4) {
    if (k2 > 0.0) { return fresnelConductor(c0v, n0, n2, k2); }
    return fresnelDielectric(c0v, n0, n2);
  }
  if (k2 > 1e4) { return 1.0; }
  let sin2_0 = max(0.0, 1.0 - c0v * c0v);
  let r01Ratio = n0 / n1;
  let sin2_1 = r01Ratio * r01Ratio * sin2_0;
  if (sin2_1 >= 1.0) { return 1.0; }
  let c1v = sqrt(max(0.0, 1.0 - sin2_1));

  let eta0 = vec2<f32>(n0, 0.0);
  let eta1 = vec2<f32>(n1, 0.0);
  let eta2 = vec2<f32>(n2, k2);
  let c0 = vec2<f32>(c0v, 0.0);
  let c1 = vec2<f32>(c1v, 0.0);

  let r02 = cDiv(eta0, eta2);
  let c2 = cSqrt(vec2<f32>(1.0, 0.0) - cMul(r02, r02) * sin2_0);

  let twoBeta = (4.0 * PI * n1 * thicknessNm * c1v) / lambdaNm;
  let phase = vec2<f32>(cos(twoBeta), sin(twoBeta));
  let one = vec2<f32>(1.0, 0.0);

  let r01s = cDiv(cMul(eta0, c0) - cMul(eta1, c1), cMul(eta0, c0) + cMul(eta1, c1));
  let r12s = cDiv(cMul(eta1, c1) - cMul(eta2, c2), cMul(eta1, c1) + cMul(eta2, c2));
  let r12sP = cMul(r12s, phase);
  let rs = cDiv(r01s + r12sP, one + cMul(r01s, r12sP));

  let r01p = cDiv(cMul(eta1, c0) - cMul(eta0, c1), cMul(eta1, c0) + cMul(eta0, c1));
  let r12p = cDiv(cMul(eta2, c1) - cMul(eta1, c2), cMul(eta2, c1) + cMul(eta1, c2));
  let r12pP = cMul(r12p, phase);
  let rp = cDiv(r01p + r12pP, one + cMul(r01p, r12pP));

  return clamp(0.5 * (cAbs2(rs) + cAbs2(rp)), 0.0, 1.0);
}

fn getCoating(part: PartGpu, localYNorm: f32, n1Out: ptr<function, f32>, dOut: ptr<function, f32>) -> bool {
  let cType = u32(round(part.v5.x));
  if (cType == 0u) { return false; }
  if (cType == 1u) {
    *n1Out = MGF2_INDEX;
    *dOut = MGF2_QW_550_NM;
    return true;
  }
  let grad = part.v5.w;
  *n1Out = max(1.01, part.v5.z);
  *dOut = max(10.0, part.v5.y - localYNorm * 0.5 * grad);
  return true;
}

fn evalSpectrumWeight(specIdx: u32, lambdaNm: f32) -> f32 {
  if (specIdx == 0u) { return 1.0; } // equal-energy
  let f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 1.0) * 80.0;
  let i0 = min(79u, u32(f));
  let i1 = i0 + 1u;
  let t = f - f32(i0);
  if (specIdx == 1u) {
    let a = tables.d65[i0 >> 2u][i0 & 3u];
    let b = tables.d65[i1 >> 2u][i1 & 3u];
    return mix(a, b, t);
  }
  if (specIdx == 2u) {
    let a = tables.bb[i0 >> 2u][i0 & 3u];
    let b = tables.bb[i1 >> 2u][i1 & 3u];
    return mix(a, b, t);
  }
  let center = select(select(650.0, 532.0, specIdx == 4u), 450.0, specIdx == 3u);
  let z = (lambdaNm - center) / 3.0;
  return exp(-0.5 * z * z) * 40.0;
}

fn lookupMetalNK(metalIdx: u32, lambdaNm: f32) -> vec2<f32> {
  if (metalIdx >= 2u) { return vec2<f32>(0.0, 1e6); } // ideal mirror
  let f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 1.0) * 20.0;
  let i0 = min(19u, u32(f));
  let t = f - f32(i0);
  let m0 = tables.metal[i0];
  let m1 = tables.metal[i0 + 1u];
  if (metalIdx == 0u) { return mix(m0.xy, m1.xy, t); } // Al (Rakić 1995)
  return mix(m0.zw, m1.zw, t); // Ag (Johnson & Christy 1972)
}

fn sampleSourceSpectrum(specIdx: u32, uStrat: f32, uAux: f32, rgbApprox: bool) -> vec2<f32> {
  // Returns vec2(lambdaNm, weight)
  if (specIdx >= 3u) {
    let center = select(select(650.0, 532.0, specIdx == 4u), 450.0, specIdx == 3u);
    let r = sqrt(-2.0 * log(max(1e-6, uStrat)));
    let wl = clamp(center + 0.2 * r * cos(TWO_PI * uAux), LAMBDA_MIN, LAMBDA_MAX);
    return vec2<f32>(wl, 1.0);
  }
  if (rgbApprox) {
    let ch = min(2u, u32(uStrat * 3.0));
    let wl = select(select(465.0, 532.0, ch == 1u), 630.0, ch == 0u);
    return vec2<f32>(wl, evalSpectrumWeight(specIdx, wl));
  }
  let wl = LAMBDA_MIN + clamp(uStrat, 0.0, 0.999999) * LAMBDA_SPAN;
  return vec2<f32>(wl, evalSpectrumWeight(specIdx, wl));
}

fn refractDir(d: vec3<f32>, nFacing: vec3<f32>, eta: f32, outDir: ptr<function, vec3<f32>>) -> bool {
  let cosI = -dot(d, nFacing);
  let sin2T = eta * eta * max(0.0, 1.0 - cosI * cosI);
  if (sin2T >= 1.0) { return false; }
  let cosT = sqrt(max(0.0, 1.0 - sin2T));
  *outDir = normalize(eta * d + (eta * cosI - cosT) * nFacing);
  return true;
}

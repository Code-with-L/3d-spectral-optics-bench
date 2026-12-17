// Shared GLSL ES 3.00 physics, analytic 3D intersections, and data-texture fetch helpers
// for the Milestone 7 WebGL2 fallback engine.

export const GLSL_COMMON = `#version 300 es
precision highp float;
precision highp int;

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;
const float SQRT1_2 = 0.70710678119;
const float LAMBDA_MIN = 380.0;
const float LAMBDA_MAX = 780.0;
const float LAMBDA_SPAN = 400.0;
const float CIE_Y_INTEGRAL = 106.8569;
const float XYZ_PHOTON_NORM = LAMBDA_SPAN / CIE_Y_INTEGRAL;
const float MGF2_INDEX = 1.38;
const float MGF2_QW_550_NM = 99.637681;
const float RAY_EPS = 2.0e-3;

const float BENCH_X_MIN = -80.0;
const float BENCH_X_MAX = 680.0;
const float BENCH_Z_MIN = -240.0;
const float BENCH_Z_MAX = 240.0;
const float BENCH_WIDTH = 760.0;
const float BENCH_DEPTH = 480.0;

const int SURF_NONE = 0;
const int SURF_DIELECTRIC = 1;
const int SURF_MIRROR = 2;
const int SURF_SOAP_FILM = 3;
const int SURF_SCREEN = 4;
const int SURF_BENCH = 5;
const int SURF_ABSORBER = 6;
const int SURF_EMITTER = 7;
const int SURF_RAIL_METAL = 8;
const int SURF_DARK_METAL = 9;
const int SURF_SELECTED = 10;

uniform highp sampler2D uDataTex; // 32x16 RGBA32F: parts (rows 0-5), glasses (6-7), d65 (8), bb (9), metal (10)
uniform int uPartCount;
uniform int uGlassCount;
uniform int uMaxDepth;
uniform int uFlags;
uniform uint uSeed;
uniform uint uBatch;
uniform vec4 uScreenSizes; // w0, h0, w1, h1 (mm)

vec4 fetchPart(int i, int k) {
  return texelFetch(uDataTex, ivec2((i & 3) * 8 + k, i >> 2), 0);
}
vec4 fetchGlass(int g, int k) {
  return texelFetch(uDataTex, ivec2((g & 3) * 8 + k, 6 + (g >> 2)), 0);
}
float vec4At(vec4 v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// Deterministic PCG32 RNG (matches TS & WGSL)
uint pcgHash(uint inp) {
  uint st = inp * 747796405u + 2891336453u;
  uint sh = (st >> 28u) + 4u;
  uint w = ((st >> sh) ^ st) * 277803737u;
  return (w >> 22u) ^ w;
}
uint hashSeed3(uint a, uint b, uint c) {
  uint h = pcgHash(a ^ 0xa511e9b3u);
  h = pcgHash(h ^ (b * 0x9e3779b1u));
  h = pcgHash(h ^ (c * 0x85ebca77u));
  return max(h, 1u);
}
float rngNext(inout uint st) {
  uint old = st;
  st = old * 747796405u + 2891336453u;
  uint sh = (old >> 28u) + 4u;
  uint w = ((old >> sh) ^ old) * 277803737u;
  w = (w >> 22u) ^ w;
  return float(w) * (1.0 / 4294967296.0);
}

vec3 wavelengthToXYZ(float wave) {
  if (wave < LAMBDA_MIN || wave > LAMBDA_MAX) return vec3(0.0);
  float tx1 = (wave - 442.0) * (wave < 442.0 ? 0.0624 : 0.0374);
  float tx2 = (wave - 599.8) * (wave < 599.8 ? 0.0264 : 0.0323);
  float tx3 = (wave - 501.1) * (wave < 501.1 ? 0.0490 : 0.0382);
  float x = 0.362 * exp(-0.5*tx1*tx1) + 1.056 * exp(-0.5*tx2*tx2) - 0.065 * exp(-0.5*tx3*tx3);
  float ty1 = (wave - 568.8) * (wave < 568.8 ? 0.0213 : 0.0247);
  float ty2 = (wave - 530.9) * (wave < 530.9 ? 0.0613 : 0.0322);
  float y = 0.821 * exp(-0.5*ty1*ty1) + 0.286 * exp(-0.5*ty2*ty2);
  float tz1 = (wave - 437.0) * (wave < 437.0 ? 0.0845 : 0.0278);
  float tz2 = (wave - 459.0) * (wave < 459.0 ? 0.0385 : 0.0725);
  float z = 1.217 * exp(-0.5*tz1*tz1) + 0.681 * exp(-0.5*tz2*tz2);
  return max(vec3(x, y, z), vec3(0.0));
}

float lookupGlassN(int gIdx, float lambdaNm) {
  vec4 B = fetchGlass(gIdx, 0);
  vec4 C = fetchGlass(gIdx, 1);
  float l = lambdaNm * 1e-3;
  float l2 = l * l;
  float n2 = 1.0 + B.x*l2/(l2-C.x) + B.y*l2/(l2-C.y) + B.z*l2/(l2-C.z);
  return sqrt(max(1.0, n2));
}

float glassAlphaSample(int gIdx, int i) {
  if (i < 4) return vec4At(fetchGlass(gIdx, 2), i);
  if (i < 8) return vec4At(fetchGlass(gIdx, 3), i - 4);
  return fetchGlass(gIdx, 4).x;
}

float lookupGlassAlpha(int gIdx, float lambdaNm, float sc) {
  if (sc <= 0.0) return 0.0;
  float f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 1.0) * 8.0;
  int i0 = min(7, int(f));
  return mix(glassAlphaSample(gIdx, i0), glassAlphaSample(gIdx, i0 + 1), fract(f)) * sc;
}

vec2 lookupMetalNK(int mIdx, float lambdaNm) {
  if (mIdx >= 2) return vec2(0.0, 1e6);
  float f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 1.0) * 20.0;
  int i0 = min(19, int(f));
  vec4 m0 = texelFetch(uDataTex, ivec2(i0, 10), 0);
  vec4 m1 = texelFetch(uDataTex, ivec2(i0 + 1, 10), 0);
  return mIdx == 0 ? mix(m0.xy, m1.xy, fract(f)) : mix(m0.zw, m1.zw, fract(f));
}

float evalSpectrumWeight(int specIdx, float lambdaNm) {
  if (specIdx == 0) return 1.0;
  float f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 1.0) * 80.0;
  int i0 = min(79, int(f));
  int i1 = i0 + 1;
  float t = fract(f);
  if (specIdx == 1 || specIdx == 2) {
    int row = specIdx == 1 ? 8 : 9;
    float a = vec4At(texelFetch(uDataTex, ivec2(i0 >> 2, row), 0), i0 & 3);
    float b = vec4At(texelFetch(uDataTex, ivec2(i1 >> 2, row), 0), i1 & 3);
    return mix(a, b, t);
  }
  float center = specIdx == 3 ? 450.0 : (specIdx == 4 ? 532.0 : 650.0);
  float z = (lambdaNm - center) / 3.0;
  return exp(-0.5 * z * z) * 40.0;
}

vec2 sampleSourceSpectrum(int specIdx, float uStrat, float uAux, bool rgbApprox) {
  if (specIdx >= 3) {
    float center = specIdx == 3 ? 450.0 : (specIdx == 4 ? 532.0 : 650.0);
    float r = sqrt(-2.0 * log(max(1e-6, uStrat)));
    return vec2(clamp(center + 0.2 * r * cos(TWO_PI * uAux), LAMBDA_MIN, LAMBDA_MAX), 1.0);
  }
  if (rgbApprox) {
    int ch = min(2, int(uStrat * 3.0));
    float wl = ch == 0 ? 630.0 : (ch == 1 ? 532.0 : 465.0);
    return vec2(wl, evalSpectrumWeight(specIdx, wl));
  }
  float wl = LAMBDA_MIN + clamp(uStrat, 0.0, 0.999999) * LAMBDA_SPAN;
  return vec2(wl, evalSpectrumWeight(specIdx, wl));
}

// Complex arithmetic & Fresnel / Airy thin films
vec2 cMul(vec2 a, vec2 b) { return vec2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
vec2 cDiv(vec2 a, vec2 b) {
  float d = max(1e-20, dot(b, b));
  return vec2(a.x*b.x + a.y*b.y, a.y*b.x - a.x*b.y) / d;
}
vec2 cSqrt(vec2 z) {
  float r = length(z);
  float re = sqrt(max(0.0, 0.5 * (r + z.x)));
  float im = sqrt(max(0.0, 0.5 * (r - z.x)));
  if (z.y < 0.0) im = -im;
  if (im < 0.0) { re = -re; im = -im; }
  return vec2(re, im);
}

float fresnelDielectric(float cosI, float nI, float nT) {
  float ci = clamp(cosI, 0.0, 1.0);
  float eta = nI / nT;
  float sin2T = eta * eta * max(0.0, 1.0 - ci * ci);
  if (sin2T >= 1.0) return 1.0;
  float ct = sqrt(max(0.0, 1.0 - sin2T));
  float rs = (nI*ci - nT*ct) / (nI*ci + nT*ct);
  float rp = (nT*ci - nI*ct) / (nT*ci + nI*ct);
  return 0.5 * (rs*rs + rp*rp);
}

float fresnelConductor(float cosI, float nI, float nT, float kT) {
  if (kT > 1e4) return 1.0;
  float ci = clamp(cosI, 0.0, 1.0);
  float sin2I = max(0.0, 1.0 - ci * ci);
  vec2 etaI = vec2(nI, 0.0);
  vec2 etaT = vec2(nT, kT);
  vec2 c0 = vec2(ci, 0.0);
  vec2 ratio = cDiv(etaI, etaT);
  vec2 cT = cSqrt(vec2(1.0, 0.0) - cMul(ratio, ratio) * sin2I);
  vec2 rs = cDiv(cMul(etaI, c0) - cMul(etaT, cT), cMul(etaI, c0) + cMul(etaT, cT));
  vec2 rp = cDiv(cMul(etaT, c0) - cMul(etaI, cT), cMul(etaT, c0) + cMul(etaI, cT));
  return clamp(0.5 * (dot(rs, rs) + dot(rp, rp)), 0.0, 1.0);
}

float fresnelThinFilm(float cos0, float n0, float n1, float dNm, float n2, float k2, float lambdaNm) {
  float c0v = clamp(cos0, 0.0, 1.0);
  if (dNm <= 1e-4) return k2 > 0.0 ? fresnelConductor(c0v, n0, n2, k2) : fresnelDielectric(c0v, n0, n2);
  if (k2 > 1e4) return 1.0;
  float sin2_0 = max(0.0, 1.0 - c0v * c0v);
  float r01 = n0 / n1;
  float sin2_1 = r01 * r01 * sin2_0;
  if (sin2_1 >= 1.0) return 1.0;
  float c1v = sqrt(max(0.0, 1.0 - sin2_1));
  vec2 eta0 = vec2(n0, 0.0), eta1 = vec2(n1, 0.0), eta2 = vec2(n2, k2);
  vec2 c0 = vec2(c0v, 0.0), c1 = vec2(c1v, 0.0);
  vec2 r02 = cDiv(eta0, eta2);
  vec2 c2 = cSqrt(vec2(1.0, 0.0) - cMul(r02, r02) * sin2_0);
  float twoBeta = (4.0 * PI * n1 * dNm * c1v) / lambdaNm;
  vec2 phase = vec2(cos(twoBeta), sin(twoBeta));
  vec2 one = vec2(1.0, 0.0);
  vec2 r01s = cDiv(cMul(eta0, c0) - cMul(eta1, c1), cMul(eta0, c0) + cMul(eta1, c1));
  vec2 r12s = cDiv(cMul(eta1, c1) - cMul(eta2, c2), cMul(eta1, c1) + cMul(eta2, c2));
  vec2 rs = cDiv(r01s + cMul(r12s, phase), one + cMul(r01s, cMul(r12s, phase)));
  vec2 r01p = cDiv(cMul(eta1, c0) - cMul(eta0, c1), cMul(eta1, c0) + cMul(eta0, c1));
  vec2 r12p = cDiv(cMul(eta2, c1) - cMul(eta1, c2), cMul(eta2, c1) + cMul(eta1, c2));
  vec2 rp = cDiv(r01p + cMul(r12p, phase), one + cMul(r01p, cMul(r12p, phase)));
  return clamp(0.5 * (dot(rs, rs) + dot(rp, rp)), 0.0, 1.0);
}

bool getCoating(int partIdx, float yNorm, out float n1, out float dNm) {
  vec4 v5 = fetchPart(partIdx, 5);
  int ct = int(floor(v5.x + 0.5));
  if (ct == 0) { n1 = 1.0; dNm = 0.0; return false; }
  if (ct == 1) { n1 = MGF2_INDEX; dNm = MGF2_QW_550_NM; return true; }
  n1 = max(1.01, v5.z);
  dNm = max(10.0, v5.y - yNorm * 0.5 * v5.w);
  return true;
}

bool refractDir(vec3 d, vec3 nF, float eta, out vec3 outD) {
  float cosI = -dot(d, nF);
  float sin2T = eta * eta * max(0.0, 1.0 - cosI * cosI);
  if (sin2T >= 1.0) { outD = vec3(0.0); return false; }
  float cosT = sqrt(max(0.0, 1.0 - sin2T));
  outD = normalize(eta * d + (eta * cosI - cosT) * nF);
  return true;
}

void buildOrtho(vec3 w, out vec3 u, out vec3 v) {
  vec3 up = abs(w.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  u = normalize(cross(up, w));
  v = cross(w, u);
}

vec3 sampleUniformCone(vec3 axis, float cosMax, float u1, float u2) {
  float ct = 1.0 - u1 * (1.0 - cosMax);
  float st = sqrt(max(0.0, 1.0 - ct * ct));
  float phi = TWO_PI * u2;
  vec3 u, v;
  buildOrtho(axis, u, v);
  return normalize(u * (cos(phi)*st) + v * (sin(phi)*st) + axis * ct);
}

vec3 sampleCosineHemi(vec3 n, float u1, float u2) {
  float r = sqrt(u1);
  float phi = TWO_PI * u2;
  vec3 u, v;
  buildOrtho(n, u, v);
  return normalize(u * (r*cos(phi)) + v * (r*sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

struct Hit {
  float t;
  vec3 point;
  vec3 normal;
  bool frontFace;
  int partIdx;
  int surface;
  vec2 uv;
  float yNorm;
  int screenSlot;
};

bool intersectBox(vec3 ro, vec3 rd, vec3 bMin, vec3 bMax, float tMin, float tMax, out float outT, out vec3 outN) {
  float t0 = tMin, t1 = tMax;
  vec3 n0 = vec3(0.0), n1 = vec3(0.0);
  for (int a = 0; a < 3; a++) {
    float o = a == 0 ? ro.x : (a == 1 ? ro.y : ro.z);
    float d = a == 0 ? rd.x : (a == 1 ? rd.y : rd.z);
    float mn = a == 0 ? bMin.x : (a == 1 ? bMin.y : bMin.z);
    float mx = a == 0 ? bMax.x : (a == 1 ? bMax.y : bMax.z);
    if (abs(d) < 1e-8) {
      if (o < mn || o > mx) return false;
    } else {
      float inv = 1.0 / d;
      float ta = (mn - o) * inv;
      float tb = (mx - o) * inv;
      vec3 na = a == 0 ? vec3(-1,0,0) : (a == 1 ? vec3(0,-1,0) : vec3(0,0,-1));
      vec3 nb = -na;
      if (ta > tb) { float tmp = ta; ta = tb; tb = tmp; vec3 tn = na; na = nb; nb = tn; }
      if (ta > t0) { t0 = ta; n0 = na; }
      if (tb < t1) { t1 = tb; n1 = nb; }
      if (t0 > t1) return false;
    }
  }
  if (t0 > tMin && t0 < tMax) { outT = t0; outN = n0; return true; }
  if (t1 > tMin && t1 < tMax) { outT = t1; outN = n1; return true; }
  return false;
}

float lensSag(float r, float rad) {
  if (abs(rad) < 1e-3) return 0.0;
  float ar = abs(rad);
  float s = ar - sqrt(max(0.0, ar*ar - r*r));
  return rad > 0.0 ? s : -s;
}

bool clipPlane(vec3 ro, vec3 rd, vec3 n, float d, inout float tE, inout float tX, inout vec3 nE, inout vec3 nX) {
  float num = d - dot(n, ro);
  float den = dot(n, rd);
  if (abs(den) < 1e-8) return num >= 0.0;
  float t = num / den;
  if (den < 0.0) { if (t > tE) { tE = t; nE = n; } }
  else { if (t < tX) { tX = t; nX = n; } }
  return tE <= tX;
}

bool intersectPartLocal(vec3 ro, vec3 rd, int kind, int flags, vec4 v4, float tMin, float tMax,
                        out float oT, out vec3 oN, out int oS, out vec2 oUv, out float oYn) {
  float bestT = tMax;
  vec3 bestN = vec3(0.0, 1.0, 0.0);
  int bestS = SURF_NONE;
  vec2 bestUv = vec2(0.0);
  bool found = false;
  float yScale = 30.0;

  if (kind == 4 || kind == 5) {
    float tE = -1e12, tX = 1e12;
    vec3 nE = vec3(0,1,0), nX = vec3(0,1,0);
    float sz = v4.x, hh = v4.y * 0.5;
    yScale = max(1.0, hh);
    bool ok = true;
    if (kind == 4) {
      float ha = v4.z * 0.5;
      float ca = cos(ha), sa = sin(ha), th = sz * ca;
      ok = ok && clipPlane(ro, rd, vec3(-ca, 0.0, -sa), (2.0/3.0)*th*sa, tE, tX, nE, nX);
      ok = ok && clipPlane(ro, rd, vec3(ca, 0.0, -sa), (2.0/3.0)*th*sa, tE, tX, nE, nX);
      ok = ok && clipPlane(ro, rd, vec3(0.0, 0.0, 1.0), (1.0/3.0)*th, tE, tX, nE, nX);
    } else {
      float dl = sz / 3.0;
      ok = ok && clipPlane(ro, rd, vec3(-1.0, 0.0, 0.0), dl, tE, tX, nE, nX);
      ok = ok && clipPlane(ro, rd, vec3(0.0, 0.0, 1.0), dl, tE, tX, nE, nX);
      ok = ok && clipPlane(ro, rd, vec3(SQRT1_2, 0.0, -SQRT1_2), dl * SQRT1_2, tE, tX, nE, nX);
    }
    ok = ok && clipPlane(ro, rd, vec3(0.0, 1.0, 0.0), hh, tE, tX, nE, nX);
    ok = ok && clipPlane(ro, rd, vec3(0.0, -1.0, 0.0), hh, tE, tX, nE, nX);
    if (ok) {
      if (tE > tMin && tE < bestT) { bestT = tE; bestN = nE; bestS = SURF_DIELECTRIC; found = true; }
      else if (tX > tMin && tX < bestT) { bestT = tX; bestN = nX; bestS = SURF_DIELECTRIC; found = true; }
    }
  } else if (kind >= 6 && kind <= 8) {
    float r1 = v4.x, r2 = v4.y, tc = max(0.05, v4.z);
    float x1 = -tc * 0.5, x2 = tc * 0.5;
    float rA = max(0.5, v4.w * 0.5);
    if (abs(r1) > 1e-3) rA = min(rA, abs(r1) * 0.995);
    if (abs(r2) > 1e-3) rA = min(rA, abs(r2) * 0.995);
    yScale = rA;
    float epsC = 2e-3;
    if (abs(r1) < 1e-3) {
      if (abs(rd.x) > 1e-8) {
        float t = (x1 - ro.x) / rd.x;
        if (t > tMin && t < bestT) {
          float r = length(ro.yz + rd.yz * t);
          if (r <= rA + epsC && x1 <= x2 + lensSag(r, r2) + epsC) {
            bestT = t; bestN = vec3(-1,0,0); bestS = SURF_DIELECTRIC; found = true;
          }
        }
      }
    } else {
      float c1 = x1 + r1;
      vec3 oc = ro - vec3(c1, 0.0, 0.0);
      float b = dot(oc, rd), disc = b*b - (dot(oc, oc) - r1*r1);
      if (disc >= 0.0) {
        float sq = sqrt(disc), invR = 1.0 / abs(r1), sgn = r1 > 0.0 ? 1.0 : -1.0;
        for (int k = 0; k < 2; k++) {
          float t = k == 0 ? -b - sq : -b + sq;
          if (t > tMin && t < bestT) {
            vec3 pt = ro + rd * t;
            if ((r1 > 0.0 && pt.x > c1) || (r1 < 0.0 && pt.x < c1)) continue;
            float r = length(pt.yz);
            if (r <= rA + epsC && pt.x <= x2 + lensSag(min(r, rA), r2) + epsC) {
              bestT = t; bestN = normalize((pt - vec3(c1,0,0)) * invR * sgn); bestS = SURF_DIELECTRIC; found = true;
            }
          }
        }
      }
    }
    if (abs(r2) < 1e-3) {
      if (abs(rd.x) > 1e-8) {
        float t = (x2 - ro.x) / rd.x;
        if (t > tMin && t < bestT) {
          float r = length(ro.yz + rd.yz * t);
          if (r <= rA + epsC && x2 >= x1 + lensSag(r, r1) - epsC) {
            bestT = t; bestN = vec3(1,0,0); bestS = SURF_DIELECTRIC; found = true;
          }
        }
      }
    } else {
      float c2 = x2 + r2;
      vec3 oc = ro - vec3(c2, 0.0, 0.0);
      float b = dot(oc, rd), disc = b*b - (dot(oc, oc) - r2*r2);
      if (disc >= 0.0) {
        float sq = sqrt(disc), invR = 1.0 / abs(r2), sgn = r2 < 0.0 ? 1.0 : -1.0;
        for (int k = 0; k < 2; k++) {
          float t = k == 0 ? -b - sq : -b + sq;
          if (t > tMin && t < bestT) {
            vec3 pt = ro + rd * t;
            if ((r2 < 0.0 && pt.x < c2) || (r2 > 0.0 && pt.x > c2)) continue;
            float r = length(pt.yz);
            if (r <= rA + epsC && pt.x >= x1 + lensSag(min(r, rA), r1) - epsC) {
              bestT = t; bestN = normalize((pt - vec3(c2,0,0)) * invR * sgn); bestS = SURF_DIELECTRIC; found = true;
            }
          }
        }
      }
    }
    float ex1 = x1 + lensSag(rA, r1), ex2 = x2 + lensSag(rA, r2);
    if (ex2 > ex1 + 1e-4) {
      float a = dot(rd.yz, rd.yz);
      if (a > 1e-8) {
        float b = dot(ro.yz, rd.yz), disc = b*b - a*(dot(ro.yz, ro.yz) - rA*rA);
        if (disc >= 0.0) {
          float sq = sqrt(disc);
          for (int k = 0; k < 2; k++) {
            float t = (k == 0 ? -b - sq : -b + sq) / a;
            if (t > tMin && t < bestT) {
              vec3 pt = ro + rd * t;
              if (pt.x >= ex1 - epsC && pt.x <= ex2 + epsC) {
                bestT = t; bestN = normalize(vec3(0.0, pt.y, pt.z)); bestS = SURF_DARK_METAL; found = true;
              }
            }
          }
        }
      }
    }
  } else if (kind == 9) {
    float r = max(0.5, v4.x * 0.5); yScale = r;
    float b = dot(ro, rd), disc = b*b - (dot(ro, ro) - r*r);
    if (disc >= 0.0) {
      float sq = sqrt(disc);
      float t = -b - sq; if (t <= tMin) t = -b + sq;
      if (t > tMin && t < bestT) { bestT = t; bestN = (ro + rd*t)/r; bestS = SURF_DIELECTRIC; found = true; }
    }
  } else if (kind == 10 || kind == 11) {
    float R = (kind == 11 && abs(v4.x) > 1e-3) ? abs(v4.x) : 0.0;
    float rA = max(1.0, v4.y * 0.5);
    if (R > 0.0) rA = min(rA, R * 0.99);
    float rOut = rA + 2.5, backX = 8.0;
    float edgeX = R > 0.0 ? -(R - sqrt(max(0.0, R*R - rA*rA))) : 0.0;
    yScale = rA;
    if (R <= 0.0) {
      if (abs(rd.x) > 1e-8) {
        float t = -ro.x / rd.x;
        if (t > tMin && t < bestT && dot(ro.yz + rd.yz*t, ro.yz + rd.yz*t) <= rA*rA) {
          bestT = t; bestN = vec3(-1,0,0); bestS = SURF_MIRROR; found = true;
        }
      }
    } else {
      float cx = -R;
      vec3 oc = ro - vec3(cx, 0.0, 0.0);
      float b = dot(oc, rd), disc = b*b - (dot(oc, oc) - R*R);
      if (disc >= 0.0) {
        float sq = sqrt(disc);
        for (int k = 0; k < 2; k++) {
          float t = k == 0 ? -b - sq : -b + sq;
          if (t > tMin && t < bestT) {
            vec3 pt = ro + rd * t;
            if (pt.x >= cx && dot(pt.yz, pt.yz) <= rA*rA + 2e-3) {
              bestT = t; bestN = normalize(vec3(cx - pt.x, -pt.y, -pt.z)); bestS = SURF_MIRROR; found = true;
            }
          }
        }
      }
    }
    if (abs(rd.x) > 1e-8) {
      float tb = (backX - ro.x) / rd.x;
      if (tb > tMin && tb < bestT && dot(ro.yz + rd.yz*tb, ro.yz + rd.yz*tb) <= rOut*rOut) {
        bestT = tb; bestN = vec3(1,0,0); bestS = SURF_DARK_METAL; found = true;
      }
      float te = (edgeX - ro.x) / rd.x;
      if (te > tMin && te < bestT) {
        float r2 = dot(ro.yz + rd.yz*te, ro.yz + rd.yz*te);
        if (r2 > rA*rA && r2 <= rOut*rOut) { bestT = te; bestN = vec3(-1,0,0); bestS = SURF_RAIL_METAL; found = true; }
      }
    }
    float a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      float b = dot(ro.yz, rd.yz), disc = b*b - a*(dot(ro.yz, ro.yz) - rOut*rOut);
      if (disc >= 0.0) {
        float sq = sqrt(disc);
        for (int k = 0; k < 2; k++) {
          float t = (k == 0 ? -b - sq : -b + sq) / a;
          if (t > tMin && t < bestT) {
            vec3 pt = ro + rd * t;
            if (pt.x >= edgeX && pt.x <= backX) { bestT = t; bestN = normalize(vec3(0.0, pt.y, pt.z)); bestS = SURF_DARK_METAL; found = true; }
          }
        }
      }
    }
  } else if (kind == 12) {
    float rIn = max(2.0, v4.x * 0.5), rOut = rIn + 3.0;
    yScale = rIn;
    if (abs(rd.x) > 1e-8) {
      float t = -ro.x / rd.x;
      if (t > tMin && t < bestT && dot(ro.yz + rd.yz*t, ro.yz + rd.yz*t) <= rIn*rIn) {
        bestT = t; bestN = vec3(-1,0,0); bestS = SURF_SOAP_FILM; found = true;
      }
      for (int s = 0; s < 2; s++) {
        float sx = s == 0 ? -2.0 : 2.0;
        float tr = (sx - ro.x) / rd.x;
        if (tr > tMin && tr < bestT) {
          float r2 = dot(ro.yz + rd.yz*tr, ro.yz + rd.yz*tr);
          if (r2 > rIn*rIn && r2 <= rOut*rOut) { bestT = tr; bestN = vec3(sign(sx),0,0); bestS = SURF_RAIL_METAL; found = true; }
        }
      }
    }
    float a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      float b = dot(ro.yz, rd.yz), disc = b*b - a*(dot(ro.yz, ro.yz) - rOut*rOut);
      if (disc >= 0.0) {
        float sq = sqrt(disc);
        for (int k = 0; k < 2; k++) {
          float t = (k == 0 ? -b - sq : -b + sq) / a;
          if (t > tMin && t < bestT && abs(ro.x + rd.x*t) <= 2.0) {
            vec3 pt = ro + rd * t; bestT = t; bestN = normalize(vec3(0.0, pt.y, pt.z)); bestS = SURF_RAIL_METAL; found = true;
          }
        }
      }
    }
  } else if (kind == 2) {
    float sw = max(0.1, v4.x*0.5), sh = max(0.1, v4.y*0.5), ho = max(10.0, v4.z*0.5), ht = 1.5;
    float bt; vec3 bn;
    if (intersectBox(ro, rd, vec3(-ht,-ho,-ho), vec3(ht,ho,-sw), tMin, bestT, bt, bn)) { bestT=bt; bestN=bn; bestS=SURF_ABSORBER; found=true; }
    if (intersectBox(ro, rd, vec3(-ht,-ho,sw), vec3(ht,ho,ho), tMin, bestT, bt, bn)) { bestT=bt; bestN=bn; bestS=SURF_ABSORBER; found=true; }
    if (intersectBox(ro, rd, vec3(-ht,-ho,-sw), vec3(ht,-sh,sw), tMin, bestT, bt, bn)) { bestT=bt; bestN=bn; bestS=SURF_ABSORBER; found=true; }
    if (intersectBox(ro, rd, vec3(-ht,sh,-sw), vec3(ht,ho,sw), tMin, bestT, bt, bn)) { bestT=bt; bestN=bn; bestS=SURF_ABSORBER; found=true; }
  } else if (kind == 3) {
    float rOut = max(5.0, v4.y*0.5), rIn = max(0.2, min(rOut - 1.0, v4.x*0.5)), ht = 1.5;
    if (abs(rd.x) > 1e-8) {
      for (int s = 0; s < 2; s++) {
        float sx = s == 0 ? -ht : ht;
        float t = (sx - ro.x) / rd.x;
        if (t > tMin && t < bestT) {
          float r2 = dot(ro.yz + rd.yz*t, ro.yz + rd.yz*t);
          if (r2 >= rIn*rIn && r2 <= rOut*rOut) { bestT=t; bestN=vec3(sign(sx),0,0); bestS=SURF_ABSORBER; found=true; }
        }
      }
    }
  } else if (kind == 13) {
    float hw = max(10.0, v4.x*0.5), hh = max(10.0, v4.y*0.5), bez = 2.5;
    float bt; vec3 bn;
    if (intersectBox(ro, rd, vec3(0.0,-(hh+bez),-(hw+bez)), vec3(6.0,hh+bez,hw+bez), tMin, bestT, bt, bn)) {
      vec3 pt = ro + rd * bt;
      bestT = bt; bestN = bn;
      if (bn.x < -0.5 && abs(pt.z) <= hw && abs(pt.y) <= hh) {
        bestS = SURF_SCREEN;
        bestUv = vec2((pt.z + hw)/(2.0*hw), (pt.y + hh)/(2.0*hh));
      } else {
        bestS = SURF_DARK_METAL;
      }
      found = true;
    }
  } else {
    float rOut = max(15.0, max(v4.y, v4.z)*0.5 + 7.0);
    float xB = -38.0, xF = -0.1;
    bool isRect = (flags & 4) != 0;
    if (abs(rd.x) > 1e-8) {
      float tf = (xF - ro.x) / rd.x;
      if (tf > tMin && tf < bestT) {
        vec2 pyz = ro.yz + rd.yz * tf;
        if (dot(pyz, pyz) <= rOut*rOut) {
          bool inA = isRect ? (abs(pyz.y) <= v4.y*0.5 && abs(pyz.x) <= v4.z*0.5)
                            : (length(pyz) <= (kind == 1 ? 3.5 : v4.y*0.5));
          bestT = tf; bestN = vec3(1,0,0); bestS = inA ? SURF_EMITTER : SURF_DARK_METAL; found = true;
        }
      }
      float tb = (xB - ro.x) / rd.x;
      if (tb > tMin && tb < bestT && dot(ro.yz+rd.yz*tb, ro.yz+rd.yz*tb) <= rOut*rOut) {
        bestT = tb; bestN = vec3(-1,0,0); bestS = SURF_DARK_METAL; found = true;
      }
    }
    float a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      float b = dot(ro.yz, rd.yz), disc = b*b - a*(dot(ro.yz, ro.yz) - rOut*rOut);
      if (disc >= 0.0) {
        float sq = sqrt(disc);
        for (int k = 0; k < 2; k++) {
          float t = (k == 0 ? -b - sq : -b + sq) / a;
          if (t > tMin && t < bestT) {
            vec3 pt = ro + rd * t;
            if (pt.x >= xB && pt.x <= xF) { bestT=t; bestN=normalize(vec3(0.0, pt.y, pt.z)); bestS=SURF_DARK_METAL; found=true; }
          }
        }
      }
    }
  }

  if (!found) return false;
  oT = bestT; oN = bestN; oS = bestS; oUv = bestUv;
  oYn = (ro.y + rd.y * bestT) / max(1e-3, yScale);
  return true;
}

Hit intersectScene(vec3 ro, vec3 rd, float tMaxIn, bool includeMounts) {
  Hit h;
  h.t = tMaxIn; h.point = vec3(0.0); h.normal = vec3(0,1,0); h.frontFace = true;
  h.partIdx = -1; h.surface = SURF_NONE; h.uv = vec2(0.0); h.yNorm = 0.0; h.screenSlot = -1;

  for (int i = 0; i < 24; i++) {
    if (i >= uPartCount) break;
    vec4 v0 = fetchPart(i, 0);
    vec4 v1 = fetchPart(i, 1);
    int flags = int(floor(v1.w + 0.5));
    if ((flags & 1) == 0) continue;
    vec4 v2 = fetchPart(i, 2);
    vec4 v3 = fetchPart(i, 3);
    vec4 v4 = fetchPart(i, 4);
    int kind = int(floor(v0.w + 0.5));
    vec3 rel = ro - v0.xyz;
    vec3 lro = vec3(dot(rel, v1.xyz), dot(rel, v2.xyz), dot(rel, v3.xyz));
    vec3 lrd = vec3(dot(rd, v1.xyz), dot(rd, v2.xyz), dot(rd, v3.xyz));
    float lt, lyn; vec3 ln; int ls; vec2 luv;
    if (intersectPartLocal(lro, lrd, kind, flags, v4, RAY_EPS, h.t, lt, ln, ls, luv, lyn)) {
      vec3 wn = normalize(v1.xyz*ln.x + v2.xyz*ln.y + v3.xyz*ln.z);
      h.t = lt; h.point = ro + rd*lt; h.normal = wn; h.frontFace = dot(rd, wn) < 0.0;
      h.partIdx = i; h.surface = ls; h.uv = luv; h.yNorm = lyn;
      h.screenSlot = int(floor(v2.w + 0.5));
    }
    if (includeMounts) {
      bool isHoriz = kind == 13 && abs(v1.y) > 0.7;
      if (!isHoriz) {
        vec3 pos = v0.xyz;
        bool onRail = abs(pos.z) <= 22.0 && pos.x >= 0.0 && pos.x <= 600.0;
        float baseTop = onRail ? 20.0 : 6.0;
        float baseBot = onRail ? 12.0 : 0.0;
        float clr = 24.0;
        if (kind == 4 || kind == 5) clr = v4.y * 0.5;
        else if (kind >= 6 && kind <= 8) clr = v4.w * 0.5 + 1.0;
        else if (kind == 9 || kind == 12) clr = v4.x * 0.5 + 2.0;
        else if (kind == 10 || kind == 11) clr = v4.y * 0.5 + 2.5;
        else if (kind == 2 || kind == 3) clr = (kind == 2 ? v4.z : v4.y) * 0.5;
        else if (kind == 13) clr = v4.y * 0.5 + 2.5;
        else clr = max(15.0, max(v4.y, v4.z) * 0.5 + 7.0);
        float pTop = pos.y - clr;
        if (pTop > baseTop + 0.5) {
          float pr = 3.2, ox = ro.x - pos.x, oz = ro.z - pos.z;
          float a = rd.x*rd.x + rd.z*rd.z;
          if (a > 1e-8) {
            float b = ox*rd.x + oz*rd.z, disc = b*b - a*(ox*ox + oz*oz - pr*pr);
            if (disc >= 0.0) {
              float t = (-b - sqrt(disc)) / a;
              if (t > RAY_EPS && t < h.t) {
                float py = ro.y + rd.y*t;
                if (py >= baseTop && py <= pTop) {
                  h.t = t; h.point = ro + rd*t;
                  h.normal = normalize(vec3(h.point.x - pos.x, 0.0, h.point.z - pos.z));
                  h.frontFace = true; h.partIdx = i; h.surface = SURF_RAIL_METAL;
                }
              }
            }
          }
        }
        float bw = onRail ? 15.0 : 18.0, bd = 18.0;
        float bt; vec3 bn;
        if (intersectBox(ro, rd, vec3(pos.x-bw, baseBot, pos.z-bd), vec3(pos.x+bw, baseTop, pos.z+bd), RAY_EPS, h.t, bt, bn)) {
          h.t = bt; h.point = ro + rd*bt; h.normal = bn; h.frontFace = true;
          h.partIdx = i; h.surface = ((flags & 2) != 0) ? SURF_SELECTED : SURF_DARK_METAL;
        }
      }
    }
  }
  float rt; vec3 rn;
  if (intersectBox(ro, rd, vec3(0.0, 0.0, -14.0), vec3(600.0, 12.0, 14.0), RAY_EPS, h.t, rt, rn)) {
    h.t = rt; h.point = ro + rd*rt; h.normal = rn; h.frontFace = dot(rd, rn) < 0.0;
    h.partIdx = -1; h.surface = SURF_RAIL_METAL;
  }
  if (abs(rd.y) > 1e-8) {
    float tb = -ro.y / rd.y;
    if (tb > RAY_EPS && tb < h.t) {
      float px = ro.x + rd.x*tb, pz = ro.z + rd.z*tb;
      if (px >= BENCH_X_MIN && px <= BENCH_X_MAX && pz >= BENCH_Z_MIN && pz <= BENCH_Z_MAX) {
        h.t = tb; h.point = vec3(px, 0.0, pz); h.normal = vec3(0,1,0);
        h.frontFace = rd.y < 0.0; h.partIdx = -1; h.surface = SURF_BENCH;
        h.uv = vec2((px - BENCH_X_MIN)/BENCH_WIDTH, (pz - BENCH_Z_MIN)/BENCH_DEPTH);
      }
    }
  }
  return h;
}
`;

export const GLSL_PHOTON_VS = `${GLSL_COMMON}
uniform int uSourceCount;
uniform ivec4 uSourceIndices;
uniform vec4 uSourceCdf;
uniform float uTotalPower;
uniform int uIsRgb;

out vec4 vSplat;

void main() {
  gl_Position = vec4(-2.0, -2.0, -2.0, 1.0);
  gl_PointSize = 1.0;
  vSplat = vec4(0.0);
  if (uSourceCount <= 0 || uTotalPower <= 0.0) return;

  uint idx = uint(gl_VertexID);
  bool isRgb = uIsRgb != 0;
  uint batch = uBatch + (isRgb ? 0x40000000u : 0u);
  uint rng = hashSeed3(uSeed, batch, idx);

  float uSrc = rngNext(rng);
  int sSlot = 0;
  if (1 < uSourceCount && uSrc > uSourceCdf.x) sSlot = 1;
  if (2 < uSourceCount && uSrc > uSourceCdf.y) sSlot = 2;
  if (3 < uSourceCount && uSrc > uSourceCdf.z) sSlot = 3;
  int srcIdx = sSlot == 0 ? uSourceIndices.x : (sSlot == 1 ? uSourceIndices.y : (sSlot == 2 ? uSourceIndices.z : uSourceIndices.w));

  vec4 v0 = fetchPart(srcIdx, 0);
  vec4 v1 = fetchPart(srcIdx, 1);
  vec4 v2 = fetchPart(srcIdx, 2);
  vec4 v3 = fetchPart(srcIdx, 3);
  vec4 v4 = fetchPart(srcIdx, 4);
  vec4 v7 = fetchPart(srcIdx, 7);
  int kind = int(floor(v0.w + 0.5));
  int flags = int(floor(v1.w + 0.5));
  int specIdx = int(floor(v3.w + 0.5));
  bool isRect = (flags & 4) != 0;

  uint stratum = (idx + batch * 17u) % 64u;
  float uWave = (float(stratum) + rngNext(rng)) / 64.0;
  vec2 sw = sampleSourceSpectrum(specIdx, uWave, rngNext(rng), isRgb);
  float lambdaNm = sw.x;
  float initFlux = uTotalPower * sw.y;
  float flux = initFlux;
  if (flux <= 0.0) return;

  vec3 ro, rd;
  if (kind == 0) {
    float ly = 0.0, lz = 0.0;
    if (isRect) { lz = (rngNext(rng)-0.5)*v4.y; ly = (rngNext(rng)-0.5)*v4.z; }
    else { float rr = sqrt(rngNext(rng)), a = TWO_PI*rngNext(rng); lz = rr*cos(a)*v4.y*0.5; ly = rr*sin(a)*v4.z*0.5; }
    ro = v0.xyz + v1.xyz*0.1 + v2.xyz*ly + v3.xyz*lz;
    rd = v4.w > 1e-4 ? sampleUniformCone(v1.xyz, cos(v4.w), rngNext(rng), rngNext(rng)) : v1.xyz;
  } else {
    ro = v0.xyz + v1.xyz*0.1;
    float cosS = cos(clamp(v4.w, 0.008, 1.55));
    float omS = TWO_PI * (1.0 - cosS);
    if (v7.w <= 1.0 && v7.w > cosS) {
      float omT = TWO_PI * (1.0 - v7.w);
      rd = rngNext(rng) < 0.8 ? sampleUniformCone(v7.xyz, v7.w, rngNext(rng), rngNext(rng))
                              : sampleUniformCone(v1.xyz, cosS, rngNext(rng), rngNext(rng));
      if (dot(rd, v1.xyz) < cosS) return;
      float inT = dot(rd, v7.xyz) >= v7.w ? 1.0 : 0.0;
      flux *= (1.0 / omS) / (0.8*(inT/omT) + 0.2*(1.0/omS));
    } else {
      rd = sampleUniformCone(v1.xyz, cosS, rngNext(rng), rngNext(rng));
    }
  }

  for (int depth = 0; depth < 32; depth++) {
    if (depth >= uMaxDepth) break;
    Hit hit = intersectScene(ro, rd, 3000.0, false);
    if (hit.surface == SURF_NONE) return;

    if (hit.partIdx >= 0 && hit.surface == SURF_DIELECTRIC && !hit.frontFace) {
      vec4 hv3 = fetchPart(hit.partIdx, 3);
      vec4 hv6 = fetchPart(hit.partIdx, 6);
      int gIdx = min(uGlassCount - 1, int(floor(hv3.w + 0.5)));
      flux *= exp(-lookupGlassAlpha(gIdx, lambdaNm, hv6.x) * hit.t);
    }

    if (hit.surface == SURF_SCREEN && hit.screenSlot >= 0 && hit.screenSlot < 2) {
      float wMm = hit.screenSlot == 0 ? uScreenSizes.x : uScreenSizes.z;
      float hMm = hit.screenSlot == 0 ? uScreenSizes.y : uScreenSizes.w;
      float pxArea = (wMm / 512.0) * (hMm / 256.0);
      vec3 xyz = wavelengthToXYZ(lambdaNm) * (flux * XYZ_PHOTON_NORM / max(1e-6, pxArea));
      float nx = (hit.screenSlot == 0 ? -1.0 : 0.0) + clamp(hit.uv.x, 0.0005, 0.9995);
      float ny = -1.0 + clamp(hit.uv.y, 0.0005, 0.9995);
      gl_Position = vec4(nx, ny, 0.0, 1.0);
      vSplat = vec4(xyz, 1.0);
      return;
    }

    if (hit.surface == SURF_BENCH) {
      float pxArea = (BENCH_WIDTH / 512.0) * (BENCH_DEPTH / 256.0);
      vec3 xyz = wavelengthToXYZ(lambdaNm) * (flux * XYZ_PHOTON_NORM / pxArea);
      float nx = -1.0 + clamp(hit.uv.x, 0.0005, 0.9995);
      float ny = 0.0 + clamp(hit.uv.y, 0.0005, 0.9995);
      gl_Position = vec4(nx, ny, 0.0, 1.0);
      vSplat = vec4(xyz, 1.0);
      return;
    }

    if (hit.surface == SURF_ABSORBER || hit.surface == SURF_RAIL_METAL || hit.surface == SURF_DARK_METAL || hit.surface == SURF_EMITTER) {
      return;
    }

    vec3 nF = hit.frontFace ? hit.normal : -hit.normal;
    float cosI = clamp(-dot(rd, nF), 0.0, 1.0);
    float cN1, cD;
    bool hasC = getCoating(hit.partIdx, hit.yNorm, cN1, cD);

    if (hit.surface == SURF_MIRROR) {
      int mIdx = int(floor(fetchPart(hit.partIdx, 3).w + 0.5));
      vec2 nk = lookupMetalNK(mIdx, lambdaNm);
      float R = hasC ? fresnelThinFilm(cosI, 1.0, cN1, cD, nk.x, nk.y, lambdaNm)
                     : fresnelConductor(cosI, 1.0, nk.x, nk.y);
      flux *= R;
      ro = hit.point + nF * RAY_EPS;
      rd = normalize(reflect(rd, nF));
    } else if (hit.surface == SURF_SOAP_FILM) {
      float R = fresnelThinFilm(cosI, 1.0, cN1, cD, 1.0, 0.0, lambdaNm);
      if (rngNext(rng) < R) { ro = hit.point + nF * RAY_EPS; rd = normalize(reflect(rd, nF)); }
      else { ro = hit.point - nF * RAY_EPS; }
    } else if (hit.surface == SURF_DIELECTRIC) {
      int gIdx = min(uGlassCount - 1, int(floor(fetchPart(hit.partIdx, 3).w + 0.5)));
      float nG = lookupGlassN(gIdx, lambdaNm);
      float nI = hit.frontFace ? 1.0 : nG;
      float nT = hit.frontFace ? nG : 1.0;
      float R = hasC ? fresnelThinFilm(cosI, nI, cN1, cD, nT, 0.0, lambdaNm)
                     : fresnelDielectric(cosI, nI, nT);
      vec3 tDir;
      if (!refractDir(rd, nF, nI / nT, tDir) || rngNext(rng) < R) {
        ro = hit.point + nF * RAY_EPS; rd = normalize(reflect(rd, nF));
      } else {
        ro = hit.point - nF * RAY_EPS; rd = tDir;
      }
    } else {
      return;
    }

    if (depth >= 4) {
      float rel = flux / max(1e-6, initFlux);
      if (rel < 0.85) {
        float q = clamp(rel, 0.1, 0.95);
        if (rngNext(rng) >= q) return;
        flux /= q;
      }
    }
  }
}
`;

export const GLSL_PHOTON_FS = `#version 300 es
precision highp float;
in vec4 vSplat;
out vec4 fragColor;
void main() {
  fragColor = vSplat;
}
`;

export const GLSL_QUAD_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = gl_VertexID == 0 ? vec2(-1.0, -1.0) : (gl_VertexID == 1 ? vec2(3.0, -1.0) : vec2(-1.0, 3.0));
  gl_Position = vec4(p, 0.0, 1.0);
  vUv = p * 0.5 + 0.5;
}
`;

export const GLSL_CAMERA_FS = `${GLSL_COMMON}
uniform highp sampler2D uAtlasSpec;
uniform highp sampler2D uAtlasRgb;
uniform vec4 uCamEye;   // xyz, tanHalfFov
uniform vec4 uCamRight; // xyz, aspect
uniform vec3 uCamUp;
uniform vec3 uCamFwd;
uniform vec2 uCanvasSize;
uniform vec2 uTotals;   // totalSpec, totalRgb
uniform float uAmbient;
uniform float uSplitPos;
uniform uint uCamFrame;

in vec2 vUv;
out vec4 fragColor;

vec3 sampleAtlas(int tile, vec2 uv, bool useRgb) {
  vec2 c = clamp(uv, vec2(0.001), vec2(0.999));
  vec2 auv;
  if (tile == 0) auv = vec2(c.x * 0.5, c.y * 0.5);
  else if (tile == 1) auv = vec2(0.5 + c.x * 0.5, c.y * 0.5);
  else auv = vec2(c.x * 0.5, 0.5 + c.y * 0.5);
  vec2 texSz = vec2(1024.0, 512.0);
  vec2 fc = auv * texSz - 0.5;
  vec2 fl = floor(fc);
  vec2 fr = fc - fl;
  ivec2 p0 = ivec2(clamp(fl, vec2(0.0), texSz - 1.0));
  ivec2 p1 = min(ivec2(texSz) - 1, p0 + 1);
  // Clamp bilinear taps strictly inside tile border
  ivec2 tMin = tile == 0 ? ivec2(0,0) : (tile == 1 ? ivec2(512,0) : ivec2(0,256));
  ivec2 tMax = tile == 0 ? ivec2(511,255) : (tile == 1 ? ivec2(1023,255) : ivec2(511,511));
  p0 = clamp(p0, tMin, tMax);
  p1 = clamp(p1, tMin, tMax);
  vec3 c00, c10, c01, c11;
  if (useRgb) {
    c00 = texelFetch(uAtlasRgb, p0, 0).rgb;
    c10 = texelFetch(uAtlasRgb, ivec2(p1.x, p0.y), 0).rgb;
    c01 = texelFetch(uAtlasRgb, ivec2(p0.x, p1.y), 0).rgb;
    c11 = texelFetch(uAtlasRgb, p1, 0).rgb;
  } else {
    c00 = texelFetch(uAtlasSpec, p0, 0).rgb;
    c10 = texelFetch(uAtlasSpec, ivec2(p1.x, p0.y), 0).rgb;
    c01 = texelFetch(uAtlasSpec, ivec2(p0.x, p1.y), 0).rgb;
    c11 = texelFetch(uAtlasSpec, p1, 0).rgb;
  }
  return mix(mix(c00, c10, fr.x), mix(c01, c11, fr.x), fr.y) / max(1.0, useRgb ? uTotals.y : uTotals.x);
}

float darkroomEnv(vec3 rd) {
  if (uAmbient <= 0.0001) return 0.0;
  float softbox = smoothstep(0.68, 0.92, dot(rd, normalize(vec3(0.25, 0.9, 0.35))));
  float rim = smoothstep(0.75, 0.96, dot(rd, normalize(vec3(-0.7, 0.5, -0.5))));
  return uAmbient * (0.08 + 0.14 * max(0.0, rd.y) + 1.35 * softbox + 0.55 * rim);
}

float benchAlbedo(vec3 p) {
  float gx = abs(fract(p.x / 25.0 + 0.5) - 0.5) * 25.0;
  float gz = abs(fract(p.z / 25.0 + 0.5) - 0.5) * 25.0;
  float r = length(vec2(gx, gz));
  float hole = smoothstep(2.6, 3.1, r);
  float cs = 1.0 + 0.25 * (smoothstep(2.9, 3.3, r) - smoothstep(3.5, 4.1, r));
  return (0.055 + 0.145 * hole) * cs;
}

float railAlbedo(vec3 p, vec3 n) {
  float base = 0.44;
  if (n.y > 0.7) {
    if (abs(p.z) < 4.5) base = 0.10;
    else if (abs(p.z) < 6.0) base = 0.26;
    if (abs(p.z) > 8.5) {
      float d50 = abs(fract(p.x / 50.0 + 0.5) - 0.5) * 50.0;
      float d10 = abs(fract(p.x / 10.0 + 0.5) - 0.5) * 10.0;
      float d5 = abs(fract(p.x / 5.0 + 0.5) - 0.5) * 5.0;
      if ((d50 < 0.48 && abs(p.z) > 9.0) || (d10 < 0.35 && abs(p.z) > 10.8) || (d5 < 0.28 && abs(p.z) > 12.2)) base = 0.08;
    }
  } else if (abs(p.y - 6.0) < 1.6) {
    base = 0.14;
  }
  return base;
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  uint pxIdx = uint(px.y) * uint(uCanvasSize.x) + uint(px.x);
  uint rng = hashSeed3(uSeed ^ 0x517cc1b7u, uCamFrame, pxIdx);
  bool splitOn = (uFlags & 1) != 0;
  bool useRgb = splitOn && (vUv.x > uSplitPos);

  vec2 jitter = vec2(rngNext(rng), rngNext(rng));
  vec2 ndc = ((vec2(px) + jitter) / uCanvasSize) * 2.0 - 1.0;
  vec3 ro = uCamEye.xyz;
  vec3 rd = normalize(uCamFwd + uCamRight.xyz * (ndc.x * uCamEye.w * uCamRight.w) + uCamUp * (ndc.y * uCamEye.w));

  uint stratum = (uCamFrame + uint(px.x * 7 + px.y * 13)) % 32u;
  float uWl = (float(stratum) + rngNext(rng)) / 32.0;
  float lambdaNm = LAMBDA_MIN + uWl * LAMBDA_SPAN;
  if (useRgb) {
    int ch = min(2, int(uWl * 3.0));
    lambdaNm = ch == 0 ? 630.0 : (ch == 1 ? 532.0 : 465.0);
  }
  vec3 camXYZ = wavelengthToXYZ(lambdaNm) * XYZ_PHOTON_NORM;
  float throughput = 1.0;
  bool isChromatic = false;
  vec3 radXYZ = vec3(0.0);

  for (int bounce = 0; bounce < 7; bounce++) {
    Hit hit = intersectScene(ro, rd, 4000.0, true);
    if (hit.surface == SURF_NONE) {
      float env = darkroomEnv(rd) * (bounce == 0 ? 0.35 : 1.0);
      vec3 bg = (bounce == 0 ? vec3(0.72, 0.84, 1.15) : vec3(0.95, 1.0, 1.08)) * env;
      radXYZ += (isChromatic ? camXYZ * env : bg) * throughput;
      break;
    }
    if (hit.partIdx >= 0 && hit.surface == SURF_DIELECTRIC && !hit.frontFace) {
      int gIdx = min(uGlassCount - 1, int(floor(fetchPart(hit.partIdx, 3).w + 0.5)));
      float a = lookupGlassAlpha(gIdx, lambdaNm, fetchPart(hit.partIdx, 6).x);
      if (a > 0.0) { throughput *= exp(-a * hit.t); isChromatic = true; }
    }
    vec3 nF = hit.frontFace ? hit.normal : -hit.normal;

    if (hit.surface == SURF_EMITTER) {
      int specIdx = int(floor(fetchPart(hit.partIdx, 3).w + 0.5));
      float pwr = fetchPart(hit.partIdx, 4).x;
      radXYZ += camXYZ * (evalSpectrumWeight(specIdx, lambdaNm) * 0.85 * clamp(pwr * 0.12, 0.4, 3.0) * throughput);
      break;
    }
    if (hit.surface == SURF_SCREEN && hit.screenSlot >= 0 && hit.screenSlot < 2) {
      vec4 v4 = fetchPart(hit.partIdx, 4);
      float alb = 0.88;
      if ((uFlags & 8) != 0) {
        float mx = (hit.uv.x - 0.5) * v4.x;
        float my = (hit.uv.y - 0.5) * v4.y;
        float g10 = min(abs(fract(mx/10.0 + 0.5)-0.5), abs(fract(my/10.0 + 0.5)-0.5)) * 10.0;
        if (min(abs(mx), abs(my)) < 0.22) alb = 0.68;
        else if (g10 < 0.18) alb = 0.78;
      }
      vec3 irr = sampleAtlas(hit.screenSlot, hit.uv, useRgb);
      float env = darkroomEnv(sampleCosineHemi(nF, rngNext(rng), rngNext(rng))) * alb;
      radXYZ += (irr * (alb / PI) * 24.0 + vec3(0.95, 1.0, 1.08) * env) * throughput;
      break;
    }
    if (hit.surface == SURF_BENCH) {
      float alb = benchAlbedo(hit.point);
      vec3 irr = sampleAtlas(2, hit.uv, useRgb);
      float fres = fresnelDielectric(max(0.0, dot(-rd, nF)), 1.0, 1.48);
      float eD = darkroomEnv(sampleCosineHemi(nF, rngNext(rng), rngNext(rng))) * alb * (1.0 - fres);
      float eS = darkroomEnv(reflect(rd, nF)) * fres * 0.45;
      radXYZ += (irr * (alb / PI) * 28.0 + vec3(0.94, 0.99, 1.08) * (eD + eS)) * throughput;
      break;
    }
    if (hit.surface == SURF_ABSORBER || hit.surface == SURF_DARK_METAL || hit.surface == SURF_RAIL_METAL || hit.surface == SURF_SELECTED) {
      float alb = hit.surface == SURF_ABSORBER ? 0.05 : (hit.surface == SURF_DARK_METAL ? 0.14 : (hit.surface == SURF_SELECTED ? 0.42 : (hit.partIdx < 0 ? railAlbedo(hit.point, nF) : 0.56)));
      vec3 tint = hit.surface == SURF_SELECTED ? vec3(0.42, 0.98, 1.65) : vec3(0.95, 1.0, 1.08);
      float cosV = max(0.0, dot(-rd, nF));
      float fres = fresnelDielectric(cosV, 1.0, 1.6);
      float dE = darkroomEnv(sampleCosineHemi(nF, rngNext(rng), rngNext(rng))) * alb;
      float sE = darkroomEnv(normalize(reflect(rd, nF) + sampleCosineHemi(nF, rngNext(rng), rngNext(rng))*0.18)) * fres * 0.65;
      float rimB = hit.surface == SURF_SELECTED ? 0.18 * pow(1.0 - cosV, 2.0) : 0.0;
      radXYZ += tint * (dE + sE + rimB) * throughput;
      break;
    }

    float cosI = clamp(-dot(rd, nF), 0.0, 1.0);
    float cN1, cD;
    bool hasC = getCoating(hit.partIdx, hit.yNorm, cN1, cD);
    if (hit.surface == SURF_MIRROR) {
      int mIdx = int(floor(fetchPart(hit.partIdx, 3).w + 0.5));
      vec2 nk = lookupMetalNK(mIdx, lambdaNm);
      float R = hasC ? fresnelThinFilm(cosI, 1.0, cN1, cD, nk.x, nk.y, lambdaNm) : fresnelConductor(cosI, 1.0, nk.x, nk.y);
      throughput *= R;
      isChromatic = isChromatic || hasC;
      ro = hit.point + nF * RAY_EPS;
      rd = normalize(reflect(rd, nF));
    } else if (hit.surface == SURF_SOAP_FILM) {
      float R = fresnelThinFilm(cosI, 1.0, cN1, cD, 1.0, 0.0, lambdaNm);
      float pR = clamp(max(R, 0.12), 0.0, 1.0);
      if (rngNext(rng) < pR) {
        float soft = max(0.08, darkroomEnv(normalize(reflect(rd, nF)))) * 2.2;
        radXYZ += camXYZ * (R * soft * throughput / pR);
        break;
      } else {
        throughput *= (1.0 - R) / max(1e-5, 1.0 - pR);
        ro = hit.point - nF * RAY_EPS;
      }
    } else if (hit.surface == SURF_DIELECTRIC) {
      int gIdx = min(uGlassCount - 1, int(floor(fetchPart(hit.partIdx, 3).w + 0.5)));
      float nG = lookupGlassN(gIdx, lambdaNm);
      float nI = hit.frontFace ? 1.0 : nG;
      float nT = hit.frontFace ? nG : 1.0;
      float R = hasC ? fresnelThinFilm(cosI, nI, cN1, cD, nT, 0.0, lambdaNm) : fresnelDielectric(cosI, nI, nT);
      vec3 tDir;
      if (!refractDir(rd, nF, nI / nT, tDir) || rngNext(rng) < R) {
        isChromatic = isChromatic || hasC;
        ro = hit.point + nF * RAY_EPS; rd = normalize(reflect(rd, nF));
      } else {
        float eta = nT / nI;
        throughput *= eta * eta;
        ro = hit.point - nF * RAY_EPS; rd = tDir;
      }
    }
  }
  fragColor = vec4(clamp(radXYZ, vec3(0.0), vec3(1e4)), 1.0);
}
`;

export const GLSL_DISPLAY_FS = `#version 300 es
precision highp float;
uniform highp sampler2D uCamTex;
uniform float uExposureEV;
uniform int uFlags;
uniform float uSplitPos;
uniform float uCanvasW;

in vec2 vUv;
out vec4 fragColor;

vec3 srgbOetf(vec3 c) {
  vec3 v = clamp(c, 0.0, 1.0);
  return mix(1.055 * pow(v, vec3(1.0 / 2.4)) - 0.055, v * 12.92, step(v, vec3(0.0031308)));
}

void main() {
  vec4 acc = texture(uCamTex, vUv);
  vec3 xE = (acc.rgb / max(1.0, acc.a)) * exp2(uExposureEV);
  vec3 rgb = vec3(
     3.2404542 * xE.x - 1.5371385 * xE.y - 0.4985314 * xE.z,
    -0.9692660 * xE.x + 1.8760108 * xE.y + 0.0415560 * xE.z,
     0.0556434 * xE.x - 0.2040259 * xE.y + 1.0572252 * xE.z
  );
  if ((uFlags & 2) == 0) {
    float lum = max(0.0, xE.y);
    float minC = min(rgb.r, min(rgb.g, rgb.b));
    if (minC < 0.0 && lum > 1e-7) {
      float t = lum / (lum - minC);
      rgb = vec3(lum) + t * (rgb - vec3(lum));
    } else {
      rgb = max(rgb, 0.0);
    }
  } else {
    rgb = max(rgb, 0.0);
  }
  if ((uFlags & 4) == 0) {
    float maxC = max(rgb.r, max(rgb.g, rgb.b));
    if (maxC > 1e-7) {
      float sc = 1.0 / (1.0 + maxC);
      float knee = clamp((maxC - 2.5) / 14.0, 0.0, 0.72);
      rgb = rgb * sc * (1.0 - knee) + vec3(maxC * sc) * knee;
    }
  }
  vec3 outC = srgbOetf(rgb);
  if ((uFlags & 1) != 0 && abs(vUv.x - uSplitPos) * uCanvasW < 1.1) {
    outC = vec3(0.98, 0.76, 0.22);
  }
  fragColor = vec4(outC, 1.0);
}
`;

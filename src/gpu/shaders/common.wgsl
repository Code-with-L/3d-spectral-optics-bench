// ============================================================================
// Spectral Bench — Common WGSL constants, structs, RNG, CIE 1931 XYZ, Sellmeier
// Units: geometry in millimetres (mm), wavelengths in nanometres (nm), flux in W.
// ============================================================================

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const SQRT1_2: f32 = 0.70710678119;
const LAMBDA_MIN: f32 = 380.0;
const LAMBDA_MAX: f32 = 780.0;
const LAMBDA_SPAN: f32 = 400.0;
// Exact integral of Wyman-Sloan-Shirley yFit_1931 over [380, 780] nm (nm).
const CIE_Y_INTEGRAL: f32 = 106.8569;
const XYZ_PHOTON_NORM: f32 = LAMBDA_SPAN / CIE_Y_INTEGRAL; // 3.743324

// Fixed-point scale for atomic<u32> per-dispatch splatting of normalized photon flux (~1.0).
// With <= 65,536 photons per dispatch, worst-case single-pixel sum is 65536 * 2 * 16384 = 2.15e9 < 2^32.
const FIXED_SCALE: f32 = 16384.0;
const FIXED_GUARD: u32 = 0xE0000000u;

const MGF2_INDEX: f32 = 1.38;
const MGF2_QW_550_NM: f32 = 99.637681; // 550 / (4 * 1.38) nm

const SCREEN_W: u32 = 512u;
const SCREEN_H: u32 = 256u;
const SCREEN_PIXELS: u32 = 131072u; // 512 * 256
const BENCH_W: u32 = 512u;
const BENCH_H: u32 = 320u;
const BENCH_PIXELS: u32 = 163840u; // 512 * 320
const TOTAL_IRRAD_PIXELS: u32 = 425984u; // 2 * SCREEN_PIXELS + BENCH_PIXELS

const SPEC_W: u32 = 128u;
const SPEC_H: u32 = 32u;
const SPEC_BINS: u32 = 64u;
const SPEC_SLOT_LEN: u32 = 262144u; // 128 * 32 * 64
const TOTAL_SPEC_BINS: u32 = 524288u; // 2 slots

const BENCH_X_MIN: f32 = -80.0;
const BENCH_X_MAX: f32 = 680.0;
const BENCH_Z_MIN: f32 = -240.0;
const BENCH_Z_MAX: f32 = 240.0;
const BENCH_WIDTH: f32 = 760.0;
const BENCH_DEPTH: f32 = 480.0;

// Surface kind tags
const SURF_NONE: u32 = 0u;
const SURF_DIELECTRIC: u32 = 1u;
const SURF_MIRROR: u32 = 2u;
const SURF_SOAP_FILM: u32 = 3u;
const SURF_SCREEN: u32 = 4u;
const SURF_BENCH: u32 = 5u;
const SURF_ABSORBER: u32 = 6u;
const SURF_EMITTER: u32 = 7u;
const SURF_RAIL_METAL: u32 = 8u;
const SURF_DARK_METAL: u32 = 9u;
const SURF_SELECTED: u32 = 10u;

struct Uniforms {
  camEye: vec4<f32>,       // xyz = eye (mm), w = tanHalfFov
  camRight: vec4<f32>,     // xyz = right, w = aspect
  camUp: vec4<f32>,        // xyz = up
  camFwd: vec4<f32>,       // xyz = forward
  render0: vec4<u32>,      // x = canvasW, y = canvasH, z = partCount, w = glassCount
  render1: vec4<u32>,      // x = seed, y = photonBatch, z = cameraFrame, w = maxDepth
  render2: vec4<u32>,      // x = photonsThisDispatch, y = sourceCount, z = flags, w = screenCount
  render3: vec4<f32>,      // x = exposureEV, y = ambientLevel, z = totalPower (W), w = splitPos
  sourceIndices: vec4<u32>,// up to 4 source part indices
  screenSizes: vec4<f32>,  // x = scr0W, y = scr0H, z = scr1W, w = scr1H (mm)
  totals: vec4<f32>,       // x = totalPhotonsSpec, y = totalPhotonsRgb, z = invCamSamples, w = unused
  sourceCdf: vec4<f32>,    // cumulative power weights for source selection
};

struct GlassGpu {
  B: vec4<f32>,  // B1, B2, B3 (dimensionless)
  C: vec4<f32>,  // C1, C2, C3 (um^2)
  a0: vec4<f32>, // alpha(380, 430, 480, 530 nm) in mm^-1
  a1: vec4<f32>, // alpha(580, 630, 680, 730 nm) in mm^-1
  a2: vec4<f32>, // alpha(780 nm)
};

struct PartGpu {
  v0: vec4<f32>, // pos.xyz (mm), kind
  v1: vec4<f32>, // bx.xyz, flags (bit0=enabled, bit1=selected, bit2=rect, bit3=impSample)
  v2: vec4<f32>, // by.xyz, screenSlot (-1, 0, 1)
  v3: vec4<f32>, // bz.xyz, matIdx
  v4: vec4<f32>, // geometry params p0..p3
  v5: vec4<f32>, // coatType (0/1/2), coatThicknessNm, coatIndex, coatGradientNm
  v6: vec4<f32>, // absorptionScale, unused, unused, boundRadius
  v7: vec4<f32>, // impDir.xyz, impCosMax (2.0 if disabled)
};

struct Tables {
  d65: array<vec4<f32>, 21>,   // 81 floats (5 nm steps), normalized so mean ~ 1
  bb: array<vec4<f32>, 21>,    // 81 floats (5 nm steps), 3200 K Planck
  metal: array<vec4<f32>, 21>, // 21 entries (20 nm steps): (Al_n, Al_k, Ag_n, Ag_k)
};

// --- Deterministic PCG32 RNG ---
fn pcgHash(input: u32) -> u32 {
  let state = input * 747796405u + 2891336453u;
  let shift = (state >> 28u) + 4u;
  let word = ((state >> shift) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

fn hashSeed3(a: u32, b: u32, c: u32) -> u32 {
  var h = pcgHash(a ^ 0xa511e9b3u);
  h = pcgHash(h ^ (b * 0x9e3779b1u));
  h = pcgHash(h ^ (c * 0x85ebca77u));
  return max(h, 1u);
}

fn rngNextU32(state: ptr<function, u32>) -> u32 {
  let old = *state;
  *state = old * 747796405u + 2891336453u;
  let shift = (old >> 28u) + 4u;
  let word = ((old >> shift) ^ old) * 277803737u;
  return (word >> 22u) ^ word;
}

fn rngNext(state: ptr<function, u32>) -> f32 {
  return f32(rngNextU32(state)) * (1.0 / 4294967296.0);
}

// --- Wyman, Sloan, Shirley (2013) multi-lobe CIE 1931 2-deg XYZ fit ---
fn wavelengthToXYZ(wave: f32) -> vec3<f32> {
  if (wave < LAMBDA_MIN || wave > LAMBDA_MAX) {
    return vec3<f32>(0.0);
  }
  let tx1 = (wave - 442.0) * select(0.0374, 0.0624, wave < 442.0);
  let tx2 = (wave - 599.8) * select(0.0323, 0.0264, wave < 599.8);
  let tx3 = (wave - 501.1) * select(0.0382, 0.0490, wave < 501.1);
  let x = 0.362 * exp(-0.5 * tx1 * tx1) + 1.056 * exp(-0.5 * tx2 * tx2) - 0.065 * exp(-0.5 * tx3 * tx3);

  let ty1 = (wave - 568.8) * select(0.0247, 0.0213, wave < 568.8);
  let ty2 = (wave - 530.9) * select(0.0322, 0.0613, wave < 530.9);
  let y = 0.821 * exp(-0.5 * ty1 * ty1) + 0.286 * exp(-0.5 * ty2 * ty2);

  let tz1 = (wave - 437.0) * select(0.0278, 0.0845, wave < 437.0);
  let tz2 = (wave - 459.0) * select(0.0725, 0.0385, wave < 459.0);
  let z = 1.217 * exp(-0.5 * tz1 * tz1) + 0.681 * exp(-0.5 * tz2 * tz2);

  return max(vec3<f32>(x, y, z), vec3<f32>(0.0));
}



fn lookupGlassN(g: GlassGpu, lambdaNm: f32) -> f32 {
  let lUm = lambdaNm * 1e-3;
  let l2 = lUm * lUm;
  let n2 = 1.0
    + (g.B.x * l2) / (l2 - g.C.x)
    + (g.B.y * l2) / (l2 - g.C.y)
    + (g.B.z * l2) / (l2 - g.C.z);
  return sqrt(max(1.0, n2));
}

fn glassAlphaAt(g: GlassGpu, idx: u32) -> f32 {
  if (idx < 4u) { return g.a0[idx]; }
  if (idx < 8u) { return g.a1[idx - 4u]; }
  return g.a2.x;
}

fn lookupGlassAlpha(g: GlassGpu, lambdaNm: f32, scale: f32) -> f32 {
  if (scale <= 0.0) { return 0.0; }
  let f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 1.0) * 8.0;
  let i0 = min(7u, u32(f));
  let t = f - f32(i0);
  return mix(glassAlphaAt(g, i0), glassAlphaAt(g, i0 + 1u), t) * scale;
}

fn buildOrthonormal(w: vec3<f32>, uOut: ptr<function, vec3<f32>>, vOut: ptr<function, vec3<f32>>) {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(w.y) < 0.9);
  let u = normalize(cross(up, w));
  *uOut = u;
  *vOut = cross(w, u);
}

fn sampleUniformCone(axis: vec3<f32>, cosMax: f32, u1: f32, u2: f32) -> vec3<f32> {
  let cosTheta = 1.0 - u1 * (1.0 - cosMax);
  let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
  let phi = TWO_PI * u2;
  var u: vec3<f32>;
  var v: vec3<f32>;
  buildOrthonormal(axis, &u, &v);
  return normalize(u * (cos(phi) * sinTheta) + v * (sin(phi) * sinTheta) + axis * cosTheta);
}

fn sampleCosineHemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
  let r = sqrt(u1);
  let phi = TWO_PI * u2;
  let z = sqrt(max(0.0, 1.0 - u1));
  var u: vec3<f32>;
  var v: vec3<f32>;
  buildOrthonormal(n, &u, &v);
  return normalize(u * (r * cos(phi)) + v * (r * sin(phi)) + n * z);
}

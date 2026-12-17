// ============================================================================
// Spectral Bench — Progressive 3D Spectral Camera Path Tracer (WebGPU / WGSL)
// Reads forward photon-traced irradiance on diffuse surfaces (screen & bench top)
// and follows exact per-wavelength specular paths through glass, mirrors & soap films.
// Optical sources are NEVER evaluated directly on diffuse hits (zero double-counting).
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<uniform> tables: Tables;
@group(0) @binding(2) var<storage, read> parts: array<PartGpu>;
@group(0) @binding(3) var<storage, read> glasses: array<GlassGpu>;
@group(0) @binding(4) var<storage, read> irradAccumSpec: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> irradAccumRgb: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> cameraAccum: array<vec4<f32>>;

fn sampleIrradMap(basePixel: u32, w: u32, h: u32, uv: vec2<f32>, useRgb: bool) -> vec3<f32> {
  let fx = clamp(uv.x, 0.0, 1.0) * f32(w) - 0.5;
  let fy = clamp(uv.y, 0.0, 1.0) * f32(h) - 0.5;
  let x0 = u32(clamp(floor(fx), 0.0, f32(w - 1u)));
  let y0 = u32(clamp(floor(fy), 0.0, f32(h - 1u)));
  let x1 = min(w - 1u, x0 + 1u);
  let y1 = min(h - 1u, y0 + 1u);
  let tx = clamp(fx - floor(fx), 0.0, 1.0);
  let ty = clamp(fy - floor(fy), 0.0, 1.0);

  let i00 = basePixel + y0 * w + x0;
  let i10 = basePixel + y0 * w + x1;
  let i01 = basePixel + y1 * w + x0;
  let i11 = basePixel + y1 * w + x1;

  var c00: vec3<f32>; var c10: vec3<f32>; var c01: vec3<f32>; var c11: vec3<f32>;
  if (useRgb) {
    c00 = irradAccumRgb[i00].xyz;
    c10 = irradAccumRgb[i10].xyz;
    c01 = irradAccumRgb[i01].xyz;
    c11 = irradAccumRgb[i11].xyz;
  } else {
    c00 = irradAccumSpec[i00].xyz;
    c10 = irradAccumSpec[i10].xyz;
    c01 = irradAccumSpec[i01].xyz;
    c11 = irradAccumSpec[i11].xyz;
  }
  let top = mix(c00, c10, tx);
  let bot = mix(c01, c11, tx);
  let norm = select(u.totals.x, u.totals.y, useRgb);
  return mix(top, bot, ty) / max(1.0, norm);
}

// Dim neutral darkroom studio overhead softbox so mechanical hardware & glass rims remain legible.
// Scales linearly with ambientLevel (0.0 = pitch black, optical sources only).
fn darkroomEnv(rd: vec3<f32>) -> f32 {
  let amb = u.render3.y;
  if (amb <= 0.0001) { return 0.0; }
  let up = max(0.0, rd.y);
  let softbox = smoothstep(0.68, 0.92, dot(rd, normalize(vec3<f32>(0.25, 0.9, 0.35))));
  let rimLight = smoothstep(0.75, 0.96, dot(rd, normalize(vec3<f32>(-0.7, 0.5, -0.5))));
  let fill = 0.08 + 0.14 * up;
  return amb * (fill + 1.35 * softbox + 0.55 * rimLight);
}

fn benchAlbedo(p: vec3<f32>) -> f32 {
  // Anodized optical breadboard with M6 tapped hole pattern on 25 mm metric centers
  let gx = abs(fract(p.x / 25.0 + 0.5) - 0.5) * 25.0;
  let gz = abs(fract(p.z / 25.0 + 0.5) - 0.5) * 25.0;
  let rHole = length(vec2<f32>(gx, gz));
  let hole = smoothstep(2.6, 3.1, rHole);
  let countersink = 1.0 + 0.25 * (smoothstep(2.9, 3.3, rHole) - smoothstep(3.5, 4.1, rHole));
  // Subtle chamfer edge border
  let edge = smoothstep(0.0, 8.0, min(min(p.x - BENCH_X_MIN, BENCH_X_MAX - p.x), min(p.z - BENCH_Z_MIN, BENCH_Z_MAX - p.z)));
  return (0.055 + 0.145 * hole) * countersink * (0.7 + 0.3 * edge);
}

fn railAlbedo(p: vec3<f32>, n: vec3<f32>) -> f32 {
  var base = 0.44;
  if (n.y > 0.7) {
    // Center dovetail groove
    if (abs(p.z) < 4.5) { base = 0.10; }
    else if (abs(p.z) < 6.0) { base = 0.26; }
    // Engraved mm scale graduation ticks along front (+Z) and back (-Z) bevels
    if (abs(p.z) > 8.5) {
      let d50 = abs(fract(p.x / 50.0 + 0.5) - 0.5) * 50.0;
      let d10 = abs(fract(p.x / 10.0 + 0.5) - 0.5) * 10.0;
      let d5 = abs(fract(p.x / 5.0 + 0.5) - 0.5) * 5.0;
      let in50 = d50 < 0.48 && abs(p.z) > 9.0;
      let in10 = d10 < 0.35 && abs(p.z) > 10.8;
      let in5 = d5 < 0.28 && abs(p.z) > 12.2;
      if (in50 || in10 || in5) { base = 0.08; }
    }
  } else {
    // Subtle machined side groove
    if (abs(p.y - 6.0) < 1.6) { base = 0.14; }
  }
  return base;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let cw = u.render0.x;
  let ch = u.render0.y;
  if (gid.x >= cw || gid.y >= ch) { return; }

  let pxIdx = gid.y * cw + gid.x;
  let frame = u.render1.z;
  var rng = hashSeed3(u.render1.x ^ 0x517cc1b7u, frame, pxIdx);

  let splitOn = (u.render2.z & 1u) != 0u;
  let pxNormX = (f32(gid.x) + 0.5) / f32(cw);
  let useRgb = splitOn && (pxNormX > u.render3.w);

  // Jittered sub-pixel camera ray
  let jx = rngNext(&rng);
  let jy = rngNext(&rng);
  let ndcX = ((f32(gid.x) + jx) / f32(cw)) * 2.0 - 1.0;
  let ndcY = 1.0 - ((f32(gid.y) + jy) / f32(ch)) * 2.0;

  var ro = u.camEye.xyz;
  var rd = normalize(
    u.camFwd.xyz
    + u.camRight.xyz * (ndcX * u.camEye.w * u.camRight.w)
    + u.camUp.xyz * (ndcY * u.camEye.w)
  );

  // Stratified hero wavelength for camera specular paths (glass/mirror/soap film dispersion)
  let stratum = (frame + (gid.x * 7u + gid.y * 13u)) % 32u;
  let uWl = (f32(stratum) + rngNext(&rng)) / 32.0;
  var lambdaNm = LAMBDA_MIN + uWl * LAMBDA_SPAN;
  if (useRgb) {
    let chI = min(2u, u32(uWl * 3.0));
    lambdaNm = select(select(465.0, 532.0, chI == 1u), 630.0, chI == 0u);
  }
  let camXYZWeight = wavelengthToXYZ(lambdaNm) * XYZ_PHOTON_NORM;
  // Equal-energy scalar throughput for spectral camera path + full XYZ accumulator
  var throughput = 1.0;
  // Track whether ray traversed a dispersive/chromatic interface (so we tint broadband photon map reads appropriately)
  var isChromatic = false;
  var radXYZ = vec3<f32>(0.0);

  let maxCamDepth = 8u;
  for (var bounce = 0u; bounce < maxCamDepth; bounce = bounce + 1u) {
    let hit = intersectScene(ro, rd, 4000.0, true);
    if (hit.surface == SURF_NONE) {
      let env = darkroomEnv(rd) * select(1.0, 0.35, bounce == 0u);
      // Slight cool laboratory backdrop tint in background only (neutral in reflections)
      let bgXYZ = select(vec3<f32>(0.95, 1.0, 1.08), vec3<f32>(0.72, 0.84, 1.15), bounce == 0u) * env;
      radXYZ = radXYZ + select(bgXYZ, camXYZWeight * env, isChromatic) * throughput;
      break;
    }

    // Beer-Lambert inside glass
    if (hit.partIdx >= 0 && hit.surface == SURF_DIELECTRIC && !hit.frontFace) {
      let hp = parts[u32(hit.partIdx)];
      let gIdx = min(u.render0.w - 1u, u32(round(hp.v3.w)));
      let alpha = lookupGlassAlpha(glasses[gIdx], lambdaNm, hp.v6.x);
      if (alpha > 0.0) {
        throughput = throughput * exp(-alpha * hit.t);
        isChromatic = true;
      }
    }

    let nFacing = select(-hit.normal, hit.normal, hit.frontFace);

    if (hit.surface == SURF_EMITTER) {
      // Directly visible luminous aperture of an optical source (never added onto diffuse hits)
      let part = parts[u32(hit.partIdx)];
      let specIdx = u32(round(part.v3.w));
      let sw = evalSpectrumWeight(specIdx, lambdaNm);
      let glow = 0.85 * clamp(part.v4.x * 0.12, 0.4, 3.0);
      radXYZ = radXYZ + camXYZWeight * (sw * glow * throughput);
      break;
    }

    if (hit.surface == SURF_SCREEN && hit.screenSlot >= 0 && hit.screenSlot < 2) {
      let part = parts[u32(hit.partIdx)];
      var albedo = 0.88; // matte Spectralon-like white diffuse screen
      if ((u.render2.z & 8u) != 0u) {
        // Subtle 10 mm metric calibration grid (painted lower diffuse reflectance, never invents light)
        let mx = (hit.uv.x - 0.5) * part.v4.x;
        let my = (hit.uv.y - 0.5) * part.v4.y;
        let g10 = min(abs(fract(mx / 10.0 + 0.5) - 0.5), abs(fract(my / 10.0 + 0.5) - 0.5)) * 10.0;
        let gAxis = min(abs(mx), abs(my));
        if (gAxis < 0.22) { albedo = 0.68; }
        else if (g10 < 0.18) { albedo = 0.78; }
      }
      // Read forward-traced irradiance (W/mm^2) -> Lambertian radiance = (albedo / PI) * E
      let irr = sampleIrradMap(u32(hit.screenSlot) * SCREEN_PIXELS, SCREEN_W, SCREEN_H, hit.uv, useRgb);
      let directL = irr * (albedo / PI) * 24.0;
      let env = darkroomEnv(sampleCosineHemisphere(nFacing, rngNext(&rng), rngNext(&rng))) * albedo;
      let ambL = vec3<f32>(0.95, 1.0, 1.08) * env;
      radXYZ = radXYZ + (directL + ambL) * throughput;
      break;
    }

    if (hit.surface == SURF_BENCH) {
      let albedo = benchAlbedo(hit.point);
      let irr = sampleIrradMap(2u * SCREEN_PIXELS, BENCH_W, BENCH_H, hit.uv, useRgb);
      let directL = irr * (albedo / PI) * 28.0;
      // Subtle grazing specular sheen on anodized aluminum breadboard (room light only)
      let cosV = max(0.0, dot(-rd, nFacing));
      let fres = fresnelDielectric(cosV, 1.0, 1.48);
      let diffDir = sampleCosineHemisphere(nFacing, rngNext(&rng), rngNext(&rng));
      let envDiff = darkroomEnv(diffDir) * albedo * (1.0 - fres);
      let rDir = reflect(rd, nFacing);
      let envSpec = darkroomEnv(rDir) * fres * 0.45;
      radXYZ = radXYZ + (directL + vec3<f32>(0.94, 0.99, 1.08) * (envDiff + envSpec)) * throughput;
      break;
    }

    if (hit.surface == SURF_ABSORBER || hit.surface == SURF_DARK_METAL || hit.surface == SURF_RAIL_METAL || hit.surface == SURF_SELECTED) {
      var albedo = 0.08;
      var tint = vec3<f32>(0.95, 1.0, 1.08);
      if (hit.surface == SURF_ABSORBER) {
        albedo = 0.05;
      } else if (hit.surface == SURF_DARK_METAL) {
        albedo = 0.14;
      } else if (hit.surface == SURF_RAIL_METAL) {
        albedo = select(0.56, railAlbedo(hit.point, nFacing), hit.partIdx < 0);
      } else if (hit.surface == SURF_SELECTED) {
        // Subtle cyan anodized accent on selected part carriage (never affects photon pass)
        albedo = 0.42;
        tint = vec3<f32>(0.42, 0.98, 1.65);
      }
      let cosV = max(0.0, dot(-rd, nFacing));
      let fres = fresnelDielectric(cosV, 1.0, 1.6);
      let dEnv = darkroomEnv(sampleCosineHemisphere(nFacing, rngNext(&rng), rngNext(&rng))) * albedo;
      let sEnv = darkroomEnv(normalize(reflect(rd, nFacing) + sampleCosineHemisphere(nFacing, rngNext(&rng), rngNext(&rng)) * 0.18)) * fres * 0.65;
      let rimBoost = select(0.0, 0.18 * pow(1.0 - cosV, 2.0), hit.surface == SURF_SELECTED);
      radXYZ = radXYZ + (tint * (dEnv + sEnv + rimBoost)) * throughput;
      break;
    }

    // Specular optical elements (glass, mirror, soap film)
    let part = parts[u32(hit.partIdx)];
    let cosI = clamp(-dot(rd, nFacing), 0.0, 1.0);
    var cN1 = 1.0;
    var cD = 0.0;
    let hasCoat = getCoating(part, hit.localYNorm, &cN1, &cD);

    if (hit.surface == SURF_MIRROR) {
      let mIdx = u32(round(part.v3.w));
      let nk = lookupMetalNK(mIdx, lambdaNm);
      var R = 1.0;
      if (hasCoat) {
        R = fresnelThinFilm(cosI, 1.0, cN1, cD, nk.x, nk.y, lambdaNm);
      } else {
        R = fresnelConductor(cosI, 1.0, nk.x, nk.y);
      }
      throughput = throughput * R;
      isChromatic = isChromatic || hasCoat;
      ro = hit.point + nFacing * RAY_EPS;
      rd = normalize(reflect(rd, nFacing));
    } else if (hit.surface == SURF_SOAP_FILM) {
      // Exact Airy interference color visible directly on the shimmering soap film in 3D!
      let R = fresnelThinFilm(cosI, 1.0, cN1, cD, 1.0, 0.0, lambdaNm);
      // Sample reflection/transmission cleanly; also capture direct room reflection via stochastic choice
      let pRefl = clamp(max(R, 0.12), 0.0, 1.0);
      if (rngNext(&rng) < pRefl) {
        // Add subtle wavelength-exact thin-film highlight from the overhead darkroom softbox
        let rDir = normalize(reflect(rd, nFacing));
        let soft = max(0.08, darkroomEnv(rDir)) * 2.2;
        radXYZ = radXYZ + camXYZWeight * (R * soft * throughput / pRefl);
        break;
      } else {
        throughput = throughput * ((1.0 - R) / max(1e-5, 1.0 - pRefl));
        ro = hit.point - nFacing * RAY_EPS;
      }
    } else if (hit.surface == SURF_DIELECTRIC) {
      let gIdx = min(u.render0.w - 1u, u32(round(part.v3.w)));
      let nGlass = lookupGlassN(glasses[gIdx], lambdaNm);
      let nI = select(nGlass, 1.0, hit.frontFace);
      let nT = select(1.0, nGlass, hit.frontFace);
      var R = 0.0;
      if (hasCoat) {
        R = fresnelThinFilm(cosI, nI, cN1, cD, nT, 0.0, lambdaNm);
      } else {
        R = fresnelDielectric(cosI, nI, nT);
      }
      var tDir = vec3<f32>(0.0);
      let canRefract = refractDir(rd, nFacing, nI / nT, &tDir);
      if (!canRefract || rngNext(&rng) < R) {
        isChromatic = isChromatic || hasCoat;
        ro = hit.point + nFacing * RAY_EPS;
        rd = normalize(reflect(rd, nFacing));
      } else {
        // Camera paths transport radiance L: apply exact (n_t / n_i)^2 Jacobian (cancels exiting back to air).
        let eta = nT / nI;
        throughput = throughput * (eta * eta);
        ro = hit.point - nFacing * RAY_EPS;
        rd = tDir;
      }
    }
  }

  // Clamp extreme fireflies only at absurd values (1e4) while preserving full HDR dynamic range
  let safeXYZ = clamp(radXYZ, vec3<f32>(0.0), vec3<f32>(1e4));
  if (frame == 0u) {
    cameraAccum[pxIdx] = vec4<f32>(safeXYZ, 1.0);
  } else {
    cameraAccum[pxIdx] = cameraAccum[pxIdx] + vec4<f32>(safeXYZ, 1.0);
  }
}

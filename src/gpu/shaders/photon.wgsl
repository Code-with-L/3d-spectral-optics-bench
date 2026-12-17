// ============================================================================
// Spectral Bench — Forward Photon Tracing Compute Shader (WebGPU / WGSL)
// Emits photons from optical sources with continuous stratified wavelength
// sampling and unbiased MIS importance sampling for point sources.
// Deposits normalized flux into fixed-point atomic<u32> buffers with overflow guard.
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<uniform> tables: Tables;
@group(0) @binding(2) var<storage, read> parts: array<PartGpu>;
@group(0) @binding(3) var<storage, read> glasses: array<GlassGpu>;
@group(0) @binding(4) var<storage, read_write> irradSplat: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> specSplat: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> statsAtomic: array<atomic<u32>, 8>;

fn atomicAddGuarded(idx: u32, valFixed: u32) {
  if (valFixed == 0u) { return; }
  let prev = atomicLoad(&irradSplat[idx]);
  if (prev < FIXED_GUARD) {
    let old = atomicAdd(&irradSplat[idx], valFixed);
    if (old > 0xFFFFFFFFu - valFixed) {
      atomicStore(&irradSplat[idx], 0xFFFFFFFFu);
      atomicAdd(&statsAtomic[5], 1u);
    }
  } else {
    atomicAdd(&statsAtomic[5], 1u);
  }
}

fn splatXYZ(pixelIndex: u32, xyzNorm: vec3<f32>) {
  let base = pixelIndex * 4u;
  let qx = u32(clamp(xyzNorm.x * FIXED_SCALE, 0.0, 268435455.0));
  let qy = u32(clamp(xyzNorm.y * FIXED_SCALE, 0.0, 268435455.0));
  let qz = u32(clamp(xyzNorm.z * FIXED_SCALE, 0.0, 268435455.0));
  atomicAddGuarded(base + 0u, qx);
  atomicAddGuarded(base + 1u, qy);
  atomicAddGuarded(base + 2u, qz);
  atomicAdd(&irradSplat[base + 3u], 1u);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let numPhotons = u.render2.x;
  let srcCount = u.render2.y;
  if (idx >= numPhotons || srcCount == 0u || u.render3.z <= 0.0) { return; }

  let isRgb = (u.render2.z & 16u) != 0u;
  let batch = u.render1.y + select(0u, 0x40000000u, isRgb);
  var rng = hashSeed3(u.render1.x, batch, idx);

  // Select source proportional to radiant power (CDF in u.sourceCdf)
  let uSrc = rngNext(&rng);
  var sSlot = 0u;
  for (var j = 0u; j < 4u; j = j + 1u) {
    if (j + 1u < srcCount && uSrc > u.sourceCdf[j]) {
      sSlot = j + 1u;
    }
  }
  let srcIdx = u.sourceIndices[sSlot];
  let src = parts[srcIdx];
  let kind = u32(round(src.v0.w));
  let specIdx = u32(round(src.v3.w));
  let srcFlags = u32(round(src.v1.w));
  let isRect = (srcFlags & 4u) != 0u;
  let bx = src.v1.xyz;
  let by = src.v2.xyz;
  let bz = src.v3.xyz;
  let sPos = src.v0.xyz;

  // Continuous stratified wavelength sampling across [380, 780] nm (64 strata)
  let strata = 64u;
  let stratum = (idx + batch * 17u) % strata;
  let uWave = (f32(stratum) + rngNext(&rng)) / f32(strata);
  let sw = sampleSourceSpectrum(specIdx, uWave, rngNext(&rng), isRgb);
  let lambdaNm = sw.x;
  let specWgt = sw.y;
  if (specWgt <= 0.0) { return; }

  // Normalized photon flux (dimensionless; scaled back by totalPower in resolve.wgsl to prevent u32 overflow)
  let initFlux = specWgt;
  var flux = initFlux;
  var ro = vec3<f32>(0.0);
  var rd = vec3<f32>(1.0, 0.0, 0.0);

  if (kind == 0u) {
    // Collimated source
    var ly = 0.0;
    var lz = 0.0;
    if (isRect) {
      lz = (rngNext(&rng) - 0.5) * src.v4.y;
      ly = (rngNext(&rng) - 0.5) * src.v4.z;
    } else {
      let rr = sqrt(rngNext(&rng));
      let ang = TWO_PI * rngNext(&rng);
      lz = rr * cos(ang) * src.v4.y * 0.5;
      ly = rr * sin(ang) * src.v4.z * 0.5;
    }
    ro = sPos + bx * 0.1 + by * ly + bz * lz;
    if (src.v4.w > 1e-4) {
      rd = sampleUniformCone(bx, cos(src.v4.w), rngNext(&rng), rngNext(&rng));
    } else {
      rd = bx;
    }
  } else {
    // Point source with optional unbiased MIS importance sampling toward first downstream element
    ro = sPos + bx * 0.1;
    let cosSrc = cos(clamp(src.v4.w, 0.008, 1.55));
    let omegaSrc = TWO_PI * (1.0 - cosSrc);
    let impCos = src.v7.w;
    if (impCos <= 1.0 && impCos > cosSrc) {
      let impDir = src.v7.xyz;
      let omegaTgt = TWO_PI * (1.0 - impCos);
      if (rngNext(&rng) < 0.8) {
        rd = sampleUniformCone(impDir, impCos, rngNext(&rng), rngNext(&rng));
      } else {
        rd = sampleUniformCone(bx, cosSrc, rngNext(&rng), rngNext(&rng));
      }
      if (dot(rd, bx) < cosSrc) { return; }
      let inTgt = select(0.0, 1.0, dot(rd, impDir) >= impCos);
      let pdf = 0.8 * (inTgt / omegaTgt) + 0.2 * (1.0 / omegaSrc);
      flux = flux * ((1.0 / omegaSrc) / pdf);
    } else {
      rd = sampleUniformCone(bx, cosSrc, rngNext(&rng), rngNext(&rng));
    }
  }

  let trackStats = !isRgb;
  if (trackStats) {
    atomicAdd(&statsAtomic[0], 1u);
    atomicAdd(&statsAtomic[3], u32(clamp(flux * 1024.0, 0.0, 65535.0)));
  }

  let maxDepth = u.render1.w;
  var depth = 0u;
  var events = 0u;
  var alive = true;

  loop {
    if (!alive || depth >= maxDepth) { break; }
    let hit = intersectScene(ro, rd, 3000.0, false);
    if (hit.surface == SURF_NONE) { alive = false; break; }
    events = events + 1u;

    // Beer-Lambert absorption when traversing inside a dielectric glass solid
    if (hit.partIdx >= 0 && hit.surface == SURF_DIELECTRIC && !hit.frontFace) {
      let hp = parts[u32(hit.partIdx)];
      let gIdx = min(u.render0.w - 1u, u32(round(hp.v3.w)));
      let alpha = lookupGlassAlpha(glasses[gIdx], lambdaNm, hp.v6.x);
      if (alpha > 0.0) {
        flux = flux * exp(-alpha * hit.t);
      }
    }

    if (hit.surface == SURF_SCREEN && hit.screenSlot >= 0 && hit.screenSlot < 2) {
      let slot = u32(hit.screenSlot);
      let sx = min(SCREEN_W - 1u, u32(clamp(hit.uv.x, 0.0, 0.999999) * f32(SCREEN_W)));
      let sy = min(SCREEN_H - 1u, u32(clamp(hit.uv.y, 0.0, 0.999999) * f32(SCREEN_H)));
      let xyz = wavelengthToXYZ(lambdaNm) * (flux * XYZ_PHOTON_NORM);
      splatXYZ(slot * SCREEN_PIXELS + sy * SCREEN_W + sx, xyz);

      if (!isRgb) {
        let bxI = min(SPEC_W - 1u, u32(clamp(hit.uv.x, 0.0, 0.999999) * f32(SPEC_W)));
        let byI = min(SPEC_H - 1u, u32(clamp(hit.uv.y, 0.0, 0.999999) * f32(SPEC_H)));
        let bin = min(SPEC_BINS - 1u, u32(clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0.0, 0.999999) * f32(SPEC_BINS)));
        let sOffset = slot * SPEC_SLOT_LEN + (byI * SPEC_W + bxI) * SPEC_BINS + bin;
        let q = u32(clamp(flux * FIXED_SCALE, 0.0, 268435455.0));
        atomicAdd(&specSplat[sOffset], q);
        atomicAdd(&statsAtomic[2], 1u);
      }
      alive = false;
      break;
    }

    if (hit.surface == SURF_BENCH) {
      let bxI = min(BENCH_W - 1u, u32(clamp(hit.uv.x, 0.0, 0.999999) * f32(BENCH_W)));
      let byI = min(BENCH_H - 1u, u32(clamp(hit.uv.y, 0.0, 0.999999) * f32(BENCH_H)));
      let xyz = wavelengthToXYZ(lambdaNm) * (flux * XYZ_PHOTON_NORM);
      splatXYZ(2u * SCREEN_PIXELS + byI * BENCH_W + bxI, xyz);
      if (trackStats) { atomicAdd(&statsAtomic[2], 1u); }
      alive = false;
      break;
    }

    if (hit.surface == SURF_ABSORBER || hit.surface == SURF_RAIL_METAL || hit.surface == SURF_DARK_METAL || hit.surface == SURF_EMITTER) {
      alive = false;
      break;
    }

    let part = parts[u32(hit.partIdx)];
    let nFacing = select(-hit.normal, hit.normal, hit.frontFace);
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
      flux = flux * R;
      ro = hit.point + nFacing * RAY_EPS;
      rd = normalize(reflect(rd, nFacing));
    } else if (hit.surface == SURF_SOAP_FILM) {
      let R = fresnelThinFilm(cosI, 1.0, cN1, cD, 1.0, 0.0, lambdaNm);
      if (rngNext(&rng) < R) {
        ro = hit.point + nFacing * RAY_EPS;
        rd = normalize(reflect(rd, nFacing));
      } else {
        ro = hit.point - nFacing * RAY_EPS;
      }
    } else if (hit.surface == SURF_DIELECTRIC) {
      // Forward photons transport flux (W), NOT radiance: no (n_t/n_i)^2 factor on refraction.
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
        ro = hit.point + nFacing * RAY_EPS;
        rd = normalize(reflect(rd, nFacing));
      } else {
        ro = hit.point - nFacing * RAY_EPS;
        rd = tDir;
      }
    } else {
      alive = false;
      break;
    }

    depth = depth + 1u;

    // Unbiased Russian roulette after depth 5
    if (depth >= 5u) {
      let rel = flux / max(1e-6, initFlux);
      if (rel < 0.85) {
        let q = clamp(rel, 0.1, 0.95);
        if (rngNext(&rng) >= q) {
          alive = false;
          break;
        }
        flux = flux / q;
      }
    }
  }

  if (trackStats) {
    if (events > 0u) { atomicAdd(&statsAtomic[1], events); }
    if (alive && depth >= maxDepth) {
      atomicAdd(&statsAtomic[4], u32(clamp(flux * 1024.0, 0.0, 65535.0)));
    }
  }
}

import {
  LAMBDA_MIN,
  LAMBDA_SPAN,
  RGB_APPROX_WAVELENGTHS,
  XYZ_PHOTON_NORM,
  sampleSpectrum,
  wavelengthToCieXYZ,
} from './color';
import { fresnelConductor, fresnelDielectric, fresnelThinFilm } from './fresnel';
import { BENCH_DEPTH, BENCH_WIDTH, intersectScene, isSourcePart, partBoundingRadius } from './intersect';
import {
  add3,
  clamp,
  cross3,
  dot3,
  len3,
  localDirToWorld,
  localPointToWorld,
  norm3,
  partBasis,
  reflect3,
  scale3,
  sub3,
  DEG2RAD,
} from './math3d';
import { MGF2_INDEX, MGF2_QW_550_NM, glassAbsorption, glassIndexOfRefraction, metalComplexIndex } from './materials';
import { PcgRng, hashSeed3 } from './rng';
import type { OpticalPart, Ray, RaySegment, Vec3 } from './types';

const RAY_EPS = 2e-3;

function buildOrthonormal(w: Vec3): [Vec3, Vec3] {
  const up: Vec3 = Math.abs(w[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const u = norm3(cross3(up, w));
  const v = cross3(w, u);
  return [u, v];
}

function sampleUniformCone(axis: Vec3, cosMax: number, u1: number, u2: number): Vec3 {
  const cosTheta = 1 - u1 * (1 - cosMax);
  const sinTheta = Math.sqrt(Math.max(0, 1 - cosTheta * cosTheta));
  const phi = 2 * Math.PI * u2;
  const [u, v] = buildOrthonormal(axis);
  return norm3([
    u[0] * Math.cos(phi) * sinTheta + v[0] * Math.sin(phi) * sinTheta + axis[0] * cosTheta,
    u[1] * Math.cos(phi) * sinTheta + v[1] * Math.sin(phi) * sinTheta + axis[1] * cosTheta,
    u[2] * Math.cos(phi) * sinTheta + v[2] * Math.sin(phi) * sinTheta + axis[2] * cosTheta,
  ]);
}

function refractVec(dir: Vec3, nFacing: Vec3, eta: number): Vec3 | null {
  const cosI = -dot3(dir, nFacing);
  const sin2T = eta * eta * Math.max(0, 1 - cosI * cosI);
  if (sin2T >= 1.0) return null;
  const cosT = Math.sqrt(Math.max(0, 1 - sin2T));
  return norm3([
    eta * dir[0] + (eta * cosI - cosT) * nFacing[0],
    eta * dir[1] + (eta * cosI - cosT) * nFacing[1],
    eta * dir[2] + (eta * cosI - cosT) * nFacing[2],
  ]);
}

function getCoatingParams(part: OpticalPart, localYNorm: number): { active: boolean; n1: number; dNm: number } {
  const c = part.coating;
  if (part.kind === 'soap-film') {
    const grad = c.gradientNm ?? 0;
    // Gravity drains film downward: thinner at top (+1), thicker at bottom (-1)
    const dNm = Math.max(10, c.thicknessNm - localYNorm * 0.5 * grad);
    return { active: true, n1: Math.max(1.01, c.index), dNm };
  }
  if (c.type === 'mgf2-550') {
    return { active: true, n1: MGF2_INDEX, dNm: MGF2_QW_550_NM };
  }
  if (c.type === 'custom-film' && c.thicknessNm > 0.1) {
    return { active: true, n1: Math.max(1.01, c.index), dNm: c.thicknessNm };
  }
  return { active: false, n1: 1, dNm: 0 };
}

export interface ImportanceTarget {
  hasTarget: boolean;
  dir: Vec3;
  cosMax: number;
}

/** Find the nearest downstream optical element ahead of a point source for unbiased MIS. */
export function findImportanceTarget(source: OpticalPart, parts: OpticalPart[]): ImportanceTarget {
  const b = partBasis(source);
  const srcPos = localPointToWorld(b, [0.05, 0, 0]);
  const srcAxis = b.bx;
  let bestDist = Infinity;
  let bestPart: OpticalPart | null = null;

  for (const p of parts) {
    if (!p.enabled || p.id === source.id || isSourcePart(p)) continue;
    const toP = sub3([p.x, p.y, p.z], srcPos);
    const along = dot3(toP, srcAxis);
    if (along <= 5) continue;
    const dist = len3(toP);
    if (dist < bestDist) {
      bestDist = dist;
      bestPart = p;
    }
  }

  if (!bestPart || !source.importanceSample) {
    return { hasTarget: false, dir: srcAxis, cosMax: 1 };
  }
  const toP = sub3([bestPart.x, bestPart.y, bestPart.z], srcPos);
  const dist = len3(toP);
  const rad = partBoundingRadius(bestPart);
  if (dist <= rad * 1.05) {
    return { hasTarget: false, dir: srcAxis, cosMax: 1 };
  }
  const sinMax = Math.min(0.999, rad / dist);
  const cosMax = Math.sqrt(Math.max(0, 1 - sinMax * sinMax));
  return { hasTarget: true, dir: norm3(toP), cosMax };
}

export interface DeterministicTraceResult {
  segments: RaySegment[];
  exitOrigin: Vec3;
  exitDir: Vec3;
  hitScreen: boolean;
  screenUv: [number, number];
  screenSlot: number;
  bounces: number;
}

/**
 * Deterministic CPU ray tracer following the dominant refracted/transmitted path
 * (plus optional secondary Fresnel reflection branches when branchReflections = true).
 * Used for exact unit tests (prism deviation, lens focal length, mirror caustic)
 * and the exact live viewport Ray Overlay.
 */
export function traceDeterministicRay(
  startRay: Ray,
  parts: OpticalPart[],
  wavelengthNm: number,
  options?: {
    maxDepth?: number;
    includeBench?: boolean;
    branchReflections?: boolean;
    minFlux?: number;
  },
): DeterministicTraceResult {
  const maxDepth = options?.maxDepth ?? 16;
  const includeBench = options?.includeBench ?? false;
  const branchReflections = options?.branchReflections ?? false;
  const minFlux = options?.minFlux ?? 0.02;

  const segments: RaySegment[] = [];
  let primaryExitOrigin: Vec3 = startRay.origin;
  let primaryExitDir: Vec3 = startRay.dir;
  let primaryHitScreen = false;
  let primaryScreenUv: [number, number] = [0, 0];
  let primaryScreenSlot = -1;
  let primaryBounces = 0;

  interface QueueItem {
    ray: Ray;
    flux: number;
    depth: number;
    isPrimary: boolean;
    isReflected: boolean;
  }
  const queue: QueueItem[] = [{ ray: startRay, flux: 1, depth: 0, isPrimary: true, isReflected: false }];

  while (queue.length > 0 && segments.length < 256) {
    const cur = queue.shift()!;
    if (cur.depth >= maxDepth || cur.flux < minFlux) continue;

    const hit = intersectScene(cur.ray, parts, includeBench, RAY_EPS, 1200);
    if (!hit) {
      const endPt = add3(cur.ray.origin, scale3(cur.ray.dir, 420));
      segments.push({
        from: cur.ray.origin,
        to: endPt,
        wavelengthNm,
        flux: cur.flux,
        isReflected: cur.isReflected,
      });
      if (cur.isPrimary) {
        primaryExitOrigin = cur.ray.origin;
        primaryExitDir = cur.ray.dir;
      }
      continue;
    }

    let flux = cur.flux;
    // Apply Beer-Lambert attenuation when traveling inside glass
    if (hit.partIndex >= 0 && hit.surface === 'dielectric' && !hit.frontFace) {
      const p = parts[hit.partIndex];
      const alpha = glassAbsorption(p.glass, wavelengthNm, p.absorptionScale);
      flux *= Math.exp(-alpha * hit.t);
    }

    segments.push({
      from: cur.ray.origin,
      to: hit.point,
      wavelengthNm,
      flux: cur.flux,
      isReflected: cur.isReflected,
    });

    if (cur.isPrimary) {
      primaryBounces = cur.depth + 1;
      primaryExitOrigin = hit.point;
    }

    if (hit.surface === 'screen') {
      if (cur.isPrimary) {
        primaryHitScreen = true;
        primaryScreenUv = [hit.u, hit.v];
        primaryScreenSlot = hit.screenSlot;
        primaryExitDir = cur.ray.dir;
      }
      continue;
    }

    if (
      hit.surface === 'bench' ||
      hit.surface === 'absorber' ||
      hit.surface === 'rail-metal' ||
      hit.surface === 'emitter'
    ) {
      if (cur.isPrimary) primaryExitDir = cur.ray.dir;
      continue;
    }

    const part = parts[hit.partIndex];
    const nFacing: Vec3 = hit.frontFace ? hit.normal : scale3(hit.normal, -1);
    const cosI = clamp(-dot3(cur.ray.dir, nFacing), 0, 1);

    if (hit.surface === 'mirror') {
      const { n, k } = metalComplexIndex(part.metal, wavelengthNm);
      const coat = getCoatingParams(part, hit.localYNorm);
      const R = coat.active
        ? fresnelThinFilm(cosI, 1.0, coat.n1, coat.dNm, n, k, wavelengthNm)
        : fresnelConductor(cosI, 1.0, n, k);
      const rDir = norm3(reflect3(cur.ray.dir, nFacing));
      const nextOrigin = add3(hit.point, scale3(nFacing, RAY_EPS));
      if (cur.isPrimary) primaryExitDir = rDir;
      queue.push({
        ray: { origin: nextOrigin, dir: rDir },
        flux: flux * R,
        depth: cur.depth + 1,
        isPrimary: cur.isPrimary,
        isReflected: true,
      });
      continue;
    }

    if (hit.surface === 'soap-film') {
      const coat = getCoatingParams(part, hit.localYNorm);
      const R = fresnelThinFilm(cosI, 1.0, coat.n1, coat.dNm, 1.0, 0, wavelengthNm);
      const rDir = norm3(reflect3(cur.ray.dir, nFacing));
      const tOrigin = add3(hit.point, scale3(nFacing, -RAY_EPS));
      const rOrigin = add3(hit.point, scale3(nFacing, RAY_EPS));
      queue.push({
        ray: { origin: tOrigin, dir: cur.ray.dir },
        flux: flux * (1 - R),
        depth: cur.depth + 1,
        isPrimary: cur.isPrimary,
        isReflected: cur.isReflected,
      });
      if (branchReflections || R > 0.015) {
        queue.push({
          ray: { origin: rOrigin, dir: rDir },
          flux: Math.max(flux * R, branchReflections ? 0.25 : 0),
          depth: cur.depth + 1,
          isPrimary: false,
          isReflected: true,
        });
      }
      continue;
    }

    if (hit.surface === 'dielectric') {
      const nGlass = glassIndexOfRefraction(part.glass, wavelengthNm);
      const nI = hit.frontFace ? 1.0 : nGlass;
      const nT = hit.frontFace ? nGlass : 1.0;
      const coat = getCoatingParams(part, hit.localYNorm);
      const R = coat.active
        ? fresnelThinFilm(cosI, nI, coat.n1, coat.dNm, nT, 0, wavelengthNm)
        : fresnelDielectric(cosI, nI, nT);
      const tDir = refractVec(cur.ray.dir, nFacing, nI / nT);
      const rDir = norm3(reflect3(cur.ray.dir, nFacing));
      const rOrigin = add3(hit.point, scale3(nFacing, RAY_EPS));

      if (!tDir || R >= 0.9999) {
        // Total internal reflection
        if (cur.isPrimary) primaryExitDir = rDir;
        queue.push({
          ray: { origin: rOrigin, dir: rDir },
          flux,
          depth: cur.depth + 1,
          isPrimary: cur.isPrimary,
          isReflected: true,
        });
      } else {
        const tOrigin = add3(hit.point, scale3(nFacing, -RAY_EPS));
        if (cur.isPrimary) primaryExitDir = tDir;
        queue.push({
          ray: { origin: tOrigin, dir: tDir },
          flux: flux * (1 - R),
          depth: cur.depth + 1,
          isPrimary: cur.isPrimary,
          isReflected: cur.isReflected,
        });
        if (branchReflections && R > 0.015 && cur.depth < 3 && flux * R >= minFlux) {
          queue.push({
            ray: { origin: rOrigin, dir: rDir },
            flux: flux * R,
            depth: cur.depth + 1,
            isPrimary: false,
            isReflected: true,
          });
        }
      }
    }
  }

  return {
    segments,
    exitOrigin: primaryExitOrigin,
    exitDir: primaryExitDir,
    hitScreen: primaryHitScreen,
    screenUv: primaryScreenUv,
    screenSlot: primaryScreenSlot,
    bounces: primaryBounces,
  };
}

/** Generate exact preview rays per wavelength from all enabled sources for the 3D ray overlay. */
export function buildOverlayRays(
  parts: OpticalPart[],
  rayDensity: number,
  maxDepth: number,
  rgbApprox: boolean,
): RaySegment[] {
  const all: RaySegment[] = [];
  const spectralWaves = rgbApprox ? RGB_APPROX_WAVELENGTHS : [410, 450, 486.1, 532, 587.6, 625, 665];
  const count = Math.max(1, Math.min(7, rayDensity));

  for (const src of parts) {
    if (!src.enabled || !isSourcePart(src)) continue;
    const b = partBasis(src);
    const waves =
      src.spectrum === 'laser-450'
        ? [450]
        : src.spectrum === 'laser-532'
          ? [532]
          : src.spectrum === 'laser-650'
            ? [650]
            : spectralWaves;

    const offsets: number[] = [];
    if (count === 1) {
      offsets.push(0);
    } else {
      for (let i = 0; i < count; i++) {
        offsets.push(-0.82 + (1.64 * i) / (count - 1));
      }
    }

    for (const off of offsets) {
      for (const wl of waves) {
        let origin: Vec3;
        let dir: Vec3;
        if (src.kind === 'collimated-source') {
          origin = localPointToWorld(b, [0.1, 0, off * src.beamWidth * 0.5]);
          dir = b.bx;
        } else {
          origin = localPointToWorld(b, [0.1, 0, 0]);
          const ang = off * Math.min(src.halfAngle, 35) * 0.5 * DEG2RAD;
          dir = norm3(localDirToWorld(b, [Math.cos(ang), 0, Math.sin(ang)]));
        }
        const res = traceDeterministicRay({ origin, dir }, parts, wl, {
          maxDepth: Math.min(maxDepth, 14),
          includeBench: true,
          branchReflections: true,
          minFlux: 0.02,
        });
        all.push(...res.segments);
      }
    }
  }
  return all;
}

export interface CpuPhotonBuffers {
  screenW: number;
  screenH: number;
  specW: number;
  specH: number;
  specBins: number;
  benchW: number;
  benchH: number;
  /** Up to 2 screen accumulation buffers, RGBA32F (X, Y, Z, rawHits) * N_total_photons */
  screensXyz: [Float32Array, Float32Array];
  screensSpec: [Float32Array, Float32Array];
  benchXyz: Float32Array;
  totalPhotons: number;
  totalEvents: number;
  totalDeposited: number;
  totalEmittedFlux: number;
  lostDepthFlux: number;
}

export function createCpuPhotonBuffers(
  screenW = 256,
  screenH = 128,
  specW = 128,
  specH = 32,
  specBins = 64,
  benchW = 256,
  benchH = 160,
): CpuPhotonBuffers {
  return {
    screenW,
    screenH,
    specW,
    specH,
    specBins,
    benchW,
    benchH,
    screensXyz: [new Float32Array(screenW * screenH * 4), new Float32Array(screenW * screenH * 4)],
    screensSpec: [new Float32Array(specW * specH * specBins), new Float32Array(specW * specH * specBins)],
    benchXyz: new Float32Array(benchW * benchH * 4),
    totalPhotons: 0,
    totalEvents: 0,
    totalDeposited: 0,
    totalEmittedFlux: 0,
    lostDepthFlux: 0,
  };
}

export function clearCpuPhotonBuffers(buf: CpuPhotonBuffers): void {
  buf.screensXyz[0].fill(0);
  buf.screensXyz[1].fill(0);
  buf.screensSpec[0].fill(0);
  buf.screensSpec[1].fill(0);
  buf.benchXyz.fill(0);
  buf.totalPhotons = 0;
  buf.totalEvents = 0;
  buf.totalDeposited = 0;
  buf.totalEmittedFlux = 0;
  buf.lostDepthFlux = 0;
}

/**
 * Forward Monte Carlo photon tracer on CPU (reference implementation).
 * Accumulates unnormalized (flux_i * ...) sums; divide by buf.totalPhotons to get irradiance (W/mm^2).
 */
export function tracePhotonsCpu(
  parts: OpticalPart[],
  buf: CpuPhotonBuffers,
  count: number,
  seed: number,
  batchIndex: number,
  maxDepth: number,
  rgbApprox = false,
  specOnly = false,
): void {
  const sources = parts.filter((p) => p.enabled && isSourcePart(p));
  if (sources.length === 0) return;
  const screens = parts.filter((p) => p.enabled && p.kind === 'screen');
  const totalPower = sources.reduce((acc, s) => acc + Math.max(0, s.power), 0);
  if (totalPower <= 0) return;

  const targets = sources.map((s) => findImportanceTarget(s, parts));
  const strata = 64;

  for (let i = 0; i < count; i++) {
    const rng = new PcgRng(hashSeed3(seed, batchIndex, i));

    // Pick source proportional to radiant power
    const uSrc = rng.next() * totalPower;
    let accumP = 0;
    let sIdx = 0;
    for (let j = 0; j < sources.length; j++) {
      accumP += sources[j].power;
      if (uSrc <= accumP) {
        sIdx = j;
        break;
      }
    }
    const src = sources[sIdx];
    const tgt = targets[sIdx];
    const b = partBasis(src);

    // Continuous stratified wavelength sampling
    const stratum = (i + batchIndex * 17) % strata;
    const uWave = (stratum + rng.next()) / strata;
    const { lambdaNm: wavelengthNm, weight: specWgt } = sampleSpectrum(src.spectrum, uWave, rng.next(), rgbApprox);
    const lambdaNm = wavelengthNm;
    if (specWgt <= 0) continue;

    // Emit photon carrying totalPower (since we selected source with pdf = power_i / totalPower)
    let flux = totalPower * specWgt;
    let origin: Vec3;
    let dir: Vec3;

    if (src.kind === 'collimated-source') {
      let ly: number;
      let lz: number;
      if (src.beamShape === 'rect') {
        lz = (rng.next() - 0.5) * src.beamWidth;
        ly = (rng.next() - 0.5) * src.beamHeight;
      } else {
        const rr = Math.sqrt(rng.next());
        const ang = 2 * Math.PI * rng.next();
        lz = rr * Math.cos(ang) * src.beamWidth * 0.5;
        ly = rr * Math.sin(ang) * src.beamHeight * 0.5;
      }
      origin = localPointToWorld(b, [0.1, ly, lz]);
      if (src.halfAngle > 0.005) {
        const cosMax = Math.cos(src.halfAngle * DEG2RAD);
        dir = sampleUniformCone(b.bx, cosMax, rng.next(), rng.next());
      } else {
        dir = b.bx;
      }
    } else {
      origin = localPointToWorld(b, [0.1, 0, 0]);
      const cosSrc = Math.cos(clamp(src.halfAngle, 0.5, 89) * DEG2RAD);
      const omegaSrc = 2 * Math.PI * (1 - cosSrc);
      if (tgt.hasTarget && tgt.cosMax > cosSrc) {
        // One-sample balance heuristic MIS: 80% target cone, 20% source cone
        const omegaTgt = 2 * Math.PI * (1 - tgt.cosMax);
        const pickTgt = rng.next() < 0.8;
        dir = pickTgt
          ? sampleUniformCone(tgt.dir, tgt.cosMax, rng.next(), rng.next())
          : sampleUniformCone(b.bx, cosSrc, rng.next(), rng.next());
        if (dot3(dir, b.bx) < cosSrc) continue; // outside physical source cone
        const inTgt = dot3(dir, tgt.dir) >= tgt.cosMax ? 1 : 0;
        const pdf = 0.8 * (inTgt / omegaTgt) + 0.2 * (1 / omegaSrc);
        flux *= 1 / omegaSrc / pdf;
      } else {
        dir = sampleUniformCone(b.bx, cosSrc, rng.next(), rng.next());
      }
    }

    buf.totalPhotons++;
    buf.totalEmittedFlux += flux;

    let ray: Ray = { origin, dir };
    let depth = 0;
    let alive = true;

    while (alive && depth < maxDepth) {
      const hit = intersectScene(ray, parts, true, RAY_EPS, 3000);
      if (!hit) break;
      buf.totalEvents++;

      // Beer-Lambert inside dielectric
      if (hit.partIndex >= 0 && hit.surface === 'dielectric' && !hit.frontFace) {
        const p = parts[hit.partIndex];
        const alpha = glassAbsorption(p.glass, lambdaNm, p.absorptionScale);
        flux *= Math.exp(-alpha * hit.t);
      }

      if (hit.surface === 'screen' && hit.screenSlot >= 0 && hit.screenSlot < 2) {
        const scr = screens[hit.screenSlot];
        const pxArea = (scr.width / buf.screenW) * (scr.height / buf.screenH);
        const irr = flux / Math.max(1e-6, pxArea);
        if (!specOnly) {
          const sx = clamp(Math.floor(hit.u * buf.screenW), 0, buf.screenW - 1);
          const sy = clamp(Math.floor(hit.v * buf.screenH), 0, buf.screenH - 1);
          const idx = (sy * buf.screenW + sx) * 4;
          const [cx, cy, cz] = wavelengthToCieXYZ(lambdaNm);
          const scale = irr * XYZ_PHOTON_NORM;
          const arr = buf.screensXyz[hit.screenSlot];
          arr[idx] += cx * scale;
          arr[idx + 1] += cy * scale;
          arr[idx + 2] += cz * scale;
          arr[idx + 3] += 1;
        }
        // Spectral histogram bin (380-780 nm)
        const bx = clamp(Math.floor(hit.u * buf.specW), 0, buf.specW - 1);
        const by = clamp(Math.floor(hit.v * buf.specH), 0, buf.specH - 1);
        const bin = clamp(Math.floor(((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN) * buf.specBins), 0, buf.specBins - 1);
        const cellArea = (scr.width / buf.specW) * (scr.height / buf.specH);
        buf.screensSpec[hit.screenSlot][(by * buf.specW + bx) * buf.specBins + bin] += flux / cellArea;

        buf.totalDeposited++;
        alive = false;
        break;
      }

      if (hit.surface === 'bench') {
        if (!specOnly) {
          const pxArea = (BENCH_WIDTH / buf.benchW) * (BENCH_DEPTH / buf.benchH);
          const irr = flux / pxArea;
          const bx = clamp(Math.floor(hit.u * buf.benchW), 0, buf.benchW - 1);
          const by = clamp(Math.floor(hit.v * buf.benchH), 0, buf.benchH - 1);
          const idx = (by * buf.benchW + bx) * 4;
          const [cx, cy, cz] = wavelengthToCieXYZ(lambdaNm);
          const scale = irr * XYZ_PHOTON_NORM;
          buf.benchXyz[idx] += cx * scale;
          buf.benchXyz[idx + 1] += cy * scale;
          buf.benchXyz[idx + 2] += cz * scale;
          buf.benchXyz[idx + 3] += 1;
        }
        buf.totalDeposited++;
        alive = false;
        break;
      }

      if (hit.surface === 'absorber' || hit.surface === 'rail-metal' || hit.surface === 'emitter') {
        alive = false;
        break;
      }

      const part = parts[hit.partIndex];
      const nFacing: Vec3 = hit.frontFace ? hit.normal : scale3(hit.normal, -1);
      const cosI = clamp(-dot3(ray.dir, nFacing), 0, 1);

      if (hit.surface === 'mirror') {
        const { n, k } = metalComplexIndex(part.metal, wavelengthNm);
        const coat = getCoatingParams(part, hit.localYNorm);
        const R = coat.active
          ? fresnelThinFilm(cosI, 1.0, coat.n1, coat.dNm, n, k, wavelengthNm)
          : fresnelConductor(cosI, 1.0, n, k);
        flux *= R;
        ray = {
          origin: add3(hit.point, scale3(nFacing, RAY_EPS)),
          dir: norm3(reflect3(ray.dir, nFacing)),
        };
      } else if (hit.surface === 'soap-film') {
        const coat = getCoatingParams(part, hit.localYNorm);
        const R = fresnelThinFilm(cosI, 1.0, coat.n1, coat.dNm, 1.0, 0, wavelengthNm);
        if (rng.next() < R) {
          ray = {
            origin: add3(hit.point, scale3(nFacing, RAY_EPS)),
            dir: norm3(reflect3(ray.dir, nFacing)),
          };
        } else {
          ray = {
            origin: add3(hit.point, scale3(nFacing, -RAY_EPS)),
            dir: ray.dir,
          };
        }
      } else if (hit.surface === 'dielectric') {
        // Photons carry flux (W), NOT radiance, so crossing n_i -> n_t preserves flux strictly (no (n_t/n_i)^2 scaling).
        const nGlass = glassIndexOfRefraction(part.glass, wavelengthNm);
        const nI = hit.frontFace ? 1.0 : nGlass;
        const nT = hit.frontFace ? nGlass : 1.0;
        const coat = getCoatingParams(part, hit.localYNorm);
        const R = coat.active
          ? fresnelThinFilm(cosI, nI, coat.n1, coat.dNm, nT, 0, wavelengthNm)
          : fresnelDielectric(cosI, nI, nT);
        const tDir = refractVec(ray.dir, nFacing, nI / nT);
        if (!tDir || rng.next() < R) {
          ray = {
            origin: add3(hit.point, scale3(nFacing, RAY_EPS)),
            dir: norm3(reflect3(ray.dir, nFacing)),
          };
        } else {
          ray = {
            origin: add3(hit.point, scale3(nFacing, -RAY_EPS)),
            dir: tDir,
          };
        }
      }

      depth++;

      // Russian roulette after depth 5 for unbiased path termination
      if (depth >= 5) {
        const rel = flux / Math.max(1e-6, totalPower * specWgt);
        if (rel < 0.85) {
          const q = clamp(rel, 0.1, 0.95);
          if (rng.next() >= q) {
            alive = false;
            break;
          }
          flux /= q;
        }
      }
    }

    if (alive && depth >= maxDepth) {
      buf.lostDepthFlux += flux;
    }
  }
}

/**
 * Closed lossless energy conservation test:
 * Emits N photons from a point inside a closed spherical absorbing detector cavity (R = 120 mm)
 * containing an off-center lossless N-SF11 ball lens (r = 25 mm, MgF2-coated) so every photon
 * undergoes multiple Fresnel/Airy reflections, refractions, and TIR before depositing on the cavity wall.
 * Returns { emitted, deposited, lostToDepth, ratio }.
 */
export function runClosedCavityEnergyTest(
  numPhotons = 15000,
  seed = 42,
  maxDepth = 48,
): {
  emitted: number;
  deposited: number;
  lostToDepth: number;
  ratio: number;
} {
  const rng = new PcgRng(seed);
  const cavityR = 120;
  const ballCenter: Vec3 = [30, 0, 10];
  const ballR = 25;

  let emitted = 0;
  let deposited = 0;
  let lostToDepth = 0;

  for (let i = 0; i < numPhotons; i++) {
    const wl = LAMBDA_MIN + (((i % 64) + rng.next()) / 64) * LAMBDA_SPAN;
    const z = 1 - 2 * rng.next();
    const r = Math.sqrt(Math.max(0, 1 - z * z));
    const phi = 2 * Math.PI * rng.next();
    let ray: Ray = { origin: [-15, 0, 0], dir: [r * Math.cos(phi), r * Math.sin(phi), z] };
    const flux = 1.0;
    emitted += flux;

    let done = false;
    for (let d = 0; d < maxDepth; d++) {
      // Intersect lossless N-SF11 ball
      const oc = sub3(ray.origin, ballCenter);
      const b = dot3(oc, ray.dir);
      const c = dot3(oc, oc) - ballR * ballR;
      const disc = b * b - c;
      let tBall = Infinity;
      if (disc >= 0) {
        const sq = Math.sqrt(disc);
        const t0 = -b - sq;
        const t1 = -b + sq;
        if (t0 > RAY_EPS) tBall = t0;
        else if (t1 > RAY_EPS) tBall = t1;
      }

      // Intersect outer enclosing detector sphere (ray starts inside)
      const bc = dot3(ray.origin, ray.dir);
      const cc = dot3(ray.origin, ray.origin) - cavityR * cavityR;
      const dc = Math.max(0, bc * bc - cc);
      const tCav = -bc + Math.sqrt(dc);

      if (tCav < tBall) {
        deposited += flux;
        done = true;
        break;
      }

      const pt = add3(ray.origin, scale3(ray.dir, tBall));
      const outN = scale3(sub3(pt, ballCenter), 1 / ballR);
      const front = dot3(ray.dir, outN) < 0;
      const nFacing = front ? outN : scale3(outN, -1);
      const cosI = clamp(-dot3(ray.dir, nFacing), 0, 1);
      const nGlass = glassIndexOfRefraction('nsf11', wl);
      const nI = front ? 1.0 : nGlass;
      const nT = front ? nGlass : 1.0;
      const R = fresnelThinFilm(cosI, nI, MGF2_INDEX, MGF2_QW_550_NM, nT, 0, wl);
      const tDir = refractVec(ray.dir, nFacing, nI / nT);
      if (!tDir || rng.next() < R) {
        ray = { origin: add3(pt, scale3(nFacing, RAY_EPS)), dir: norm3(reflect3(ray.dir, nFacing)) };
      } else {
        ray = { origin: add3(pt, scale3(nFacing, -RAY_EPS)), dir: tDir };
      }
    }
    if (!done) lostToDepth += flux;
  }

  return { emitted, deposited, lostToDepth, ratio: deposited / emitted };
}

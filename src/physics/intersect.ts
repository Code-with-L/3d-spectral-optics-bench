import {
  add3,
  dot3,
  localDirToWorld,
  norm3,
  partBasis,
  scale3,
  worldDirToLocal,
  worldPointToLocal,
  DEG2RAD,
} from './math3d';
import type { OpticalPart, Ray, Vec3 } from './types';

export type SurfaceKind =
  | 'dielectric'
  | 'mirror'
  | 'soap-film'
  | 'screen'
  | 'bench'
  | 'absorber'
  | 'emitter'
  | 'rail-metal';

export interface HitInfo {
  t: number;
  point: Vec3;
  /** Outward geometric unit normal in world space (for thin faces, front-facing normal) */
  normal: Vec3;
  /** True if ray hit from the outside (dot(ray.dir, normal) < 0) */
  frontFace: boolean;
  partIndex: number; // -1 for bench/rail
  surface: SurfaceKind;
  /** Screen or bench UV in [0, 1] */
  u: number;
  v: number;
  /** Local vertical coordinate normalized to [-1, 1] for thickness-gradient soap films */
  localYNorm: number;
  /** Screen slot index (0 or 1) */
  screenSlot: number;
}

export const BENCH_X_MIN = -80;
export const BENCH_X_MAX = 680;
export const BENCH_Z_MIN = -240;
export const BENCH_Z_MAX = 240;
export const BENCH_WIDTH = BENCH_X_MAX - BENCH_X_MIN; // 760 mm
export const BENCH_DEPTH = BENCH_Z_MAX - BENCH_Z_MIN; // 480 mm

const EPS = 1e-4;
const SQRT1_2 = Math.SQRT1_2;

export function lensSag(r: number, radius: number): number {
  if (Math.abs(radius) < 1e-3) return 0;
  const absR = Math.abs(radius);
  const disc = Math.max(0, absR * absR - r * r);
  const s = absR - Math.sqrt(disc);
  return radius > 0 ? s : -s;
}

interface LocalHit {
  t: number;
  normal: Vec3;
  surface: SurfaceKind;
  u: number;
  v: number;
  localYNorm: number;
}

function intersectBoxLocal(
  ro: Vec3,
  rd: Vec3,
  bMin: Vec3,
  bMax: Vec3,
  tMin: number,
  tMax: number
): { t: number; normal: Vec3 } | null {
  let t0 = tMin;
  let t1 = tMax;
  let n0: Vec3 = [0, 0, 0];
  let n1: Vec3 = [0, 0, 0];

  for (let axis = 0; axis < 3; axis++) {
    const o = ro[axis];
    const d = rd[axis];
    if (Math.abs(d) < 1e-10) {
      if (o < bMin[axis] || o > bMax[axis]) return null;
      continue;
    }
    const invD = 1 / d;
    let ta = (bMin[axis] - o) * invD;
    let tb = (bMax[axis] - o) * invD;
    const na: Vec3 = [0, 0, 0];
    const nb: Vec3 = [0, 0, 0];
    na[axis] = -1;
    nb[axis] = 1;
    if (ta > tb) {
      const tmp = ta; ta = tb; tb = tmp;
      na[axis] = 1; nb[axis] = -1;
    }
    if (ta > t0) {
      t0 = ta;
      n0 = na;
    }
    if (tb < t1) {
      t1 = tb;
      n1 = nb;
    }
    if (t0 > t1) return null;
  }

  if (t0 > tMin && t0 < tMax) return { t: t0, normal: n0 };
  if (t1 > tMin && t1 < tMax) return { t: t1, normal: n1 };
  return null;
}

function intersectHalfSpaces5(
  ro: Vec3,
  rd: Vec3,
  planes: [Vec3, number][],
  tMin: number,
  tMax: number
): { t: number; normal: Vec3; faceIdx: number } | null {
  let tEnter = -1e18;
  let tExit = 1e18;
  let nEnter: Vec3 = [0, 1, 0];
  let nExit: Vec3 = [0, 1, 0];
  let fEnter = 0;
  let fExit = 0;

  for (let i = 0; i < planes.length; i++) {
    const [n, d] = planes[i];
    const num = d - (n[0] * ro[0] + n[1] * ro[1] + n[2] * ro[2]);
    const den = n[0] * rd[0] + n[1] * rd[1] + n[2] * rd[2];
    if (Math.abs(den) < 1e-10) {
      if (num < 0) return null;
    } else {
      const t = num / den;
      if (den < 0) {
        if (t > tEnter) {
          tEnter = t;
          nEnter = n;
          fEnter = i;
        }
      } else {
        if (t < tExit) {
          tExit = t;
          nExit = n;
          fExit = i;
        }
      }
      if (tEnter > tExit) return null;
    }
  }

  if (tEnter > tMin && tEnter < tMax) return { t: tEnter, normal: nEnter, faceIdx: fEnter };
  if (tExit > tMin && tExit < tMax) return { t: tExit, normal: nExit, faceIdx: fExit };
  return null;
}

function intersectEquilateralPrism(
  ro: Vec3,
  rd: Vec3,
  size: number,
  height: number,
  apexDeg: number,
  tMin: number,
  tMax: number
): LocalHit | null {
  const halfA = Math.max(10, Math.min(80, apexDeg * 0.5)) * DEG2RAD;
  const ca = Math.cos(halfA);
  const sa = Math.sin(halfA);
  const triH = size * ca;
  const dSide = (2 / 3) * triH * sa;
  const dBase = (1 / 3) * triH;
  const hh = height * 0.5;
  const planes: [Vec3, number][] = [
    [[-ca, 0, -sa], dSide], // left optical face
    [[ca, 0, -sa], dSide],  // right optical face
    [[0, 0, 1], dBase],     // base optical face
    [[0, 1, 0], hh],        // top
    [[0, -1, 0], hh],       // bottom
  ];
  const hit = intersectHalfSpaces5(ro, rd, planes, tMin, tMax);
  if (!hit) return null;
  const py = ro[1] + rd[1] * hit.t;
  return {
    t: hit.t,
    normal: hit.normal,
    surface: 'dielectric',
    u: 0,
    v: 0,
    localYNorm: py / Math.max(1e-3, hh),
  };
}

function intersectRightAnglePrism(
  ro: Vec3,
  rd: Vec3,
  size: number,
  height: number,
  tMin: number,
  tMax: number
): LocalHit | null {
  const dLeg = size / 3;
  const dHyp = dLeg * SQRT1_2;
  const hh = height * 0.5;
  // Oriented so a +X ray entering the left leg bounces via TIR on the 45-deg hypotenuse toward +Z
  const planes: [Vec3, number][] = [
    [[-1, 0, 0], dLeg],
    [[0, 0, 1], dLeg],
    [[SQRT1_2, 0, -SQRT1_2], dHyp],
    [[0, 1, 0], hh],
    [[0, -1, 0], hh],
  ];
  const hit = intersectHalfSpaces5(ro, rd, planes, tMin, tMax);
  if (!hit) return null;
  const py = ro[1] + rd[1] * hit.t;
  return {
    t: hit.t,
    normal: hit.normal,
    surface: 'dielectric',
    u: 0,
    v: 0,
    localYNorm: py / Math.max(1e-3, hh),
  };
}

function intersectLensCsg(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const r1 = part.r1;
  const r2 = part.r2;
  const tc = Math.max(0.05, part.thickness);
  const x1 = -tc * 0.5;
  const x2 = tc * 0.5;
  let rAper = Math.max(0.5, part.diameter * 0.5);
  if (Math.abs(r1) > 1e-3) rAper = Math.min(rAper, Math.abs(r1) * 0.995);
  if (Math.abs(r2) > 1e-3) rAper = Math.min(rAper, Math.abs(r2) * 0.995);

  let bestT = tMax;
  let bestN: Vec3 = [1, 0, 0];
  let bestSurf: SurfaceKind = 'dielectric';
  let found = false;

  const epsCheck = 1e-3;

  // Front surface (1)
  if (Math.abs(r1) < 1e-3) {
    if (Math.abs(rd[0]) > 1e-10) {
      const t = (x1 - ro[0]) / rd[0];
      if (t > tMin && t < bestT) {
        const py = ro[1] + rd[1] * t;
        const pz = ro[2] + rd[2] * t;
        const r = Math.hypot(py, pz);
        if (r <= rAper + epsCheck && x1 <= x2 + lensSag(r, r2) + epsCheck) {
          bestT = t;
          bestN = [-1, 0, 0];
          bestSurf = 'dielectric';
          found = true;
        }
      }
    }
  } else {
    const c1 = x1 + r1;
    const ocx = ro[0] - c1;
    const b = ocx * rd[0] + ro[1] * rd[1] + ro[2] * rd[2];
    const c = ocx * ocx + ro[1] * ro[1] + ro[2] * ro[2] - r1 * r1;
    const disc = b * b - c;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      const roots = [-b - sq, -b + sq];
      const invR = 1 / Math.abs(r1);
      const sgn = r1 > 0 ? 1 : -1;
      for (const t of roots) {
        if (t > tMin && t < bestT) {
          const px = ro[0] + rd[0] * t;
          const py = ro[1] + rd[1] * t;
          const pz = ro[2] + rd[2] * t;
          if ((r1 > 0 && px > c1) || (r1 < 0 && px < c1)) continue;
          const r = Math.hypot(py, pz);
          if (r <= rAper + epsCheck && px <= x2 + lensSag(Math.min(r, rAper), r2) + epsCheck) {
            bestT = t;
            bestN = [(px - c1) * invR * sgn, py * invR * sgn, pz * invR * sgn];
            bestSurf = 'dielectric';
            found = true;
          }
        }
      }
    }
  }

  // Back surface (2)
  if (Math.abs(r2) < 1e-3) {
    if (Math.abs(rd[0]) > 1e-10) {
      const t = (x2 - ro[0]) / rd[0];
      if (t > tMin && t < bestT) {
        const py = ro[1] + rd[1] * t;
        const pz = ro[2] + rd[2] * t;
        const r = Math.hypot(py, pz);
        if (r <= rAper + epsCheck && x2 >= x1 + lensSag(r, r1) - epsCheck) {
          bestT = t;
          bestN = [1, 0, 0];
          bestSurf = 'dielectric';
          found = true;
        }
      }
    }
  } else {
    const c2 = x2 + r2;
    const ocx = ro[0] - c2;
    const b = ocx * rd[0] + ro[1] * rd[1] + ro[2] * rd[2];
    const c = ocx * ocx + ro[1] * ro[1] + ro[2] * ro[2] - r2 * r2;
    const disc = b * b - c;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      const roots = [-b - sq, -b + sq];
      const invR = 1 / Math.abs(r2);
      const sgn = r2 < 0 ? 1 : -1;
      for (const t of roots) {
        if (t > tMin && t < bestT) {
          const px = ro[0] + rd[0] * t;
          const py = ro[1] + rd[1] * t;
          const pz = ro[2] + rd[2] * t;
          if ((r2 < 0 && px < c2) || (r2 > 0 && px > c2)) continue;
          const r = Math.hypot(py, pz);
          if (r <= rAper + epsCheck && px >= x1 + lensSag(Math.min(r, rAper), r1) - epsCheck) {
            bestT = t;
            bestN = [(px - c2) * invR * sgn, py * invR * sgn, pz * invR * sgn];
            bestSurf = 'dielectric';
            found = true;
          }
        }
      }
    }
  }

  // Outer ground-glass rim cylinder (r = rAper)
  const edgeX1 = x1 + lensSag(rAper, r1);
  const edgeX2 = x2 + lensSag(rAper, r2);
  if (edgeX2 > edgeX1 + 1e-4) {
    const a = rd[1] * rd[1] + rd[2] * rd[2];
    if (a > 1e-10) {
      const b = ro[1] * rd[1] + ro[2] * rd[2];
      const c = ro[1] * ro[1] + ro[2] * ro[2] - rAper * rAper;
      const disc = b * b - a * c;
      if (disc >= 0) {
        const sq = Math.sqrt(disc);
        const roots = [(-b - sq) / a, (-b + sq) / a];
        for (const t of roots) {
          if (t > tMin && t < bestT) {
            const px = ro[0] + rd[0] * t;
            if (px >= edgeX1 - epsCheck && px <= edgeX2 + epsCheck) {
              const py = ro[1] + rd[1] * t;
              const pz = ro[2] + rd[2] * t;
              bestT = t;
              bestN = [0, py / rAper, pz / rAper];
              bestSurf = 'absorber';
              found = true;
            }
          }
        }
      }
    }
  }

  if (!found) return null;
  const py = ro[1] + rd[1] * bestT;
  return {
    t: bestT,
    normal: norm3(bestN),
    surface: bestSurf,
    u: 0,
    v: 0,
    localYNorm: py / rAper,
  };
}

function intersectBallLens(
  ro: Vec3,
  rd: Vec3,
  diameter: number,
  tMin: number,
  tMax: number
): LocalHit | null {
  const r = Math.max(0.5, diameter * 0.5);
  const b = ro[0] * rd[0] + ro[1] * rd[1] + ro[2] * rd[2];
  const c = ro[0] * ro[0] + ro[1] * ro[1] + ro[2] * ro[2] - r * r;
  const disc = b * b - c;
  if (disc < 0) return null;
  const sq = Math.sqrt(disc);
  let t = -b - sq;
  if (t <= tMin) t = -b + sq;
  if (t <= tMin || t >= tMax) return null;
  const px = ro[0] + rd[0] * t;
  const py = ro[1] + rd[1] * t;
  const pz = ro[2] + rd[2] * t;
  return {
    t,
    normal: [px / r, py / r, pz / r],
    surface: 'dielectric',
    u: 0,
    v: 0,
    localYNorm: py / r,
  };
}

function intersectMirror(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const isConcave = part.kind === 'concave-mirror' && Math.abs(part.r1) > 1e-3;
  const R = isConcave ? Math.abs(part.r1) : 0;
  let rAper = Math.max(1, part.diameter * 0.5);
  if (isConcave) rAper = Math.min(rAper, R * 0.99);
  const backX = 8.0;
  const edgeX = isConcave ? -(R - Math.sqrt(Math.max(0, R * R - rAper * rAper))) : 0;

  let bestT = tMax;
  let bestN: Vec3 = [-1, 0, 0];
  let bestSurf: SurfaceKind = 'mirror';
  let found = false;

  // Front reflective face (facing -X)
  if (!isConcave) {
    if (Math.abs(rd[0]) > 1e-10) {
      const t = -ro[0] / rd[0];
      if (t > tMin && t < bestT) {
        const py = ro[1] + rd[1] * t;
        const pz = ro[2] + rd[2] * t;
        if (py * py + pz * pz <= rAper * rAper) {
          bestT = t;
          bestN = [-1, 0, 0];
          bestSurf = 'mirror';
          found = true;
        }
      }
    }
  } else {
    const cx = -R;
    const ocx = ro[0] - cx;
    const b = ocx * rd[0] + ro[1] * rd[1] + ro[2] * rd[2];
    const c = ocx * ocx + ro[1] * ro[1] + ro[2] * ro[2] - R * R;
    const disc = b * b - c;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      for (const t of [-b - sq, -b + sq]) {
        if (t > tMin && t < bestT) {
          const px = ro[0] + rd[0] * t;
          if (px < cx) continue; // only right-side concave cap facing -X
          const py = ro[1] + rd[1] * t;
          const pz = ro[2] + rd[2] * t;
          if (py * py + pz * pz <= rAper * rAper + 1e-3) {
            bestT = t;
            bestN = norm3([cx - px, -py, -pz]);
            bestSurf = 'mirror';
            found = true;
          }
        }
      }
    }
  }

  // Back anodized disc at x = backX
  if (Math.abs(rd[0]) > 1e-10) {
    const t = (backX - ro[0]) / rd[0];
    if (t > tMin && t < bestT) {
      const py = ro[1] + rd[1] * t;
      const pz = ro[2] + rd[2] * t;
      if (py * py + pz * pz <= (rAper + 2.5) * (rAper + 2.5)) {
        bestT = t;
        bestN = [1, 0, 0];
        bestSurf = 'rail-metal';
        found = true;
      }
    }
  }

  // Outer rim cylinder
  const rOut = rAper + 2.5;
  const a = rd[1] * rd[1] + rd[2] * rd[2];
  if (a > 1e-10) {
    const b = ro[1] * rd[1] + ro[2] * rd[2];
    const c = ro[1] * ro[1] + ro[2] * ro[2] - rOut * rOut;
    const disc = b * b - a * c;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      for (const t of [(-b - sq) / a, (-b + sq) / a]) {
        if (t > tMin && t < bestT) {
          const px = ro[0] + rd[0] * t;
          if (px >= edgeX && px <= backX) {
            const py = ro[1] + rd[1] * t;
            const pz = ro[2] + rd[2] * t;
            bestT = t;
            bestN = [0, py / rOut, pz / rOut];
            bestSurf = 'rail-metal';
            found = true;
          }
        }
      }
    }
  }

  // Front rim annulus at x = edgeX
  if (Math.abs(rd[0]) > 1e-10) {
    const t = (edgeX - ro[0]) / rd[0];
    if (t > tMin && t < bestT) {
      const py = ro[1] + rd[1] * t;
      const pz = ro[2] + rd[2] * t;
      const r2 = py * py + pz * pz;
      if (r2 > rAper * rAper && r2 <= rOut * rOut) {
        bestT = t;
        bestN = [-1, 0, 0];
        bestSurf = 'rail-metal';
        found = true;
      }
    }
  }

  if (!found) return null;
  const py = ro[1] + rd[1] * bestT;
  return {
    t: bestT,
    normal: bestN,
    surface: bestSurf,
    u: 0,
    v: 0,
    localYNorm: py / rAper,
  };
}

function intersectSlit(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const hw = Math.max(10, part.outerSize * 0.5);
  const hh = hw;
  const sw = Math.max(0.1, part.slitWidth * 0.5);
  const sh = Math.max(0.1, part.slitHeight * 0.5);
  const ht = 1.5;

  let bestT = tMax;
  let bestN: Vec3 = [-1, 0, 0];
  let found = false;

  const boxes: [Vec3, Vec3][] = [
    [[-ht, -hh, -hw], [ht, hh, -sw]], // left blade
    [[-ht, -hh, sw], [ht, hh, hw]],   // right blade
    [[-ht, -hh, -sw], [ht, -sh, sw]], // bottom blade
    [[-ht, sh, -sw], [ht, hh, sw]],   // top blade
  ];
  for (const [mn, mx] of boxes) {
    const h = intersectBoxLocal(ro, rd, mn, mx, tMin, bestT);
    if (h && h.t < bestT) {
      bestT = h.t;
      bestN = h.normal;
      found = true;
    }
  }
  if (!found) return null;
  return { t: bestT, normal: bestN, surface: 'absorber', u: 0, v: 0, localYNorm: 0 };
}

function intersectApertureStop(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const rOut = Math.max(5, part.outerSize * 0.5);
  const rIn = Math.max(0.2, Math.min(rOut - 1, part.diameter * 0.5));
  const ht = 1.5;
  let bestT = tMax;
  let bestN: Vec3 = [-1, 0, 0];
  let found = false;

  if (Math.abs(rd[0]) > 1e-10) {
    for (const sx of [-ht, ht]) {
      const t = (sx - ro[0]) / rd[0];
      if (t > tMin && t < bestT) {
        const py = ro[1] + rd[1] * t;
        const pz = ro[2] + rd[2] * t;
        const r2 = py * py + pz * pz;
        if (r2 >= rIn * rIn && r2 <= rOut * rOut) {
          bestT = t;
          bestN = [sx < 0 ? -1 : 1, 0, 0];
          found = true;
        }
      }
    }
  }

  const a = rd[1] * rd[1] + rd[2] * rd[2];
  if (a > 1e-10) {
    const b = ro[1] * rd[1] + ro[2] * rd[2];
    for (const [rad, sgn] of [[rOut, 1], [rIn, -1]] as [number, number][]) {
      const c = ro[1] * ro[1] + ro[2] * ro[2] - rad * rad;
      const disc = b * b - a * c;
      if (disc >= 0) {
        const sq = Math.sqrt(disc);
        for (const t of [(-b - sq) / a, (-b + sq) / a]) {
          if (t > tMin && t < bestT) {
            const px = ro[0] + rd[0] * t;
            if (px >= -ht && px <= ht) {
              const py = ro[1] + rd[1] * t;
              const pz = ro[2] + rd[2] * t;
              bestT = t;
              bestN = [0, (py / rad) * sgn, (pz / rad) * sgn];
              found = true;
            }
          }
        }
      }
    }
  }

  if (!found) return null;
  return { t: bestT, normal: bestN, surface: 'absorber', u: 0, v: 0, localYNorm: 0 };
}

function intersectSoapFilm(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const rIn = Math.max(2, part.diameter * 0.5);
  const rOut = rIn + 3.0;
  let bestT = tMax;
  let bestN: Vec3 = [-1, 0, 0];
  let bestSurf: SurfaceKind = 'soap-film';
  let found = false;

  if (Math.abs(rd[0]) > 1e-10) {
    const t = -ro[0] / rd[0];
    if (t > tMin && t < bestT) {
      const py = ro[1] + rd[1] * t;
      const pz = ro[2] + rd[2] * t;
      if (py * py + pz * pz <= rIn * rIn) {
        bestT = t;
        bestN = [-1, 0, 0];
        bestSurf = 'soap-film';
        found = true;
      }
    }
  }

  // Thin metal frame ring
  const ht = 2.0;
  if (Math.abs(rd[0]) > 1e-10) {
    for (const sx of [-ht, ht]) {
      const t = (sx - ro[0]) / rd[0];
      if (t > tMin && t < bestT) {
        const py = ro[1] + rd[1] * t;
        const pz = ro[2] + rd[2] * t;
        const r2 = py * py + pz * pz;
        if (r2 > rIn * rIn && r2 <= rOut * rOut) {
          bestT = t;
          bestN = [sx < 0 ? -1 : 1, 0, 0];
          bestSurf = 'rail-metal';
          found = true;
        }
      }
    }
  }

  if (!found) return null;
  const py = ro[1] + rd[1] * bestT;
  return {
    t: bestT,
    normal: bestN,
    surface: bestSurf,
    u: 0,
    v: 0,
    localYNorm: py / rIn,
  };
}

function intersectScreen(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const hw = Math.max(10, part.width * 0.5);
  const hh = Math.max(10, part.height * 0.5);
  const bezel = 2.5;
  const h = intersectBoxLocal(ro, rd, [0, -(hh + bezel), -(hw + bezel)], [6, hh + bezel, hw + bezel], tMin, tMax);
  if (!h) return null;
  const py = ro[1] + rd[1] * h.t;
  const pz = ro[2] + rd[2] * h.t;
  if (h.normal[0] < -0.5 && Math.abs(pz) <= hw && Math.abs(py) <= hh) {
    return {
      t: h.t,
      normal: [-1, 0, 0],
      surface: 'screen',
      u: (pz + hw) / (2 * hw),
      v: (py + hh) / (2 * hh),
      localYNorm: py / hh,
    };
  }
  return { t: h.t, normal: h.normal, surface: 'rail-metal', u: 0, v: 0, localYNorm: 0 };
}

function intersectSourceHousing(
  ro: Vec3,
  rd: Vec3,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit | null {
  const rOut = Math.max(15, Math.max(part.beamWidth, part.beamHeight) * 0.5 + 7);
  const xBack = -38;
  const xFront = -0.1;
  let bestT = tMax;
  let bestN: Vec3 = [-1, 0, 0];
  let bestSurf: SurfaceKind = 'rail-metal';
  let found = false;

  if (Math.abs(rd[0]) > 1e-10) {
    const tf = (xFront - ro[0]) / rd[0];
    if (tf > tMin && tf < bestT) {
      const py = ro[1] + rd[1] * tf;
      const pz = ro[2] + rd[2] * tf;
      if (py * py + pz * pz <= rOut * rOut) {
        bestT = tf;
        bestN = [1, 0, 0];
        const inAper =
          part.beamShape === 'rect'
            ? Math.abs(pz) <= part.beamWidth * 0.5 && Math.abs(py) <= part.beamHeight * 0.5
            : Math.hypot(py, pz) <= (part.kind === 'point-source' ? 3.5 : part.beamWidth * 0.5);
        bestSurf = inAper ? 'emitter' : 'rail-metal';
        found = true;
      }
    }
    const tb = (xBack - ro[0]) / rd[0];
    if (tb > tMin && tb < bestT) {
      const py = ro[1] + rd[1] * tb;
      const pz = ro[2] + rd[2] * tb;
      if (py * py + pz * pz <= rOut * rOut) {
        bestT = tb;
        bestN = [-1, 0, 0];
        bestSurf = 'rail-metal';
        found = true;
      }
    }
  }

  const a = rd[1] * rd[1] + rd[2] * rd[2];
  if (a > 1e-10) {
    const b = ro[1] * rd[1] + ro[2] * rd[2];
    const c = ro[1] * ro[1] + ro[2] * ro[2] - rOut * rOut;
    const disc = b * b - a * c;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      for (const t of [(-b - sq) / a, (-b + sq) / a]) {
        if (t > tMin && t < bestT) {
          const px = ro[0] + rd[0] * t;
          if (px >= xBack && px <= xFront) {
            const py = ro[1] + rd[1] * t;
            const pz = ro[2] + rd[2] * t;
            bestT = t;
            bestN = [0, py / rOut, pz / rOut];
            bestSurf = 'rail-metal';
            found = true;
          }
        }
      }
    }
  }

  if (!found) return null;
  return { t: bestT, normal: bestN, surface: bestSurf, u: 0, v: 0, localYNorm: 0 };
}

export function intersectPart(
  ray: Ray,
  part: OpticalPart,
  tMin: number,
  tMax: number
): LocalHit & { worldNormal: Vec3 } | null {
  const b = partBasis(part);
  const ro = worldPointToLocal(b, ray.origin);
  const rd = worldDirToLocal(b, ray.dir);

  let lh: LocalHit | null = null;
  switch (part.kind) {
    case 'equilateral-prism':
      lh = intersectEquilateralPrism(ro, rd, part.size, part.height, part.apexAngle, tMin, tMax);
      break;
    case 'right-angle-prism':
      lh = intersectRightAnglePrism(ro, rd, part.size, part.height, tMin, tMax);
      break;
    case 'biconvex-lens':
    case 'plano-convex-lens':
    case 'concave-lens':
      lh = intersectLensCsg(ro, rd, part, tMin, tMax);
      break;
    case 'ball-lens':
      lh = intersectBallLens(ro, rd, part.diameter, tMin, tMax);
      break;
    case 'flat-mirror':
    case 'concave-mirror':
      lh = intersectMirror(ro, rd, part, tMin, tMax);
      break;
    case 'slit':
      lh = intersectSlit(ro, rd, part, tMin, tMax);
      break;
    case 'aperture-stop':
      lh = intersectApertureStop(ro, rd, part, tMin, tMax);
      break;
    case 'soap-film':
      lh = intersectSoapFilm(ro, rd, part, tMin, tMax);
      break;
    case 'screen':
      lh = intersectScreen(ro, rd, part, tMin, tMax);
      break;
    case 'collimated-source':
    case 'point-source':
      lh = intersectSourceHousing(ro, rd, part, tMin, tMax);
      break;
  }
  if (!lh) return null;
  return { ...lh, worldNormal: norm3(localDirToWorld(b, lh.normal)) };
}

export function intersectScene(
  ray: Ray,
  parts: OpticalPart[],
  includeBench = true,
  tMin = EPS,
  tMax = 5000
): HitInfo | null {
  let bestT = tMax;
  let best: HitInfo | null = null;
  let screenCounter = 0;

  for (let i = 0; i < parts.length; i++) {
    const p = parts[i];
    if (!p.enabled) continue;
    const slot = p.kind === 'screen' ? screenCounter++ : -1;
    const h = intersectPart(ray, p, tMin, bestT);
    if (h && h.t < bestT) {
      bestT = h.t;
      const frontFace = dot3(ray.dir, h.worldNormal) < 0;
      best = {
        t: h.t,
        point: add3(ray.origin, scale3(ray.dir, h.t)),
        normal: h.worldNormal,
        frontFace,
        partIndex: i,
        surface: h.surface,
        u: h.u,
        v: h.v,
        localYNorm: h.localYNorm,
        screenSlot: slot,
      };
    }
  }

  if (includeBench) {
    // Bench breadboard plane y = 0
    if (Math.abs(ray.dir[1]) > 1e-10) {
      const tb = -ray.origin[1] / ray.dir[1];
      if (tb > tMin && tb < bestT) {
        const px = ray.origin[0] + ray.dir[0] * tb;
        const pz = ray.origin[2] + ray.dir[2] * tb;
        if (px >= BENCH_X_MIN && px <= BENCH_X_MAX && pz >= BENCH_Z_MIN && pz <= BENCH_Z_MAX) {
          bestT = tb;
          best = {
            t: tb,
            point: [px, 0, pz],
            normal: [0, 1, 0],
            frontFace: ray.dir[1] < 0,
            partIndex: -1,
            surface: 'bench',
            u: (px - BENCH_X_MIN) / BENCH_WIDTH,
            v: (pz - BENCH_Z_MIN) / BENCH_DEPTH,
            localYNorm: 0,
            screenSlot: -1,
          };
        }
      }
    }

    // Optical rail bar (x in [0, 600], y in [0, 12], z in [-14, 14])
    const rh = intersectBoxLocal(ray.origin, ray.dir, [0, 0, -14], [600, 12, 14], tMin, bestT);
    if (rh && rh.t < bestT) {
      bestT = rh.t;
      best = {
        t: rh.t,
        point: add3(ray.origin, scale3(ray.dir, rh.t)),
        normal: rh.normal,
        frontFace: dot3(ray.dir, rh.normal) < 0,
        partIndex: -1,
        surface: 'rail-metal',
        u: 0,
        v: 0,
        localYNorm: 0,
        screenSlot: -1,
      };
    }
  }

  return best;
}

/** Approximate bounding sphere radius (mm) used for point-source importance sampling. */
export function partBoundingRadius(p: OpticalPart): number {
  switch (p.kind) {
    case 'equilateral-prism':
    case 'right-angle-prism':
      return Math.hypot(p.size * 0.65, p.height * 0.5);
    case 'biconvex-lens':
    case 'plano-convex-lens':
    case 'concave-lens':
    case 'ball-lens':
    case 'flat-mirror':
    case 'concave-mirror':
    case 'soap-film':
      return p.diameter * 0.55;
    case 'slit':
      return Math.hypot(p.slitWidth * 0.5 + 1.5, p.slitHeight * 0.5 + 1.5);
    case 'aperture-stop':
      return p.diameter * 0.55;
    case 'screen':
      return Math.hypot(p.width * 0.5, p.height * 0.5);
    default:
      return 15;
  }
}

export function isSourcePart(p: OpticalPart): boolean {
  return p.kind === 'collimated-source' || p.kind === 'point-source';
}

export function isGlassPart(p: OpticalPart): boolean {
  return (
    p.kind === 'equilateral-prism' ||
    p.kind === 'right-angle-prism' ||
    p.kind === 'biconvex-lens' ||
    p.kind === 'plano-convex-lens' ||
    p.kind === 'concave-lens' ||
    p.kind === 'ball-lens'
  );
}

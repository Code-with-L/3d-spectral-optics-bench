// ============================================================================
// Spectral Bench — Analytic 3D intersections for optical parts & rail hardware
// ============================================================================

const RAY_EPS: f32 = 2.0e-3;

struct Hit {
  t: f32,
  point: vec3<f32>,
  normal: vec3<f32>,
  frontFace: bool,
  partIdx: i32,
  surface: u32,
  uv: vec2<f32>,
  localYNorm: f32,
  screenSlot: i32,
};

struct BoxHit {
  hit: bool,
  t: f32,
  normal: vec3<f32>,
};

fn intersectBox(ro: vec3<f32>, rd: vec3<f32>, bMin: vec3<f32>, bMax: vec3<f32>, tMin: f32, tMax: f32) -> BoxHit {
  var res = BoxHit(false, tMax, vec3<f32>(0.0));
  var t0 = tMin;
  var t1 = tMax;
  var n0 = vec3<f32>(0.0);
  var n1 = vec3<f32>(0.0);

  for (var axis: u32 = 0u; axis < 3u; axis = axis + 1u) {
    let o = ro[axis];
    let d = rd[axis];
    if (abs(d) < 1e-8) {
      if (o < bMin[axis] || o > bMax[axis]) { return res; }
    } else {
      let invD = 1.0 / d;
      var ta = (bMin[axis] - o) * invD;
      var tb = (bMax[axis] - o) * invD;
      var na = vec3<f32>(0.0);
      var nb = vec3<f32>(0.0);
      na[axis] = -1.0;
      nb[axis] = 1.0;
      if (ta > tb) {
        let tmp = ta; ta = tb; tb = tmp;
        na[axis] = 1.0; nb[axis] = -1.0;
      }
      if (ta > t0) { t0 = ta; n0 = na; }
      if (tb < t1) { t1 = tb; n1 = nb; }
      if (t0 > t1) { return res; }
    }
  }
  if (t0 > tMin && t0 < tMax) { return BoxHit(true, t0, n0); }
  if (t1 > tMin && t1 < tMax) { return BoxHit(true, t1, n1); }
  return res;
}

fn lensSag(r: f32, radius: f32) -> f32 {
  if (abs(radius) < 1e-3) { return 0.0; }
  let absR = abs(radius);
  let s = absR - sqrt(max(0.0, absR * absR - r * r));
  return select(-s, s, radius > 0.0);
}

fn clipPlane(ro: vec3<f32>, rd: vec3<f32>, n: vec3<f32>, d: f32,
             tEnter: ptr<function, f32>, tExit: ptr<function, f32>,
             nEnter: ptr<function, vec3<f32>>, nExit: ptr<function, vec3<f32>>) -> bool {
  let num = d - dot(n, ro);
  let den = dot(n, rd);
  if (abs(den) < 1e-8) {
    return num >= 0.0;
  }
  let t = num / den;
  if (den < 0.0) {
    if (t > *tEnter) { *tEnter = t; *nEnter = n; }
  } else {
    if (t < *tExit) { *tExit = t; *nExit = n; }
  }
  return *tEnter <= *tExit;
}

fn intersectPartLocal(ro: vec3<f32>, rd: vec3<f32>, p: PartGpu, tMin: f32, tMax: f32,
                      outT: ptr<function, f32>, outN: ptr<function, vec3<f32>>,
                      outSurf: ptr<function, u32>, outUv: ptr<function, vec2<f32>>,
                      outYNorm: ptr<function, f32>) -> bool {
  let kind = u32(round(p.v0.w));
  var bestT = tMax;
  var bestN = vec3<f32>(0.0, 1.0, 0.0);
  var bestSurf = SURF_NONE;
  var bestUv = vec2<f32>(0.0);
  var found = false;
  var yScale = 30.0;

  if (kind == 4u || kind == 5u) {
    // 5-half-space convex prisms
    var tEnter = -1e12;
    var tExit = 1e12;
    var nEnter = vec3<f32>(0.0, 1.0, 0.0);
    var nExit = vec3<f32>(0.0, 1.0, 0.0);
    let size = p.v4.x;
    let hh = p.v4.y * 0.5;
    yScale = max(1.0, hh);
    var ok = true;
    if (kind == 4u) {
      let halfA = p.v4.z * 0.5;
      let ca = cos(halfA);
      let sa = sin(halfA);
      let triH = size * ca;
      let dSide = (2.0 / 3.0) * triH * sa;
      let dBase = (1.0 / 3.0) * triH;
      ok = ok && clipPlane(ro, rd, vec3<f32>(-ca, 0.0, -sa), dSide, &tEnter, &tExit, &nEnter, &nExit);
      ok = ok && clipPlane(ro, rd, vec3<f32>(ca, 0.0, -sa), dSide, &tEnter, &tExit, &nEnter, &nExit);
      ok = ok && clipPlane(ro, rd, vec3<f32>(0.0, 0.0, 1.0), dBase, &tEnter, &tExit, &nEnter, &nExit);
    } else {
      let dLeg = size / 3.0;
      let dHyp = dLeg * SQRT1_2;
      ok = ok && clipPlane(ro, rd, vec3<f32>(-1.0, 0.0, 0.0), dLeg, &tEnter, &tExit, &nEnter, &nExit);
      ok = ok && clipPlane(ro, rd, vec3<f32>(0.0, 0.0, 1.0), dLeg, &tEnter, &tExit, &nEnter, &nExit);
      ok = ok && clipPlane(ro, rd, vec3<f32>(SQRT1_2, 0.0, -SQRT1_2), dHyp, &tEnter, &tExit, &nEnter, &nExit);
    }
    ok = ok && clipPlane(ro, rd, vec3<f32>(0.0, 1.0, 0.0), hh, &tEnter, &tExit, &nEnter, &nExit);
    ok = ok && clipPlane(ro, rd, vec3<f32>(0.0, -1.0, 0.0), hh, &tEnter, &tExit, &nEnter, &nExit);
    if (ok) {
      if (tEnter > tMin && tEnter < bestT) {
        bestT = tEnter; bestN = nEnter; bestSurf = SURF_DIELECTRIC; found = true;
      } else if (tExit > tMin && tExit < bestT) {
        bestT = tExit; bestN = nExit; bestSurf = SURF_DIELECTRIC; found = true;
      }
    }
  } else if (kind >= 6u && kind <= 8u) {
    // Spherical lens: exact CSG of two spherical caps and outer cylinder edge
    let r1 = p.v4.x;
    let r2 = p.v4.y;
    let tc = max(0.05, p.v4.z);
    let x1 = -tc * 0.5;
    let x2 = tc * 0.5;
    var rAper = max(0.5, p.v4.w * 0.5);
    if (abs(r1) > 1e-3) { rAper = min(rAper, abs(r1) * 0.995); }
    if (abs(r2) > 1e-3) { rAper = min(rAper, abs(r2) * 0.995); }
    yScale = rAper;
    let epsC = 2e-3;

    // Front surface
    if (abs(r1) < 1e-3) {
      if (abs(rd.x) > 1e-8) {
        let t = (x1 - ro.x) / rd.x;
        if (t > tMin && t < bestT) {
          let pyz = ro.yz + rd.yz * t;
          let r = length(pyz);
          if (r <= rAper + epsC && x1 <= x2 + lensSag(r, r2) + epsC) {
            bestT = t; bestN = vec3<f32>(-1.0, 0.0, 0.0); bestSurf = SURF_DIELECTRIC; found = true;
          }
        }
      }
    } else {
      let c1 = x1 + r1;
      let oc = ro - vec3<f32>(c1, 0.0, 0.0);
      let b = dot(oc, rd);
      let c = dot(oc, oc) - r1 * r1;
      let disc = b * b - c;
      if (disc >= 0.0) {
        let sq = sqrt(disc);
        let invR = 1.0 / abs(r1);
        let sgn = select(-1.0, 1.0, r1 > 0.0);
        var roots = array<f32, 2>(-b - sq, -b + sq);
        for (var k = 0u; k < 2u; k = k + 1u) {
          let t = roots[k];
          if (t > tMin && t < bestT) {
            let pt = ro + rd * t;
            if ((r1 > 0.0 && pt.x > c1) || (r1 < 0.0 && pt.x < c1)) { continue; }
            let r = length(pt.yz);
            if (r <= rAper + epsC && pt.x <= x2 + lensSag(min(r, rAper), r2) + epsC) {
              bestT = t;
              bestN = normalize((pt - vec3<f32>(c1, 0.0, 0.0)) * invR * sgn);
              bestSurf = SURF_DIELECTRIC; found = true;
            }
          }
        }
      }
    }

    // Back surface
    if (abs(r2) < 1e-3) {
      if (abs(rd.x) > 1e-8) {
        let t = (x2 - ro.x) / rd.x;
        if (t > tMin && t < bestT) {
          let pyz = ro.yz + rd.yz * t;
          let r = length(pyz);
          if (r <= rAper + epsC && x2 >= x1 + lensSag(r, r1) - epsC) {
            bestT = t; bestN = vec3<f32>(1.0, 0.0, 0.0); bestSurf = SURF_DIELECTRIC; found = true;
          }
        }
      }
    } else {
      let c2 = x2 + r2;
      let oc = ro - vec3<f32>(c2, 0.0, 0.0);
      let b = dot(oc, rd);
      let c = dot(oc, oc) - r2 * r2;
      let disc = b * b - c;
      if (disc >= 0.0) {
        let sq = sqrt(disc);
        let invR = 1.0 / abs(r2);
        let sgn = select(-1.0, 1.0, r2 < 0.0);
        var roots = array<f32, 2>(-b - sq, -b + sq);
        for (var k = 0u; k < 2u; k = k + 1u) {
          let t = roots[k];
          if (t > tMin && t < bestT) {
            let pt = ro + rd * t;
            if ((r2 < 0.0 && pt.x < c2) || (r2 > 0.0 && pt.x > c2)) { continue; }
            let r = length(pt.yz);
            if (r <= rAper + epsC && pt.x >= x1 + lensSag(min(r, rAper), r1) - epsC) {
              bestT = t;
              bestN = normalize((pt - vec3<f32>(c2, 0.0, 0.0)) * invR * sgn);
              bestSurf = SURF_DIELECTRIC; found = true;
            }
          }
        }
      }
    }

    // Ground rim cylinder (absorbs stray rays hitting lens edge)
    let ex1 = x1 + lensSag(rAper, r1);
    let ex2 = x2 + lensSag(rAper, r2);
    if (ex2 > ex1 + 1e-4) {
      let a = dot(rd.yz, rd.yz);
      if (a > 1e-8) {
        let b = dot(ro.yz, rd.yz);
        let c = dot(ro.yz, ro.yz) - rAper * rAper;
        let disc = b * b - a * c;
        if (disc >= 0.0) {
          let sq = sqrt(disc);
          var roots = array<f32, 2>((-b - sq) / a, (-b + sq) / a);
          for (var k = 0u; k < 2u; k = k + 1u) {
            let t = roots[k];
            if (t > tMin && t < bestT) {
              let pt = ro + rd * t;
              if (pt.x >= ex1 - epsC && pt.x <= ex2 + epsC) {
                bestT = t;
                bestN = normalize(vec3<f32>(0.0, pt.y, pt.z));
                bestSurf = SURF_DARK_METAL; found = true;
              }
            }
          }
        }
      }
    }
  } else if (kind == 9u) {
    // Ball lens
    let r = max(0.5, p.v4.x * 0.5);
    yScale = r;
    let b = dot(ro, rd);
    let c = dot(ro, ro) - r * r;
    let disc = b * b - c;
    if (disc >= 0.0) {
      let sq = sqrt(disc);
      var t = -b - sq;
      if (t <= tMin) { t = -b + sq; }
      if (t > tMin && t < bestT) {
        let pt = ro + rd * t;
        bestT = t; bestN = pt / r; bestSurf = SURF_DIELECTRIC; found = true;
      }
    }
  } else if (kind == 10u || kind == 11u) {
    // Flat / concave spherical mirror facing -X
    let R = select(0.0, abs(p.v4.x), kind == 11u && abs(p.v4.x) > 1e-3);
    var rAper = max(1.0, p.v4.y * 0.5);
    if (R > 0.0) { rAper = min(rAper, R * 0.99); }
    let rOut = rAper + 2.5;
    let backX = 8.0;
    let edgeX = select(0.0, -(R - sqrt(max(0.0, R * R - rAper * rAper))), R > 0.0);
    yScale = rAper;

    if (R <= 0.0) {
      if (abs(rd.x) > 1e-8) {
        let t = -ro.x / rd.x;
        if (t > tMin && t < bestT) {
          let pyz = ro.yz + rd.yz * t;
          if (dot(pyz, pyz) <= rAper * rAper) {
            bestT = t; bestN = vec3<f32>(-1.0, 0.0, 0.0); bestSurf = SURF_MIRROR; found = true;
          }
        }
      }
    } else {
      let cx = -R;
      let oc = ro - vec3<f32>(cx, 0.0, 0.0);
      let b = dot(oc, rd);
      let c = dot(oc, oc) - R * R;
      let disc = b * b - c;
      if (disc >= 0.0) {
        let sq = sqrt(disc);
        var roots = array<f32, 2>(-b - sq, -b + sq);
        for (var k = 0u; k < 2u; k = k + 1u) {
          let t = roots[k];
          if (t > tMin && t < bestT) {
            let pt = ro + rd * t;
            if (pt.x < cx) { continue; }
            if (dot(pt.yz, pt.yz) <= rAper * rAper + 2e-3) {
              bestT = t;
              bestN = normalize(vec3<f32>(cx - pt.x, -pt.y, -pt.z));
              bestSurf = SURF_MIRROR; found = true;
            }
          }
        }
      }
    }
    // Backing & rim
    if (abs(rd.x) > 1e-8) {
      let tb = (backX - ro.x) / rd.x;
      if (tb > tMin && tb < bestT) {
        let pyz = ro.yz + rd.yz * tb;
        if (dot(pyz, pyz) <= rOut * rOut) {
          bestT = tb; bestN = vec3<f32>(1.0, 0.0, 0.0); bestSurf = SURF_DARK_METAL; found = true;
        }
      }
      let te = (edgeX - ro.x) / rd.x;
      if (te > tMin && te < bestT) {
        let pyz = ro.yz + rd.yz * te;
        let r2 = dot(pyz, pyz);
        if (r2 > rAper * rAper && r2 <= rOut * rOut) {
          bestT = te; bestN = vec3<f32>(-1.0, 0.0, 0.0); bestSurf = SURF_RAIL_METAL; found = true;
        }
      }
    }
    let a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      let b = dot(ro.yz, rd.yz);
      let c = dot(ro.yz, ro.yz) - rOut * rOut;
      let disc = b * b - a * c;
      if (disc >= 0.0) {
        let sq = sqrt(disc);
        var roots = array<f32, 2>((-b - sq) / a, (-b + sq) / a);
        for (var k = 0u; k < 2u; k = k + 1u) {
          let t = roots[k];
          if (t > tMin && t < bestT) {
            let pt = ro + rd * t;
            if (pt.x >= edgeX && pt.x <= backX) {
              bestT = t; bestN = normalize(vec3<f32>(0.0, pt.y, pt.z)); bestSurf = SURF_DARK_METAL; found = true;
            }
          }
        }
      }
    }
  } else if (kind == 12u) {
    // Freestanding soap film disc in narrow ring frame
    let rIn = max(2.0, p.v4.x * 0.5);
    let rOut = rIn + 3.0;
    yScale = rIn;
    if (abs(rd.x) > 1e-8) {
      let t = -ro.x / rd.x;
      if (t > tMin && t < bestT) {
        let pyz = ro.yz + rd.yz * t;
        if (dot(pyz, pyz) <= rIn * rIn) {
          bestT = t; bestN = vec3<f32>(-1.0, 0.0, 0.0); bestSurf = SURF_SOAP_FILM; found = true;
        }
      }
      for (var s = 0; s < 2; s = s + 1) {
        let sx = select(2.0, -2.0, s == 0);
        let tr = (sx - ro.x) / rd.x;
        if (tr > tMin && tr < bestT) {
          let pyz = ro.yz + rd.yz * tr;
          let r2 = dot(pyz, pyz);
          if (r2 > rIn * rIn && r2 <= rOut * rOut) {
            bestT = tr; bestN = vec3<f32>(sign(sx), 0.0, 0.0); bestSurf = SURF_RAIL_METAL; found = true;
          }
        }
      }
    }
    let a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      let b = dot(ro.yz, rd.yz);
      let c = dot(ro.yz, ro.yz) - rOut * rOut;
      let disc = b * b - a * c;
      if (disc >= 0.0) {
        let sq = sqrt(disc);
        var roots = array<f32, 2>((-b - sq) / a, (-b + sq) / a);
        for (var k = 0u; k < 2u; k = k + 1u) {
          let t = roots[k];
          if (t > tMin && t < bestT) {
            let pt = ro + rd * t;
            if (abs(pt.x) <= 2.0) {
              bestT = t; bestN = normalize(vec3<f32>(0.0, pt.y, pt.z)); bestSurf = SURF_RAIL_METAL; found = true;
            }
          }
        }
      }
    }
  } else if (kind == 2u) {
    // Precision slit (4 anodized blades)
    let sw = max(0.1, p.v4.x * 0.5);
    let sh = max(0.1, p.v4.y * 0.5);
    let ho = max(10.0, p.v4.z * 0.5);
    let ht = 1.5;
    let b0 = intersectBox(ro, rd, vec3<f32>(-ht, -ho, -ho), vec3<f32>(ht, ho, -sw), tMin, bestT);
    if (b0.hit) { bestT = b0.t; bestN = b0.normal; bestSurf = SURF_ABSORBER; found = true; }
    let b1 = intersectBox(ro, rd, vec3<f32>(-ht, -ho, sw), vec3<f32>(ht, ho, ho), tMin, bestT);
    if (b1.hit) { bestT = b1.t; bestN = b1.normal; bestSurf = SURF_ABSORBER; found = true; }
    let b2 = intersectBox(ro, rd, vec3<f32>(-ht, -ho, -sw), vec3<f32>(ht, -sh, sw), tMin, bestT);
    if (b2.hit) { bestT = b2.t; bestN = b2.normal; bestSurf = SURF_ABSORBER; found = true; }
    let b3 = intersectBox(ro, rd, vec3<f32>(-ht, sh, -sw), vec3<f32>(ht, ho, sw), tMin, bestT);
    if (b3.hit) { bestT = b3.t; bestN = b3.normal; bestSurf = SURF_ABSORBER; found = true; }
  } else if (kind == 3u) {
    // Circular aperture iris stop
    let rOut = max(5.0, p.v4.y * 0.5);
    let rIn = max(0.2, min(rOut - 1.0, p.v4.x * 0.5));
    let ht = 1.5;
    if (abs(rd.x) > 1e-8) {
      for (var s = 0; s < 2; s = s + 1) {
        let sx = select(ht, -ht, s == 0);
        let t = (sx - ro.x) / rd.x;
        if (t > tMin && t < bestT) {
          let pyz = ro.yz + rd.yz * t;
          let r2 = dot(pyz, pyz);
          if (r2 >= rIn * rIn && r2 <= rOut * rOut) {
            bestT = t; bestN = vec3<f32>(sign(sx), 0.0, 0.0); bestSurf = SURF_ABSORBER; found = true;
          }
        }
      }
    }
    let a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      let b = dot(ro.yz, rd.yz);
      for (var m = 0; m < 2; m = m + 1) {
        let rad = select(rIn, rOut, m == 0);
        let sgn = select(-1.0, 1.0, m == 0);
        let c = dot(ro.yz, ro.yz) - rad * rad;
        let disc = b * b - a * c;
        if (disc >= 0.0) {
          let sq = sqrt(disc);
          var roots = array<f32, 2>((-b - sq) / a, (-b + sq) / a);
          for (var k = 0u; k < 2u; k = k + 1u) {
            let t = roots[k];
            if (t > tMin && t < bestT) {
              let pt = ro + rd * t;
              if (abs(pt.x) <= ht) {
                bestT = t; bestN = normalize(vec3<f32>(0.0, pt.y, pt.z)) * sgn; bestSurf = SURF_ABSORBER; found = true;
              }
            }
          }
        }
      }
    }
  } else if (kind == 13u) {
    // Diffuse measurement screen with aluminum bezel
    let hw = max(10.0, p.v4.x * 0.5);
    let hh = max(10.0, p.v4.y * 0.5);
    let bez = 2.5;
    let bh = intersectBox(ro, rd, vec3<f32>(0.0, -(hh + bez), -(hw + bez)), vec3<f32>(6.0, hh + bez, hw + bez), tMin, bestT);
    if (bh.hit) {
      let pt = ro + rd * bh.t;
      bestT = bh.t;
      bestN = bh.normal;
      if (bh.normal.x < -0.5 && abs(pt.z) <= hw && abs(pt.y) <= hh) {
        bestSurf = SURF_SCREEN;
        bestUv = vec2<f32>((pt.z + hw) / (2.0 * hw), (pt.y + hh) / (2.0 * hh));
      } else {
        bestSurf = SURF_DARK_METAL;
      }
      found = true;
    }
  } else {
    // Source lamp housing (kind 0 or 1)
    let rOut = max(15.0, max(p.v4.y, p.v4.z) * 0.5 + 7.0);
    let xBack = -38.0;
    let xFront = -0.1;
    let isRect = (u32(round(p.v1.w)) & 4u) != 0u;
    if (abs(rd.x) > 1e-8) {
      let tf = (xFront - ro.x) / rd.x;
      if (tf > tMin && tf < bestT) {
        let pyz = ro.yz + rd.yz * tf;
        if (dot(pyz, pyz) <= rOut * rOut) {
          let inAper = select(
            length(pyz) <= select(p.v4.y * 0.5, 3.5, kind == 1u),
            abs(pyz.y) <= p.v4.y * 0.5 && abs(pyz.x) <= p.v4.z * 0.5,
            isRect
          );
          bestT = tf; bestN = vec3<f32>(1.0, 0.0, 0.0);
          bestSurf = select(SURF_DARK_METAL, SURF_EMITTER, inAper);
          found = true;
        }
      }
      let tb = (xBack - ro.x) / rd.x;
      if (tb > tMin && tb < bestT) {
        let pyz = ro.yz + rd.yz * tb;
        if (dot(pyz, pyz) <= rOut * rOut) {
          bestT = tb; bestN = vec3<f32>(-1.0, 0.0, 0.0); bestSurf = SURF_DARK_METAL; found = true;
        }
      }
    }
    let a = dot(rd.yz, rd.yz);
    if (a > 1e-8) {
      let b = dot(ro.yz, rd.yz);
      let c = dot(ro.yz, ro.yz) - rOut * rOut;
      let disc = b * b - a * c;
      if (disc >= 0.0) {
        let sq = sqrt(disc);
        var roots = array<f32, 2>((-b - sq) / a, (-b + sq) / a);
        for (var k = 0u; k < 2u; k = k + 1u) {
          let t = roots[k];
          if (t > tMin && t < bestT) {
            let pt = ro + rd * t;
            if (pt.x >= xBack && pt.x <= xFront) {
              bestT = t; bestN = normalize(vec3<f32>(0.0, pt.y, pt.z)); bestSurf = SURF_DARK_METAL; found = true;
            }
          }
        }
      }
    }
  }

  if (!found) { return false; }
  *outT = bestT;
  *outN = bestN;
  *outSurf = bestSurf;
  *outUv = bestUv;
  *outYNorm = (ro.y + rd.y * bestT) / max(1e-3, yScale);
  return true;
}

fn intersectScene(ro: vec3<f32>, rd: vec3<f32>, tMaxIn: f32, includeMounts: bool) -> Hit {
  var hit = Hit(tMaxIn, vec3<f32>(0.0), vec3<f32>(0.0, 1.0, 0.0), true, -1, SURF_NONE, vec2<f32>(0.0), 0.0, -1);
  let count = u.render0.z;

  for (var i: u32 = 0u; i < count; i = i + 1u) {
    let p = parts[i];
    let flags = u32(round(p.v1.w));
    if ((flags & 1u) == 0u) { continue; }
    let pos = p.v0.xyz;
    let bx = p.v1.xyz;
    let by = p.v2.xyz;
    let bz = p.v3.xyz;
    let rel = ro - pos;
    let lro = vec3<f32>(dot(rel, bx), dot(rel, by), dot(rel, bz));
    let lrd = vec3<f32>(dot(rd, bx), dot(rd, by), dot(rd, bz));

    var lt: f32;
    var ln: vec3<f32>;
    var lsurf: u32;
    var luv: vec2<f32>;
    var lyn: f32;
    if (intersectPartLocal(lro, lrd, p, RAY_EPS, hit.t, &lt, &ln, &lsurf, &luv, &lyn)) {
      let wn = normalize(bx * ln.x + by * ln.y + bz * ln.z);
      hit.t = lt;
      hit.point = ro + rd * lt;
      hit.normal = wn;
      hit.frontFace = dot(rd, wn) < 0.0;
      hit.partIdx = i32(i);
      hit.surface = lsurf;
      hit.uv = luv;
      hit.localYNorm = lyn;
      hit.screenSlot = i32(round(p.v2.w));
    }

    // Visual stainless steel post & rail carrier / base (camera pass only so mounts don't block oblique horizontal beams)
    if (includeMounts) {
      let kind = u32(round(p.v0.w));
      let isSel = (flags & 2u) != 0u;
      let isHorizScreen = kind == 13u && abs(bx.y) > 0.7;
      if (!isHorizScreen) {
        let onRail = abs(pos.z) <= 22.0 && pos.x >= 0.0 && pos.x <= 600.0;
        let baseTop = select(6.0, 20.0, onRail);
        let baseBot = select(0.0, 12.0, onRail);
        // Compute lowest optical height so post stops cleanly beneath lens/prism/screen
        var clearance = 24.0;
        if (kind == 4u || kind == 5u) { clearance = p.v4.y * 0.5; }
        else if (kind >= 6u && kind <= 8u) { clearance = p.v4.w * 0.5 + 1.0; }
        else if (kind == 9u || kind == 12u) { clearance = p.v4.x * 0.5 + 2.0; }
        else if (kind == 10u || kind == 11u) { clearance = p.v4.y * 0.5 + 2.5; }
        else if (kind == 2u || kind == 3u) { clearance = select(p.v4.y, p.v4.z, kind == 2u) * 0.5; }
        else if (kind == 13u) { clearance = p.v4.y * 0.5 + 2.5; }
        else { clearance = max(15.0, max(p.v4.y, p.v4.z) * 0.5 + 7.0); }

        let postTop = pos.y - clearance;
        if (postTop > baseTop + 0.5) {
          let pr = 3.2;
          let ox = ro.x - pos.x;
          let oz = ro.z - pos.z;
          let a = rd.x * rd.x + rd.z * rd.z;
          if (a > 1e-8) {
            let b = ox * rd.x + oz * rd.z;
            let c = ox * ox + oz * oz - pr * pr;
            let disc = b * b - a * c;
            if (disc >= 0.0) {
              let t = (-b - sqrt(disc)) / a;
              if (t > RAY_EPS && t < hit.t) {
                let py = ro.y + rd.y * t;
                if (py >= baseTop && py <= postTop) {
                  let px = ro.x + rd.x * t;
                  let pz = ro.z + rd.z * t;
                  hit.t = t;
                  hit.point = vec3<f32>(px, py, pz);
                  hit.normal = normalize(vec3<f32>(px - pos.x, 0.0, pz - pos.z));
                  hit.frontFace = true;
                  hit.partIdx = i32(i);
                  hit.surface = SURF_RAIL_METAL;
                }
              }
            }
          }
        }
        // Carrier block or magnetic base
        let bw = select(18.0, 15.0, onRail);
        let bd = select(18.0, 18.0, onRail);
        let bh = intersectBox(ro, rd, vec3<f32>(pos.x - bw, baseBot, pos.z - bd), vec3<f32>(pos.x + bw, baseTop, pos.z + bd), RAY_EPS, hit.t);
        if (bh.hit) {
          hit.t = bh.t;
          hit.point = ro + rd * bh.t;
          hit.normal = bh.normal;
          hit.frontFace = true;
          hit.partIdx = i32(i);
          hit.surface = select(SURF_DARK_METAL, SURF_SELECTED, isSel);
        }
      }
    }
  }

  // Optical rail extrusion: x in [0, 600], y in [0, 12], z in [-14, 14]
  let rh = intersectBox(ro, rd, vec3<f32>(0.0, 0.0, -14.0), vec3<f32>(600.0, 12.0, 14.0), RAY_EPS, hit.t);
  if (rh.hit) {
    hit.t = rh.t;
    hit.point = ro + rd * rh.t;
    hit.normal = rh.normal;
    hit.frontFace = dot(rd, rh.normal) < 0.0;
    hit.partIdx = -1;
    hit.surface = SURF_RAIL_METAL;
  }

  // Breadboard bench surface y = 0
  if (abs(rd.y) > 1e-8) {
    let tb = -ro.y / rd.y;
    if (tb > RAY_EPS && tb < hit.t) {
      let px = ro.x + rd.x * tb;
      let pz = ro.z + rd.z * tb;
      if (px >= BENCH_X_MIN && px <= BENCH_X_MAX && pz >= BENCH_Z_MIN && pz <= BENCH_Z_MAX) {
        hit.t = tb;
        hit.point = vec3<f32>(px, 0.0, pz);
        hit.normal = vec3<f32>(0.0, 1.0, 0.0);
        hit.frontFace = rd.y < 0.0;
        hit.partIdx = -1;
        hit.surface = SURF_BENCH;
        hit.uv = vec2<f32>((px - BENCH_X_MIN) / BENCH_WIDTH, (pz - BENCH_Z_MIN) / BENCH_DEPTH);
        hit.screenSlot = -1;
      }
    }
  }

  return hit;
}

import type { CameraState, OpticalPart, Ray, Vec3 } from './types';

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;

export function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function len3(a: Vec3): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function norm3(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]);
  if (l < 1e-12) return [1, 0, 0];
  return [a[0] / l, a[1] / l, a[2] / l];
}

export function reflect3(d: Vec3, n: Vec3): Vec3 {
  const k = 2 * dot3(d, n);
  return [d[0] - k * n[0], d[1] - k * n[1], d[2] - k * n[2]];
}

export function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Orthonormal rigid basis for a part.
 * Rotation order: R = R_y(yaw) * R_z(tilt).
 * Right-handed: +yaw rotates +X toward -Z (CCW when viewed from +Y).
 * Columns of R are (bx, by, bz) in world space.
 */
export interface PartBasis {
  pos: Vec3;
  bx: Vec3; // local +X (optical axis) in world space
  by: Vec3; // local +Y (up) in world space
  bz: Vec3; // local +Z (transverse) in world space
}

export function computeBasis(x: number, y: number, z: number, yawDeg: number, tiltDeg: number): PartBasis {
  const cy = Math.cos(yawDeg * DEG2RAD);
  const sy = Math.sin(yawDeg * DEG2RAD);
  const ct = Math.cos(tiltDeg * DEG2RAD);
  const st = Math.sin(tiltDeg * DEG2RAD);

  // R_z(tilt): x'=(ct, st, 0), y'=(-st, ct, 0), z'=(0, 0, 1)
  // R_y(yaw) * v = (cy*vx + sy*vz, vy, -sy*vx + cy*vz)
  const bx: Vec3 = [cy * ct, st, -sy * ct];
  const by: Vec3 = [-cy * st, ct, sy * st];
  const bz: Vec3 = [sy, 0, cy];

  return { pos: [x, y, z], bx, by, bz };
}

export function partBasis(part: Pick<OpticalPart, 'x' | 'y' | 'z' | 'yaw' | 'tilt'>): PartBasis {
  return computeBasis(part.x, part.y, part.z, part.yaw, part.tilt);
}

export function worldPointToLocal(b: PartBasis, p: Vec3): Vec3 {
  const dx = p[0] - b.pos[0];
  const dy = p[1] - b.pos[1];
  const dz = p[2] - b.pos[2];
  return [
    dx * b.bx[0] + dy * b.bx[1] + dz * b.bx[2],
    dx * b.by[0] + dy * b.by[1] + dz * b.by[2],
    dx * b.bz[0] + dy * b.bz[1] + dz * b.bz[2],
  ];
}

export function worldDirToLocal(b: PartBasis, d: Vec3): Vec3 {
  return [
    d[0] * b.bx[0] + d[1] * b.bx[1] + d[2] * b.bx[2],
    d[0] * b.by[0] + d[1] * b.by[1] + d[2] * b.by[2],
    d[0] * b.bz[0] + d[1] * b.bz[1] + d[2] * b.bz[2],
  ];
}

export function localPointToWorld(b: PartBasis, p: Vec3): Vec3 {
  return [
    b.pos[0] + p[0] * b.bx[0] + p[1] * b.by[0] + p[2] * b.bz[0],
    b.pos[1] + p[0] * b.bx[1] + p[1] * b.by[1] + p[2] * b.bz[1],
    b.pos[2] + p[0] * b.bx[2] + p[1] * b.by[2] + p[2] * b.bz[2],
  ];
}

export function localDirToWorld(b: PartBasis, d: Vec3): Vec3 {
  return [
    d[0] * b.bx[0] + d[1] * b.by[0] + d[2] * b.bz[0],
    d[0] * b.bx[1] + d[1] * b.by[1] + d[2] * b.bz[1],
    d[0] * b.bx[2] + d[1] * b.by[2] + d[2] * b.bz[2],
  ];
}

export interface CameraFrame {
  eye: Vec3;
  right: Vec3;
  up: Vec3;
  forward: Vec3;
  tanHalfFov: number;
  aspect: number;
}

export function computeCameraFrame(cam: CameraState, width: number, height: number): CameraFrame {
  const aspect = Math.max(1e-4, width / Math.max(1, height));
  const cp = Math.cos(cam.pitch);
  const sp = Math.sin(cam.pitch);
  const cy = Math.cos(cam.yaw);
  const sy = Math.sin(cam.yaw);
  const eye: Vec3 = [
    cam.target[0] + cam.distance * cp * sy,
    cam.target[1] + cam.distance * sp,
    cam.target[2] + cam.distance * cp * cy,
  ];
  const forward = norm3(sub3(cam.target, eye));
  const worldUp: Vec3 = [0, 1, 0];
  let right = cross3(forward, worldUp);
  if (len3(right) < 1e-6) {
    right = [1, 0, 0];
  } else {
    right = norm3(right);
  }
  const up = norm3(cross3(right, forward));
  const tanHalfFov = Math.tan(0.5 * cam.fov * DEG2RAD);
  return { eye, right, up, forward, tanHalfFov, aspect };
}

export function cameraRayFromNdc(frame: CameraFrame, ndcX: number, ndcY: number): Ray {
  // ndcX in [-1, 1] left->right, ndcY in [-1, 1] bottom->top
  const sx = ndcX * frame.tanHalfFov * frame.aspect;
  const sy = ndcY * frame.tanHalfFov;
  const dir = norm3([
    frame.forward[0] + sx * frame.right[0] + sy * frame.up[0],
    frame.forward[1] + sx * frame.right[1] + sy * frame.up[1],
    frame.forward[2] + sx * frame.right[2] + sy * frame.up[2],
  ]);
  return { origin: [frame.eye[0], frame.eye[1], frame.eye[2]], dir };
}

/** Project world point to canvas pixel coordinates; returns null if behind camera near plane. */
export function projectWorldToScreen(
  frame: CameraFrame,
  p: Vec3,
  width: number,
  height: number
): { x: number; y: number; depth: number } | null {
  const v = sub3(p, frame.eye);
  const depth = dot3(v, frame.forward);
  if (depth <= 1.0) return null;
  const vx = dot3(v, frame.right);
  const vy = dot3(v, frame.up);
  const ndcX = vx / (depth * frame.tanHalfFov * frame.aspect);
  const ndcY = vy / (depth * frame.tanHalfFov);
  return {
    x: (ndcX * 0.5 + 0.5) * width,
    y: (0.5 - ndcY * 0.5) * height,
    depth,
  };
}

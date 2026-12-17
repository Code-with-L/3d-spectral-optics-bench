import { BB3200_PDF_81, D65_PDF_81, spectrumToIndex } from '../physics/color';
import { findImportanceTarget } from '../physics/cpuTracer';
import { isGlassPart, isSourcePart, partBoundingRadius } from '../physics/intersect';
import {
  ALUMINUM_K_20NM,
  ALUMINUM_N_20NM,
  GLASS_CATALOG,
  GLASS_BY_ID,
  SILVER_K_20NM,
  SILVER_N_20NM,
  metalToIndex,
} from '../physics/materials';
import { DEG2RAD, computeCameraFrame, partBasis } from '../physics/math3d';
import type { OpticalPart, PartKind, SceneState } from '../physics/types';
import { MAX_GLASSES, MAX_PARTS } from './engineInterface';

export function partKindToCode(kind: PartKind): number {
  switch (kind) {
    case 'collimated-source':
      return 0;
    case 'point-source':
      return 1;
    case 'slit':
      return 2;
    case 'aperture-stop':
      return 3;
    case 'equilateral-prism':
      return 4;
    case 'right-angle-prism':
      return 5;
    case 'biconvex-lens':
      return 6;
    case 'plano-convex-lens':
      return 7;
    case 'concave-lens':
      return 8;
    case 'ball-lens':
      return 9;
    case 'flat-mirror':
      return 10;
    case 'concave-mirror':
      return 11;
    case 'soap-film':
      return 12;
    case 'screen':
      return 13;
  }
}

export function coatingTypeToCode(type: OpticalPart['coating']['type']): number {
  return type === 'none' ? 0 : type === 'mgf2-550' ? 1 : 2;
}

/** Pack glass catalog into MAX_GLASSES * 20 floats (5 vec4<f32> per glass). */
export function packGlasses(): Float32Array {
  const data = new Float32Array(MAX_GLASSES * 20);
  for (let i = 0; i < Math.min(GLASS_CATALOG.length, MAX_GLASSES); i++) {
    const g = GLASS_CATALOG[i];
    const o = i * 20;
    data[o + 0] = g.B[0];
    data[o + 1] = g.B[1];
    data[o + 2] = g.B[2];
    data[o + 3] = 0;
    data[o + 4] = g.C[0];
    data[o + 5] = g.C[1];
    data[o + 6] = g.C[2];
    data[o + 7] = 0;
    for (let k = 0; k < 9; k++) data[o + 8 + k] = g.alpha50nm[k];
  }
  return data;
}

/** Pack D65 (81->84), BB3200 (81->84), and Metal (21*4=84) lookup tables = 252 floats (63 vec4<f32>). */
export function packTables(): Float32Array {
  const data = new Float32Array(63 * 4);
  for (let i = 0; i < 81; i++) data[i] = D65_PDF_81[i];
  for (let i = 0; i < 81; i++) data[84 + i] = BB3200_PDF_81[i];
  for (let i = 0; i < 21; i++) {
    const o = 168 + i * 4;
    data[o + 0] = ALUMINUM_N_20NM[i];
    data[o + 1] = ALUMINUM_K_20NM[i];
    data[o + 2] = SILVER_N_20NM[i];
    data[o + 3] = SILVER_K_20NM[i];
  }
  return data;
}

export interface PackedPartsResult {
  buffer: Float32Array; // MAX_PARTS * 32 floats (8 vec4 per part)
  count: number;
  sourceIndices: [number, number, number, number];
  sourceCdf: [number, number, number, number];
  sourceCount: number;
  totalPower: number;
  screenCount: number;
  screenSizes: [number, number, number, number]; // w0, h0, w1, h1 (mm)
}

/** Pack optical parts into MAX_PARTS * 32 floats (8 vec4<f32> per part, 128 bytes/part). */
export function packParts(parts: OpticalPart[], selectedPartId: string | null): PackedPartsResult {
  const buffer = new Float32Array(MAX_PARTS * 32);
  const count = Math.min(parts.length, MAX_PARTS);
  const srcList: { idx: number; power: number }[] = [];
  const screenSizes: [number, number, number, number] = [140, 82, 140, 82];
  let screenCount = 0;

  for (let i = 0; i < count; i++) {
    const p = parts[i];
    const b = partBasis(p);
    const o = i * 32;
    const isSel = p.id === selectedPartId;
    const flags =
      (p.enabled ? 1 : 0) | (isSel ? 2 : 0) | (p.beamShape === 'rect' ? 4 : 0) | (p.importanceSample ? 8 : 0);

    let screenSlot = -1;
    if (p.enabled && p.kind === 'screen') {
      if (screenCount < 2) {
        screenSlot = screenCount;
        screenSizes[screenCount * 2] = Math.max(10, p.width);
        screenSizes[screenCount * 2 + 1] = Math.max(10, p.height);
        screenCount++;
      }
    }

    if (p.enabled && isSourcePart(p) && p.power > 0 && srcList.length < 4) {
      srcList.push({ idx: i, power: p.power });
    }

    let matIdx = 0;
    if (isSourcePart(p)) matIdx = spectrumToIndex(p.spectrum);
    else if (isGlassPart(p)) matIdx = GLASS_BY_ID[p.glass].index;
    else if (p.kind === 'flat-mirror' || p.kind === 'concave-mirror') matIdx = metalToIndex(p.metal);

    // v0: pos + kind
    buffer[o + 0] = p.x;
    buffer[o + 1] = p.y;
    buffer[o + 2] = p.z;
    buffer[o + 3] = partKindToCode(p.kind);

    // v1: bx + flags
    buffer[o + 4] = b.bx[0];
    buffer[o + 5] = b.bx[1];
    buffer[o + 6] = b.bx[2];
    buffer[o + 7] = flags;

    // v2: by + screenSlot
    buffer[o + 8] = b.by[0];
    buffer[o + 9] = b.by[1];
    buffer[o + 10] = b.by[2];
    buffer[o + 11] = screenSlot;

    // v3: bz + matIdx
    buffer[o + 12] = b.bz[0];
    buffer[o + 13] = b.bz[1];
    buffer[o + 14] = b.bz[2];
    buffer[o + 15] = matIdx;

    // v4: geometry params
    if (isSourcePart(p)) {
      buffer[o + 16] = Math.max(0, p.power);
      buffer[o + 17] = Math.max(0.2, p.beamWidth);
      buffer[o + 18] = Math.max(0.2, p.beamHeight);
      buffer[o + 19] = Math.max(0, p.halfAngle) * DEG2RAD;
    } else if (p.kind === 'slit') {
      buffer[o + 16] = Math.max(0.1, p.slitWidth);
      buffer[o + 17] = Math.max(0.1, p.slitHeight);
      buffer[o + 18] = Math.max(10, p.outerSize);
      buffer[o + 19] = 0;
    } else if (p.kind === 'aperture-stop') {
      buffer[o + 16] = Math.max(0.4, p.diameter);
      buffer[o + 17] = Math.max(10, p.outerSize);
      buffer[o + 18] = 0;
      buffer[o + 19] = 0;
    } else if (p.kind === 'equilateral-prism' || p.kind === 'right-angle-prism') {
      buffer[o + 16] = Math.max(5, p.size);
      buffer[o + 17] = Math.max(5, p.height);
      buffer[o + 18] = Math.max(20, Math.min(160, p.apexAngle)) * DEG2RAD;
      buffer[o + 19] = 0;
    } else if (p.kind === 'biconvex-lens' || p.kind === 'plano-convex-lens' || p.kind === 'concave-lens') {
      buffer[o + 16] = p.r1;
      buffer[o + 17] = p.r2;
      buffer[o + 18] = Math.max(0.05, p.thickness);
      buffer[o + 19] = Math.max(2, p.diameter);
    } else if (p.kind === 'ball-lens' || p.kind === 'soap-film') {
      buffer[o + 16] = Math.max(2, p.diameter);
      buffer[o + 17] = 0;
      buffer[o + 18] = 0;
      buffer[o + 19] = 0;
    } else if (p.kind === 'flat-mirror' || p.kind === 'concave-mirror') {
      buffer[o + 16] = p.kind === 'concave-mirror' ? Math.abs(p.r1) : 0;
      buffer[o + 17] = Math.max(4, p.diameter);
      buffer[o + 18] = 0;
      buffer[o + 19] = 0;
    } else if (p.kind === 'screen') {
      buffer[o + 16] = Math.max(10, p.width);
      buffer[o + 17] = Math.max(10, p.height);
      buffer[o + 18] = 0;
      buffer[o + 19] = 0;
    }

    // v5: coating
    const coatCode = p.kind === 'soap-film' ? 2 : coatingTypeToCode(p.coating.type);
    buffer[o + 20] = coatCode;
    buffer[o + 21] = Math.max(0, p.coating.thicknessNm);
    buffer[o + 22] = Math.max(1.01, p.coating.index);
    buffer[o + 23] = p.coating.gradientNm ?? 0;

    // v6: absorption + bounding radius
    buffer[o + 24] = Math.max(0, p.absorptionScale);
    buffer[o + 25] = 0;
    buffer[o + 26] = 0;
    buffer[o + 27] = partBoundingRadius(p);

    // v7: importance sampling target cone (point sources)
    if (p.kind === 'point-source' && p.enabled) {
      const tgt = findImportanceTarget(p, parts);
      buffer[o + 28] = tgt.dir[0];
      buffer[o + 29] = tgt.dir[1];
      buffer[o + 30] = tgt.dir[2];
      buffer[o + 31] = tgt.hasTarget ? tgt.cosMax : 2.0;
    } else {
      buffer[o + 28] = 1;
      buffer[o + 29] = 0;
      buffer[o + 30] = 0;
      buffer[o + 31] = 2.0;
    }
  }

  const totalPower = srcList.reduce((a, s) => a + s.power, 0);
  const sourceIndices: [number, number, number, number] = [0, 0, 0, 0];
  const sourceCdf: [number, number, number, number] = [1, 1, 1, 1];
  let acc = 0;
  for (let i = 0; i < srcList.length; i++) {
    sourceIndices[i] = srcList[i].idx;
    acc += srcList[i].power / Math.max(1e-12, totalPower);
    sourceCdf[i] = acc;
  }

  return {
    buffer,
    count,
    sourceIndices,
    sourceCdf,
    sourceCount: srcList.length,
    totalPower,
    screenCount,
    screenSizes,
  };
}

/** Pack 12-vec4 (192-byte) uniform block for WebGPU. */
export function writeUniformsBuffer(
  f32: Float32Array,
  u32: Uint32Array,
  scene: SceneState,
  packed: PackedPartsResult,
  canvasW: number,
  canvasH: number,
  photonBatch: number,
  cameraFrame: number,
  photonsThisDispatch: number,
  totalPhotonsSpec: number,
  totalPhotonsRgb: number,
  dispatchIsRgb: boolean,
): void {
  const cam = computeCameraFrame(scene.camera, canvasW, canvasH);
  // 0..3: camEye + tanHalfFov
  f32[0] = cam.eye[0];
  f32[1] = cam.eye[1];
  f32[2] = cam.eye[2];
  f32[3] = cam.tanHalfFov;
  // 4..7: camRight + aspect
  f32[4] = cam.right[0];
  f32[5] = cam.right[1];
  f32[6] = cam.right[2];
  f32[7] = cam.aspect;
  // 8..11: camUp
  f32[8] = cam.up[0];
  f32[9] = cam.up[1];
  f32[10] = cam.up[2];
  f32[11] = 0;
  // 12..15: camFwd
  f32[12] = cam.forward[0];
  f32[13] = cam.forward[1];
  f32[14] = cam.forward[2];
  f32[15] = 0;
  // 16..19: render0 (u32)
  u32[16] = canvasW >>> 0;
  u32[17] = canvasH >>> 0;
  u32[18] = packed.count >>> 0;
  u32[19] = GLASS_CATALOG.length >>> 0;
  // 20..23: render1 (u32)
  u32[20] = scene.settings.seed >>> 0;
  u32[21] = photonBatch >>> 0;
  u32[22] = cameraFrame >>> 0;
  u32[23] = Math.max(2, Math.min(48, scene.settings.maxDepth)) >>> 0;
  // 24..27: render2 (u32)
  const flags =
    (scene.settings.splitRgb ? 1 : 0) |
    (scene.settings.gamutMap === 'clamp' ? 2 : 0) |
    (scene.settings.toneMap === 'linear' ? 4 : 0) |
    (scene.settings.screenGrid ? 8 : 0) |
    (dispatchIsRgb ? 16 : 0);
  u32[24] = photonsThisDispatch >>> 0;
  u32[25] = packed.sourceCount >>> 0;
  u32[26] = flags >>> 0;
  u32[27] = packed.screenCount >>> 0;
  // 28..31: render3 (f32)
  f32[28] = scene.settings.exposureEV;
  f32[29] = scene.settings.ambientLevel;
  f32[30] = packed.totalPower;
  f32[31] = scene.settings.splitPos;
  // 32..35: sourceIndices (u32)
  u32[32] = packed.sourceIndices[0];
  u32[33] = packed.sourceIndices[1];
  u32[34] = packed.sourceIndices[2];
  u32[35] = packed.sourceIndices[3];
  // 36..39: screenSizes (f32)
  f32[36] = packed.screenSizes[0];
  f32[37] = packed.screenSizes[1];
  f32[38] = packed.screenSizes[2];
  f32[39] = packed.screenSizes[3];
  // 40..43: totals (f32)
  f32[40] = Math.max(1, totalPhotonsSpec);
  f32[41] = Math.max(1, totalPhotonsRgb);
  f32[42] = 1.0 / Math.max(1, cameraFrame + 1);
  f32[43] = 0;
  // 44..47: sourceCdf (f32)
  f32[44] = packed.sourceCdf[0];
  f32[45] = packed.sourceCdf[1];
  f32[46] = packed.sourceCdf[2];
  f32[47] = packed.sourceCdf[3];
}

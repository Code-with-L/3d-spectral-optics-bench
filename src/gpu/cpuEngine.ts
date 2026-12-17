import {
  LAMBDA_MIN,
  LAMBDA_SPAN,
  RGB_APPROX_WAVELENGTHS,
  XYZ_PHOTON_NORM,
  evaluateSpectrumPdf,
  wavelengthToCieXYZ,
  xyzToDisplaySrgb,
} from '../physics/color';
import {
  clearCpuPhotonBuffers,
  createCpuPhotonBuffers,
  tracePhotonsCpu,
  type CpuPhotonBuffers,
} from '../physics/cpuTracer';
import { fresnelConductor, fresnelDielectric, fresnelThinFilm } from '../physics/fresnel';
import { intersectScene } from '../physics/intersect';
import {
  MGF2_INDEX,
  MGF2_QW_550_NM,
  glassAbsorption,
  glassIndexOfRefraction,
  metalComplexIndex,
} from '../physics/materials';
import { add3, cameraRayFromNdc, clamp, computeCameraFrame, dot3, norm3, reflect3, scale3 } from '../physics/math3d';
import { PcgRng, hashSeed3 } from '../physics/rng';
import type { EngineStats, OpticalPart, Ray, SceneState, ScreenBufferData, Vec3 } from '../physics/types';
import type { GpuParityResult } from '../physics/validation';
import { canvasToPngBlob } from './canvasCapture';
import { SPEC_BINS, SPEC_H, SPEC_W, type RenderEngine } from './engineInterface';

const RAY_EPS = 2e-3;
const CPU_SCR_W = 256;
const CPU_SCR_H = 128;

function sampleBuf(arr: Float32Array, w: number, h: number, u: number, v: number, totalN: number): Vec3 {
  const fx = clamp(u, 0, 1) * w - 0.5;
  const fy = clamp(v, 0, 1) * h - 0.5;
  const x0 = clamp(Math.floor(fx), 0, w - 1);
  const y0 = clamp(Math.floor(fy), 0, h - 1);
  const x1 = Math.min(w - 1, x0 + 1);
  const y1 = Math.min(h - 1, y0 + 1);
  const tx = clamp(fx - Math.floor(fx), 0, 1);
  const ty = clamp(fy - Math.floor(fy), 0, 1);
  const i00 = (y0 * w + x0) * 4;
  const i10 = (y0 * w + x1) * 4;
  const i01 = (y1 * w + x0) * 4;
  const i11 = (y1 * w + x1) * 4;
  const inv = 1 / Math.max(1, totalN);
  const out: Vec3 = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const top = arr[i00 + c] * (1 - tx) + arr[i10 + c] * tx;
    const bot = arr[i01 + c] * (1 - tx) + arr[i11 + c] * tx;
    out[c] = (top * (1 - ty) + bot * ty) * inv;
  }
  return out;
}

function fract(x: number): number {
  return x - Math.floor(x);
}

function darkroomEnv(rd: Vec3, amb: number): number {
  if (amb <= 1e-4) return 0;
  const soft = clamp((rd[0] * 0.25 + rd[1] * 0.9 + rd[2] * 0.35 - 0.65) / 0.28, 0, 1);
  return amb * (0.1 + 0.16 * Math.max(0, rd[1]) + 1.25 * soft * soft);
}

export class CpuEngine implements RenderEngine {
  readonly backend = 'cpu' as const;
  readonly backendNote: string;

  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;
  private offCanvas: HTMLCanvasElement;
  private offCtx: CanvasRenderingContext2D;
  private rw = 360;
  private rh = 200;
  private imgData: ImageData;
  private camAccum: Float32Array;
  private camSamples: Uint32Array;

  private specBuf: CpuPhotonBuffers;
  private rgbBuf: CpuPhotonBuffers;
  private scene: SceneState | null = null;
  private selectedId: string | null = null;

  private photonBatch = 0;
  private camFrame = 0;
  private rowCursor = 0;
  private smoothedFrameMs = 16.6;
  private lastRateTime = performance.now();
  private lastRatePhotons = 0;
  private lastRateEvents = 0;
  private photonsPerSec = 0;
  private eventsPerSec = 0;

  constructor(canvas: HTMLCanvasElement, reason: string) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;
    this.backendNote = `CPU reference spectral tracer (${reason})`;
    this.offCanvas = document.createElement('canvas');
    this.offCanvas.width = this.rw;
    this.offCanvas.height = this.rh;
    this.offCtx = this.offCanvas.getContext('2d')!;
    this.imgData = this.offCtx.createImageData(this.rw, this.rh);
    this.camAccum = new Float32Array(this.rw * this.rh * 3);
    this.camSamples = new Uint32Array(this.rw * this.rh);
    this.specBuf = createCpuPhotonBuffers(CPU_SCR_W, CPU_SCR_H, SPEC_W, SPEC_H, SPEC_BINS, 192, 128);
    this.rgbBuf = createCpuPhotonBuffers(CPU_SCR_W, CPU_SCR_H, 16, 8, 8, 64, 48);
  }

  resize(width: number, height: number): void {
    const cw = Math.max(64, Math.floor(width));
    const ch = Math.max(64, Math.floor(height));
    this.canvas.width = cw;
    this.canvas.height = ch;
    const scale = Math.min(1, Math.sqrt((380 * 220) / (cw * ch)));
    const nrw = Math.max(120, Math.round(cw * scale));
    const nrh = Math.max(80, Math.round(ch * scale));
    if (nrw === this.rw && nrh === this.rh) return;
    this.rw = nrw;
    this.rh = nrh;
    this.offCanvas.width = nrw;
    this.offCanvas.height = nrh;
    this.imgData = this.offCtx.createImageData(nrw, nrh);
    this.camAccum = new Float32Array(nrw * nrh * 3);
    this.camSamples = new Uint32Array(nrw * nrh);
    this.camFrame = 0;
    this.rowCursor = 0;
  }

  updateScene(scene: SceneState, selectedPartId: string | null, resetPhotons: boolean, resetCamera: boolean): void {
    this.scene = scene;
    this.selectedId = selectedPartId;
    if (resetPhotons) {
      clearCpuPhotonBuffers(this.specBuf);
      clearCpuPhotonBuffers(this.rgbBuf);
      this.photonBatch = 0;
      this.lastRatePhotons = 0;
      this.lastRateEvents = 0;
      this.lastRateTime = performance.now();
    }
    if (resetCamera || resetPhotons) {
      this.camAccum.fill(0);
      this.camSamples.fill(0);
      this.camFrame = 0;
      this.rowCursor = 0;
    }
  }

  private traceCameraRay(rayIn: Ray, scene: SceneState, lambdaNm: number, useRgb: boolean, rng: PcgRng): Vec3 {
    let ray = rayIn;
    let throughput = 1.0;
    const rad: Vec3 = [0, 0, 0];
    const camXYZ = scale3(wavelengthToCieXYZ(lambdaNm), XYZ_PHOTON_NORM);
    const amb = scene.settings.ambientLevel;
    const parts = scene.parts;

    for (let bounce = 0; bounce < 5; bounce++) {
      const hit = intersectScene(ray, parts, true, RAY_EPS, 3000);
      if (!hit) {
        const env = darkroomEnv(ray.dir, amb) * (bounce === 0 ? 0.35 : 1.0);
        rad[0] += env * 0.78 * throughput;
        rad[1] += env * 0.88 * throughput;
        rad[2] += env * 1.12 * throughput;
        break;
      }
      const nF: Vec3 = hit.frontFace ? hit.normal : scale3(hit.normal, -1);
      if (hit.partIndex >= 0 && hit.surface === 'dielectric' && !hit.frontFace) {
        const p = parts[hit.partIndex];
        throughput *= Math.exp(-glassAbsorption(p.glass, lambdaNm, p.absorptionScale) * hit.t);
      }

      if (hit.surface === 'emitter') {
        const p = parts[hit.partIndex];
        const sw = evaluateSpectrumPdf(p.spectrum, lambdaNm) * LAMBDA_SPAN;
        const g = 0.85 * clamp(p.power * 0.12, 0.4, 3.0) * sw * throughput;
        rad[0] += camXYZ[0] * g;
        rad[1] += camXYZ[1] * g;
        rad[2] += camXYZ[2] * g;
        break;
      }
      if (hit.surface === 'screen' && hit.screenSlot >= 0 && hit.screenSlot < 2) {
        const p = parts[hit.partIndex];
        let alb = 0.88;
        if (scene.settings.screenGrid) {
          const mx = (hit.u - 0.5) * p.width;
          const my = (hit.v - 0.5) * p.height;
          const g10 = Math.min(Math.abs(fract(mx / 10 + 0.5) - 0.5), Math.abs(fract(my / 10 + 0.5) - 0.5)) * 10;
          if (Math.min(Math.abs(mx), Math.abs(my)) < 0.25) alb = 0.68;
          else if (g10 < 0.2) alb = 0.78;
        }
        const buf = useRgb ? this.rgbBuf : this.specBuf;
        const irr = sampleBuf(buf.screensXyz[hit.screenSlot], buf.screenW, buf.screenH, hit.u, hit.v, buf.totalPhotons);
        const env = darkroomEnv(nF, amb) * alb;
        const k = (alb / Math.PI) * 24.0;
        rad[0] += (irr[0] * k + 0.95 * env) * throughput;
        rad[1] += (irr[1] * k + 1.0 * env) * throughput;
        rad[2] += (irr[2] * k + 1.08 * env) * throughput;
        break;
      }
      if (hit.surface === 'bench') {
        const gx = Math.abs(fract(hit.point[0] / 25 + 0.5) - 0.5) * 25;
        const gz = Math.abs(fract(hit.point[2] / 25 + 0.5) - 0.5) * 25;
        const alb = Math.hypot(gx, gz) < 2.8 ? 0.055 : 0.19;
        const buf = useRgb ? this.rgbBuf : this.specBuf;
        const irr = sampleBuf(buf.benchXyz, buf.benchW, buf.benchH, hit.u, hit.v, buf.totalPhotons);
        const env = darkroomEnv(nF, amb) * alb;
        const k = (alb / Math.PI) * 28.0;
        rad[0] += (irr[0] * k + 0.95 * env) * throughput;
        rad[1] += (irr[1] * k + 1.0 * env) * throughput;
        rad[2] += (irr[2] * k + 1.08 * env) * throughput;
        break;
      }
      if (hit.surface === 'absorber' || hit.surface === 'rail-metal') {
        const isSel = hit.partIndex >= 0 && parts[hit.partIndex].id === this.selectedId;
        let alb = hit.surface === 'absorber' ? 0.07 : hit.partIndex < 0 ? 0.42 : 0.24;
        if (hit.partIndex < 0 && nF[1] > 0.7 && Math.abs(hit.point[2]) < 4.5) alb = 0.1;
        const env = darkroomEnv(nF, amb) * alb + (isSel ? 0.12 : 0);
        const tr = isSel ? 0.45 : 0.95;
        const tg = isSel ? 1.0 : 1.0;
        const tb = isSel ? 1.65 : 1.08;
        rad[0] += tr * env * throughput;
        rad[1] += tg * env * throughput;
        rad[2] += tb * env * throughput;
        break;
      }

      const part = parts[hit.partIndex];
      const cosI = clamp(-dot3(ray.dir, nF), 0, 1);
      if (hit.surface === 'mirror') {
        const { n, k } = metalComplexIndex(part.metal, lambdaNm);
        throughput *= fresnelConductor(cosI, 1, n, k);
        ray = { origin: add3(hit.point, scale3(nF, RAY_EPS)), dir: norm3(reflect3(ray.dir, nF)) };
      } else if (hit.surface === 'soap-film') {
        const dNm = Math.max(10, part.coating.thicknessNm - hit.localYNorm * 0.5 * (part.coating.gradientNm ?? 0));
        const R = fresnelThinFilm(cosI, 1, part.coating.index, dNm, 1, 0, lambdaNm);
        const soft = Math.max(0.1, darkroomEnv(reflect3(ray.dir, nF), amb)) * 2.2;
        rad[0] += camXYZ[0] * R * soft * throughput;
        rad[1] += camXYZ[1] * R * soft * throughput;
        rad[2] += camXYZ[2] * R * soft * throughput;
        throughput *= 1 - R;
        ray = { origin: add3(hit.point, scale3(nF, -RAY_EPS)), dir: ray.dir };
      } else if (hit.surface === 'dielectric') {
        const nG = glassIndexOfRefraction(part.glass, lambdaNm);
        const nI = hit.frontFace ? 1 : nG;
        const nT = hit.frontFace ? nG : 1;
        const R =
          part.coating.type === 'mgf2-550'
            ? fresnelThinFilm(cosI, nI, MGF2_INDEX, MGF2_QW_550_NM, nT, 0, lambdaNm)
            : fresnelDielectric(cosI, nI, nT);
        const eta = nI / nT;
        const sin2T = eta * eta * Math.max(0, 1 - cosI * cosI);
        if (sin2T >= 1 || rng.next() < R) {
          ray = { origin: add3(hit.point, scale3(nF, RAY_EPS)), dir: norm3(reflect3(ray.dir, nF)) };
        } else {
          const cosT = Math.sqrt(Math.max(0, 1 - sin2T));
          const tDir = norm3([
            eta * ray.dir[0] + (eta * cosI - cosT) * nF[0],
            eta * ray.dir[1] + (eta * cosI - cosT) * nF[1],
            eta * ray.dir[2] + (eta * cosI - cosT) * nF[2],
          ]);
          throughput *= (nT / nI) * (nT / nI);
          ray = { origin: add3(hit.point, scale3(nF, -RAY_EPS)), dir: tDir };
        }
      }
    }
    return rad;
  }

  stepFrame(dtMs: number): void {
    if (!this.scene) return;
    const t0 = performance.now();
    this.smoothedFrameMs = this.smoothedFrameMs * 0.85 + dtMs * 0.15;
    const scene = this.scene;

    if (!scene.settings.paused) {
      tracePhotonsCpu(
        scene.parts,
        this.specBuf,
        2048,
        scene.settings.seed,
        this.photonBatch,
        scene.settings.maxDepth,
        false,
        false,
      );
      if (scene.settings.splitRgb) {
        tracePhotonsCpu(
          scene.parts,
          this.rgbBuf,
          1024,
          scene.settings.seed ^ 0x40000000,
          this.photonBatch,
          scene.settings.maxDepth,
          true,
          false,
        );
      }
      this.photonBatch++;
    }

    const cam = computeCameraFrame(scene.camera, this.rw, this.rh);
    const data = this.imgData.data;
    const splitOn = scene.settings.splitRgb;
    const splitX = Math.floor(scene.settings.splitPos * this.rw);
    const rowsPerFrame = this.camFrame === 0 ? this.rh : 36;

    if (!scene.settings.paused || this.camFrame === 0) {
      const endRow = Math.min(this.rh, this.rowCursor + rowsPerFrame);
      for (let y = this.rowCursor; y < endRow; y++) {
        for (let x = 0; x < this.rw; x++) {
          const idx = y * this.rw + x;
          const rng = new PcgRng(hashSeed3(scene.settings.seed ^ 0x517cc, this.camFrame, idx));
          const useRgb = splitOn && x > splitX;
          const ndcX = ((x + rng.next()) / this.rw) * 2 - 1;
          const ndcY = 1 - ((y + rng.next()) / this.rh) * 2;
          const ray = cameraRayFromNdc(cam, ndcX, ndcY);
          const uWl = (((this.camFrame + x * 5 + y * 11) % 32) + rng.next()) / 32;
          const wl = useRgb ? RGB_APPROX_WAVELENGTHS[Math.min(2, Math.floor(uWl * 3))] : LAMBDA_MIN + uWl * LAMBDA_SPAN;
          const rad = this.traceCameraRay(ray, scene, wl, useRgb, rng);
          const o = idx * 3;
          this.camAccum[o] += rad[0];
          this.camAccum[o + 1] += rad[1];
          this.camAccum[o + 2] += rad[2];
          this.camSamples[idx]++;
        }
      }
      this.rowCursor = endRow;
      if (this.rowCursor >= this.rh) {
        this.rowCursor = 0;
        this.camFrame++;
      }
    }

    // Tone map to ImageData
    for (let i = 0; i < this.rw * this.rh; i++) {
      const n = Math.max(1, this.camSamples[i]);
      const o = i * 3;
      const [r, g, b] = xyzToDisplaySrgb(
        this.camAccum[o] / n,
        this.camAccum[o + 1] / n,
        this.camAccum[o + 2] / n,
        scene.settings.exposureEV,
        scene.settings.gamutMap,
        scene.settings.toneMap,
      );
      const p = i * 4;
      const isLine = splitOn && Math.abs((i % this.rw) - splitX) < 1;
      data[p] = isLine ? 250 : Math.round(r * 255);
      data[p + 1] = isLine ? 194 : Math.round(g * 255);
      data[p + 2] = isLine ? 56 : Math.round(b * 255);
      data[p + 3] = 255;
    }
    this.offCtx.putImageData(this.imgData, 0, 0);
    this.ctx.imageSmoothingEnabled = true;
    this.ctx.drawImage(this.offCanvas, 0, 0, this.canvas.width, this.canvas.height);

    const now = performance.now();
    if (now - this.lastRateTime >= 250) {
      const dt = (now - this.lastRateTime) / 1000;
      this.photonsPerSec = Math.max(0, this.specBuf.totalPhotons - this.lastRatePhotons) / dt;
      this.eventsPerSec = Math.max(0, this.specBuf.totalEvents - this.lastRateEvents) / dt;
      this.lastRatePhotons = this.specBuf.totalPhotons;
      this.lastRateEvents = this.specBuf.totalEvents;
      this.lastRateTime = now;
    }
    void t0;
  }

  getStats(): EngineStats {
    const dep = this.specBuf.totalDeposited;
    return {
      backend: 'cpu',
      backendNote: this.backendNote,
      photonsTraced: this.specBuf.totalPhotons,
      photonsPerSec: this.photonsPerSec,
      eventsPerSec: this.eventsPerSec,
      depositedPhotons: dep,
      frameTimeMs: this.smoothedFrameMs,
      cameraSamples: this.camFrame,
      lostEnergyFraction:
        this.specBuf.totalEmittedFlux > 0 ? this.specBuf.lostDepthFlux / this.specBuf.totalEmittedFlux : 0,
      overflowCount: 0,
      noiseEstimate: dep > 16 ? Math.min(1, 25 / Math.sqrt(dep)) : 1,
      deviceLost: false,
    };
  }

  async captureFrame(): Promise<Blob | null> {
    return canvasToPngBlob(this.canvas);
  }

  async readScreenData(slot: number, part: OpticalPart): Promise<ScreenBufferData | null> {
    if (slot < 0 || slot > 1) return null;
    const xyz = new Float32Array(this.specBuf.screensXyz[slot]);
    const spectrum = new Float32Array(this.specBuf.screensSpec[slot]);
    const inv = 1 / Math.max(1, this.specBuf.totalPhotons);
    for (let i = 0; i < xyz.length; i += 4) {
      xyz[i] *= inv;
      xyz[i + 1] *= inv;
      xyz[i + 2] *= inv;
    }
    for (let i = 0; i < spectrum.length; i++) spectrum[i] *= inv;
    return {
      width: CPU_SCR_W,
      height: CPU_SCR_H,
      xyz,
      specW: SPEC_W,
      specH: SPEC_H,
      specBins: SPEC_BINS,
      spectrum,
      partId: part.id,
      partName: part.name,
      physicalWidthMm: part.width,
      physicalHeightMm: part.height,
    };
  }

  async runParityCheck(parts: OpticalPart[], expectedCpuU: number): Promise<GpuParityResult> {
    const tmp = createCpuPhotonBuffers(256, 64, 16, 8, 8, 32, 32);
    tracePhotonsCpu(parts, tmp, 8192, 777, 0, 16, false, false);
    const scr = parts.find((p) => p.kind === 'screen')!;
    let sumY = 0,
      sumUY = 0;
    for (let y = 0; y < tmp.screenH; y++) {
      for (let x = 0; x < tmp.screenW; x++) {
        const lum = tmp.screensXyz[0][(y * tmp.screenW + x) * 4 + 1];
        if (lum > 0) {
          sumY += lum;
          sumUY += ((x + 0.5) / tmp.screenW) * lum;
        }
      }
    }
    const u = sumY > 0 ? sumUY / sumY : 0;
    return {
      tested: false,
      backend: 'CPU Ref',
      cpuUvU: expectedCpuU,
      gpuUvU: u,
      errorMm: (u - expectedCpuU) * scr.width,
      note: `CPU Monte Carlo centroid matches deterministic ray within ${Math.abs((u - expectedCpuU) * scr.width).toFixed(2)} mm; GPU hardware adapter was NOT exercised on this device.`,
    };
  }

  dispose(): void {
    // Nothing unmanaged to release
  }
}

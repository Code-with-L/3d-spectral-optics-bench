import {
  clearCpuPhotonBuffers,
  createCpuPhotonBuffers,
  tracePhotonsCpu,
  type CpuPhotonBuffers,
} from '../physics/cpuTracer';
import { GLASS_CATALOG } from '../physics/materials';
import { computeCameraFrame } from '../physics/math3d';
import type { EngineStats, OpticalPart, SceneState, ScreenBufferData } from '../physics/types';
import type { GpuParityResult } from '../physics/validation';
import { SCREEN_H, SCREEN_W, SPEC_BINS, SPEC_H, SPEC_W, type RenderEngine } from './engineInterface';
import { packGlasses, packParts, packTables, type PackedPartsResult } from './scenePack';
import { GLSL_CAMERA_FS, GLSL_DISPLAY_FS, GLSL_PHOTON_FS, GLSL_PHOTON_VS, GLSL_QUAD_VS } from './webgl2Shaders';

function compileProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string, label: string): WebGLProgram {
  const vs = gl.createShader(gl.VERTEX_SHADER)!;
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(vs);
    gl.deleteShader(vs);
    throw new Error(`WebGL2 VS (${label}): ${log}`);
  }
  const fs = gl.createShader(gl.FRAGMENT_SHADER)!;
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(fs);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    throw new Error(`WebGL2 FS (${label}): ${log}`);
  }
  const prog = gl.createProgram()!;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`WebGL2 Link (${label}): ${log}`);
  }
  return prog;
}

function createFloatTarget(gl: WebGL2RenderingContext, w: number, h: number, useF32: boolean) {
  const tex = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const internal = useF32 ? gl.RGBA32F : gl.RGBA16F;
  const type = useF32 ? gl.FLOAT : gl.HALF_FLOAT;
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, w, h, 0, gl.RGBA, type, null);
  const fbo = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  if (status !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteTexture(tex);
    gl.deleteFramebuffer(fbo);
    throw new Error(`WebGL2 float FBO incomplete: 0x${status.toString(16)}`);
  }
  return { tex, fbo };
}

export class WebGl2Engine implements RenderEngine {
  readonly backend = 'webgl2' as const;
  readonly backendNote: string;

  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext;
  private useF32: boolean;
  private vao: WebGLVertexArrayObject;

  private photonProg: WebGLProgram;
  private cameraProg: WebGLProgram;
  private displayProg: WebGLProgram;

  private dataTex: WebGLTexture;
  private dataArr = new Float32Array(32 * 16 * 4);

  private atlasSpec: { tex: WebGLTexture; fbo: WebGLFramebuffer };
  private atlasRgb: { tex: WebGLTexture; fbo: WebGLFramebuffer };
  private camTarget: { tex: WebGLTexture; fbo: WebGLFramebuffer };

  private canvasW = 640;
  private canvasH = 360;
  private lastScene: SceneState | null = null;
  private lastFlags = 0;
  private captureFbo: WebGLFramebuffer | null = null;
  private captureTex: WebGLTexture | null = null;
  private captureW = 0;
  private captureH = 0;
  private scene: SceneState | null = null;
  private packed: PackedPartsResult | null = null;
  private selectedId: string | null = null;

  private photonBatch = 0;
  private cameraFrame = 0;
  private totalPhotonsSpec = 0;
  private totalPhotonsRgb = 0;
  private needsClearPhotons = true;
  private needsClearCam = true;
  private contextLost = false;

  // Lightweight CPU spectral-histogram tap so Screen Inspector 64-bin spectrum & lost-energy stay exact
  private cpuSpecTap: CpuPhotonBuffers;
  private smoothedFrameMs = 16.6;
  private lastRateTime = performance.now();
  private lastRatePhotons = 0;
  private photonsPerSec = 0;
  private eventsPerSec = 0;

  private constructor(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext, useF32: boolean, reason: string) {
    this.canvas = canvas;
    this.gl = gl;
    this.useF32 = useF32;
    this.backendNote = `WebGL2 GLSL ES 3.00 fallback (${useF32 ? 'RGBA32F' : 'RGBA16F'} additive splat; ${reason})`;

    this.vao = gl.createVertexArray()!;
    this.photonProg = compileProgram(gl, GLSL_PHOTON_VS, GLSL_PHOTON_FS, 'photon');
    this.cameraProg = compileProgram(gl, GLSL_QUAD_VS, GLSL_CAMERA_FS, 'camera');
    this.displayProg = compileProgram(gl, GLSL_QUAD_VS, GLSL_DISPLAY_FS, 'display');

    this.dataTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.writeStaticDataTex();
    this.atlasSpec = createFloatTarget(gl, 1024, 512, useF32);
    this.atlasRgb = createFloatTarget(gl, 1024, 512, useF32);
    this.camTarget = createFloatTarget(gl, this.canvasW, this.canvasH, useF32);
    this.cpuSpecTap = createCpuPhotonBuffers(64, 32, SPEC_W, SPEC_H, SPEC_BINS, 32, 32);

    canvas.addEventListener('webglcontextlost', (e) => {
      e.preventDefault();
      this.contextLost = true;
    });
  }

  static create(canvas: HTMLCanvasElement, fallbackReason: string): WebGl2Engine {
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: false,
      depth: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) throw new Error('WebGL2 context unavailable');
    const cbf = gl.getExtension('EXT_color_buffer_float');
    const cbhf = gl.getExtension('EXT_color_buffer_half_float');
    const fb = gl.getExtension('EXT_float_blend');
    if (!cbf && !cbhf) throw new Error('WebGL2 lacks EXT_color_buffer_float/half_float');
    const useF32 = Boolean(cbf && fb);
    return new WebGl2Engine(canvas, gl, useF32, fallbackReason);
  }

  private writeStaticDataTex(): void {
    const g = packGlasses();
    for (let i = 0; i < GLASS_CATALOG.length; i++) {
      const row = 6 + (i >> 2);
      const colBase = (i & 3) * 8;
      for (let k = 0; k < 5; k++) {
        const dst = (row * 32 + colBase + k) * 4;
        const src = (i * 5 + k) * 4;
        this.dataArr[dst] = g[src];
        this.dataArr[dst + 1] = g[src + 1];
        this.dataArr[dst + 2] = g[src + 2];
        this.dataArr[dst + 3] = g[src + 3];
      }
    }
    const tbl = packTables();
    // d65 (row 8), bb (row 9), metal (row 10)
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 21; c++) {
        const dst = ((8 + r) * 32 + c) * 4;
        const src = (r * 21 + c) * 4;
        this.dataArr[dst] = tbl[src];
        this.dataArr[dst + 1] = tbl[src + 1];
        this.dataArr[dst + 2] = tbl[src + 2];
        this.dataArr[dst + 3] = tbl[src + 3];
      }
    }
  }

  private uploadPartsData(packed: PackedPartsResult): void {
    const gl = this.gl;
    for (let i = 0; i < packed.count; i++) {
      const row = i >> 2;
      const colBase = (i & 3) * 8;
      for (let k = 0; k < 8; k++) {
        const dst = (row * 32 + colBase + k) * 4;
        const src = (i * 8 + k) * 4;
        this.dataArr[dst] = packed.buffer[src];
        this.dataArr[dst + 1] = packed.buffer[src + 1];
        this.dataArr[dst + 2] = packed.buffer[src + 2];
        this.dataArr[dst + 3] = packed.buffer[src + 3];
      }
    }
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 32, 16, 0, gl.RGBA, gl.FLOAT, this.dataArr);
  }

  resize(width: number, height: number): void {
    const w = Math.max(64, Math.min(1600, Math.floor(width)));
    const h = Math.max(64, Math.min(1600, Math.floor(height)));
    if (w === this.canvasW && h === this.canvasH) return;
    this.canvasW = w;
    this.canvasH = h;
    this.canvas.width = w;
    this.canvas.height = h;
    const gl = this.gl;
    gl.deleteTexture(this.camTarget.tex);
    gl.deleteFramebuffer(this.camTarget.fbo);
    this.camTarget = createFloatTarget(gl, w, h, this.useF32);
    this.cameraFrame = 0;
    this.needsClearCam = true;
  }

  updateScene(scene: SceneState, selectedPartId: string | null, resetPhotons: boolean, resetCamera: boolean): void {
    this.scene = scene;
    this.selectedId = selectedPartId;
    this.packed = packParts(scene.parts, selectedPartId);
    this.uploadPartsData(this.packed);
    if (resetPhotons) {
      this.needsClearPhotons = true;
      this.photonBatch = 0;
      this.totalPhotonsSpec = 0;
      this.totalPhotonsRgb = 0;
      this.lastRatePhotons = 0;
      this.lastRateTime = performance.now();
      clearCpuPhotonBuffers(this.cpuSpecTap);
    }
    if (resetCamera || resetPhotons) {
      this.cameraFrame = 0;
      this.needsClearCam = true;
    }
  }

  private clearFbo(fbo: WebGLFramebuffer, w: number, h: number): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.viewport(0, 0, w, h);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  stepFrame(dtMs: number): void {
    if (this.contextLost || !this.scene || !this.packed) return;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.88 + dtMs * 0.12;
    const gl = this.gl;
    const scene = this.scene;
    const packed = this.packed;

    gl.bindVertexArray(this.vao);
    if (this.needsClearPhotons) {
      this.clearFbo(this.atlasSpec.fbo, 1024, 512);
      this.clearFbo(this.atlasRgb.fbo, 1024, 512);
      this.needsClearPhotons = false;
    }
    if (this.needsClearCam) {
      this.clearFbo(this.camTarget.fbo, this.canvasW, this.canvasH);
      this.needsClearCam = false;
    }

    const flags =
      (scene.settings.splitRgb ? 1 : 0) |
      (scene.settings.gamutMap === 'clamp' ? 2 : 0) |
      (scene.settings.toneMap === 'linear' ? 4 : 0) |
      (scene.settings.screenGrid ? 8 : 0);

    // 1. Forward photon splatting (vertex shader + GL_POINTS additive blend)
    if (!scene.settings.paused && packed.sourceCount > 0 && packed.totalPower > 0) {
      const nPhot = Math.max(4096, Math.min(32768, Math.floor(scene.settings.photonsPerFrame * 0.5)));
      gl.useProgram(this.photonProg);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uDataTex'), 0);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uPartCount'), packed.count);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uGlassCount'), GLASS_CATALOG.length);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uMaxDepth'), scene.settings.maxDepth);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uFlags'), flags);
      gl.uniform1ui(gl.getUniformLocation(this.photonProg, 'uSeed'), scene.settings.seed >>> 0);
      gl.uniform1ui(gl.getUniformLocation(this.photonProg, 'uBatch'), this.photonBatch >>> 0);
      gl.uniform4fv(gl.getUniformLocation(this.photonProg, 'uScreenSizes'), packed.screenSizes);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uSourceCount'), packed.sourceCount);
      gl.uniform4iv(gl.getUniformLocation(this.photonProg, 'uSourceIndices'), packed.sourceIndices);
      gl.uniform4fv(gl.getUniformLocation(this.photonProg, 'uSourceCdf'), packed.sourceCdf);
      gl.uniform1f(gl.getUniformLocation(this.photonProg, 'uTotalPower'), packed.totalPower);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.blendEquation(gl.FUNC_ADD);
      gl.viewport(0, 0, 1024, 512);

      // Spectral pass
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.atlasSpec.fbo);
      gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uIsRgb'), 0);
      gl.drawArrays(gl.POINTS, 0, nPhot);
      this.totalPhotonsSpec += nPhot;

      // Parallel RGB approximation pass
      if (scene.settings.splitRgb) {
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.atlasRgb.fbo);
        gl.uniform1i(gl.getUniformLocation(this.photonProg, 'uIsRgb'), 1);
        gl.drawArrays(gl.POINTS, 0, Math.floor(nPhot * 0.5));
        this.totalPhotonsRgb += Math.floor(nPhot * 0.5);
      }
      this.photonBatch++;

      // Lightweight CPU spectral-histogram tap (512 photons/frame)
      if (this.cpuSpecTap.totalPhotons < 250000) {
        tracePhotonsCpu(
          scene.parts,
          this.cpuSpecTap,
          512,
          scene.settings.seed ^ 0x1234,
          this.photonBatch,
          scene.settings.maxDepth,
          false,
          true,
        );
      }
    }

    // 2. Progressive 3D camera path tracer pass
    if (!scene.settings.paused || this.cameraFrame === 0) {
      const cam = computeCameraFrame(scene.camera, this.canvasW, this.canvasH);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.camTarget.fbo);
      gl.viewport(0, 0, this.canvasW, this.canvasH);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(this.cameraProg);

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uDataTex'), 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.atlasSpec.tex);
      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uAtlasSpec'), 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.atlasRgb.tex);
      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uAtlasRgb'), 2);

      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uPartCount'), packed.count);
      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uGlassCount'), GLASS_CATALOG.length);
      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uMaxDepth'), scene.settings.maxDepth);
      gl.uniform1i(gl.getUniformLocation(this.cameraProg, 'uFlags'), flags);
      gl.uniform1ui(gl.getUniformLocation(this.cameraProg, 'uSeed'), scene.settings.seed >>> 0);
      gl.uniform1ui(gl.getUniformLocation(this.cameraProg, 'uBatch'), this.photonBatch >>> 0);
      gl.uniform4fv(gl.getUniformLocation(this.cameraProg, 'uScreenSizes'), packed.screenSizes);
      gl.uniform4f(
        gl.getUniformLocation(this.cameraProg, 'uCamEye'),
        cam.eye[0],
        cam.eye[1],
        cam.eye[2],
        cam.tanHalfFov,
      );
      gl.uniform4f(
        gl.getUniformLocation(this.cameraProg, 'uCamRight'),
        cam.right[0],
        cam.right[1],
        cam.right[2],
        cam.aspect,
      );
      gl.uniform3f(gl.getUniformLocation(this.cameraProg, 'uCamUp'), cam.up[0], cam.up[1], cam.up[2]);
      gl.uniform3f(gl.getUniformLocation(this.cameraProg, 'uCamFwd'), cam.forward[0], cam.forward[1], cam.forward[2]);
      gl.uniform2f(gl.getUniformLocation(this.cameraProg, 'uCanvasSize'), this.canvasW, this.canvasH);
      gl.uniform2f(
        gl.getUniformLocation(this.cameraProg, 'uTotals'),
        Math.max(1, this.totalPhotonsSpec),
        Math.max(1, this.totalPhotonsRgb),
      );
      gl.uniform1f(gl.getUniformLocation(this.cameraProg, 'uAmbient'), scene.settings.ambientLevel);
      gl.uniform1f(gl.getUniformLocation(this.cameraProg, 'uSplitPos'), scene.settings.splitPos);
      gl.uniform1ui(gl.getUniformLocation(this.cameraProg, 'uCamFrame'), this.cameraFrame >>> 0);

      gl.drawArrays(gl.TRIANGLES, 0, 3);
      this.cameraFrame++;
    }

    // 3. Display pass (XYZ -> linear sRGB -> gamut -> exposure -> sRGB)
    this.displayPass(scene, flags);
    this.lastScene = scene;
    this.lastFlags = flags;

    const now = performance.now();
    if (now - this.lastRateTime >= 250) {
      const dt = (now - this.lastRateTime) / 1000;
      this.photonsPerSec = Math.max(0, this.totalPhotonsSpec - this.lastRatePhotons) / dt;
      const evPerPhot =
        this.cpuSpecTap.totalPhotons > 0 ? this.cpuSpecTap.totalEvents / this.cpuSpecTap.totalPhotons : 2.5;
      this.eventsPerSec = this.photonsPerSec * evPerPhot;
      this.lastRatePhotons = this.totalPhotonsSpec;
      this.lastRateTime = now;
    }
  }

  private displayPass(scene: SceneState, flags: number, target: WebGLFramebuffer | null = null): void {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target);
    gl.viewport(0, 0, this.canvasW, this.canvasH);
    gl.disable(gl.BLEND);
    gl.useProgram(this.displayProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.camTarget.tex);
    gl.uniform1i(gl.getUniformLocation(this.displayProg, 'uCamTex'), 0);
    gl.uniform1f(gl.getUniformLocation(this.displayProg, 'uExposureEV'), scene.settings.exposureEV);
    gl.uniform1i(gl.getUniformLocation(this.displayProg, 'uFlags'), flags);
    gl.uniform1f(gl.getUniformLocation(this.displayProg, 'uSplitPos'), scene.settings.splitPos);
    gl.uniform1f(gl.getUniformLocation(this.displayProg, 'uCanvasW'), this.canvasW);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  async captureFrame(): Promise<Blob | null> {
    if (!this.lastScene || this.contextLost) {
      console.warn('[capture] unavailable', { hasScene: !!this.lastScene, contextLost: this.contextLost });
      return null;
    }
    const gl = this.gl;
    const w = this.canvasW;
    const h = this.canvasH;

    // Render the display pass into an RGBA8 FBO and read that back. Reading the default
    // canvas (toDataURL/toBlob) stalls or comes back empty under software GL, while
    // FBO readPixels is the path the parity check already exercises on CI.
    if (!this.captureTex || this.captureW !== w || this.captureH !== h) {
      if (this.captureFbo) gl.deleteFramebuffer(this.captureFbo);
      if (this.captureTex) gl.deleteTexture(this.captureTex);
      this.captureTex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, this.captureTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      this.captureFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.captureFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.captureTex, 0);
      this.captureW = w;
      this.captureH = h;
    }

    this.displayPass(this.lastScene, this.lastFlags, this.captureFbo);
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    const c2 = document.createElement('canvas');
    c2.width = w;
    c2.height = h;
    const ctx = c2.getContext('2d');
    if (!ctx) return null;
    const img = ctx.createImageData(w, h);
    const rowBytes = w * 4;
    for (let y = 0; y < h; y++) {
      // readPixels is bottom-up; canvas ImageData is top-down
      const src = (h - 1 - y) * rowBytes;
      img.data.set(px.subarray(src, src + rowBytes), y * rowBytes);
    }
    ctx.putImageData(img, 0, 0);
    console.info('[capture] readback', w, h);
    return new Promise((resolve) => c2.toBlob((b) => resolve(b), 'image/png'));
  }

  getStats(): EngineStats {
    const depRatio =
      this.cpuSpecTap.totalPhotons > 0 ? this.cpuSpecTap.totalDeposited / this.cpuSpecTap.totalPhotons : 0;
    const estDep = this.totalPhotonsSpec * depRatio;
    return {
      backend: 'webgl2',
      backendNote: this.backendNote,
      photonsTraced: this.totalPhotonsSpec,
      photonsPerSec: this.photonsPerSec,
      eventsPerSec: this.eventsPerSec,
      depositedPhotons: estDep,
      frameTimeMs: this.smoothedFrameMs,
      cameraSamples: this.cameraFrame,
      lostEnergyFraction:
        this.cpuSpecTap.totalEmittedFlux > 0 ? this.cpuSpecTap.lostDepthFlux / this.cpuSpecTap.totalEmittedFlux : 0,
      overflowCount: 0,
      noiseEstimate: estDep > 16 ? Math.min(1, 25 / Math.sqrt(estDep)) : 1,
      deviceLost: this.contextLost,
    };
  }

  async readScreenData(slot: number, part: OpticalPart): Promise<ScreenBufferData | null> {
    if (this.contextLost || slot < 0 || slot > 1) return null;
    const gl = this.gl;
    const xyz = new Float32Array(SCREEN_W * SCREEN_H * 4);
    try {
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.atlasSpec.fbo);
      gl.readPixels(slot * 512, 0, SCREEN_W, SCREEN_H, gl.RGBA, gl.FLOAT, xyz);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    } catch {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return null;
    }
    const invN = 1.0 / Math.max(1, this.totalPhotonsSpec);
    for (let i = 0; i < xyz.length; i += 4) {
      xyz[i] *= invN;
      xyz[i + 1] *= invN;
      xyz[i + 2] *= invN;
    }
    const spectrum = new Float32Array(this.cpuSpecTap.screensSpec[slot]);
    const invTap = 1.0 / Math.max(1, this.cpuSpecTap.totalPhotons);
    for (let i = 0; i < spectrum.length; i++) spectrum[i] *= invTap;
    return {
      width: SCREEN_W,
      height: SCREEN_H,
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
    if (this.contextLost || !this.scene) {
      return {
        tested: false,
        backend: 'WebGL2',
        cpuUvU: expectedCpuU,
        gpuUvU: 0,
        errorMm: 0,
        note: 'Context unavailable.',
      };
    }
    const savedScene = this.scene;
    const savedSel = this.selectedId;
    const testScene: SceneState = {
      ...savedScene,
      parts,
      settings: { ...savedScene.settings, paused: false, splitRgb: false, photonsPerFrame: 32768 },
    };
    this.updateScene(testScene, null, true, true);
    this.stepFrame(16);
    this.stepFrame(16);
    const scr = parts.find((p) => p.kind === 'screen')!;
    const data = await this.readScreenData(0, scr);
    this.updateScene(savedScene, savedSel, true, true);
    if (!data) {
      return {
        tested: false,
        backend: 'WebGL2',
        cpuUvU: expectedCpuU,
        gpuUvU: 0,
        errorMm: 0,
        note: 'Readback failed.',
      };
    }
    let sumY = 0,
      sumUY = 0;
    for (let y = 0; y < data.height; y++) {
      for (let x = 0; x < data.width; x++) {
        const lum = data.xyz[(y * data.width + x) * 4 + 1];
        if (lum > 0) {
          sumY += lum;
          sumUY += ((x + 0.5) / data.width) * lum;
        }
      }
    }
    if (sumY <= 1e-12) {
      return {
        tested: true,
        backend: 'WebGL2',
        cpuUvU: expectedCpuU,
        gpuUvU: 0,
        errorMm: 999,
        note: 'No photons reached screen.',
      };
    }
    const gpuU = sumUY / sumY;
    return {
      tested: true,
      backend: 'WebGL2 · GLSL3',
      cpuUvU: expectedCpuU,
      gpuUvU: gpuU,
      errorMm: (gpuU - expectedCpuU) * scr.width,
      note: 'Measured 32,768 GLSL vertex-shader photons (532 nm N-SF11 prism) vs exact CPU ray centroid.',
    };
  }

  dispose(): void {
    const gl = this.gl;
    gl.deleteProgram(this.photonProg);
    gl.deleteProgram(this.cameraProg);
    gl.deleteProgram(this.displayProg);
    gl.deleteTexture(this.dataTex);
    gl.deleteTexture(this.atlasSpec.tex);
    gl.deleteFramebuffer(this.atlasSpec.fbo);
    gl.deleteTexture(this.atlasRgb.tex);
    gl.deleteFramebuffer(this.atlasRgb.fbo);
    gl.deleteTexture(this.camTarget.tex);
    gl.deleteFramebuffer(this.camTarget.fbo);
    if (this.captureTex) gl.deleteTexture(this.captureTex);
    if (this.captureFbo) gl.deleteFramebuffer(this.captureFbo);
    gl.deleteVertexArray(this.vao);
  }
}

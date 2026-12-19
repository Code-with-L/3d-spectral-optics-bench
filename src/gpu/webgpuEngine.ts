import {
  BENCH_H,
  BENCH_W,
  MAX_GLASSES,
  MAX_PARTS,
  SCREEN_H,
  SCREEN_W,
  SPEC_BINS,
  SPEC_H,
  SPEC_W,
  type RenderEngine,
} from './engineInterface';
import { packGlasses, packParts, packTables, writeUniformsBuffer, type PackedPartsResult } from './scenePack';
import commonWgsl from './shaders/common.wgsl?raw';
import opticsWgsl from './shaders/optics.wgsl?raw';
import intersectWgsl from './shaders/intersect.wgsl?raw';
import photonWgsl from './shaders/photon.wgsl?raw';
import resolveWgsl from './shaders/resolve.wgsl?raw';
import resolveSpecWgsl from './shaders/resolve_spec.wgsl?raw';
import cameraWgsl from './shaders/camera.wgsl?raw';
import displayWgsl from './shaders/display.wgsl?raw';
import type { EngineStats, OpticalPart, SceneState, ScreenBufferData } from '../physics/types';
import type { GpuParityResult } from '../physics/validation';

const SCREEN_PIXELS = SCREEN_W * SCREEN_H;
const BENCH_PIXELS = BENCH_W * BENCH_H;
const TOTAL_IRRAD_PIXELS = 2 * SCREEN_PIXELS + BENCH_PIXELS;
const SPEC_SLOT_LEN = SPEC_W * SPEC_H * SPEC_BINS;
const TOTAL_SPEC_BINS = 2 * SPEC_SLOT_LEN;
const MAX_DISPATCH_PHOTONS = 65536; // Guarantees zero u32 atomic overflow at FIXED_SCALE = 16384

async function compileChecked(device: GPUDevice, label: string, code: string): Promise<GPUShaderModule> {
  const mod = device.createShaderModule({ label, code });
  if (typeof mod.getCompilationInfo === 'function') {
    const info = await mod.getCompilationInfo();
    const errs = info.messages.filter((m) => m.type === 'error');
    if (errs.length > 0) {
      const detail = errs.map((e) => `[${label}:${e.lineNum}:${e.linePos}] ${e.message}`).join('\n');
      throw new Error(`WGSL compile error in ${label}:\n${detail}`);
    }
  }
  return mod;
}

export class WebGpuEngine implements RenderEngine {
  readonly backend = 'webgpu' as const;
  readonly backendNote: string;

  private canvas: HTMLCanvasElement;
  private device: GPUDevice;
  private ctx: GPUCanvasContext;
  private format: GPUTextureFormat;

  private uniformBuf: GPUBuffer;
  private uniformArrBuf = new ArrayBuffer(192);
  private uniformF32 = new Float32Array(this.uniformArrBuf);
  private uniformU32 = new Uint32Array(this.uniformArrBuf);
  private uniformBufRgb: GPUBuffer;
  private uniformRgbArrBuf = new ArrayBuffer(192);
  private uniformRgbF32 = new Float32Array(this.uniformRgbArrBuf);
  private uniformRgbU32 = new Uint32Array(this.uniformRgbArrBuf);

  private tablesBuf: GPUBuffer;
  private partsBuf: GPUBuffer;
  private glassesBuf: GPUBuffer;

  private irradSplatBuf: GPUBuffer;
  private irradAccumSpecBuf: GPUBuffer;
  private irradAccumRgbBuf: GPUBuffer;
  private specSplatBuf: GPUBuffer;
  private specAccumBuf: GPUBuffer;
  private statsAtomicBuf: GPUBuffer;
  private statsAccumBuf: GPUBuffer;
  private statsReadBuf: GPUBuffer;
  private screenReadBuf: GPUBuffer;
  private specReadBuf: GPUBuffer;
  private cameraAccumBuf: GPUBuffer;

  private photonPipeline: GPUComputePipeline;
  private resolveIrradPipeline: GPUComputePipeline;
  private resolveSpecPipeline: GPUComputePipeline;
  private cameraPipeline: GPUComputePipeline;
  private displayPipeline: GPURenderPipeline;

  private photonBG!: GPUBindGroup;
  private photonRgbBG!: GPUBindGroup;
  private resolveIrradBG!: GPUBindGroup;
  private resolveIrradRgbBG!: GPUBindGroup;
  private resolveSpecBG!: GPUBindGroup;
  private cameraBG!: GPUBindGroup;
  private displayBG!: GPUBindGroup;

  private canvasW = 640;
  private canvasH = 360;
  private scene: SceneState | null = null;
  private packed: PackedPartsResult | null = null;
  private selectedId: string | null = null;

  private photonBatch = 0;
  private cameraFrame = 0;
  private totalPhotonsSpec = 0;
  private totalPhotonsRgb = 0;
  private pendingClearPhotons = true;
  private deviceLost = false;
  private disposed = false;

  // Non-blocking async telemetry
  private statsMapping = false;
  private screenMapping = false;
  private lastStatsTime = performance.now();
  private lastStatsPhotons = 0;
  private lastStatsEvents = 0;
  private smoothedFrameMs = 16.6;
  private cachedStats: EngineStats;

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    ctx: GPUCanvasContext,
    format: GPUTextureFormat,
    adapterDesc: string,
    pipelines: {
      photon: GPUComputePipeline;
      resolveIrrad: GPUComputePipeline;
      resolveSpec: GPUComputePipeline;
      camera: GPUComputePipeline;
      display: GPURenderPipeline;
    },
  ) {
    this.canvas = canvas;
    this.device = device;
    this.ctx = ctx;
    this.format = format;
    this.backendNote = `Raw WebGPU compute/render (${adapterDesc})`;
    this.photonPipeline = pipelines.photon;
    this.resolveIrradPipeline = pipelines.resolveIrrad;
    this.resolveSpecPipeline = pipelines.resolveSpec;
    this.cameraPipeline = pipelines.camera;
    this.displayPipeline = pipelines.display;

    const BU = GPUBufferUsage;
    this.uniformBuf = device.createBuffer({ label: 'uniforms', size: 192, usage: BU.UNIFORM | BU.COPY_DST });
    this.uniformBufRgb = device.createBuffer({ label: 'uniformsRgb', size: 192, usage: BU.UNIFORM | BU.COPY_DST });

    const tablesData = packTables();
    this.tablesBuf = device.createBuffer({
      label: 'tables',
      size: tablesData.byteLength,
      usage: BU.UNIFORM | BU.COPY_DST,
    });
    device.queue.writeBuffer(this.tablesBuf, 0, tablesData.buffer, tablesData.byteOffset, tablesData.byteLength);

    this.partsBuf = device.createBuffer({
      label: 'parts',
      size: MAX_PARTS * 32 * 4,
      usage: BU.STORAGE | BU.COPY_DST,
    });

    const glassData = packGlasses();
    this.glassesBuf = device.createBuffer({
      label: 'glasses',
      size: MAX_GLASSES * 20 * 4,
      usage: BU.STORAGE | BU.COPY_DST,
    });
    device.queue.writeBuffer(this.glassesBuf, 0, glassData.buffer, glassData.byteOffset, glassData.byteLength);

    this.irradSplatBuf = device.createBuffer({
      label: 'irradSplat',
      size: TOTAL_IRRAD_PIXELS * 4 * 4,
      usage: BU.STORAGE | BU.COPY_DST,
    });
    this.irradAccumSpecBuf = device.createBuffer({
      label: 'irradAccumSpec',
      size: TOTAL_IRRAD_PIXELS * 4 * 4,
      usage: BU.STORAGE | BU.COPY_DST | BU.COPY_SRC,
    });
    this.irradAccumRgbBuf = device.createBuffer({
      label: 'irradAccumRgb',
      size: TOTAL_IRRAD_PIXELS * 4 * 4,
      usage: BU.STORAGE | BU.COPY_DST,
    });
    this.specSplatBuf = device.createBuffer({
      label: 'specSplat',
      size: TOTAL_SPEC_BINS * 4,
      usage: BU.STORAGE | BU.COPY_DST,
    });
    this.specAccumBuf = device.createBuffer({
      label: 'specAccum',
      size: TOTAL_SPEC_BINS * 4,
      usage: BU.STORAGE | BU.COPY_DST | BU.COPY_SRC,
    });
    this.statsAtomicBuf = device.createBuffer({
      label: 'statsAtomic',
      size: 32,
      usage: BU.STORAGE | BU.COPY_DST,
    });
    this.statsAccumBuf = device.createBuffer({
      label: 'statsAccum',
      size: 32,
      usage: BU.STORAGE | BU.COPY_DST | BU.COPY_SRC,
    });
    this.statsReadBuf = device.createBuffer({
      label: 'statsRead',
      size: 32,
      usage: BU.MAP_READ | BU.COPY_DST,
    });
    this.screenReadBuf = device.createBuffer({
      label: 'screenRead',
      size: SCREEN_PIXELS * 4 * 4,
      usage: BU.MAP_READ | BU.COPY_DST,
    });
    this.specReadBuf = device.createBuffer({
      label: 'specRead',
      size: SPEC_SLOT_LEN * 4,
      usage: BU.MAP_READ | BU.COPY_DST,
    });

    this.cameraAccumBuf = device.createBuffer({
      label: 'cameraAccum',
      size: Math.max(64, this.canvasW * this.canvasH * 16),
      usage: BU.STORAGE | BU.COPY_DST,
    });

    this.cachedStats = {
      backend: 'webgpu',
      backendNote: this.backendNote,
      photonsTraced: 0,
      photonsPerSec: 0,
      eventsPerSec: 0,
      depositedPhotons: 0,
      frameTimeMs: 0,
      cameraSamples: 0,
      lostEnergyFraction: 0,
      overflowCount: 0,
      noiseEstimate: 1,
      deviceLost: false,
    };

    this.rebuildStaticBindGroups();
    this.rebuildCameraBindGroups();

    void device.lost.then((info) => {
      if (this.disposed) return;
      this.deviceLost = true;
      this.cachedStats.deviceLost = true;
      console.error('WebGPU device lost:', info.reason, info.message);
    });
  }

  static async create(canvas: HTMLCanvasElement): Promise<WebGpuEngine> {
    if (typeof navigator === 'undefined' || !('gpu' in navigator) || !navigator.gpu) {
      throw new Error('navigator.gpu is not available in this browser');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('No WebGPU adapter found');
    }
    const device = await adapter.requestDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 134217728),
        maxBufferSize: Math.min(adapter.limits.maxBufferSize, 268435456),
      },
    });
    const ctx = canvas.getContext('webgpu');
    if (!ctx) {
      device.destroy();
      throw new Error('Could not acquire WebGPU canvas context');
    }
    const format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format, alphaMode: 'opaque' });

    const info = (adapter as unknown as { info?: { vendor?: string; architecture?: string; description?: string } })
      .info;
    const adapterDesc = info?.description || info?.architecture || info?.vendor || 'GPU Adapter';

    const shared = `${commonWgsl}\n${opticsWgsl}\n${intersectWgsl}\n`;
    const [photonMod, resolveMod, resolveSpecMod, cameraMod, displayMod] = await Promise.all([
      compileChecked(device, 'photon', shared + photonWgsl),
      compileChecked(device, 'resolveIrrad', `${commonWgsl}\n${resolveWgsl}`),
      compileChecked(device, 'resolveSpec', `${commonWgsl}\n${resolveSpecWgsl}`),
      compileChecked(device, 'camera', shared + cameraWgsl),
      compileChecked(device, 'display', `${commonWgsl}\n${displayWgsl}`),
    ]);

    const pipelines = {
      photon: device.createComputePipeline({
        label: 'photonPipeline',
        layout: 'auto',
        compute: { module: photonMod, entryPoint: 'main' },
      }),
      resolveIrrad: device.createComputePipeline({
        label: 'resolveIrradPipeline',
        layout: 'auto',
        compute: { module: resolveMod, entryPoint: 'resolveIrrad' },
      }),
      resolveSpec: device.createComputePipeline({
        label: 'resolveSpecPipeline',
        layout: 'auto',
        compute: { module: resolveSpecMod, entryPoint: 'resolveSpec' },
      }),
      camera: device.createComputePipeline({
        label: 'cameraPipeline',
        layout: 'auto',
        compute: { module: cameraMod, entryPoint: 'main' },
      }),
      display: device.createRenderPipeline({
        label: 'displayPipeline',
        layout: 'auto',
        vertex: { module: displayMod, entryPoint: 'vsMain' },
        fragment: { module: displayMod, entryPoint: 'fsMain', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      }),
    };

    return new WebGpuEngine(canvas, device, ctx, format, adapterDesc, pipelines);
  }

  private rebuildStaticBindGroups(): void {
    const d = this.device;
    const makePhoton = (uBuf: GPUBuffer) =>
      d.createBindGroup({
        layout: this.photonPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: this.tablesBuf } },
          { binding: 2, resource: { buffer: this.partsBuf } },
          { binding: 3, resource: { buffer: this.glassesBuf } },
          { binding: 4, resource: { buffer: this.irradSplatBuf } },
          { binding: 5, resource: { buffer: this.specSplatBuf } },
          { binding: 6, resource: { buffer: this.statsAtomicBuf } },
        ],
      });
    this.photonBG = makePhoton(this.uniformBuf);
    this.photonRgbBG = makePhoton(this.uniformBufRgb);

    const makeResolve = (uBuf: GPUBuffer) =>
      d.createBindGroup({
        layout: this.resolveIrradPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: { buffer: this.irradSplatBuf } },
          { binding: 2, resource: { buffer: this.irradAccumSpecBuf } },
          { binding: 3, resource: { buffer: this.irradAccumRgbBuf } },
          { binding: 4, resource: { buffer: this.statsAtomicBuf } },
          { binding: 5, resource: { buffer: this.statsAccumBuf } },
        ],
      });
    this.resolveIrradBG = makeResolve(this.uniformBuf);
    this.resolveIrradRgbBG = makeResolve(this.uniformBufRgb);

    this.resolveSpecBG = d.createBindGroup({
      layout: this.resolveSpecPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.specSplatBuf } },
        { binding: 2, resource: { buffer: this.specAccumBuf } },
      ],
    });
  }

  private rebuildCameraBindGroups(): void {
    const d = this.device;
    this.cameraBG = d.createBindGroup({
      layout: this.cameraPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.tablesBuf } },
        { binding: 2, resource: { buffer: this.partsBuf } },
        { binding: 3, resource: { buffer: this.glassesBuf } },
        { binding: 4, resource: { buffer: this.irradAccumSpecBuf } },
        { binding: 5, resource: { buffer: this.irradAccumRgbBuf } },
        { binding: 6, resource: { buffer: this.cameraAccumBuf } },
      ],
    });
    this.displayBG = d.createBindGroup({
      layout: this.displayPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: { buffer: this.cameraAccumBuf } },
      ],
    });
  }

  resize(width: number, height: number): void {
    const w = Math.max(64, Math.min(2048, Math.floor(width)));
    const h = Math.max(64, Math.min(2048, Math.floor(height)));
    if (w === this.canvasW && h === this.canvasH) return;
    this.canvasW = w;
    this.canvasH = h;
    this.canvas.width = w;
    this.canvas.height = h;
    this.ctx.configure({ device: this.device, format: this.format, alphaMode: 'opaque' });
    this.cameraAccumBuf.destroy();
    this.cameraAccumBuf = this.device.createBuffer({
      label: 'cameraAccum',
      size: w * h * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.cameraFrame = 0;
    this.rebuildCameraBindGroups();
  }

  updateScene(scene: SceneState, selectedPartId: string | null, resetPhotons: boolean, resetCamera: boolean): void {
    this.scene = scene;
    this.selectedId = selectedPartId;
    this.packed = packParts(scene.parts, selectedPartId);
    const pb = this.packed.buffer;
    this.device.queue.writeBuffer(this.partsBuf, 0, pb.buffer, pb.byteOffset, pb.byteLength);

    if (resetPhotons) {
      this.pendingClearPhotons = true;
      this.photonBatch = 0;
      this.totalPhotonsSpec = 0;
      this.totalPhotonsRgb = 0;
      this.lastStatsPhotons = 0;
      this.lastStatsEvents = 0;
      this.lastStatsTime = performance.now();
      this.cachedStats.photonsTraced = 0;
      this.cachedStats.depositedPhotons = 0;
      this.cachedStats.lostEnergyFraction = 0;
      this.cachedStats.overflowCount = 0;
      this.cachedStats.noiseEstimate = 1;
    }
    if (resetCamera || resetPhotons) {
      this.cameraFrame = 0;
    }
  }

  stepFrame(dtMs: number): void {
    if (this.disposed || this.deviceLost || !this.scene || !this.packed) return;
    this.smoothedFrameMs = this.smoothedFrameMs * 0.88 + dtMs * 0.12;
    this.cachedStats.frameTimeMs = this.smoothedFrameMs;

    const scene = this.scene;
    const packed = this.packed;
    let enc = this.device.createCommandEncoder({ label: 'frameEncoder' });

    if (this.pendingClearPhotons) {
      enc.clearBuffer(this.irradSplatBuf);
      enc.clearBuffer(this.irradAccumSpecBuf);
      enc.clearBuffer(this.irradAccumRgbBuf);
      enc.clearBuffer(this.specSplatBuf);
      enc.clearBuffer(this.specAccumBuf);
      enc.clearBuffer(this.statsAtomicBuf);
      enc.clearBuffer(this.statsAccumBuf);
      this.pendingClearPhotons = false;
    }

    const paused = scene.settings.paused;
    const budget = Math.max(4096, Math.min(262144, scene.settings.photonsPerFrame));
    const chunk = Math.min(MAX_DISPATCH_PHOTONS, budget);

    if (!paused && packed.sourceCount > 0 && packed.totalPower > 0) {
      // Flush pending clears first so every photon chunk starts on clean buffers
      this.device.queue.submit([enc.finish()]);
      const chunks = Math.max(1, Math.min(4, Math.ceil(budget / MAX_DISPATCH_PHOTONS)));
      const perChunk = Math.min(MAX_DISPATCH_PHOTONS, Math.ceil(budget / chunks));
      for (let c = 0; c < chunks; c++) {
        this.totalPhotonsSpec += perChunk;
        writeUniformsBuffer(
          this.uniformF32,
          this.uniformU32,
          scene,
          packed,
          this.canvasW,
          this.canvasH,
          this.photonBatch,
          this.cameraFrame,
          perChunk,
          this.totalPhotonsSpec,
          this.totalPhotonsRgb,
          false,
        );
        this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformArrBuf);

        const subEnc = this.device.createCommandEncoder({ label: `chunkEnc${c}` });
        const pPass = subEnc.beginComputePass({ label: 'photonPassSpec' });
        pPass.setPipeline(this.photonPipeline);
        pPass.setBindGroup(0, this.photonBG);
        pPass.dispatchWorkgroups(Math.ceil(perChunk / 128));
        pPass.end();

        const rPass = subEnc.beginComputePass({ label: 'resolveIrradSpec' });
        rPass.setPipeline(this.resolveIrradPipeline);
        rPass.setBindGroup(0, this.resolveIrradBG);
        rPass.dispatchWorkgroups(Math.ceil(TOTAL_IRRAD_PIXELS / 256));
        rPass.end();

        if (c === chunks - 1) {
          const rsPass = subEnc.beginComputePass({ label: 'resolveSpec' });
          rsPass.setPipeline(this.resolveSpecPipeline);
          rsPass.setBindGroup(0, this.resolveSpecBG);
          rsPass.dispatchWorkgroups(Math.ceil(TOTAL_SPEC_BINS / 256));
          rsPass.end();
        }
        this.device.queue.submit([subEnc.finish()]);
        this.photonBatch++;
      }
      enc = this.device.createCommandEncoder({ label: 'postPhotonEncoder' });

      // Parallel RGB-approximation dispatch whenever Split View is enabled
      if (scene.settings.splitRgb) {
        const rgbChunk = Math.min(32768, chunk);
        this.totalPhotonsRgb += rgbChunk;
        writeUniformsBuffer(
          this.uniformRgbF32,
          this.uniformRgbU32,
          scene,
          packed,
          this.canvasW,
          this.canvasH,
          this.photonBatch,
          this.cameraFrame,
          rgbChunk,
          this.totalPhotonsSpec,
          this.totalPhotonsRgb,
          true,
        );
        this.device.queue.writeBuffer(this.uniformBufRgb, 0, this.uniformRgbArrBuf);

        const prPass = enc.beginComputePass({ label: 'photonPassRgb' });
        prPass.setPipeline(this.photonPipeline);
        prPass.setBindGroup(0, this.photonRgbBG);
        prPass.dispatchWorkgroups(Math.ceil(rgbChunk / 128));
        prPass.end();

        const rrPass = enc.beginComputePass({ label: 'resolveIrradRgb' });
        rrPass.setPipeline(this.resolveIrradPipeline);
        rrPass.setBindGroup(0, this.resolveIrradRgbBG);
        rrPass.dispatchWorkgroups(Math.ceil(TOTAL_IRRAD_PIXELS / 256));
        rrPass.end();
      }
    }

    // Write final uniforms for camera & display pass
    writeUniformsBuffer(
      this.uniformF32,
      this.uniformU32,
      scene,
      packed,
      this.canvasW,
      this.canvasH,
      this.photonBatch,
      this.cameraFrame,
      chunk,
      Math.max(1, this.totalPhotonsSpec),
      Math.max(1, this.totalPhotonsRgb),
      false,
    );
    this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformArrBuf);

    // Progressive 3D camera path tracer pass
    if (!paused || this.cameraFrame === 0) {
      const cPass = enc.beginComputePass({ label: 'cameraPass' });
      cPass.setPipeline(this.cameraPipeline);
      cPass.setBindGroup(0, this.cameraBG);
      cPass.dispatchWorkgroups(Math.ceil(this.canvasW / 8), Math.ceil(this.canvasH / 8));
      cPass.end();
      this.cameraFrame++;
    }

    // Display pass
    const view = this.ctx.getCurrentTexture().createView();
    const dPass = enc.beginRenderPass({
      label: 'displayPass',
      colorAttachments: [
        { view, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.027, g: 0.035, b: 0.051, a: 1 } },
      ],
    });
    dPass.setPipeline(this.displayPipeline);
    dPass.setBindGroup(0, this.displayBG);
    dPass.draw(3);
    dPass.end();

    // Throttled non-blocking stats readback (~180 ms)
    const now = performance.now();
    const shouldReadStats = !this.statsMapping && now - this.lastStatsTime >= 180;
    if (shouldReadStats) {
      enc.copyBufferToBuffer(this.statsAccumBuf, 0, this.statsReadBuf, 0, 32);
    }

    this.device.queue.submit([enc.finish()]);
    this.cachedStats.cameraSamples = this.cameraFrame;

    if (shouldReadStats) {
      this.statsMapping = true;
      const dtSec = Math.max(0.05, (now - this.lastStatsTime) / 1000);
      this.lastStatsTime = now;
      void this.statsReadBuf
        .mapAsync(GPUMapMode.READ)
        .then(() => {
          if (this.disposed) return;
          const arr = new Float32Array(this.statsReadBuf.getMappedRange().slice(0));
          this.statsReadBuf.unmap();
          this.statsMapping = false;

          const photons = arr[0];
          const events = arr[1];
          const deposited = arr[2];
          const emittedFlux = arr[3];
          const lostFlux = arr[4];
          const overflow = arr[5];

          const dPhot = Math.max(0, photons - this.lastStatsPhotons);
          const dEv = Math.max(0, events - this.lastStatsEvents);
          this.lastStatsPhotons = photons;
          this.lastStatsEvents = events;

          this.cachedStats.photonsTraced = photons;
          this.cachedStats.depositedPhotons = deposited;
          this.cachedStats.photonsPerSec = dPhot / dtSec;
          this.cachedStats.eventsPerSec = dEv / dtSec;
          this.cachedStats.lostEnergyFraction = emittedFlux > 0 ? lostFlux / emittedFlux : 0;
          this.cachedStats.overflowCount = overflow;
          // Poisson relative noise estimate across illuminated fraction of screen
          this.cachedStats.noiseEstimate = deposited > 16 ? Math.min(1, 25 / Math.sqrt(deposited)) : 1;
        })
        .catch(() => {
          this.statsMapping = false;
        });
    }
  }

  getStats(): EngineStats {
    return { ...this.cachedStats };
  }

  async captureFrame(): Promise<Blob | null> {
    if (this.disposed || this.deviceLost) return null;
    const device = this.device;
    const w = this.canvasW;
    const h = this.canvasH;
    try {
      // Render the display pass into an offscreen COPY_SRC texture: the canvas
      // context has no COPY_SRC usage, so it cannot be the copy source itself.
      const tex = device.createTexture({
        label: 'captureTarget',
        size: [w, h],
        format: this.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      const alignedRow = Math.ceil((w * 4) / 256) * 256; // copyTextureToBuffer needs 256-byte rows
      const readBuf = device.createBuffer({
        label: 'captureReadback',
        size: alignedRow * h,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });

      const enc = device.createCommandEncoder({ label: 'capture' });
      const pass = enc.beginRenderPass({
        label: 'captureDisplayPass',
        colorAttachments: [
          {
            view: tex.createView(),
            loadOp: 'clear',
            storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      pass.setPipeline(this.displayPipeline);
      pass.setBindGroup(0, this.displayBG);
      pass.draw(3);
      pass.end();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: readBuf, bytesPerRow: alignedRow, rowsPerImage: h }, [w, h]);
      device.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(readBuf.getMappedRange());

      const c2 = document.createElement('canvas');
      c2.width = w;
      c2.height = h;
      const ctx2d = c2.getContext('2d');
      if (!ctx2d) return null;
      const img = ctx2d.createImageData(w, h);
      const bgra = this.format.startsWith('bgra');
      for (let y = 0; y < h; y++) {
        const row = y * alignedRow;
        for (let x = 0; x < w; x++) {
          const s = row + x * 4;
          const d = (y * w + x) * 4;
          img.data[d] = src[bgra ? s + 2 : s];
          img.data[d + 1] = src[s + 1];
          img.data[d + 2] = src[bgra ? s : s + 2];
          img.data[d + 3] = src[s + 3];
        }
      }
      ctx2d.putImageData(img, 0, 0);

      readBuf.unmap();
      readBuf.destroy();
      tex.destroy();
      return new Promise((resolve) => c2.toBlob((b) => resolve(b), 'image/png'));
    } catch (err) {
      console.warn('[capture] WebGPU readback failed', err);
      return null;
    }
  }

  async readScreenData(slot: number, part: OpticalPart): Promise<ScreenBufferData | null> {
    if (this.disposed || this.deviceLost || this.screenMapping || slot < 0 || slot > 1) return null;
    this.screenMapping = true;
    try {
      const enc = this.device.createCommandEncoder({ label: 'screenReadback' });
      const byteOffIrr = slot * SCREEN_PIXELS * 16;
      const byteOffSpec = slot * SPEC_SLOT_LEN * 4;
      enc.copyBufferToBuffer(this.irradAccumSpecBuf, byteOffIrr, this.screenReadBuf, 0, SCREEN_PIXELS * 16);
      enc.copyBufferToBuffer(this.specAccumBuf, byteOffSpec, this.specReadBuf, 0, SPEC_SLOT_LEN * 4);
      this.device.queue.submit([enc.finish()]);

      await Promise.all([this.screenReadBuf.mapAsync(GPUMapMode.READ), this.specReadBuf.mapAsync(GPUMapMode.READ)]);
      const xyz = new Float32Array(this.screenReadBuf.getMappedRange().slice(0));
      const spectrum = new Float32Array(this.specReadBuf.getMappedRange().slice(0));
      this.screenReadBuf.unmap();
      this.specReadBuf.unmap();

      const invN = 1.0 / Math.max(1, this.totalPhotonsSpec);
      for (let i = 0; i < xyz.length; i += 4) {
        xyz[i] *= invN;
        xyz[i + 1] *= invN;
        xyz[i + 2] *= invN;
      }
      for (let i = 0; i < spectrum.length; i++) spectrum[i] *= invN;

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
    } catch {
      try {
        this.screenReadBuf.unmap();
      } catch {
        /* ignore */
      }
      try {
        this.specReadBuf.unmap();
      } catch {
        /* ignore */
      }
      return null;
    } finally {
      this.screenMapping = false;
    }
  }

  async runParityCheck(parts: OpticalPart[], expectedCpuU: number): Promise<GpuParityResult> {
    if (this.disposed || this.deviceLost || !this.scene) {
      return {
        tested: false,
        backend: 'WebGPU',
        cpuUvU: expectedCpuU,
        gpuUvU: 0,
        errorMm: 0,
        note: 'Device unavailable.',
      };
    }
    const savedScene = this.scene;
    const savedSel = this.selectedId;
    const testPacked = packParts(parts, null);
    const pb = testPacked.buffer;
    this.device.queue.writeBuffer(this.partsBuf, 0, pb.buffer, pb.byteOffset, pb.byteLength);

    const nPhotons = 32768;
    const enc = this.device.createCommandEncoder({ label: 'parityEnc' });
    enc.clearBuffer(this.irradSplatBuf);
    enc.clearBuffer(this.irradAccumSpecBuf);
    enc.clearBuffer(this.specSplatBuf);
    enc.clearBuffer(this.statsAtomicBuf);
    writeUniformsBuffer(
      this.uniformF32,
      this.uniformU32,
      savedScene,
      testPacked,
      this.canvasW,
      this.canvasH,
      777,
      0,
      nPhotons,
      nPhotons,
      1,
      false,
    );
    this.device.queue.writeBuffer(this.uniformBuf, 0, this.uniformArrBuf);

    const pPass = enc.beginComputePass();
    pPass.setPipeline(this.photonPipeline);
    pPass.setBindGroup(0, this.photonBG);
    pPass.dispatchWorkgroups(Math.ceil(nPhotons / 128));
    pPass.end();

    const rPass = enc.beginComputePass();
    rPass.setPipeline(this.resolveIrradPipeline);
    rPass.setBindGroup(0, this.resolveIrradBG);
    rPass.dispatchWorkgroups(Math.ceil(TOTAL_IRRAD_PIXELS / 256));
    rPass.end();
    this.device.queue.submit([enc.finish()]);
    await this.device.queue.onSubmittedWorkDone();

    const scr = parts.find((p) => p.kind === 'screen')!;
    const data = await this.readScreenData(0, scr);

    // Restore user scene & reset accumulation cleanly
    this.updateScene(savedScene, savedSel, true, true);

    if (!data) {
      return {
        tested: false,
        backend: 'WebGPU',
        cpuUvU: expectedCpuU,
        gpuUvU: 0,
        errorMm: 0,
        note: 'Readback busy; retry.',
      };
    }
    let sumY = 0;
    let sumUY = 0;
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
        backend: 'WebGPU',
        cpuUvU: expectedCpuU,
        gpuUvU: 0,
        errorMm: 999,
        note: 'No photons reached screen on GPU.',
      };
    }
    const gpuU = sumUY / sumY;
    const errorMm = (gpuU - expectedCpuU) * scr.width;
    return {
      tested: true,
      backend: 'WebGPU · WGSL',
      cpuUvU: expectedCpuU,
      gpuUvU: gpuU,
      errorMm,
      note: `Measured ${nPhotons.toLocaleString()} WGSL photons (532 nm N-SF11 prism) vs exact CPU ray centroid.`,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    const bufs = [
      this.uniformBuf,
      this.uniformBufRgb,
      this.tablesBuf,
      this.partsBuf,
      this.glassesBuf,
      this.irradSplatBuf,
      this.irradAccumSpecBuf,
      this.irradAccumRgbBuf,
      this.specSplatBuf,
      this.specAccumBuf,
      this.statsAtomicBuf,
      this.statsAccumBuf,
      this.statsReadBuf,
      this.screenReadBuf,
      this.specReadBuf,
      this.cameraAccumBuf,
    ];
    for (const b of bufs) {
      try {
        b.destroy();
      } catch {
        /* ignore */
      }
    }
    try {
      this.device.destroy();
    } catch {
      /* ignore */
    }
  }
}

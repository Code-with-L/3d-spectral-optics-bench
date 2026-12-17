import type { BackendKind, EngineStats, OpticalPart, SceneState, ScreenBufferData } from '../physics/types';
import type { GpuParityResult } from '../physics/validation';

export const MAX_PARTS = 24;
export const MAX_GLASSES = 8;
export const SCREEN_W = 512;
export const SCREEN_H = 256;
export const SPEC_W = 128;
export const SPEC_H = 32;
export const SPEC_BINS = 64;
export const BENCH_W = 512;
export const BENCH_H = 320;

export interface RenderEngine {
  readonly backend: BackendKind;
  readonly backendNote: string;

  resize(width: number, height: number): void;
  /** Upload updated optical parts/settings. resetPhotons = true on any optical edit; false on pure camera orbit. */
  updateScene(scene: SceneState, selectedPartId: string | null, resetPhotons: boolean, resetCamera: boolean): void;
  /** Execute one progressive frame (photon dispatch + resolve + camera pass + display). */
  stepFrame(dtMs: number): void;
  /** Return latest non-blocking engine telemetry snapshot. */
  getStats(): EngineStats;
  /** Request an async snapshot of the given measurement screen slot (0 or 1) for the Screen Inspector. */
  readScreenData(slot: number, part: OpticalPart): Promise<ScreenBufferData | null>;
  /** Capture the currently rendered viewport as a PNG blob. Resolves null when the backend can't read back. */
  captureFrame(): Promise<Blob | null>;
  /** Run an actual GPU/backend vs CPU prism centroid parity check without corrupting the user's current scene. */
  runParityCheck(parts: OpticalPart[], expectedCpuU: number): Promise<GpuParityResult>;
  dispose(): void;
}

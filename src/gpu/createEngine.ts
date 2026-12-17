import type { BackendPreference } from '../physics/types';
import { CpuEngine } from './cpuEngine';
import type { RenderEngine } from './engineInterface';
import { WebGl2Engine } from './webgl2Engine';
import { WebGpuEngine } from './webgpuEngine';

export interface EngineCreationResult {
  engine: RenderEngine;
  webgpuError?: string;
}

/**
 * Create a render engine on a fresh canvas.
 * Note: browsers lock a single <canvas> element to whichever context type ('webgpu', 'webgl2', '2d')
 * was requested first, so callers should supply a fresh canvas clone when switching context types.
 */
export async function createRenderEngine(
  makeCanvas: () => HTMLCanvasElement,
  pref: BackendPreference,
): Promise<EngineCreationResult> {
  let webgpuError: string | undefined;

  if (pref === 'auto' || pref === 'webgpu') {
    try {
      const engine = await WebGpuEngine.create(makeCanvas());
      return { engine };
    } catch (err) {
      webgpuError = err instanceof Error ? err.message : String(err);
      if (pref === 'webgpu') {
        // Fall through to WebGL2/CPU only in auto; if explicitly requested, still return cleanly with reason via caller
        console.warn('WebGPU unavailable:', webgpuError);
      }
    }
  }

  if (pref === 'auto' || pref === 'webgl2' || pref === 'webgpu') {
    try {
      const reason = webgpuError ? `WebGPU unavailable: ${webgpuError}` : 'Selected WebGL2 fallback';
      const engine = WebGl2Engine.create(makeCanvas(), reason);
      return { engine, webgpuError };
    } catch (err) {
      const glErr = err instanceof Error ? err.message : String(err);
      console.warn('WebGL2 fallback unavailable:', glErr);
      webgpuError = webgpuError ? `${webgpuError}; WebGL2: ${glErr}` : glErr;
    }
  }

  const reason = webgpuError ? `No GPU backend (${webgpuError})` : 'Selected CPU reference tracer';
  return { engine: new CpuEngine(makeCanvas(), reason), webgpuError };
}

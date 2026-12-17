import React from 'react';
import { Eye, EyeOff, RotateCcw, Trash2 } from 'lucide-react';
import { PRESETS } from '../physics/presets';
import type {
  BackendPreference,
  EngineStats,
  GamutMapMode,
  OpticalPart,
  RenderSettings,
  ToneMapMode,
} from '../physics/types';

interface ScenePanelProps {
  presetId: string;
  parts: OpticalPart[];
  selectedPartId: string | null;
  settings: RenderSettings;
  stats: EngineStats;
  onSelectPart: (id: string) => void;
  onTogglePart: (id: string) => void;
  onDeletePart: (id: string) => void;
  onUpdateSettings: (patch: Partial<RenderSettings>, resetPhotons?: boolean, resetCamera?: boolean) => void;
  onResetCamera: () => void;
  onResetPreset: () => void;
  onExportScene: () => void;
  onImportScene: (file: File) => void;
  importError: string | null;
}

export const ScenePanel: React.FC<ScenePanelProps> = ({
  presetId,
  parts,
  selectedPartId,
  settings,
  stats,
  onSelectPart,
  onTogglePart,
  onDeletePart,
  onUpdateSettings,
  onResetCamera,
  onResetPreset,
  onExportScene,
  onImportScene,
  importError,
}) => {
  const preset = PRESETS.find((p) => p.id === presetId);
  const sorted = [...parts].sort((a, b) => a.x - b.x);

  return (
    <div className="p-3 space-y-4">
      {preset && (
        <div className="rounded-lg bg-slate-950/60 border border-slate-800/80 p-2 text-[10.5px] text-slate-400 leading-snug">
          <div className="text-slate-200 font-medium mb-0.5">{preset.name}</div>
          {preset.shortDesc}
        </div>
      )}

      {/* Scene file import / export */}
      <section className="space-y-1.5">
        <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Scene File</h3>
        <div className="flex gap-1.5">
          <button
            onClick={onExportScene}
            className="flex-1 h-7 rounded-md bg-slate-900/80 border border-slate-700/60 text-[11px] text-slate-200 hover:border-sky-400/60 hover:text-sky-200 cursor-pointer"
          >
            Export JSON
          </button>
          <label className="flex-1 h-7 rounded-md bg-slate-900/80 border border-slate-700/60 text-[11px] text-slate-200 hover:border-sky-400/60 hover:text-sky-200 cursor-pointer flex items-center justify-center">
            Import JSON
            <input
              type="file"
              accept="application/json,.json"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onImportScene(f);
                e.target.value = '';
              }}
            />
          </label>
        </div>
        {importError && <p className="text-[10px] text-rose-300">{importError}</p>}
      </section>

      {/* Parts ordered along rail */}
      <section className="space-y-1.5">
        <div className="flex items-center justify-between">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Bench Elements ({parts.length}/24)
          </h3>
          <button
            onClick={onResetPreset}
            className="text-[10px] text-slate-400 hover:text-sky-300 flex items-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-2.5 h-2.5" />
            Reset
          </button>
        </div>
        <div className="rounded-lg border border-slate-800/80 divide-y divide-slate-800/60 overflow-hidden bg-slate-950/45 max-h-48 overflow-y-auto">
          {sorted.map((p) => {
            const isSel = p.id === selectedPartId;
            return (
              <div
                key={p.id}
                onClick={() => onSelectPart(p.id)}
                className={`flex items-center justify-between gap-1.5 px-2 py-1.5 text-[11px] cursor-pointer transition-colors ${
                  isSel ? 'bg-sky-500/18 text-sky-100' : 'text-slate-300 hover:bg-slate-900/80'
                } ${!p.enabled ? 'opacity-45' : ''}`}
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium">{p.name}</div>
                  <div className="text-[9.5px] font-mono-num text-slate-500">
                    x {p.x.toFixed(1)} mm{Math.abs(p.z) > 0.1 ? ` · z ${p.z.toFixed(0)}` : ''}
                  </div>
                </div>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onTogglePart(p.id);
                  }}
                  className="p-1 text-slate-400 hover:text-white cursor-pointer"
                  title={p.enabled ? 'Hide' : 'Show'}
                >
                  {p.enabled ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
                </button>
                <button
                  onClick={(e) => {
                    e.stopPropagation();
                    onDeletePart(p.id);
                  }}
                  className="p-1 text-slate-500 hover:text-rose-400 cursor-pointer"
                  title="Delete"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* Exposure & Display */}
      <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
        <div className="flex items-center justify-between">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Display &amp; Colour</h3>
          <button onClick={onResetCamera} className="text-[10px] text-sky-400 hover:text-sky-300 cursor-pointer">
            Reset Camera (R)
          </button>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-[11px]">
            <span className="text-slate-400">Exposure</span>
            <span className="font-mono-num text-slate-200">
              {settings.exposureEV >= 0 ? `+${settings.exposureEV.toFixed(2)}` : settings.exposureEV.toFixed(2)} EV
            </span>
          </div>
          <input
            type="range"
            aria-label="Exposure (EV)"
            className="lab-slider"
            min={-5}
            max={6}
            step={0.1}
            value={settings.exposureEV}
            onChange={(e) => onUpdateSettings({ exposureEV: parseFloat(e.target.value) }, false, false)}
          />
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-[11px]">
            <span className="text-slate-400">Darkroom Room Light</span>
            <span className="font-mono-num text-slate-200">{Math.round(settings.ambientLevel * 100)}%</span>
          </div>
          <input
            type="range"
            aria-label="Darkroom room light"
            className="lab-slider"
            min={0}
            max={0.65}
            step={0.01}
            value={settings.ambientLevel}
            onChange={(e) => onUpdateSettings({ ambientLevel: parseFloat(e.target.value) }, false, true)}
          />
          <p className="text-[9px] text-slate-500">0% = pitch black (optical bench light sources only).</p>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-[11px]">
            <span className="text-slate-400">Overlay Rays / λ</span>
            <span className="font-mono-num text-slate-200">{settings.rayDensity}</span>
          </div>
          <input
            type="range"
            aria-label="Overlay rays per wavelength"
            className="lab-slider"
            min={1}
            max={7}
            step={2}
            value={settings.rayDensity}
            onChange={(e) => onUpdateSettings({ rayDensity: parseInt(e.target.value, 10) }, false, false)}
          />
        </div>

        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-400">Out-of-Gamut Map</span>
          <select
            aria-label="Out-of-gamut mapping"
            value={settings.gamutMap}
            onChange={(e) => onUpdateSettings({ gamutMap: e.target.value as GamutMapMode }, false, false)}
            className="h-6 px-1.5 rounded bg-slate-950 border border-slate-700/60 text-[10.5px] text-slate-200"
          >
            <option value="desaturate">Preserve Y (Desat.)</option>
            <option value="clamp">Linear Clamp</option>
          </select>
        </div>

        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-400">Tone Mapping</span>
          <select
            aria-label="Tone mapping"
            value={settings.toneMap}
            onChange={(e) => onUpdateSettings({ toneMap: e.target.value as ToneMapMode }, false, false)}
            className="h-6 px-1.5 rounded bg-slate-950 border border-slate-700/60 text-[10.5px] text-slate-200"
          >
            <option value="reinhard">Soft Reinhard</option>
            <option value="linear">Strict Linear</option>
          </select>
        </div>

        <label className="flex items-center justify-between text-[11px] text-slate-300 cursor-pointer">
          <span>Screen 10 mm metric grid</span>
          <input
            type="checkbox"
            checked={settings.screenGrid}
            onChange={(e) => onUpdateSettings({ screenGrid: e.target.checked }, false, true)}
            className="accent-sky-400"
          />
        </label>
      </section>

      {/* Integrator & Backend */}
      <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
        <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Photon Integrator</h3>

        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-400">Photons / frame</span>
          <select
            aria-label="Photons per frame"
            value={settings.photonsPerFrame}
            onChange={(e) => onUpdateSettings({ photonsPerFrame: parseInt(e.target.value, 10) }, false, false)}
            className="h-6 px-1.5 rounded bg-slate-950 border border-slate-700/60 text-[10.5px] font-mono-num text-slate-200"
          >
            {[16384, 32768, 65536, 131072, 262144].map((n) => (
              <option key={n} value={n}>
                {n.toLocaleString()}
              </option>
            ))}
          </select>
        </div>

        <div className="space-y-1">
          <div className="flex justify-between text-[11px]">
            <span className="text-slate-400">Max Bounce Depth</span>
            <span className="font-mono-num text-slate-200">{settings.maxDepth}</span>
          </div>
          <input
            type="range"
            aria-label="Max bounce depth"
            className="lab-slider"
            min={4}
            max={32}
            step={1}
            value={settings.maxDepth}
            onChange={(e) => onUpdateSettings({ maxDepth: parseInt(e.target.value, 10) }, true, true)}
          />
        </div>

        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-400">PCG32 Seed</span>
          <input
            type="number"
            aria-label="PCG32 seed"
            value={settings.seed}
            onChange={(e) => {
              const v = parseInt(e.target.value, 10);
              if (Number.isFinite(v)) onUpdateSettings({ seed: v >>> 0 }, true, true);
            }}
            className="w-24 h-6 px-1.5 rounded bg-slate-950 border border-slate-700/60 text-right font-mono-num text-[10.5px] text-slate-200"
          />
        </div>

        <div className="flex items-center justify-between text-[11px]">
          <span className="text-slate-400">Backend Engine</span>
          <select
            aria-label="Backend engine"
            value={settings.backendPref}
            onChange={(e) => onUpdateSettings({ backendPref: e.target.value as BackendPreference }, true, true)}
            className="h-6 px-1.5 rounded bg-slate-950 border border-slate-700/60 text-[10.5px] text-slate-200"
          >
            <option value="auto">Auto (WebGPU → GL2)</option>
            <option value="webgpu">WebGPU (WGSL)</option>
            <option value="webgl2">WebGL2 Fallback</option>
            <option value="cpu">CPU Reference</option>
          </select>
        </div>

        <div className="rounded-md bg-slate-950/60 border border-slate-800/80 p-2 text-[9.5px] font-mono-num text-slate-400 space-y-0.5">
          <div>
            Active: <span className="text-slate-200">{stats.backend.toUpperCase()}</span>
          </div>
          <div>
            Samples/px: <span className="text-slate-200">{stats.cameraSamples}</span>
          </div>
          <div>
            Deposited: <span className="text-slate-200">{Math.round(stats.depositedPhotons).toLocaleString()}</span>
          </div>
          <div>
            Overflows:{' '}
            <span className={stats.overflowCount > 0 ? 'text-amber-300' : 'text-emerald-300'}>
              {stats.overflowCount}
            </span>
          </div>
          <div>
            Depth-cap loss: <span className="text-slate-200">{(stats.lostEnergyFraction * 100).toFixed(3)}%</span>
          </div>
        </div>
      </section>
    </div>
  );
};

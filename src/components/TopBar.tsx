import React from 'react';
import {
  Columns2,
  Info,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  Redo2,
  RotateCcw,
  Share2,
  Sparkles,
  Undo2,
  Check,
} from 'lucide-react';
import { PRESETS } from '../physics/presets';
import type { EngineStats, RenderSettings } from '../physics/types';

interface TopBarProps {
  presetId: string;
  settings: RenderSettings;
  stats: EngineStats;
  webgpuError?: string;
  canUndo: boolean;
  canRedo: boolean;
  dockOpen: boolean;
  copiedUrl: boolean;
  onSelectPreset: (id: string) => void;
  onToggleRays: () => void;
  onToggleSplit: () => void;
  onTogglePause: () => void;
  onResetAccum: () => void;
  onUndo: () => void;
  onRedo: () => void;
  onShare: () => void;
  onToggleDock: () => void;
  onOpenMethod: () => void;
}

function fmtCount(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}G`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return `${Math.round(n)}`;
}

export const TopBar: React.FC<TopBarProps> = ({
  presetId,
  settings,
  stats,
  webgpuError,
  canUndo,
  canRedo,
  dockOpen,
  copiedUrl,
  onSelectPreset,
  onToggleRays,
  onToggleSplit,
  onTogglePause,
  onResetAccum,
  onUndo,
  onRedo,
  onShare,
  onToggleDock,
  onOpenMethod,
}) => {
  const backendBadge =
    stats.backend === 'webgpu'
      ? { label: 'WebGPU', cls: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/35' }
      : stats.backend === 'webgl2'
        ? { label: 'WebGL2 Fallback', cls: 'bg-sky-500/15 text-sky-300 border-sky-400/35' }
        : { label: 'CPU Ref', cls: 'bg-amber-500/15 text-amber-300 border-amber-400/35' };

  const lostPct = stats.lostEnergyFraction * 100;
  const highLoss = lostPct > 0.5;

  return (
    <header className="h-11 shrink-0 bg-[#0a0d13]/92 backdrop-blur-md border-b border-slate-400/15 px-3 flex items-center justify-between gap-2 z-30">
      {/* Brand + Backend badge + Preset */}
      <div className="flex items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-2 shrink-0">
          <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
            <line x1="1" y1="11.5" x2="7.2" y2="9.6" stroke="#e2e8f0" strokeWidth="1.4" strokeLinecap="round" />
            <line x1="12.8" y1="9.6" x2="19" y2="7.2" stroke="#ef4444" strokeWidth="1.15" strokeLinecap="round" />
            <line x1="12.8" y1="9.9" x2="19" y2="10.2" stroke="#22c55e" strokeWidth="1.15" strokeLinecap="round" />
            <line x1="12.8" y1="10.2" x2="19" y2="13.4" stroke="#60a5fa" strokeWidth="1.15" strokeLinecap="round" />
            <polygon
              points="10,3.2 4.4,15.4 15.6,15.4"
              fill="rgba(56,189,248,0.14)"
              stroke="#bae6fd"
              strokeWidth="1.25"
              strokeLinejoin="round"
            />
          </svg>
          <span className="text-[12px] font-semibold tracking-[0.08em] text-slate-100 hidden sm:inline">
            SPECTRAL BENCH
          </span>
        </div>

        <button
          onClick={onOpenMethod}
          title={webgpuError ? `${stats.backendNote} (${webgpuError})` : stats.backendNote}
          className={`px-2 py-0.5 rounded-full border text-[10px] font-medium tracking-wide whitespace-nowrap cursor-pointer transition-opacity hover:opacity-85 ${backendBadge.cls}`}
        >
          {backendBadge.label}
        </button>

        <div className="h-4 w-px bg-slate-600/35 hidden md:block" />

        <select
          aria-label="Optical bench preset"
          value={presetId}
          onChange={(e) => onSelectPreset(e.target.value)}
          className="h-7 px-2 pr-6 rounded-md bg-slate-900/90 border border-slate-600/40 text-xs text-slate-100 focus:outline-none focus:border-sky-400/70 cursor-pointer max-w-[180px]"
        >
          {PRESETS.map((p) => (
            <option key={p.id} value={p.id} className="bg-[#0b0f17] text-slate-100">
              {p.name}
            </option>
          ))}
          {presetId === 'custom' && <option value="custom">Custom Scene</option>}
        </select>
      </div>

      {/* Proof & Playback controls */}
      <div className="flex items-center gap-1">
        <button
          onClick={onToggleRays}
          title="Toggle exact per-wavelength ray overlay"
          className={`h-7 px-2 rounded-md border text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
            settings.showRays
              ? 'bg-sky-500/18 border-sky-400/50 text-sky-200'
              : 'bg-slate-900/60 border-slate-700/40 text-slate-400 hover:text-slate-200'
          }`}
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span className="hidden lg:inline">Rays</span>
        </button>

        <button
          onClick={onToggleSplit}
          title="Compare continuous 380-780 nm spectral transport vs 3-channel RGB approximation"
          className={`h-7 px-2 rounded-md border text-[11px] font-medium flex items-center gap-1.5 transition-colors cursor-pointer ${
            settings.splitRgb
              ? 'bg-amber-500/20 border-amber-400/55 text-amber-200'
              : 'bg-slate-900/60 border-slate-700/40 text-slate-400 hover:text-slate-200'
          }`}
        >
          <Columns2 className="w-3.5 h-3.5" />
          <span className="hidden lg:inline">Spectral | RGB</span>
        </button>

        <div className="h-4 w-px bg-slate-600/35 mx-0.5" />

        <button
          onClick={onTogglePause}
          aria-label={settings.paused ? 'Resume accumulation' : 'Pause accumulation'}
          title={settings.paused ? 'Resume accumulation (Space)' : 'Pause accumulation (Space)'}
          className="h-7 w-7 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white hover:border-slate-500/60 flex items-center justify-center cursor-pointer"
        >
          {settings.paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
        </button>
        <button
          onClick={onResetAccum}
          aria-label="Reset photon accumulation"
          title="Reset photon accumulation"
          className="h-7 w-7 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white hover:border-slate-500/60 flex items-center justify-center cursor-pointer"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={onUndo}
          disabled={!canUndo}
          aria-label="Undo"
          title="Undo (Ctrl+Z)"
          className="h-7 w-7 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white disabled:opacity-30 disabled:cursor-not-allowed flex items-center justify-center cursor-pointer"
        >
          <Undo2 className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={onRedo}
          disabled={!canRedo}
          aria-label="Redo"
          title="Redo (Ctrl+Shift+Z)"
          className="h-7 w-7 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white disabled:opacity-30 disabled:cursor-not-allowed flex items-center justify-center cursor-pointer"
        >
          <Redo2 className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={onShare}
          title="Copy shareable URL with full scene state"
          className="h-7 px-2 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white hover:border-slate-500/60 text-[11px] font-medium flex items-center gap-1 cursor-pointer"
        >
          {copiedUrl ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Share2 className="w-3.5 h-3.5" />}
          <span className="hidden xl:inline">{copiedUrl ? 'Copied' : 'Share'}</span>
        </button>
      </div>

      {/* Live telemetry + Method + Dock toggle */}
      <div className="flex items-center gap-2">
        <div className="hidden xl:flex items-center gap-3 px-2.5 py-1 rounded-md bg-slate-950/60 border border-slate-700/30 text-[10px] font-mono-num text-slate-300">
          <span title="Total forward-traced spectral photons">
            <span className="text-slate-500 mr-1">γ</span>
            {fmtCount(stats.photonsTraced)}
          </span>
          <span title="Photon-surface interaction events per second">
            <span className="text-slate-500 mr-1">ev/s</span>
            {fmtCount(stats.eventsPerSec)}
          </span>
          <span title="Frame time (ms)">
            {stats.frameTimeMs.toFixed(1)}
            <span className="text-slate-500 ml-0.5">ms</span>
          </span>
          <span title="Estimated relative Poisson noise on illuminated detector pixels">
            <span className="text-slate-500 mr-1">σ</span>
            {(stats.noiseEstimate * 100).toFixed(1)}%
          </span>
          <span
            title="Fraction of emitted photon energy terminated by the max bounce depth cap"
            className={highLoss ? 'text-amber-300' : 'text-slate-400'}
          >
            <span className="text-slate-500 mr-1">cap</span>
            {lostPct.toFixed(2)}%
          </span>
        </div>

        <button
          onClick={onOpenMethod}
          aria-label="Method, physics and limits"
          title="Method, equations, citations & physics limits"
          className="h-7 w-7 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white flex items-center justify-center cursor-pointer"
        >
          <Info className="w-3.5 h-3.5" />
        </button>
        <button
          onClick={onToggleDock}
          aria-label={dockOpen ? 'Collapse inspector panel' : 'Open inspector panel'}
          title={dockOpen ? 'Collapse inspector panel' : 'Open inspector panel'}
          className="h-7 w-7 rounded-md bg-slate-900/60 border border-slate-700/40 text-slate-300 hover:text-white flex items-center justify-center cursor-pointer"
        >
          {dockOpen ? <PanelRightClose className="w-3.5 h-3.5" /> : <PanelRightOpen className="w-3.5 h-3.5" />}
        </button>
      </div>
    </header>
  );
};

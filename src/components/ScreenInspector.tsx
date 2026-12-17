import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Download, FileSpreadsheet, RefreshCw } from 'lucide-react';
import type { RenderEngine } from '../gpu/engineInterface';
import { LAMBDA_MIN, LAMBDA_SPAN, infernoColormap, wavelengthToCss, xyzToDisplaySrgb } from '../physics/color';
import { clamp } from '../physics/math3d';
import type { OpticalPart, RenderSettings, ScreenBufferData } from '../physics/types';

interface ScreenInspectorProps {
  engine: RenderEngine | null;
  parts: OpticalPart[];
  settings: RenderSettings;
  active: boolean;
}

export const ScreenInspector: React.FC<ScreenInspectorProps> = ({ engine, parts, settings, active }) => {
  const screens = useMemo(() => parts.filter((p) => p.enabled && p.kind === 'screen').slice(0, 2), [parts]);
  const [slot, setSlot] = useState(0);
  const [falseColor, setFalseColor] = useState(false);
  const [logScale, setLogScale] = useState(false);
  const [expOffset, setExpOffset] = useState(0);
  const [cursor, setCursor] = useState<{ u: number; v: number }>({ u: 0.5, v: 0.5 });
  const [data, setData] = useState<ScreenBufferData | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const safeSlot = slot < screens.length ? slot : 0;
  const currentScreen = screens[safeSlot] ?? null;

  const refresh = async () => {
    if (!engine || !currentScreen) return;
    const d = await engine.readScreenData(safeSlot, currentScreen);
    if (d) setData(d);
  };

  useEffect(() => {
    if (!active || !engine || !currentScreen) return;
    let cancelled = false;
    const tick = async () => {
      const d = await engine.readScreenData(safeSlot, currentScreen);
      if (!cancelled && d) setData(d);
    };
    void tick();
    const id = window.setInterval(() => void tick(), 550);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active, engine, safeSlot, currentScreen?.id]);

  // Draw 2D screen irradiance preview canvas
  const maxIrr = useMemo(() => {
    if (!data) return 1;
    let mx = 0;
    for (let i = 0; i < data.xyz.length; i += 4) {
      const y = data.xyz[i + 1];
      if (y > mx) mx = y;
    }
    return Math.max(mx, 1e-9);
  }, [data]);

  useEffect(() => {
    const cvs = canvasRef.current;
    if (!cvs || !data) return;
    cvs.width = data.width;
    cvs.height = data.height;
    const ctx = cvs.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(data.width, data.height);
    const out = img.data;
    const ev = settings.exposureEV + expOffset + 2.75;
    const logMax = Math.log10(maxIrr * 1000 + 1);

    for (let y = 0; y < data.height; y++) {
      // v = 0 is bottom in physical space, so flip Y for standard top-down canvas display
      const srcY = data.height - 1 - y;
      for (let x = 0; x < data.width; x++) {
        const si = (srcY * data.width + x) * 4;
        const di = (y * data.width + x) * 4;
        const X = data.xyz[si];
        const Y = data.xyz[si + 1];
        const Z = data.xyz[si + 2];
        if (falseColor) {
          let t = Y / maxIrr;
          if (logScale) t = Math.log10(Y * 1000 + 1) / Math.max(1e-6, logMax);
          const [r, g, b] = infernoColormap(t);
          out[di] = r;
          out[di + 1] = g;
          out[di + 2] = b;
          out[di + 3] = 255;
        } else {
          const [r, g, b] = xyzToDisplaySrgb(X, Y, Z, ev, settings.gamutMap, settings.toneMap);
          out[di] = Math.round(r * 255);
          out[di + 1] = Math.round(g * 255);
          out[di + 2] = Math.round(b * 255);
          out[di + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [data, falseColor, logScale, expOffset, maxIrr, settings.exposureEV, settings.gamutMap, settings.toneMap]);

  // Cursor sample & horizontal line profile
  const analysis = useMemo(() => {
    if (!data) return null;
    const px = clamp(Math.floor(cursor.u * data.width), 0, data.width - 1);
    const py = clamp(Math.floor(cursor.v * data.height), 0, data.height - 1);
    // Average 3x3 around cursor for cleaner chromaticity readout
    let sX = 0,
      sY = 0,
      sZ = 0,
      cnt = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const xx = clamp(px + dx, 0, data.width - 1);
        const yy = clamp(py + dy, 0, data.height - 1);
        const idx = (yy * data.width + xx) * 4;
        sX += data.xyz[idx];
        sY += data.xyz[idx + 1];
        sZ += data.xyz[idx + 2];
        cnt++;
      }
    }
    sX /= cnt;
    sY /= cnt;
    sZ /= cnt;
    const sum = sX + sY + sZ;
    const cx = sum > 1e-9 ? sX / sum : 0;
    const cy = sum > 1e-9 ? sY / sum : 0;

    // Horizontal line profile at row py
    const profile: number[] = new Array(data.width);
    let profMax = 1e-9;
    let peakX = 0;
    for (let x = 0; x < data.width; x++) {
      const val = data.xyz[(py * data.width + x) * 4 + 1];
      profile[x] = val;
      if (val > profMax) {
        profMax = val;
        peakX = x;
      }
    }

    // Local 3x3 cell spectrum around cursor (64 bins)
    const sx = clamp(Math.floor(cursor.u * data.specW), 0, data.specW - 1);
    const sy = clamp(Math.floor(cursor.v * data.specH), 0, data.specH - 1);
    const bins = new Float32Array(data.specBins);
    let specMax = 1e-12;
    let peakBin = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const xx = clamp(sx + dx, 0, data.specW - 1);
        const yy = clamp(sy + dy, 0, data.specH - 1);
        const base = (yy * data.specW + xx) * data.specBins;
        for (let b = 0; b < data.specBins; b++) bins[b] += data.spectrum[base + b];
      }
    }
    for (let b = 0; b < data.specBins; b++) {
      bins[b] /= 9;
      if (bins[b] > specMax) {
        specMax = bins[b];
        peakBin = b;
      }
    }
    const peakWl = LAMBDA_MIN + ((peakBin + 0.5) / data.specBins) * LAMBDA_SPAN;
    const uMm = (cursor.u - 0.5) * data.physicalWidthMm;
    const vMm = (cursor.v - 0.5) * data.physicalHeightMm;
    const peakUMm = ((peakX + 0.5) / data.width - 0.5) * data.physicalWidthMm;

    return { irr: sY, cx, cy, profile, profMax, peakUMm, bins, specMax, peakWl, uMm, vMm };
  }, [data, cursor]);

  const binColors = useMemo(() => {
    const arr: string[] = [];
    for (let b = 0; b < 64; b++) {
      arr.push(wavelengthToCss(LAMBDA_MIN + ((b + 0.5) / 64) * LAMBDA_SPAN, 0.25));
    }
    return arr;
  }, []);

  const exportPng = () => {
    const cvs = canvasRef.current;
    if (!cvs || !currentScreen) return;
    const a = document.createElement('a');
    a.href = cvs.toDataURL('image/png');
    a.download = `spectral-bench-${currentScreen.name.toLowerCase().replace(/\s+/g, '-')}.png`;
    a.click();
  };

  const exportCsv = () => {
    if (!data || !analysis) return;
    const lines: string[] = [];
    lines.push(`# Spectral Bench Screen Export: ${data.partName}`);
    lines.push(`# Physical size: ${data.physicalWidthMm} x ${data.physicalHeightMm} mm`);
    lines.push(`# Cursor: u=${analysis.uMm.toFixed(2)} mm, v=${analysis.vMm.toFixed(2)} mm`);
    lines.push('');
    lines.push('# Horizontal Line Profile (at cursor v)');
    lines.push('u_mm,irradiance_Y_rel');
    for (let x = 0; x < data.width; x++) {
      const u = ((x + 0.5) / data.width - 0.5) * data.physicalWidthMm;
      lines.push(`${u.toFixed(3)},${analysis.profile[x].toExponential(5)}`);
    }
    lines.push('');
    lines.push('# Spectrum at Cursor (380-780 nm)');
    lines.push('wavelength_nm,spectral_irradiance_W_per_mm2_bin');
    for (let b = 0; b < data.specBins; b++) {
      const wl = LAMBDA_MIN + ((b + 0.5) / data.specBins) * LAMBDA_SPAN;
      lines.push(`${wl.toFixed(2)},${analysis.bins[b].toExponential(5)}`);
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `spectral-bench-${data.partName.toLowerCase().replace(/\s+/g, '-')}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (screens.length === 0) {
    return (
      <div className="p-4 text-center mt-10 space-y-2">
        <p className="text-xs text-slate-300 font-medium">No measurement screen in scene</p>
        <p className="text-[11px] text-slate-500">
          Add a Measurement Screen from the bottom rail bar to inspect irradiance profiles and spectra.
        </p>
      </div>
    );
  }

  const handleCanvasPointer = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const u = clamp((e.clientX - r.left) / r.width, 0, 1);
    const v = clamp(1 - (e.clientY - r.top) / r.height, 0, 1);
    setCursor({ u, v });
  };

  const profPath = analysis
    ? analysis.profile
        .map((val, i) => {
          const x = (i / Math.max(1, analysis.profile.length - 1)) * 280;
          const y = 62 - (val / analysis.profMax) * 56;
          return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .join(' ')
    : '';

  return (
    <div className="p-3 space-y-3.5">
      {/* Screen switcher & actions */}
      <div className="flex items-center gap-1.5">
        <select
          aria-label="Measurement screen"
          value={safeSlot}
          onChange={(e) => setSlot(Number(e.target.value))}
          className="flex-1 h-7 px-2 rounded-md bg-slate-950/80 border border-slate-700/60 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
        >
          {screens.map((s, i) => (
            <option key={s.id} value={i} className="bg-[#0b0f17]">
              {s.name} ({s.width}×{s.height} mm)
            </option>
          ))}
        </select>
        <button
          onClick={() => void refresh()}
          title="Refresh screen buffer"
          className="h-7 w-7 rounded-md bg-slate-900 border border-slate-700/60 text-slate-300 hover:text-white flex items-center justify-center cursor-pointer"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Display mode controls */}
      <div className="flex items-center justify-between gap-2 text-[10.5px]">
        <div className="flex rounded-md overflow-hidden border border-slate-700/60">
          <button
            onClick={() => setFalseColor(false)}
            className={`px-2 py-1 cursor-pointer ${!falseColor ? 'bg-sky-500/25 text-sky-200' : 'bg-slate-950 text-slate-400'}`}
          >
            True sRGB
          </button>
          <button
            onClick={() => setFalseColor(true)}
            className={`px-2 py-1 cursor-pointer ${falseColor ? 'bg-sky-500/25 text-sky-200' : 'bg-slate-950 text-slate-400'}`}
          >
            False-Colour
          </button>
        </div>
        {falseColor ? (
          <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={logScale}
              onChange={(e) => setLogScale(e.target.checked)}
              className="accent-sky-400"
            />
            <span>Log scale</span>
          </label>
        ) : (
          <div className="flex items-center gap-1.5 flex-1 max-w-[130px]">
            <span className="text-slate-500 font-mono-num">EV</span>
            <input
              type="range"
              aria-label="Exposure offset"
              className="lab-slider"
              min={-4}
              max={6}
              step={0.25}
              value={expOffset}
              onChange={(e) => setExpOffset(parseFloat(e.target.value))}
            />
            <span className="text-slate-300 font-mono-num w-6 text-right">
              {expOffset > 0 ? `+${expOffset}` : expOffset}
            </span>
          </div>
        )}
      </div>

      {/* Interactive 2D Screen Image */}
      <div className="relative rounded-lg overflow-hidden border border-slate-700/60 bg-black aspect-[2/1]">
        <canvas
          ref={canvasRef}
          onPointerDown={handleCanvasPointer}
          onPointerMove={(e) => {
            if (e.buttons === 1) handleCanvasPointer(e);
          }}
          className="w-full h-full block cursor-crosshair"
        />
        {/* Crosshair */}
        <div
          className="absolute left-0 right-0 h-px bg-sky-300/60 pointer-events-none"
          style={{ top: `${(1 - cursor.v) * 100}%` }}
        />
        <div
          className="absolute top-0 bottom-0 w-px bg-sky-300/60 pointer-events-none"
          style={{ left: `${cursor.u * 100}%` }}
        />
        <div className="absolute bottom-1 right-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[9px] font-mono-num text-slate-300 pointer-events-none">
          Click / drag crosshair
        </div>
      </div>

      {falseColor && (
        <div className="space-y-0.5">
          <div
            className="h-2 rounded-full"
            style={{
              background: 'linear-gradient(90deg, #000004, #420a68, #932667, #dd513a, #fca50a, #fcffa4)',
            }}
          />
          <div className="flex justify-between text-[9px] font-mono-num text-slate-500">
            <span>0</span>
            <span>Inferno Y ({logScale ? 'log' : 'linear'})</span>
            <span>{maxIrr.toExponential(1)}</span>
          </div>
        </div>
      )}

      {/* Cursor numeric readout */}
      {analysis && (
        <div className="grid grid-cols-2 gap-1.5 text-[10px] font-mono-num bg-slate-950/60 rounded-lg p-2 border border-slate-800/80">
          <div>
            <span className="text-slate-500">pos </span>
            <span className="text-slate-200">
              {analysis.uMm.toFixed(1)}, {analysis.vMm.toFixed(1)} mm
            </span>
          </div>
          <div>
            <span className="text-slate-500">λ_pk </span>
            <span className="text-sky-300">{analysis.specMax > 1e-10 ? `${analysis.peakWl.toFixed(0)} nm` : '—'}</span>
          </div>
          <div>
            <span className="text-slate-500">Y </span>
            <span className="text-slate-200">{analysis.irr.toExponential(2)}</span>
          </div>
          <div>
            <span className="text-slate-500">xy </span>
            <span className="text-slate-200">
              {analysis.irr > 1e-8 ? `${analysis.cx.toFixed(3)}, ${analysis.cy.toFixed(3)}` : '—'}
            </span>
          </div>
        </div>
      )}

      {/* Horizontal line profile */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-[10px]">
          <span className="uppercase tracking-wider font-semibold text-slate-400">Horizontal Line Profile</span>
          {analysis && <span className="font-mono-num text-slate-500">peak @ {analysis.peakUMm.toFixed(1)} mm</span>}
        </div>
        <div className="rounded-lg bg-slate-950/75 border border-slate-800/80 p-1.5">
          <svg viewBox="0 0 280 68" className="w-full h-16 overflow-visible">
            <line x1={0} y1={62} x2={280} y2={62} stroke="rgba(148,163,184,0.2)" />
            <line
              x1={cursor.u * 280}
              y1={2}
              x2={cursor.u * 280}
              y2={62}
              stroke="rgba(56,189,248,0.45)"
              strokeDasharray="2 2"
            />
            {profPath && <path d={profPath} fill="none" stroke="#38bdf8" strokeWidth={1.5} />}
          </svg>
        </div>
      </div>

      {/* Spectrum at cursor (380-780 nm, 64 bins) */}
      <div className="space-y-1">
        <div className="flex items-center justify-between text-[10px]">
          <span className="uppercase tracking-wider font-semibold text-slate-400">Spectrum at Cursor (64 bins)</span>
          <span className="font-mono-num text-slate-500">380–780 nm</span>
        </div>
        <div className="rounded-lg bg-slate-950/75 border border-slate-800/80 p-1.5">
          <svg viewBox="0 0 256 64" className="w-full h-16">
            {analysis &&
              Array.from({ length: analysis.bins.length }, (_, b) => {
                const h = (analysis.bins[b] / analysis.specMax) * 54;
                return (
                  <rect
                    key={b}
                    x={b * 4 + 0.3}
                    y={58 - h}
                    width={3.4}
                    height={Math.max(0.4, h)}
                    fill={binColors[b]}
                    fillOpacity={analysis.specMax > 1e-10 ? 0.92 : 0.12}
                  />
                );
              })}
            <line x1={0} y1={58} x2={256} y2={58} stroke="rgba(148,163,184,0.2)" />
          </svg>
          <div className="flex justify-between text-[8.5px] font-mono-num text-slate-500 px-0.5">
            <span>380</span>
            <span>480</span>
            <span>580</span>
            <span>680</span>
            <span>780 nm</span>
          </div>
        </div>
      </div>

      {/* Export buttons */}
      <div className="grid grid-cols-2 gap-1.5 pt-1">
        <button
          onClick={exportPng}
          className="h-7 rounded-md bg-slate-900 hover:bg-slate-800 border border-slate-700/60 text-slate-200 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" />
          Export PNG
        </button>
        <button
          onClick={exportCsv}
          className="h-7 rounded-md bg-slate-900 hover:bg-slate-800 border border-slate-700/60 text-slate-200 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
        >
          <FileSpreadsheet className="w-3.5 h-3.5" />
          Export CSV
        </button>
      </div>
    </div>
  );
};

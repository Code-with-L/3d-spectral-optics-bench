import React, { useRef, useState } from 'react';
import { Plus } from 'lucide-react';
import { clamp } from '../physics/math3d';
import { PART_CATEGORIES, partDefaultName } from '../physics/presets';
import type { OpticalPart, PartKind } from '../physics/types';

interface RailBarProps {
  parts: OpticalPart[];
  selectedPartId: string | null;
  snapMm: number;
  onSelectPart: (id: string) => void;
  onSlidePart: (id: string, x: number, commit: boolean) => void;
  onAddPart: (kind: PartKind) => void;
  onOpenMethod: () => void;
}

const RAIL_MIN = 0;
const RAIL_MAX = 600;

function markerStyle(kind: PartKind): { color: string; short: string } {
  if (kind === 'collimated-source' || kind === 'point-source') return { color: '#fbbf24', short: 'SRC' };
  if (kind === 'equilateral-prism' || kind === 'right-angle-prism') return { color: '#38bdf8', short: 'PRM' };
  if (kind.includes('lens')) return { color: '#67e8f9', short: 'LNS' };
  if (kind.includes('mirror')) return { color: '#cbd5e1', short: 'MIR' };
  if (kind === 'soap-film') return { color: '#c084fc', short: 'FLM' };
  if (kind === 'screen') return { color: '#34d399', short: 'SCR' };
  return { color: '#94a3b8', short: 'STP' };
}

export const RailBar: React.FC<RailBarProps> = ({
  parts,
  selectedPartId,
  snapMm,
  onSelectPart,
  onSlidePart,
  onAddPart,
  onOpenMethod,
}) => {
  const [menuOpen, setMenuOpen] = useState(false);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const draggingIdRef = useRef<string | null>(null);

  const clientXToMm = (clientX: number): number => {
    const rect = trackRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return 0;
    const t = clamp((clientX - rect.left) / rect.width, 0, 1);
    const raw = RAIL_MIN + t * (RAIL_MAX - RAIL_MIN);
    return snapMm > 0 ? Math.round(raw / snapMm) * snapMm : Math.round(raw * 10) / 10;
  };

  const handleMarkerDown = (e: React.PointerEvent, part: OpticalPart) => {
    e.stopPropagation();
    onSelectPart(part.id);
    draggingIdRef.current = part.id;
    (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handleMarkerMove = (e: React.PointerEvent) => {
    const id = draggingIdRef.current;
    if (!id) return;
    onSlidePart(id, clientXToMm(e.clientX), false);
  };

  const handleMarkerUp = (e: React.PointerEvent) => {
    const id = draggingIdRef.current;
    if (!id) return;
    draggingIdRef.current = null;
    onSlidePart(id, clientXToMm(e.clientX), true);
  };

  const ticks: number[] = [];
  for (let m = 0; m <= 600; m += 25) ticks.push(m);

  return (
    <div className="pointer-events-none absolute bottom-3 left-3 right-3 flex flex-col items-center gap-1.5 z-20">
      <div className="pointer-events-auto relative w-full max-w-2xl rounded-xl bg-[#0b0f17]/88 backdrop-blur-md border border-slate-400/18 px-2.5 py-1.5 flex items-center gap-2.5 shadow-2xl">
        {/* Add Part button + popover */}
        <div className="relative shrink-0">
          <button
            onClick={() => setMenuOpen((o) => !o)}
            className="h-8 px-2.5 rounded-lg bg-sky-500/18 hover:bg-sky-500/28 border border-sky-400/45 text-sky-200 text-[11px] font-medium flex items-center gap-1 cursor-pointer transition-colors"
          >
            <Plus className="w-3.5 h-3.5" />
            <span>Add</span>
          </button>

          {menuOpen && (
            <>
              <div className="fixed inset-0 z-10" onClick={() => setMenuOpen(false)} />
              <div className="absolute bottom-10 left-0 z-20 w-72 rounded-xl bg-[#0e131d]/96 backdrop-blur-xl border border-slate-500/30 p-2.5 shadow-2xl space-y-2.5">
                {PART_CATEGORIES.map((cat) => (
                  <div key={cat.label}>
                    <div className="text-[9.5px] uppercase tracking-wider text-slate-500 font-semibold px-1 mb-1">
                      {cat.label}
                    </div>
                    <div className="grid grid-cols-2 gap-1">
                      {cat.items.map((kind) => (
                        <button
                          key={kind}
                          onClick={() => {
                            onAddPart(kind);
                            setMenuOpen(false);
                          }}
                          className="text-left px-2 py-1 rounded-md text-[11px] text-slate-200 hover:bg-sky-500/20 hover:text-sky-100 border border-transparent hover:border-sky-400/30 transition-colors cursor-pointer truncate"
                        >
                          {partDefaultName(kind)}
                        </button>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>

        {/* Interactive 0-600 mm rail track */}
        <div ref={trackRef} className="relative flex-1 h-9 select-none">
          {/* Metallic rail line */}
          <div className="absolute left-0 right-0 top-[20px] h-[3px] rounded-full bg-slate-700/75" />
          {/* Ticks */}
          {ticks.map((m) => {
            const pct = (m / RAIL_MAX) * 100;
            const major = m % 100 === 0;
            const med = m % 50 === 0;
            return (
              <div key={m} className="absolute top-[16px]" style={{ left: `${pct}%` }}>
                <div
                  className={`w-px -ml-[0.5px] ${
                    major ? 'h-2.5 bg-slate-400/70' : med ? 'h-2 bg-slate-500/50' : 'h-1.5 bg-slate-600/40'
                  }`}
                />
                {major && (
                  <div className="absolute top-2.5 -translate-x-1/2 text-[8.5px] font-mono-num text-slate-500">
                    {m}
                  </div>
                )}
              </div>
            );
          })}

          {/* Draggable part markers */}
          {parts.map((p) => {
            const pct = clamp((p.x - RAIL_MIN) / (RAIL_MAX - RAIL_MIN), 0, 1) * 100;
            const st = markerStyle(p.kind);
            const isSel = p.id === selectedPartId;
            return (
              <button
                key={p.id}
                onPointerDown={(e) => handleMarkerDown(e, p)}
                onPointerMove={handleMarkerMove}
                onPointerUp={handleMarkerUp}
                onPointerCancel={handleMarkerUp}
                title={`${p.name} — x: ${p.x.toFixed(1)} mm${Math.abs(p.z) > 0.1 ? `, z: ${p.z.toFixed(1)} mm` : ''} (drag to slide)`}
                style={{ left: `${pct}%` }}
                className={`absolute top-[1px] -translate-x-1/2 flex flex-col items-center group cursor-ew-resize ${
                  !p.enabled ? 'opacity-35' : ''
                } ${isSel ? 'z-20' : 'z-10'}`}
              >
                <span
                  className={`px-1 py-[1px] rounded text-[8.5px] font-mono-num font-semibold leading-none border transition-transform ${
                    isSel
                      ? 'bg-sky-400 text-slate-950 border-sky-200 scale-110 shadow-md'
                      : 'bg-[#101622] text-slate-200 border-slate-600/60 group-hover:border-slate-300'
                  }`}
                >
                  {st.short}
                </span>
                <span
                  className="w-1.5 h-1.5 rounded-full mt-0.5 border border-[#07090d]"
                  style={{ backgroundColor: isSel ? '#38bdf8' : st.color }}
                />
              </button>
            );
          })}
        </div>

        <span className="text-[9.5px] font-mono-num text-slate-500 shrink-0 hidden sm:inline pr-0.5">mm</span>
      </div>

      {/* Explicit physics-limits & controls disclaimer line */}
      <button
        onClick={onOpenMethod}
        className="pointer-events-auto text-[10px] text-slate-500 hover:text-slate-300 transition-colors bg-[#07090d]/70 px-2.5 py-0.5 rounded-full backdrop-blur-sm border border-slate-800/60 cursor-pointer"
      >
        Geometric optics · Unpolarised · No diffraction · Interference in thin films only · Drag to orbit, click &amp; drag part to slide
      </button>
    </div>
  );
};

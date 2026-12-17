import React, { useMemo, useState } from 'react';
import { CheckCircle2, Cpu, HelpCircle, Play, RefreshCw, XCircle } from 'lucide-react';
import type { RenderEngine } from '../gpu/engineInterface';
import type { ValidationRow } from '../physics/types';
import { buildGpuParityScene, runValidationSuite, type GpuParityResult } from '../physics/validation';

interface ValidationPanelProps {
  engine: RenderEngine | null;
}

export const ValidationPanel: React.FC<ValidationPanelProps> = ({ engine }) => {
  const [runCount, setRunCount] = useState(0);
  const [gpuParity, setGpuParity] = useState<GpuParityResult | undefined>(undefined);
  const [runningGpu, setRunningGpu] = useState(false);

  const rows = useMemo(() => {
    void runCount; // re-run trigger: the suite is recomputed on demand
    return runValidationSuite(gpuParity);
  }, [runCount, gpuParity]);

  const passed = rows.filter((r) => r.status === 'pass').length;
  const failed = rows.filter((r) => r.status === 'fail').length;
  const unverified = rows.filter((r) => r.status === 'unverified').length;

  const grouped = useMemo(() => {
    const map = new Map<string, ValidationRow[]>();
    for (const r of rows) {
      const list = map.get(r.category) ?? [];
      list.push(r);
      map.set(r.category, list);
    }
    return Array.from(map.entries());
  }, [rows]);

  const handleRunGpu = async () => {
    if (!engine || runningGpu) return;
    setRunningGpu(true);
    try {
      const { parts, expectedCpuU } = buildGpuParityScene();
      const res = await engine.runParityCheck(parts, expectedCpuU);
      setGpuParity(res);
    } finally {
      setRunningGpu(false);
    }
  };

  return (
    <div className="p-3 space-y-3">
      {/* Summary card */}
      <div className="rounded-lg bg-slate-950/75 border border-slate-700/50 p-2.5 space-y-2">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-1.5">
            {failed === 0 ? (
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            ) : (
              <XCircle className="w-4 h-4 text-rose-400" />
            )}
            <span className="text-xs font-semibold text-slate-100 font-mono-num">
              {passed}/{rows.length - unverified} PASSED
            </span>
          </div>
          {unverified > 0 && (
            <span className="text-[9.5px] font-mono-num px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-400/30">
              {unverified} unverified
            </span>
          )}
        </div>
        <p className="text-[10px] text-slate-400 leading-snug">
          Live TypeScript 3D reference ray traces compared against textbook Sellmeier, Airy &amp; paraxial formulas. No
          constants are tuned to pass.
        </p>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            onClick={() => setRunCount((c) => c + 1)}
            className="h-7 rounded-md bg-slate-900 hover:bg-slate-800 border border-slate-700/60 text-slate-200 text-[10.5px] font-medium flex items-center justify-center gap-1 cursor-pointer"
          >
            <RefreshCw className="w-3 h-3" />
            Re-run CPU
          </button>
          <button
            onClick={() => void handleRunGpu()}
            disabled={!engine || runningGpu}
            className="h-7 rounded-md bg-sky-500/20 hover:bg-sky-500/30 border border-sky-400/45 text-sky-100 text-[10.5px] font-medium flex items-center justify-center gap-1 disabled:opacity-40 cursor-pointer"
          >
            {runningGpu ? <Cpu className="w-3 h-3 animate-pulse" /> : <Play className="w-3 h-3" />}
            {runningGpu ? 'Running…' : 'Run GPU Check'}
          </button>
        </div>
      </div>

      {/* Grouped verification table */}
      <div className="space-y-3">
        {grouped.map(([cat, list]) => (
          <div key={cat} className="space-y-1">
            <h3 className="text-[9.5px] font-semibold uppercase tracking-wider text-slate-500 px-0.5">{cat}</h3>
            <div className="rounded-lg border border-slate-800/80 overflow-hidden divide-y divide-slate-800/70 bg-slate-950/45">
              {list.map((r) => (
                <div key={r.id} className="px-2 py-1.5 space-y-0.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10.5px] text-slate-200 truncate" title={r.label}>
                      {r.label}
                    </span>
                    {r.status === 'pass' && (
                      <span className="shrink-0 px-1.5 py-[1px] rounded text-[8.5px] font-mono-num font-semibold bg-emerald-500/18 text-emerald-300 border border-emerald-400/30">
                        PASS
                      </span>
                    )}
                    {r.status === 'fail' && (
                      <span className="shrink-0 px-1.5 py-[1px] rounded text-[8.5px] font-mono-num font-semibold bg-rose-500/20 text-rose-300 border border-rose-400/40">
                        FAIL
                      </span>
                    )}
                    {r.status === 'unverified' && (
                      <span className="shrink-0 inline-flex items-center gap-0.5 px-1.5 py-[1px] rounded text-[8.5px] font-mono-num font-semibold bg-amber-500/15 text-amber-300 border border-amber-400/30">
                        <HelpCircle className="w-2.5 h-2.5" />
                        UNTESTED
                      </span>
                    )}
                  </div>
                  <div className="grid grid-cols-3 text-[9.5px] font-mono-num text-slate-400">
                    <span>
                      exp <span className="text-slate-300">{r.expected}</span>
                    </span>
                    <span>
                      sim <span className="text-slate-100">{r.measured}</span>
                    </span>
                    <span className="text-right">
                      Δ <span className={r.status === 'fail' ? 'text-rose-300' : 'text-slate-300'}>{r.error}</span>
                    </span>
                  </div>
                  {r.note && <p className="text-[9px] text-slate-500 leading-snug pt-0.5">{r.note}</p>}
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

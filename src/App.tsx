import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CheckCircle2, Layers, ScanLine, SlidersHorizontal } from 'lucide-react';
import type { RenderEngine } from './gpu/engineInterface';
import { MethodModal } from './components/MethodModal';
import { PartInspector } from './components/PartInspector';
import { RailBar } from './components/RailBar';
import { ScenePanel } from './components/ScenePanel';
import { ScreenInspector } from './components/ScreenInspector';
import { TopBar } from './components/TopBar';
import { ValidationPanel } from './components/ValidationPanel';
import { Viewport } from './components/Viewport';
import {
  PRESETS,
  cloneCamera,
  clonePart,
  cloneSceneState,
  createPart,
  loadPresetState,
  nextPartId,
} from './physics/presets';
import { decodeSceneFromHash, decodeSceneFromJson, encodeSceneToHash, encodeSceneToJson } from './physics/serialize';
import type { CameraState, EngineStats, OpticalPart, PartKind, RenderSettings, SceneState } from './physics/types';

type DockTab = 'part' | 'screen' | 'verify' | 'scene';

const INITIAL_STATS: EngineStats = {
  backend: 'webgpu',
  backendNote: 'Initializing renderer…',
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

function loadInitialScene(): SceneState {
  if (typeof window !== 'undefined' && window.location.hash) {
    const decoded = decodeSceneFromHash(window.location.hash);
    if (decoded) return decoded;
  }
  return loadPresetState('prism-rainbow');
}

export function App() {
  const [scene, setScene] = useState<SceneState>(loadInitialScene);
  const [selectedPartId, setSelectedPartId] = useState<string | null>(() => {
    const init = loadInitialScene();
    const prism = init.parts.find((p) => p.kind === 'equilateral-prism') ?? init.parts[1] ?? init.parts[0];
    return prism?.id ?? null;
  });

  const [sceneVersion, setSceneVersion] = useState(1);
  const [cameraVersion, setCameraVersion] = useState(1);
  const [dockOpen, setDockOpen] = useState(true);
  const [dockTab, setDockTab] = useState<DockTab>('part');
  const [methodOpen, setMethodOpen] = useState(false);
  const [copiedUrl, setCopiedUrl] = useState(false);

  const [engine, setEngine] = useState<RenderEngine | null>(null);
  const [webgpuError, setWebgpuError] = useState<string | undefined>(undefined);
  const [stats, setStats] = useState<EngineStats>(INITIAL_STATS);

  // Undo / Redo stacks storing full scene snapshots
  const undoStackRef = useRef<SceneState[]>([]);
  const redoStackRef = useRef<SceneState[]>([]);
  const dragSnapshotRef = useRef<OpticalPart[] | null>(null);
  const [historyMeta, setHistoryMeta] = useState({ undo: 0, redo: 0 });
  const [importError, setImportError] = useState<string | null>(null);

  const syncHistoryMeta = useCallback(() => {
    setHistoryMeta({ undo: undoStackRef.current.length, redo: redoStackRef.current.length });
  }, []);

  const pushUndo = useCallback(
    (snapshot: SceneState) => {
      undoStackRef.current.push(cloneSceneState(snapshot));
      if (undoStackRef.current.length > 50) undoStackRef.current.shift();
      redoStackRef.current = [];
      syncHistoryMeta();
    },
    [syncHistoryMeta],
  );

  const handleEngineReady = useCallback((eng: RenderEngine, err?: string) => {
    setEngine(eng);
    setWebgpuError(err);
    setStats(eng.getStats());
  }, []);

  const handleStats = useCallback((st: EngineStats) => {
    setStats(st);
  }, []);

  const handleSelectPreset = useCallback(
    (id: string) => {
      if (id === 'custom') return;
      setScene((prev) => {
        pushUndo(prev);
        const next = loadPresetState(id, {
          backendPref: prev.settings.backendPref,
          photonsPerFrame: prev.settings.photonsPerFrame,
          snapMm: prev.settings.snapMm,
          ambientLevel: prev.settings.ambientLevel,
          gamutMap: prev.settings.gamutMap,
          toneMap: prev.settings.toneMap,
          screenGrid: prev.settings.screenGrid,
        });
        const focus =
          next.parts.find((p) => p.kind !== 'collimated-source' && p.kind !== 'point-source' && p.kind !== 'screen') ??
          next.parts[0];
        setSelectedPartId(focus?.id ?? null);
        return next;
      });
      setSceneVersion((v) => v + 1);
    },
    [pushUndo],
  );

  const handleUpdatePart = useCallback(
    (id: string, patch: Partial<OpticalPart>, commitHistory = true) => {
      setScene((prev) => {
        if (!commitHistory && !dragSnapshotRef.current) {
          dragSnapshotRef.current = prev.parts.map(clonePart);
        }
        if (commitHistory) {
          const snap = dragSnapshotRef.current ?? prev.parts;
          dragSnapshotRef.current = null;
          pushUndo({ ...prev, parts: snap });
        }
        const parts = prev.parts.map((p) =>
          p.id === id ? { ...p, ...patch, coating: patch.coating ? { ...p.coating, ...patch.coating } : p.coating } : p,
        );
        return { ...prev, parts };
      });
      setSceneVersion((v) => v + 1);
    },
    [pushUndo],
  );

  const handleAddPart = useCallback(
    (kind: PartKind) => {
      setScene((prev) => {
        if (prev.parts.length >= 24) return prev;
        pushUndo(prev);
        const p = createPart(kind);
        setSelectedPartId(p.id);
        setDockTab('part');
        return { ...prev, presetId: 'custom', parts: [...prev.parts, p] };
      });
      setSceneVersion((v) => v + 1);
    },
    [pushUndo],
  );

  const handleDuplicatePart = useCallback(
    (id: string) => {
      setScene((prev) => {
        if (prev.parts.length >= 24) return prev;
        const src = prev.parts.find((p) => p.id === id);
        if (!src) return prev;
        pushUndo(prev);
        const copy: OpticalPart = {
          ...clonePart(src),
          id: nextPartId(src.kind.slice(0, 3)),
          name: `${src.name} (copy)`,
          x: Math.min(580, src.x + 28),
        };
        setSelectedPartId(copy.id);
        return { ...prev, presetId: 'custom', parts: [...prev.parts, copy] };
      });
      setSceneVersion((v) => v + 1);
    },
    [pushUndo],
  );

  const handleDeletePart = useCallback(
    (id: string) => {
      setScene((prev) => {
        pushUndo(prev);
        const nextParts = prev.parts.filter((p) => p.id !== id);
        setSelectedPartId((cur) => (cur === id ? (nextParts[0]?.id ?? null) : cur));
        return { ...prev, presetId: 'custom', parts: nextParts };
      });
      setSceneVersion((v) => v + 1);
    },
    [pushUndo],
  );

  const handleUndo = useCallback(() => {
    const target = undoStackRef.current.pop();
    if (!target) return;
    redoStackRef.current.push(cloneSceneState(scene));
    syncHistoryMeta();
    setSelectedPartId((cur) => (target.parts.some((p) => p.id === cur) ? cur : (target.parts[0]?.id ?? null)));
    setScene(target);
    setSceneVersion((v) => v + 1);
    setCameraVersion((v) => v + 1);
  }, [scene, syncHistoryMeta]);

  const handleRedo = useCallback(() => {
    const target = redoStackRef.current.pop();
    if (!target) return;
    undoStackRef.current.push(cloneSceneState(scene));
    syncHistoryMeta();
    setSelectedPartId((cur) => (target.parts.some((p) => p.id === cur) ? cur : (target.parts[0]?.id ?? null)));
    setScene(target);
    setSceneVersion((v) => v + 1);
    setCameraVersion((v) => v + 1);
  }, [scene, syncHistoryMeta]);

  const handleExportScene = useCallback(() => {
    const blob = new Blob([encodeSceneToJson(scene)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `spectral-bench-${scene.presetId}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Revoking synchronously would cancel the download in Chromium
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }, [scene]);

  const handleImportScene = useCallback(
    (file: File) => {
      void file.text().then((text) => {
        const next = decodeSceneFromJson(text);
        if (!next) {
          setImportError(`Could not read a valid scene from ${file.name}`);
          return;
        }
        setImportError(null);
        pushUndo(scene);
        setScene(next);
        setSelectedPartId(next.parts[0]?.id ?? null);
        setSceneVersion((v) => v + 1);
        setCameraVersion((v) => v + 1);
      });
    },
    [scene, pushUndo],
  );

  const handleUpdateCamera = useCallback((camera: CameraState) => {
    setScene((prev) => ({ ...prev, camera }));
    setCameraVersion((v) => v + 1);
  }, []);

  const handleResetCamera = useCallback(() => {
    setScene((prev) => {
      const pr = PRESETS.find((p) => p.id === prev.presetId) ?? PRESETS[0];
      return { ...prev, camera: cloneCamera(pr.camera) };
    });
    setCameraVersion((v) => v + 1);
  }, []);

  const handleUpdateSettings = useCallback(
    (patch: Partial<RenderSettings>, resetPhotons = false, resetCamera = false) => {
      setScene((prev) => ({ ...prev, settings: { ...prev.settings, ...patch } }));
      if (resetPhotons) setSceneVersion((v) => v + 1);
      else if (resetCamera) setCameraVersion((v) => v + 1);
    },
    [],
  );

  const handleUpdateSplitPos = useCallback((splitPos: number) => {
    setScene((prev) => ({ ...prev, settings: { ...prev.settings, splitPos } }));
    setCameraVersion((v) => v + 1);
  }, []);

  const handleShare = useCallback(() => {
    const hash = encodeSceneToHash(scene);
    window.history.replaceState(null, '', hash);
    const fullUrl = `${window.location.origin}${window.location.pathname}${hash}`;
    void navigator.clipboard?.writeText(fullUrl).catch(() => {});
    setCopiedUrl(true);
    window.setTimeout(() => setCopiedUrl(false), 1800);
  }, [scene]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (e.shiftKey) handleRedo();
        else handleUndo();
      } else if (e.key === ' ') {
        e.preventDefault();
        handleUpdateSettings({ paused: !scene.settings.paused });
      } else if (e.key.toLowerCase() === 'r' && !e.metaKey && !e.ctrlKey) {
        handleResetCamera();
      } else if ((e.key === 'Delete' || e.key === 'Backspace') && selectedPartId) {
        handleDeletePart(selectedPartId);
      } else if (e.key >= '1' && e.key <= '6') {
        const idx = parseInt(e.key, 10) - 1;
        if (PRESETS[idx]) handleSelectPreset(PRESETS[idx].id);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [
    handleUndo,
    handleRedo,
    handleUpdateSettings,
    handleResetCamera,
    handleDeletePart,
    handleSelectPreset,
    scene.settings.paused,
    selectedPartId,
  ]);

  const selectedPart = scene.parts.find((p) => p.id === selectedPartId) ?? null;

  const tabs: { id: DockTab; label: string; icon: React.ReactNode }[] = [
    { id: 'part', label: 'Part', icon: <SlidersHorizontal className="w-3.5 h-3.5" /> },
    { id: 'screen', label: 'Screen', icon: <ScanLine className="w-3.5 h-3.5" /> },
    { id: 'verify', label: 'Verify', icon: <CheckCircle2 className="w-3.5 h-3.5" /> },
    { id: 'scene', label: 'Scene', icon: <Layers className="w-3.5 h-3.5" /> },
  ];

  return (
    <div className="w-screen h-screen flex flex-col bg-[#07090d] text-[#e5e9f0] overflow-hidden">
      {/* Subtle 1.5px spectral signature bar across very top edge */}
      <div className="h-[1.5px] w-full spectral-hairline shrink-0 opacity-85" />

      <TopBar
        presetId={scene.presetId}
        settings={scene.settings}
        stats={stats}
        webgpuError={webgpuError}
        canUndo={historyMeta.undo > 0}
        canRedo={historyMeta.redo > 0}
        dockOpen={dockOpen}
        copiedUrl={copiedUrl}
        onSelectPreset={handleSelectPreset}
        onToggleRays={() => handleUpdateSettings({ showRays: !scene.settings.showRays })}
        onToggleSplit={() => handleUpdateSettings({ splitRgb: !scene.settings.splitRgb }, false, true)}
        onTogglePause={() => handleUpdateSettings({ paused: !scene.settings.paused })}
        onResetAccum={() => setSceneVersion((v) => v + 1)}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onShare={handleShare}
        onToggleDock={() => setDockOpen((o) => !o)}
        onOpenMethod={() => setMethodOpen(true)}
      />

      <div className="relative flex-1 flex min-h-0 overflow-hidden">
        {/* Full-bleed 3D optical bench viewport */}
        <main className="relative flex-1 min-w-0 h-full">
          <Viewport
            scene={scene}
            selectedPartId={selectedPartId}
            sceneVersion={sceneVersion}
            cameraVersion={cameraVersion}
            onSelectPart={(id) => {
              setSelectedPartId(id);
              if (id) setDockTab('part');
            }}
            onUpdatePart={handleUpdatePart}
            onUpdateCamera={handleUpdateCamera}
            onUpdateSplitPos={handleUpdateSplitPos}
            onEngineReady={handleEngineReady}
            onStats={handleStats}
          />

          <RailBar
            parts={scene.parts}
            selectedPartId={selectedPartId}
            snapMm={scene.settings.snapMm}
            onSelectPart={(id) => {
              setSelectedPartId(id);
              setDockTab('part');
            }}
            onSlidePart={(id, x, commit) => handleUpdatePart(id, { x }, commit)}
            onAddPart={handleAddPart}
            onOpenMethod={() => setMethodOpen(true)}
          />
        </main>

        {/* Right collapsible Inspector Dock */}
        {dockOpen && (
          <aside className="w-[316px] shrink-0 h-full bg-[#0b0f17]/94 backdrop-blur-xl border-l border-slate-400/15 flex flex-col z-20">
            <nav className="grid grid-cols-4 border-b border-slate-700/40 shrink-0 bg-[#080b11]/70">
              {tabs.map((t) => {
                const active = dockTab === t.id;
                return (
                  <button
                    key={t.id}
                    onClick={() => setDockTab(t.id)}
                    className={`h-9 flex items-center justify-center gap-1 text-[11px] font-medium border-b-2 transition-colors cursor-pointer ${
                      active
                        ? 'border-sky-400 text-sky-200 bg-sky-500/10'
                        : 'border-transparent text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {t.icon}
                    <span>{t.label}</span>
                  </button>
                );
              })}
            </nav>

            <div className="flex-1 overflow-y-auto min-h-0">
              {dockTab === 'part' && (
                <PartInspector
                  part={selectedPart}
                  snapMm={scene.settings.snapMm}
                  onChangeSnap={(snapMm) => handleUpdateSettings({ snapMm })}
                  onUpdate={handleUpdatePart}
                  onDuplicate={handleDuplicatePart}
                  onDelete={handleDeletePart}
                />
              )}
              {dockTab === 'screen' && (
                <ScreenInspector
                  engine={engine}
                  parts={scene.parts}
                  settings={scene.settings}
                  active={dockTab === 'screen' && dockOpen}
                />
              )}
              {dockTab === 'verify' && <ValidationPanel engine={engine} />}
              {dockTab === 'scene' && (
                <ScenePanel
                  presetId={scene.presetId}
                  parts={scene.parts}
                  selectedPartId={selectedPartId}
                  settings={scene.settings}
                  stats={stats}
                  onSelectPart={(id) => {
                    setSelectedPartId(id);
                    setDockTab('part');
                  }}
                  onTogglePart={(id) => {
                    const p = scene.parts.find((item) => item.id === id);
                    if (p) handleUpdatePart(id, { enabled: !p.enabled }, true);
                  }}
                  onDeletePart={handleDeletePart}
                  onUpdateSettings={handleUpdateSettings}
                  onResetCamera={handleResetCamera}
                  onResetPreset={() =>
                    handleSelectPreset(scene.presetId === 'custom' ? 'prism-rainbow' : scene.presetId)
                  }
                  onExportScene={handleExportScene}
                  onImportScene={handleImportScene}
                  importError={importError}
                />
              )}
            </div>
          </aside>
        )}
      </div>

      <MethodModal open={methodOpen} stats={stats} webgpuError={webgpuError} onClose={() => setMethodOpen(false)} />
    </div>
  );
}

export default App;

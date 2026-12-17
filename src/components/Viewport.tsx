import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Camera } from 'lucide-react';
import { blobToDataUrl } from '../gpu/canvasCapture';
import { createRenderEngine } from '../gpu/createEngine';
import type { RenderEngine } from '../gpu/engineInterface';
import { wavelengthToCss } from '../physics/color';
import { buildOverlayRays } from '../physics/cpuTracer';
import { intersectScene } from '../physics/intersect';
import {
  cameraRayFromNdc,
  clamp,
  computeCameraFrame,
  dot3,
  projectWorldToScreen,
  scale3,
  sub3,
} from '../physics/math3d';
import type { CameraState, EngineStats, OpticalPart, SceneState } from '../physics/types';

interface ViewportProps {
  scene: SceneState;
  selectedPartId: string | null;
  sceneVersion: number; // increments on any optical edit (resets photons + camera)
  cameraVersion: number; // increments on camera/display-only edit (resets camera only)
  onSelectPart: (id: string | null) => void;
  onUpdatePart: (id: string, patch: Partial<OpticalPart>, commitHistory?: boolean) => void;
  onUpdateCamera: (cam: CameraState) => void;
  onUpdateSplitPos: (pos: number) => void;
  onEngineReady: (engine: RenderEngine, webgpuError?: string) => void;
  onStats: (stats: EngineStats) => void;
}

type DragMode =
  | { kind: 'none' }
  | { kind: 'orbit'; startX: number; startY: number; startCam: CameraState; moved: boolean }
  | { kind: 'pan'; startX: number; startY: number; startCam: CameraState }
  | {
      kind: 'slide';
      partId: string;
      startClientX: number;
      startWorldX: number;
      startWorldZ: number;
      moveZ: boolean;
      planeY: number;
      startHit: [number, number, number];
    }
  | { kind: 'split' };

// Pure memoization of wavelength → CSS color; safe to share across renders.
const wlColorCache = new Map<number, string>();

export const Viewport: React.FC<ViewportProps> = ({
  scene,
  selectedPartId,
  sceneVersion,
  cameraVersion,
  onSelectPart,
  onUpdatePart,
  onUpdateCamera,
  onUpdateSplitPos,
  onEngineReady,
  onStats,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const canvasSlotRef = useRef<HTMLDivElement | null>(null);
  const engineRef = useRef<RenderEngine | null>(null);
  const sceneRef = useRef(scene);
  const selectedRef = useRef(selectedPartId);
  const dragRef = useRef<DragMode>({ kind: 'none' });
  const isInteractingRef = useRef(false);

  const [size, setSize] = useState({ w: 960, h: 600 });
  const [initError, setInitError] = useState<string | null>(null);
  const [deviceLost, setDeviceLost] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const [hoverPartId, setHoverPartId] = useState<string | null>(null);
  const [dragReadout, setDragReadout] = useState<string | null>(null);
  const [dragKind, setDragKind] = useState<DragMode['kind']>('none');
  const [captureBusy, setCaptureBusy] = useState(false);
  const [captureError, setCaptureError] = useState<string | null>(null);

  // Mirror latest props into refs for use inside engine callbacks (not read during render)
  useEffect(() => {
    sceneRef.current = scene;
    selectedRef.current = selectedPartId;
  }, [scene, selectedPartId]);

  // Create / recreate render engine when backend preference changes
  useEffect(() => {
    let cancelled = false;
    const slot = canvasSlotRef.current;
    if (!slot) return;

    const makeCanvas = () => {
      slot.innerHTML = '';
      const c = document.createElement('canvas');
      c.style.width = '100%';
      c.style.height = '100%';
      c.style.display = 'block';
      slot.appendChild(c);
      return c;
    };

    setInitError(null);
    setDeviceLost(false);

    void createRenderEngine(makeCanvas, sceneRef.current.settings.backendPref)
      .then(({ engine, webgpuError }) => {
        if (cancelled) {
          engine.dispose();
          return;
        }
        engineRef.current = engine;
        const rect = hostRef.current?.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
        if (rect && rect.width > 0 && rect.height > 0) {
          engine.resize(rect.width * dpr, rect.height * dpr);
          setSize({ w: Math.round(rect.width), h: Math.round(rect.height) });
        }
        engine.updateScene(sceneRef.current, selectedRef.current, true, true);
        onEngineReady(engine, webgpuError);
      })
      .catch((err) => {
        if (!cancelled) {
          setInitError(err instanceof Error ? err.message : String(err));
        }
      });

    return () => {
      cancelled = true;
      if (engineRef.current) {
        engineRef.current.dispose();
        engineRef.current = null;
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [scene.settings.backendPref, reloadNonce]);

  // Resize observer
  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (!r || r.width < 16 || r.height < 16) return;
      setSize({ w: Math.round(r.width), h: Math.round(r.height) });
      const dpr = Math.min(window.devicePixelRatio || 1, isInteractingRef.current ? 1.0 : 1.5);
      engineRef.current?.resize(r.width * dpr, r.height * dpr);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Push optical edits (resets photon + camera accumulation)
  useEffect(() => {
    engineRef.current?.updateScene(scene, selectedPartId, true, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sceneVersion]);

  // Push camera / selection / display edits (preserves converged photon map!)
  useEffect(() => {
    engineRef.current?.updateScene(scene, selectedPartId, false, true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cameraVersion, selectedPartId]);

  // Push non-resetting display-only tweaks (exposure, tonemap, gamut, paused, photonsPerFrame)
  useEffect(() => {
    engineRef.current?.updateScene(scene, selectedPartId, false, false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    scene.settings.exposureEV,
    scene.settings.gamutMap,
    scene.settings.toneMap,
    scene.settings.paused,
    scene.settings.photonsPerFrame,
    scene.settings.screenGrid,
  ]);

  // Main animation loop
  useEffect(() => {
    let raf = 0;
    let lastT = performance.now();
    let lastUiStat = 0;

    const tick = (now: number) => {
      const dt = Math.min(100, Math.max(1, now - lastT));
      lastT = now;
      const eng = engineRef.current;
      if (eng) {
        eng.stepFrame(dt);
        if (now - lastUiStat >= 180) {
          lastUiStat = now;
          const st = eng.getStats();
          if (st.deviceLost) setDeviceLost(true);
          onStats(st);
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [onStats]);

  // Exact CPU preview rays for SVG overlay (recomputed only when optical parts / ray density / split change)
  const overlayRaysSpec = useMemo(() => {
    if (!scene.settings.showRays) return [];
    return buildOverlayRays(scene.parts, scene.settings.rayDensity, scene.settings.maxDepth, false);
  }, [scene.parts, scene.settings.showRays, scene.settings.rayDensity, scene.settings.maxDepth]);

  const overlayRaysRgb = useMemo(() => {
    if (!scene.settings.showRays || !scene.settings.splitRgb) return [];
    return buildOverlayRays(scene.parts, scene.settings.rayDensity, scene.settings.maxDepth, true);
  }, [
    scene.parts,
    scene.settings.showRays,
    scene.settings.rayDensity,
    scene.settings.maxDepth,
    scene.settings.splitRgb,
  ]);

  const camFrame = useMemo(() => computeCameraFrame(scene.camera, size.w, size.h), [scene.camera, size.w, size.h]);

  // Pre-cache CSS colors for wavelengths (pure memoization, shared across renders)
  const getWlColor = (wl: number) => {
    const key = Math.round(wl * 10);
    let c = wlColorCache.get(key);
    if (!c) {
      c = wavelengthToCss(wl, 0.35);
      wlColorCache.set(key, c);
    }
    return c;
  };

  // Helper: intersect pointer ray with horizontal plane y = planeY
  const intersectPlaneY = (clientX: number, clientY: number, planeY: number): [number, number, number] | null => {
    const rect = hostRef.current?.getBoundingClientRect();
    if (!rect) return null;
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    const ray = cameraRayFromNdc(computeCameraFrame(sceneRef.current.camera, rect.width, rect.height), ndcX, ndcY);
    if (Math.abs(ray.dir[1]) < 1e-5) return null;
    const t = (planeY - ray.origin[1]) / ray.dir[1];
    if (t <= 0) return null;
    return [ray.origin[0] + ray.dir[0] * t, planeY, ray.origin[2] + ray.dir[2] * t];
  };

  const pickPartAt = (clientX: number, clientY: number): OpticalPart | null => {
    const rect = hostRef.current?.getBoundingClientRect();
    if (!rect) return null;
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
    const ray = cameraRayFromNdc(computeCameraFrame(sceneRef.current.camera, rect.width, rect.height), ndcX, ndcY);
    const hit = intersectScene(ray, sceneRef.current.parts, false, 1.0, 4000);
    if (hit && hit.partIndex >= 0) {
      return sceneRef.current.parts[hit.partIndex];
    }
    return null;
  };

  const setInteractiveRes = (active: boolean) => {
    if (isInteractingRef.current === active) return;
    isInteractingRef.current = active;
    const rect = hostRef.current?.getBoundingClientRect();
    if (!rect || !engineRef.current) return;
    const dpr = active ? Math.min(window.devicePixelRatio || 1, 0.95) : Math.min(window.devicePixelRatio || 1, 1.5);
    engineRef.current.resize(rect.width * dpr, rect.height * dpr);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button === 1 || (e.button === 0 && e.shiftKey && !pickPartAt(e.clientX, e.clientY))) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setInteractiveRes(true);
      dragRef.current = {
        kind: 'pan',
        startX: e.clientX,
        startY: e.clientY,
        startCam: { ...scene.camera, target: [...scene.camera.target] },
      };
      setDragKind('pan');
      return;
    }
    if (e.button === 2) {
      e.currentTarget.setPointerCapture(e.pointerId);
      setInteractiveRes(true);
      dragRef.current = {
        kind: 'pan',
        startX: e.clientX,
        startY: e.clientY,
        startCam: { ...scene.camera, target: [...scene.camera.target] },
      };
      setDragKind('pan');
      return;
    }
    if (e.button !== 0) return;

    const picked = pickPartAt(e.clientX, e.clientY);
    if (picked && picked.id === selectedPartId) {
      // Dragging the already-selected part slides it along the optical rail (hold Shift to also adjust Z)
      const hitPt = intersectPlaneY(e.clientX, e.clientY, picked.y);
      if (hitPt) {
        e.currentTarget.setPointerCapture(e.pointerId);
        setInteractiveRes(true);
        dragRef.current = {
          kind: 'slide',
          partId: picked.id,
          startClientX: e.clientX,
          startWorldX: picked.x,
          startWorldZ: picked.z,
          moveZ: e.shiftKey || picked.kind === 'screen',
          planeY: picked.y,
          startHit: hitPt,
        };
        setDragKind('slide');
        return;
      }
    }

    e.currentTarget.setPointerCapture(e.pointerId);
    setInteractiveRes(true);
    dragRef.current = {
      kind: 'orbit',
      startX: e.clientX,
      startY: e.clientY,
      startCam: { ...scene.camera, target: [...scene.camera.target] },
      moved: false,
    };
    setDragKind('orbit');
  };

  const startGizmoSlide = (e: React.PointerEvent, part: OpticalPart, moveZ: boolean) => {
    e.stopPropagation();
    const hitPt = intersectPlaneY(e.clientX, e.clientY, part.y);
    if (!hitPt || !hostRef.current) return;
    hostRef.current.setPointerCapture(e.pointerId);
    setInteractiveRes(true);
    dragRef.current = {
      kind: 'slide',
      partId: part.id,
      startClientX: e.clientX,
      startWorldX: part.x,
      startWorldZ: part.z,
      moveZ,
      planeY: part.y,
      startHit: hitPt,
    };
    setDragKind('slide');
  };

  const startSplitDrag = (e: React.PointerEvent) => {
    e.stopPropagation();
    hostRef.current?.setPointerCapture(e.pointerId);
    dragRef.current = { kind: 'split' };
    setDragKind('split');
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (d.kind === 'none') {
      const picked = pickPartAt(e.clientX, e.clientY);
      setHoverPartId(picked ? picked.id : null);
      return;
    }

    if (d.kind === 'split') {
      const rect = hostRef.current?.getBoundingClientRect();
      if (!rect) return;
      const pos = clamp((e.clientX - rect.left) / rect.width, 0.08, 0.92);
      onUpdateSplitPos(pos);
      return;
    }

    if (d.kind === 'orbit') {
      const dx = e.clientX - d.startX;
      const dy = e.clientY - d.startY;
      if (Math.hypot(dx, dy) > 3) d.moved = true;
      onUpdateCamera({
        ...d.startCam,
        yaw: d.startCam.yaw - dx * 0.0065,
        pitch: clamp(d.startCam.pitch + dy * 0.006, 0.04, 1.48),
      });
      return;
    }

    if (d.kind === 'pan') {
      const dx = e.clientX - d.startX;
      const dy = e.clientY - d.startY;
      const frame = computeCameraFrame(d.startCam, size.w, size.h);
      const panScale = d.startCam.distance * 0.0014;
      const shiftR = scale3(frame.right, -dx * panScale);
      const shiftU = scale3(frame.up, dy * panScale);
      onUpdateCamera({
        ...d.startCam,
        target: [
          clamp(d.startCam.target[0] + shiftR[0] + shiftU[0], -100, 700),
          clamp(d.startCam.target[1] + shiftR[1] + shiftU[1], 10, 220),
          clamp(d.startCam.target[2] + shiftR[2] + shiftU[2], -260, 260),
        ],
      });
      return;
    }

    if (d.kind === 'slide') {
      const curPt = intersectPlaneY(e.clientX, e.clientY, d.planeY);
      if (!curPt) return;
      const snap = sceneRef.current.settings.snapMm;
      const applySnap = (v: number) => (snap > 0 ? Math.round(v / snap) * snap : Math.round(v * 10) / 10);
      const nx = clamp(applySnap(d.startWorldX + (curPt[0] - d.startHit[0])), -40, 620);
      const nz = d.moveZ ? clamp(applySnap(d.startWorldZ + (curPt[2] - d.startHit[2])), -220, 220) : d.startWorldZ;
      setDragReadout(d.moveZ ? `x ${nx.toFixed(1)} · z ${nz.toFixed(1)} mm` : `x ${nx.toFixed(1)} mm`);
      onUpdatePart(d.partId, { x: nx, z: nz }, false);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    dragRef.current = { kind: 'none' };
    setDragKind('none');
    setDragReadout(null);
    setInteractiveRes(false);

    if (d.kind === 'orbit' && !d.moved) {
      const picked = pickPartAt(e.clientX, e.clientY);
      onSelectPart(picked ? picked.id : null);
    } else if (d.kind === 'slide') {
      const p = sceneRef.current.parts.find((item) => item.id === d.partId);
      if (p) onUpdatePart(d.partId, { x: p.x, z: p.z }, true);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const factor = Math.exp(e.deltaY * 0.0011);
    onUpdateCamera({
      ...scene.camera,
      distance: clamp(scene.camera.distance * factor, 110, 1150),
    });
  };

  const handleCapture = async () => {
    const eng = engineRef.current;
    if (!eng || captureBusy) return;
    setCaptureBusy(true);
    setCaptureError(null);
    try {
      console.info('[capture] start');
      const blob = await eng.captureFrame();
      console.info('[capture] blob', blob?.size ?? null);
      if (!blob) {
        setCaptureError('Screenshot is not supported by this backend yet');
        return;
      }
      // Data-URL downloads are the pattern proven to work in headless CI (ScreenInspector)
      const url = await blobToDataUrl(blob);
      console.info('[capture] dataUrl', url.length);
      const a = document.createElement('a');
      a.href = url;
      a.download = `spectral-bench-${scene.presetId || 'custom'}-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
    } catch (err) {
      setCaptureError(err instanceof Error ? err.message : String(err));
    } finally {
      setCaptureBusy(false);
    }
  };

  // Project rail mm ticks (0..600)
  const railLabels = useMemo(() => {
    const out: { mm: number; x: number; y: number }[] = [];
    for (let mm = 0; mm <= 600; mm += 100) {
      const pr = projectWorldToScreen(camFrame, [mm, 12.5, 19], size.w, size.h);
      if (pr && pr.x > 10 && pr.x < size.w - 10 && pr.y > 10 && pr.y < size.h - 10) {
        out.push({ mm, x: pr.x, y: pr.y });
      }
    }
    return out;
  }, [camFrame, size.w, size.h]);

  const selectedPart = scene.parts.find((p) => p.id === selectedPartId) ?? null;
  const hoveredPart = scene.parts.find((p) => p.id === hoverPartId) ?? null;
  const selProj = selectedPart
    ? projectWorldToScreen(camFrame, [selectedPart.x, selectedPart.y, selectedPart.z], size.w, size.h)
    : null;
  const selXPlus = selectedPart
    ? projectWorldToScreen(camFrame, [selectedPart.x + 34, selectedPart.y, selectedPart.z], size.w, size.h)
    : null;
  const selZPlus = selectedPart
    ? projectWorldToScreen(camFrame, [selectedPart.x, selectedPart.y, selectedPart.z + 34], size.w, size.h)
    : null;
  const hovProj =
    hoveredPart && hoveredPart.id !== selectedPartId
      ? projectWorldToScreen(camFrame, [hoveredPart.x, hoveredPart.y + 42, hoveredPart.z], size.w, size.h)
      : null;

  const renderRayGroup = (rays: typeof overlayRaysSpec, keyPrefix: string) =>
    rays.map((seg, i) => {
      // Clip segment against camera near plane cleanly
      const dA = dot3(sub3(seg.from, camFrame.eye), camFrame.forward);
      const dB = dot3(sub3(seg.to, camFrame.eye), camFrame.forward);
      if (dA <= 1.5 && dB <= 1.5) return null;
      let a = seg.from;
      let b = seg.to;
      if (dA <= 1.5) {
        const t = (1.5 - dA) / (dB - dA);
        a = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
      } else if (dB <= 1.5) {
        const t = (1.5 - dB) / (dA - dB);
        b = [b[0] + (a[0] - b[0]) * t, b[1] + (a[1] - b[1]) * t, b[2] + (a[2] - b[2]) * t];
      }
      const pa = projectWorldToScreen(camFrame, a, size.w, size.h);
      const pb = projectWorldToScreen(camFrame, b, size.w, size.h);
      if (!pa || !pb) return null;
      const alpha = seg.isReflected ? clamp(seg.flux * 0.72, 0.14, 0.52) : clamp(seg.flux * 0.68, 0.22, 0.78);
      return (
        <line
          key={`${keyPrefix}-${i}`}
          x1={pa.x}
          y1={pa.y}
          x2={pb.x}
          y2={pb.y}
          stroke={getWlColor(seg.wavelengthNm)}
          strokeOpacity={alpha}
          strokeWidth={seg.isReflected ? 1.0 : 1.35}
          strokeDasharray={seg.isReflected ? '4 3' : undefined}
        />
      );
    });

  const splitPx = scene.settings.splitPos * size.w;
  const cursorClass =
    dragKind === 'orbit'
      ? 'cursor-grabbing'
      : dragKind === 'slide'
        ? 'cursor-ew-resize'
        : hoverPartId && hoverPartId === selectedPartId
          ? 'cursor-move'
          : hoverPartId
            ? 'cursor-pointer'
            : 'cursor-grab';

  return (
    <div
      ref={hostRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onWheel={handleWheel}
      onContextMenu={(e) => e.preventDefault()}
      className={`relative w-full h-full select-none overflow-hidden bg-[#07090d] ${cursorClass}`}
    >
      {/* Dedicated slot for raw WebGPU / WebGL2 / 2D canvas */}
      <div ref={canvasSlotRef} className="absolute inset-0 w-full h-full" />

      {/* Synchronized SVG overlay for exact rays, rail mm labels, and 3D drag gizmo */}
      <svg
        width={size.w}
        height={size.h}
        className="absolute inset-0 pointer-events-none"
        style={{ overflow: 'hidden' }}
      >
        <defs>
          <clipPath id="sb-clip-left">
            <rect x={0} y={0} width={splitPx} height={size.h} />
          </clipPath>
          <clipPath id="sb-clip-right">
            <rect x={splitPx} y={0} width={Math.max(0, size.w - splitPx)} height={size.h} />
          </clipPath>
        </defs>

        {scene.settings.showRays && !scene.settings.splitRgb && (
          <g style={{ mixBlendMode: 'screen' }}>{renderRayGroup(overlayRaysSpec, 'sp')}</g>
        )}
        {scene.settings.showRays && scene.settings.splitRgb && (
          <>
            <g clipPath="url(#sb-clip-left)" style={{ mixBlendMode: 'screen' }}>
              {renderRayGroup(overlayRaysSpec, 'spl')}
            </g>
            <g clipPath="url(#sb-clip-right)" style={{ mixBlendMode: 'screen' }}>
              {renderRayGroup(overlayRaysRgb, 'spr')}
            </g>
          </>
        )}

        {/* Rail mm scale labels */}
        <g className="font-mono-num" fontSize={10} fill="rgba(203, 213, 225, 0.58)" textAnchor="middle">
          {railLabels.map((l) => (
            <text key={l.mm} x={l.x} y={l.y}>
              {l.mm}
            </text>
          ))}
        </g>

        {/* Hovered part subtle name tag */}
        {hovProj && hoveredPart && (
          <g transform={`translate(${hovProj.x}, ${hovProj.y})`}>
            <rect
              x={-hoveredPart.name.length * 3.4 - 10}
              y={-18}
              width={hoveredPart.name.length * 6.8 + 20}
              height={18}
              rx={4}
              fill="rgba(10, 14, 21, 0.82)"
              stroke="rgba(148, 163, 184, 0.28)"
              strokeWidth={1}
            />
            <text x={0} y={-6} textAnchor="middle" fontSize={10} fill="#e2e8f0" fontFamily="var(--font-sans)">
              {hoveredPart.name}
            </text>
          </g>
        )}

        {/* Selected part 3D X/Z translation gizmo */}
        {selectedPart && selProj && selXPlus && (
          <g>
            <circle cx={selProj.x} cy={selProj.y} r={3.5} fill="#38bdf8" stroke="#07090d" strokeWidth={1.2} />
            <line x1={selProj.x} y1={selProj.y} x2={selXPlus.x} y2={selXPlus.y} stroke="#38bdf8" strokeWidth={2} />
            <g
              className="pointer-events-auto cursor-ew-resize"
              onPointerDown={(e) => startGizmoSlide(e, selectedPart, false)}
            >
              <circle
                cx={selXPlus.x}
                cy={selXPlus.y}
                r={8}
                fill="rgba(56, 189, 248, 0.22)"
                stroke="#38bdf8"
                strokeWidth={1.5}
              />
              <text
                x={selXPlus.x}
                y={selXPlus.y + 3}
                textAnchor="middle"
                fontSize={8.5}
                fontWeight={700}
                fill="#e0f2fe"
              >
                X
              </text>
            </g>
            {selZPlus && (
              <>
                <line
                  x1={selProj.x}
                  y1={selProj.y}
                  x2={selZPlus.x}
                  y2={selZPlus.y}
                  stroke="#94a3b8"
                  strokeWidth={1.4}
                  strokeDasharray="2 2"
                />
                <g
                  className="pointer-events-auto cursor-move"
                  onPointerDown={(e) => startGizmoSlide(e, selectedPart, true)}
                >
                  <circle
                    cx={selZPlus.x}
                    cy={selZPlus.y}
                    r={6.5}
                    fill="rgba(15, 23, 42, 0.78)"
                    stroke="#cbd5e1"
                    strokeWidth={1.2}
                  />
                  <text
                    x={selZPlus.x}
                    y={selZPlus.y + 2.8}
                    textAnchor="middle"
                    fontSize={7.5}
                    fontWeight={600}
                    fill="#f1f5f9"
                  >
                    Z
                  </text>
                </g>
              </>
            )}
          </g>
        )}
      </svg>

      {/* Dragging mm coordinate readout */}
      {dragReadout && selProj && (
        <div
          className="absolute pointer-events-none px-2 py-0.5 rounded bg-sky-950/90 border border-sky-400/50 text-sky-100 text-[11px] font-mono-num shadow-lg"
          style={{ left: clamp(selProj.x + 14, 12, size.w - 180), top: clamp(selProj.y - 34, 54, size.h - 40) }}
        >
          {dragReadout}
        </div>
      )}

      {/* Viewport screenshot (canvas only, not the SVG overlays) */}
      <button
        onClick={() => void handleCapture()}
        disabled={captureBusy}
        title="Save viewport screenshot (PNG)"
        className="absolute top-2 right-2 z-10 h-7 w-7 rounded-md bg-slate-900/70 border border-slate-700/50 text-slate-300 hover:text-white backdrop-blur flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-wait"
      >
        <Camera className="w-3.5 h-3.5" />
      </button>
      {captureError && (
        <div className="absolute top-11 right-2 z-10 px-2 py-1 rounded bg-rose-950/90 border border-rose-400/40 text-rose-100 text-[10px] max-w-60">
          {captureError}
        </div>
      )}

      {/* Spectral vs RGB draggable split divider & explicit labels */}
      {scene.settings.splitRgb && (
        <>
          <div className="absolute top-14 left-4 pointer-events-none flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#0b1018]/85 border border-sky-400/35 backdrop-blur-md text-[10px] font-medium tracking-wide text-sky-200">
            <span className="w-1.5 h-1.5 rounded-full bg-sky-400" />
            SPECTRAL · 380–780 nm CIE XYZ
          </div>
          <div className="absolute top-14 right-4 pointer-events-none flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-950/85 border border-amber-400/50 backdrop-blur-md text-[10px] font-medium tracking-wide text-amber-200">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
            RGB APPROXIMATION · 630 / 532 / 465 nm (NOT PHYSICAL)
          </div>
          <div
            onPointerDown={startSplitDrag}
            className="absolute top-12 bottom-16 w-6 -ml-3 cursor-col-resize flex items-center justify-center group"
            style={{ left: `${scene.settings.splitPos * 100}%` }}
            title="Drag to compare continuous spectral vs 3-channel RGB"
          >
            <div className="w-5 h-9 rounded-full bg-amber-400/90 border-2 border-[#07090d] shadow-lg flex flex-col items-center justify-center gap-0.5 group-hover:scale-110 transition-transform">
              <span className="w-2 h-[1.5px] bg-[#07090d] rounded" />
              <span className="w-2 h-[1.5px] bg-[#07090d] rounded" />
              <span className="w-2 h-[1.5px] bg-[#07090d] rounded" />
            </div>
          </div>
        </>
      )}

      {/* Error / device lost overlay */}
      {(initError || deviceLost) && (
        <div className="absolute inset-0 bg-[#07090d]/90 backdrop-blur-sm flex items-center justify-center p-6 z-20">
          <div className="max-w-md w-full rounded-xl bg-[#0f141d] border border-slate-700/60 p-5 text-center space-y-3">
            <h2 className="text-sm font-semibold text-slate-100">
              {deviceLost ? 'GPU Device Lost' : 'Renderer Initialization Failed'}
            </h2>
            <p className="text-xs text-slate-400 leading-relaxed font-mono-num break-words">
              {initError ?? 'The WebGPU or WebGL2 device was lost (e.g. driver reset or GPU watchdog).'}
            </p>
            <button
              onClick={() => setReloadNonce((n) => n + 1)}
              className="px-3.5 py-1.5 rounded-md bg-sky-500 hover:bg-sky-400 text-slate-950 text-xs font-semibold transition-colors cursor-pointer"
            >
              Reinitialize Engine
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

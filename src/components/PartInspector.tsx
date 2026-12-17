import React from 'react';
import { Copy, Eye, EyeOff, Trash2, Compass } from 'lucide-react';
import { spectrumLabel } from '../physics/color';
import { isGlassPart, isSourcePart } from '../physics/intersect';
import { GLASS_BY_ID, GLASS_CATALOG, METAL_INFO, abbeNumberVd, sellmeierN } from '../physics/materials';
import { DEG2RAD, RAD2DEG } from '../physics/math3d';
import type { CoatingType, GlassId, MetalId, OpticalPart, SpectrumType } from '../physics/types';

interface PartInspectorProps {
  part: OpticalPart | null;
  snapMm: number;
  onChangeSnap: (mm: number) => void;
  onUpdate: (id: string, patch: Partial<OpticalPart>, commit?: boolean) => void;
  onDuplicate: (id: string) => void;
  onDelete: (id: string) => void;
}

interface NumRowProps {
  label: string;
  unit?: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number, commit: boolean) => void;
}

const NumRow: React.FC<NumRowProps> = ({ label, unit, value, min, max, step, onChange }) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between gap-2 text-[11px]">
      <span className="text-slate-400">{label}</span>
      <div className="flex items-center gap-1">
        <input
          type="number"
          aria-label={label}
          value={Number(value.toFixed(2))}
          step={step}
          min={min}
          max={max}
          onChange={(e) => {
            const v = parseFloat(e.target.value);
            if (Number.isFinite(v)) onChange(Math.max(min, Math.min(max, v)), true);
          }}
          className="w-16 h-6 px-1.5 rounded bg-slate-950/80 border border-slate-700/60 text-right font-mono-num text-[11px] text-slate-100 focus:outline-none focus:border-sky-400"
        />
        {unit && <span className="text-[10px] font-mono-num text-slate-500 w-6">{unit}</span>}
      </div>
    </div>
    <input
      type="range"
      aria-label={`${label} slider`}
      className="lab-slider"
      min={min}
      max={max}
      step={step}
      value={Math.max(min, Math.min(max, value))}
      onChange={(e) => onChange(parseFloat(e.target.value), false)}
      onPointerUp={(e) => onChange(parseFloat((e.target as HTMLInputElement).value), true)}
    />
  </div>
);

const SPECTRA: SpectrumType[] = ['d65', 'equal-energy', 'blackbody-3200k', 'laser-450', 'laser-532', 'laser-650'];

export const PartInspector: React.FC<PartInspectorProps> = ({
  part,
  snapMm,
  onChangeSnap,
  onUpdate,
  onDuplicate,
  onDelete,
}) => {
  if (!part) {
    return (
      <div className="p-4 text-center space-y-2 mt-10">
        <p className="text-xs text-slate-300 font-medium">No optical element selected</p>
        <p className="text-[11px] text-slate-500 leading-relaxed">
          Click any part in the 3D bench or on the bottom millimeter rail track to inspect and edit its pose, glass, or
          thin-film coating.
        </p>
      </div>
    );
  }

  const update = (patch: Partial<OpticalPart>, commit = true) => onUpdate(part.id, patch, commit);
  const updateCoating = (patch: Partial<OpticalPart['coating']>, commit = true) =>
    update({ coating: { ...part.coating, ...patch } }, commit);

  const stepPos = snapMm > 0 ? snapMm : 0.5;
  const isLens = part.kind === 'biconvex-lens' || part.kind === 'plano-convex-lens' || part.kind === 'concave-lens';
  const isPrism = part.kind === 'equilateral-prism' || part.kind === 'right-angle-prism';
  const isMirror = part.kind === 'flat-mirror' || part.kind === 'concave-mirror';
  const isGlass = isGlassPart(part);

  // Compute paraxial focal length f_d for lenses using thick-lens Gullstrand formula
  let lensFocalInfo: string | null = null;
  if (isLens) {
    const nd = sellmeierN(GLASS_BY_ID[part.glass], 587.5618);
    const invR1 = Math.abs(part.r1) > 1e-3 ? 1 / part.r1 : 0;
    const invR2 = Math.abs(part.r2) > 1e-3 ? 1 / part.r2 : 0;
    const phi = (nd - 1) * (invR1 - invR2 + ((nd - 1) * part.thickness * invR1 * invR2) / nd);
    lensFocalInfo = Math.abs(phi) > 1e-6 ? `${(1 / phi).toFixed(2)} mm` : '∞';
  } else if (part.kind === 'ball-lens') {
    const nd = sellmeierN(GLASS_BY_ID[part.glass], 587.5618);
    const efl = (nd * part.diameter) / (4 * (nd - 1));
    lensFocalInfo = `${efl.toFixed(2)} mm (EFL)`;
  }

  const snapMinDev = () => {
    const nd = sellmeierN(GLASS_BY_ID[part.glass], 587.5618);
    const halfA = part.apexAngle * 0.5 * DEG2RAD;
    const s = nd * Math.sin(halfA);
    if (s >= 0.999) return;
    const iMinDeg = Math.asin(s) * RAD2DEG;
    const yawDeg = 180 + (iMinDeg - part.apexAngle * 0.5);
    update({ yaw: Math.round(yawDeg * 100) / 100 }, true);
  };

  return (
    <div className="p-3 space-y-4">
      {/* Header row */}
      <div className="space-y-2">
        <div className="flex items-center gap-1.5">
          <input
            type="text"
            aria-label="Part name"
            value={part.name}
            onChange={(e) => update({ name: e.target.value }, false)}
            onBlur={() => update({ name: part.name }, true)}
            className="flex-1 min-w-0 h-7 px-2 rounded-md bg-slate-950/70 border border-slate-700/50 text-xs font-medium text-slate-100 focus:outline-none focus:border-sky-400"
          />
          <button
            onClick={() => update({ enabled: !part.enabled }, true)}
            title={part.enabled ? 'Disable part' : 'Enable part'}
            className="h-7 w-7 rounded-md bg-slate-900 border border-slate-700/50 text-slate-300 hover:text-white flex items-center justify-center cursor-pointer"
          >
            {part.enabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5 text-slate-500" />}
          </button>
          <button
            onClick={() => onDuplicate(part.id)}
            title="Duplicate part"
            className="h-7 w-7 rounded-md bg-slate-900 border border-slate-700/50 text-slate-300 hover:text-white flex items-center justify-center cursor-pointer"
          >
            <Copy className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => onDelete(part.id)}
            title="Delete part"
            className="h-7 w-7 rounded-md bg-slate-900 border border-slate-700/50 text-rose-300 hover:bg-rose-950/60 hover:border-rose-500/50 flex items-center justify-center cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="flex items-center justify-between text-[10px] text-slate-500">
          <span className="uppercase tracking-wider font-medium">{part.kind.replace(/-/g, ' ')}</span>
          <div className="flex items-center gap-1">
            <span>Snap:</span>
            {[0, 1, 5].map((s) => (
              <button
                key={s}
                onClick={() => onChangeSnap(s)}
                className={`px-1.5 py-0.5 rounded font-mono-num cursor-pointer ${
                  snapMm === s
                    ? 'bg-sky-500/25 text-sky-200 border border-sky-400/40'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {s === 0 ? 'Off' : `${s}mm`}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Pose on rail */}
      <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
        <div className="flex items-center justify-between">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Pose</h3>
          {Math.abs(part.z) > 0.05 && (
            <button
              onClick={() => update({ z: 0 }, true)}
              className="text-[10px] text-sky-400 hover:text-sky-300 cursor-pointer"
            >
              Center on rail (z=0)
            </button>
          )}
        </div>
        <NumRow
          label="Rail X"
          unit="mm"
          value={part.x}
          min={-40}
          max={620}
          step={stepPos}
          onChange={(x, c) => update({ x }, c)}
        />
        <NumRow
          label="Lateral Z"
          unit="mm"
          value={part.z}
          min={-220}
          max={220}
          step={stepPos}
          onChange={(z, c) => update({ z }, c)}
        />
        <NumRow
          label="Height Y"
          unit="mm"
          value={part.y}
          min={12}
          max={180}
          step={stepPos}
          onChange={(y, c) => update({ y }, c)}
        />
        <NumRow
          label="Yaw"
          unit="deg"
          value={part.yaw}
          min={-180}
          max={360}
          step={0.1}
          onChange={(yaw, c) => update({ yaw }, c)}
        />
        <NumRow
          label="Tilt"
          unit="deg"
          value={part.tilt}
          min={-90}
          max={90}
          step={0.5}
          onChange={(tilt, c) => update({ tilt }, c)}
        />

        {part.kind === 'equilateral-prism' && (
          <button
            onClick={snapMinDev}
            className="w-full h-7 rounded-md bg-sky-500/15 hover:bg-sky-500/25 border border-sky-400/40 text-sky-200 text-[11px] font-medium flex items-center justify-center gap-1.5 cursor-pointer"
          >
            <Compass className="w-3.5 h-3.5" />
            Set Minimum Deviation Yaw (587.6 nm)
          </button>
        )}
      </section>

      {/* Source controls */}
      {isSourcePart(part) && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Light Source</h3>
          <div className="space-y-1">
            <label className="text-[11px] text-slate-400 block">Spectrum</label>
            <select
              aria-label="Light spectrum"
              value={part.spectrum}
              onChange={(e) => update({ spectrum: e.target.value as SpectrumType }, true)}
              className="w-full h-7 px-2 rounded-md bg-slate-950/80 border border-slate-700/60 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
            >
              {SPECTRA.map((s) => (
                <option key={s} value={s} className="bg-[#0b0f17]">
                  {spectrumLabel(s)}
                </option>
              ))}
            </select>
          </div>
          <NumRow
            label="Radiant Power"
            unit="W"
            value={part.power}
            min={0.1}
            max={300}
            step={0.5}
            onChange={(power, c) => update({ power }, c)}
          />
          {part.kind === 'collimated-source' ? (
            <>
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-slate-400">Aperture Shape</span>
                <div className="flex rounded-md overflow-hidden border border-slate-700/60">
                  {(['circle', 'rect'] as const).map((sh) => (
                    <button
                      key={sh}
                      onClick={() => update({ beamShape: sh }, true)}
                      className={`px-2.5 py-0.5 text-[10px] capitalize cursor-pointer ${
                        part.beamShape === sh ? 'bg-sky-500/25 text-sky-200' : 'bg-slate-950 text-slate-400'
                      }`}
                    >
                      {sh}
                    </button>
                  ))}
                </div>
              </div>
              <NumRow
                label="Beam Width"
                unit="mm"
                value={part.beamWidth}
                min={0.5}
                max={90}
                step={0.5}
                onChange={(beamWidth, c) => update({ beamWidth }, c)}
              />
              <NumRow
                label="Beam Height"
                unit="mm"
                value={part.beamHeight}
                min={0.5}
                max={90}
                step={0.5}
                onChange={(beamHeight, c) => update({ beamHeight }, c)}
              />
              <NumRow
                label="Divergence ½∠"
                unit="deg"
                value={part.halfAngle}
                min={0}
                max={15}
                step={0.05}
                onChange={(halfAngle, c) => update({ halfAngle }, c)}
              />
            </>
          ) : (
            <>
              <NumRow
                label="Cone Half-Angle"
                unit="deg"
                value={part.halfAngle}
                min={1}
                max={85}
                step={0.5}
                onChange={(halfAngle, c) => update({ halfAngle }, c)}
              />
              <label className="flex items-center justify-between text-[11px] text-slate-300 cursor-pointer pt-0.5">
                <span>MIS toward first element</span>
                <input
                  type="checkbox"
                  checked={part.importanceSample}
                  onChange={(e) => update({ importanceSample: e.target.checked }, true)}
                  className="accent-sky-400"
                />
              </label>
            </>
          )}
        </section>
      )}

      {/* Slit / Aperture */}
      {part.kind === 'slit' && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Slit Geometry</h3>
          <NumRow
            label="Slit Width"
            unit="mm"
            value={part.slitWidth}
            min={0.2}
            max={30}
            step={0.2}
            onChange={(slitWidth, c) => update({ slitWidth }, c)}
          />
          <NumRow
            label="Slit Height"
            unit="mm"
            value={part.slitHeight}
            min={2}
            max={70}
            step={1}
            onChange={(slitHeight, c) => update({ slitHeight }, c)}
          />
          <NumRow
            label="Plate Size"
            unit="mm"
            value={part.outerSize}
            min={30}
            max={120}
            step={2}
            onChange={(outerSize, c) => update({ outerSize }, c)}
          />
        </section>
      )}

      {part.kind === 'aperture-stop' && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Iris Aperture</h3>
          <NumRow
            label="Open Diameter"
            unit="mm"
            value={part.diameter}
            min={1}
            max={part.outerSize - 4}
            step={0.5}
            onChange={(diameter, c) => update({ diameter }, c)}
          />
          <NumRow
            label="Outer Diameter"
            unit="mm"
            value={part.outerSize}
            min={24}
            max={120}
            step={2}
            onChange={(outerSize, c) => update({ outerSize }, c)}
          />
        </section>
      )}

      {/* Prism */}
      {isPrism && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Prism Geometry</h3>
          <NumRow
            label={part.kind === 'equilateral-prism' ? 'Side Length' : 'Leg Length'}
            unit="mm"
            value={part.size}
            min={16}
            max={110}
            step={1}
            onChange={(size, c) => update({ size }, c)}
          />
          <NumRow
            label="Height"
            unit="mm"
            value={part.height}
            min={16}
            max={110}
            step={1}
            onChange={(height, c) => update({ height }, c)}
          />
          {part.kind === 'equilateral-prism' && (
            <NumRow
              label="Apex Angle"
              unit="deg"
              value={part.apexAngle}
              min={30}
              max={75}
              step={0.5}
              onChange={(apexAngle, c) => update({ apexAngle }, c)}
            />
          )}
        </section>
      )}

      {/* Lens */}
      {isLens && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <div className="flex items-center justify-between">
            <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Lens CSG (0 = flat)</h3>
            {lensFocalInfo && <span className="text-[10px] font-mono-num text-sky-300">f_d = {lensFocalInfo}</span>}
          </div>
          <NumRow
            label="Front Radius R1"
            unit="mm"
            value={part.r1}
            min={-400}
            max={400}
            step={1}
            onChange={(r1, c) => update({ r1 }, c)}
          />
          <NumRow
            label="Back Radius R2"
            unit="mm"
            value={part.r2}
            min={-400}
            max={400}
            step={1}
            onChange={(r2, c) => update({ r2 }, c)}
          />
          <NumRow
            label="Center Thickness"
            unit="mm"
            value={part.thickness}
            min={0.5}
            max={40}
            step={0.2}
            onChange={(thickness, c) => update({ thickness }, c)}
          />
          <NumRow
            label="Diameter"
            unit="mm"
            value={part.diameter}
            min={8}
            max={100}
            step={1}
            onChange={(diameter, c) => update({ diameter }, c)}
          />
        </section>
      )}

      {part.kind === 'ball-lens' && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <div className="flex items-center justify-between">
            <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Ball Lens</h3>
            {lensFocalInfo && <span className="text-[10px] font-mono-num text-sky-300">{lensFocalInfo}</span>}
          </div>
          <NumRow
            label="Diameter"
            unit="mm"
            value={part.diameter}
            min={6}
            max={90}
            step={1}
            onChange={(diameter, c) => update({ diameter }, c)}
          />
        </section>
      )}

      {/* Mirror */}
      {isMirror && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <div className="flex items-center justify-between">
            <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Mirror</h3>
            {part.kind === 'concave-mirror' && (
              <span className="text-[10px] font-mono-num text-sky-300">
                f = {(Math.abs(part.r1) / 2).toFixed(1)} mm
              </span>
            )}
          </div>
          <div className="space-y-1">
            <label className="text-[11px] text-slate-400 block">Reflective Metal</label>
            <select
              aria-label="Reflective metal"
              value={part.metal}
              onChange={(e) => update({ metal: e.target.value as MetalId }, true)}
              className="w-full h-7 px-2 rounded-md bg-slate-950/80 border border-slate-700/60 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
            >
              {(['aluminum', 'silver', 'ideal'] as MetalId[]).map((m) => (
                <option key={m} value={m} className="bg-[#0b0f17]">
                  {METAL_INFO[m].name}
                </option>
              ))}
            </select>
            <p className="text-[9.5px] text-slate-500">{METAL_INFO[part.metal].source}</p>
          </div>
          {part.kind === 'concave-mirror' && (
            <NumRow
              label="Radius R"
              unit="mm"
              value={Math.abs(part.r1)}
              min={30}
              max={600}
              step={2}
              onChange={(r1, c) => update({ r1 }, c)}
            />
          )}
          <NumRow
            label="Diameter"
            unit="mm"
            value={part.diameter}
            min={12}
            max={140}
            step={2}
            onChange={(diameter, c) => update({ diameter }, c)}
          />
        </section>
      )}

      {/* Soap Film */}
      {part.kind === 'soap-film' && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Thin Soap Film (Airy)</h3>
          <NumRow
            label="Ring Diameter"
            unit="mm"
            value={part.diameter}
            min={16}
            max={120}
            step={2}
            onChange={(diameter, c) => update({ diameter }, c)}
          />
          <NumRow
            label="Center Thickness"
            unit="nm"
            value={part.coating.thicknessNm}
            min={100}
            max={1500}
            step={5}
            onChange={(thicknessNm, c) => updateCoating({ thicknessNm }, c)}
          />
          <NumRow
            label="Vertical Gradient"
            unit="nm"
            value={part.coating.gradientNm ?? 0}
            min={0}
            max={1000}
            step={10}
            onChange={(gradientNm, c) => updateCoating({ gradientNm }, c)}
          />
          <NumRow
            label="Film Index n"
            unit=""
            value={part.coating.index}
            min={1.15}
            max={2.2}
            step={0.005}
            onChange={(index, c) => updateCoating({ index }, c)}
          />
        </section>
      )}

      {/* Screen */}
      {part.kind === 'screen' && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">Measurement Screen</h3>
          <NumRow
            label="Width"
            unit="mm"
            value={part.width}
            min={30}
            max={320}
            step={2}
            onChange={(width, c) => update({ width }, c)}
          />
          <NumRow
            label="Height"
            unit="mm"
            value={part.height}
            min={30}
            max={240}
            step={2}
            onChange={(height, c) => update({ height }, c)}
          />
          <div className="flex gap-1.5 pt-1">
            <button
              onClick={() => update({ tilt: 0 }, true)}
              className="flex-1 h-6 rounded bg-slate-900 border border-slate-700/60 text-[10px] text-slate-300 hover:text-white cursor-pointer"
            >
              Vertical
            </button>
            <button
              onClick={() => update({ tilt: -90, yaw: 0 }, true)}
              className="flex-1 h-6 rounded bg-slate-900 border border-slate-700/60 text-[10px] text-slate-300 hover:text-white cursor-pointer"
            >
              Horizontal (Up)
            </button>
          </div>
        </section>
      )}

      {/* Glass material & coating */}
      {isGlass && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Optical Glass (Sellmeier)
          </h3>
          <select
            aria-label="Optical glass"
            value={part.glass}
            onChange={(e) => update({ glass: e.target.value as GlassId }, true)}
            className="w-full h-7 px-2 rounded-md bg-slate-950/80 border border-slate-700/60 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
          >
            {GLASS_CATALOG.map((g) => (
              <option key={g.id} value={g.id} className="bg-[#0b0f17]">
                {g.name}
              </option>
            ))}
          </select>
          <div className="flex items-center justify-between text-[10px] font-mono-num text-slate-400 bg-slate-950/50 rounded px-2 py-1 border border-slate-800/70">
            <span>n_d = {sellmeierN(GLASS_BY_ID[part.glass], 587.5618).toFixed(4)}</span>
            <span>V_d = {abbeNumberVd(GLASS_BY_ID[part.glass]).toFixed(2)}</span>
          </div>
          <p className="text-[9.5px] text-slate-500 leading-snug">{GLASS_BY_ID[part.glass].source}</p>
          <NumRow
            label="Absorption Scale"
            unit="×"
            value={part.absorptionScale}
            min={0}
            max={25}
            step={0.1}
            onChange={(absorptionScale, c) => update({ absorptionScale }, c)}
          />
        </section>
      )}

      {/* Thin-film coating (for glass & mirrors) */}
      {(isGlass || isMirror) && (
        <section className="space-y-2.5 pt-2 border-t border-slate-700/35">
          <h3 className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Thin-Film Coating (Airy)
          </h3>
          <select
            aria-label="Thin-film coating"
            value={part.coating.type}
            onChange={(e) => {
              const type = e.target.value as CoatingType;
              if (type === 'mgf2-550') updateCoating({ type, thicknessNm: 99.64, index: 1.38 }, true);
              else updateCoating({ type }, true);
            }}
            className="w-full h-7 px-2 rounded-md bg-slate-950/80 border border-slate-700/60 text-xs text-slate-100 focus:outline-none focus:border-sky-400"
          >
            <option value="none" className="bg-[#0b0f17]">
              Uncoated (Bare)
            </option>
            <option value="mgf2-550" className="bg-[#0b0f17]">
              MgF₂ λ/4 @ 550 nm (n = 1.38)
            </option>
            <option value="custom-film" className="bg-[#0b0f17]">
              Custom Single-Layer Film
            </option>
          </select>
          {part.coating.type === 'custom-film' && (
            <>
              <NumRow
                label="Thickness"
                unit="nm"
                value={part.coating.thicknessNm}
                min={10}
                max={1500}
                step={5}
                onChange={(thicknessNm, c) => updateCoating({ thicknessNm }, c)}
              />
              <NumRow
                label="Film Index n"
                unit=""
                value={part.coating.index}
                min={1.1}
                max={2.5}
                step={0.01}
                onChange={(index, c) => updateCoating({ index }, c)}
              />
            </>
          )}
        </section>
      )}
    </div>
  );
};

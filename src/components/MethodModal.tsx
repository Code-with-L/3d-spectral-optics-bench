import React, { useEffect, useId, useRef } from 'react';
import { X } from 'lucide-react';
import { GLASS_CATALOG, METAL_INFO } from '../physics/materials';
import type { EngineStats } from '../physics/types';

interface MethodModalProps {
  open: boolean;
  stats: EngineStats;
  webgpuError?: string;
  onClose: () => void;
}

export const MethodModal: React.FC<MethodModalProps> = ({ open, stats, webgpuError, onClose }) => {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const restoreFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  const titleId = useId();

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    if (!open) return;
    restoreFocusRef.current = document.activeElement as HTMLElement | null;
    const dialog = dialogRef.current;
    dialog?.focus();

    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onCloseRef.current();
        return;
      }
      if (e.key !== 'Tab' || !dialog) return;
      const focusables = dialog.querySelectorAll<HTMLElement>(
        'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
      );
      if (focusables.length === 0) return;
      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('keydown', onKey);
      restoreFocusRef.current?.focus();
    };
  }, [open]);

  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        className="w-full max-w-2xl max-h-[85vh] overflow-y-auto rounded-2xl bg-[#0d1119] border border-slate-600/35 shadow-2xl p-5 space-y-4 text-xs text-slate-300 leading-relaxed outline-none"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-700/40 pb-3">
          <div>
            <h2 id={titleId} className="text-base font-semibold text-slate-100 tracking-tight">
              Spectral Bench — Method, Physics &amp; Limits
            </h2>
            <p className="text-[11px] text-slate-400 mt-0.5">
              Zero rendering engine · Raw WebGPU WGSL + Milestone 7 WebGL2 GLSL ES 3.00 fallback · Analytic
              intersections
            </p>
          </div>
          <button
            onClick={onClose}
            aria-label="Close method dialog"
            className="h-7 w-7 rounded-md bg-slate-900 border border-slate-700/60 text-slate-300 hover:text-white flex items-center justify-center cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        {/* Active backend status */}
        <div className="rounded-lg bg-slate-950/75 border border-slate-700/50 p-3 space-y-1">
          <div className="text-[10.5px] uppercase tracking-wider font-semibold text-sky-300">Active Backend</div>
          <div className="font-mono-num text-[11px] text-slate-100">{stats.backendNote}</div>
          {webgpuError && stats.backend !== 'webgpu' && (
            <div className="text-[10.5px] text-amber-300/90 mt-1">
              WebGPU notice: {webgpuError}. Running fallback with the identical physical equations at reduced photon
              throughput.
            </div>
          )}
        </div>

        {/* Architecture & Estimator Maths */}
        <section className="space-y-1.5">
          <h3 className="text-[11px] uppercase tracking-wider font-semibold text-slate-100">
            1. Rendering Architecture &amp; Estimator Maths
          </h3>
          <ul className="list-disc pl-4 space-y-1 text-slate-300">
            <li>
              <strong>Forward Photon Tracing (Core Pass):</strong> Emits photons from optical sources in millimetres
              (mm) with continuous 64-stratum stratified wavelengths over{' '}
              <code className="font-mono-num text-sky-200">[380, 780] nm</code>. Point sources use one-sample
              balance-heuristic MIS (<code className="font-mono-num">80%</code> bounding cone toward the nearest
              downstream element, <code className="font-mono-num">20%</code> source cone).
            </li>
            <li>
              <strong>Fixed-Point Atomic Splatting (WebGPU):</strong> Because WGSL has no float atomics, each dispatch
              splats dimensionless normalized flux (<code className="font-mono-num">Φ_norm ≈ 1</code>) scaled by{' '}
              <code className="font-mono-num">2¹⁴ = 16,384</code> into{' '}
              <code className="font-mono-num">atomic&lt;u32&gt;</code> buffers (capped at{' '}
              <code className="font-mono-num">≤ 65,536</code> photons per dispatch, so even a razor-sharp single-pixel
              focus peaks at <code className="font-mono-num">2.15 × 10⁹ &lt; 2³² − 1</code>) with an explicit{' '}
              <code className="font-mono-num">0xE0000000</code> overflow guard. A resolve compute pass immediately
              flushes splats into <code className="font-mono-num">vec4&lt;f32&gt;</code> irradiance buffers scaled by{' '}
              <code className="font-mono-num">P_total / A_px</code> (<code className="font-mono-num">W/mm²</code>).
            </li>
            <li>
              <strong>Flux vs. Radiance &amp; Zero Double-Counting:</strong> Forward photons carry <em>flux</em> (W), so
              refracting across <code className="font-mono-num">n_i → n_t</code> applies no{' '}
              <code className="font-mono-num">(n_t/n_i)²</code> factor. The progressive 3D camera path tracer carries{' '}
              <em>radiance</em> <code className="font-mono-num">L</code> (applying{' '}
              <code className="font-mono-num">(n_t/n_i)²</code> through glass), follows exact per-wavelength specular
              paths, and reads photon-traced irradiance <code className="font-mono-num">E</code> on diffuse surfaces
              (screen &amp; bench) as <code className="font-mono-num">(ρ/π)·E</code>. Optical bench sources are never
              directly evaluated on diffuse hits.
            </li>
            <li>
              <strong>Termination:</strong> Unbiased Russian roulette begins at depth 5; paths reaching{' '}
              <code className="font-mono-num">maxDepth</code> record their remaining flux in the live{' '}
              <em>depth-cap loss</em> readout.
            </li>
          </ul>
        </section>

        {/* Colour & Out-of-gamut */}
        <section className="space-y-1.5">
          <h3 className="text-[11px] uppercase tracking-wider font-semibold text-slate-100">
            2. Colour Pipeline &amp; Out-of-Gamut Handling
          </h3>
          <p>
            Every photon converts to linear CIE 1931 2° XYZ via the <strong>Wyman, Sloan &amp; Shirley (2013)</strong>{' '}
            multi-lobe piecewise Gaussian fit, normalised by{' '}
            <code className="font-mono-num">∫₃₈₀⁷⁸⁰ ȳ(λ) dλ = 106.8569 nm</code> so{' '}
            <code className="font-mono-num">1 W/mm²</code> of equal-energy white gives{' '}
            <code className="font-mono-num">Y = 1.0</code>. Linear XYZ converts to linear sRGB via the IEC 61966-2-1 D65
            matrix.
          </p>
          <p>
            Because monochromatic spectral colours lie outside the sRGB gamut triangle (producing negative linear
            channels), naive clamping distorts hue and inflates brightness. By default,{' '}
            <strong>Preserve Y (Desaturate)</strong> moves any negative-channel linear RGB colour strictly along the
            segment toward the achromatic point <code className="font-mono-num">(Y, Y, Y)</code> until{' '}
            <code className="font-mono-num">min(R, G, B) = 0</code>, preserving CIE luminance{' '}
            <code className="font-mono-num">Y</code> and dominant hue toward D65 before exposure, optional soft Reinhard
            highlight roll-off, and exact IEC sRGB OETF encoding.
          </p>
        </section>

        {/* Explicit physical limits */}
        <section className="space-y-1.5 rounded-lg bg-amber-950/20 border border-amber-500/25 p-3">
          <h3 className="text-[11px] uppercase tracking-wider font-semibold text-amber-200">
            3. Physical Model Limits
          </h3>
          <p className="text-amber-100/85">
            <strong>Geometric optics only · Unpolarised transport · No diffraction</strong> (slits and irises do not
            produce Fraunhofer/Airy rings) · <strong>No interference except inside single-layer thin films</strong>{' '}
            (exact complex-amplitude Airy reflectance with <em>s</em> and <em>p</em> polarisations computed separately
            and averaged) · <strong>Sapphire uses the ordinary ray (o-ray) only</strong> (no birefringence) · Relative
            air refractive index assumed <code className="font-mono-num">n_air = 1.0</code> (matching SCHOTT datasheet
            convention at 20 °C, 1 atm).
          </p>
        </section>

        {/* Material Citations */}
        <section className="space-y-1.5">
          <h3 className="text-[11px] uppercase tracking-wider font-semibold text-slate-100">
            4. Material Data &amp; Citations
          </h3>
          <div className="grid sm:grid-cols-2 gap-1.5 text-[10.5px]">
            {GLASS_CATALOG.map((g) => (
              <div key={g.id} className="rounded bg-slate-950/60 border border-slate-800/80 p-2">
                <div className="text-slate-100 font-medium">{g.name}</div>
                <div className="text-slate-400 text-[10px]">{g.source}</div>
              </div>
            ))}
            {(['aluminum', 'silver'] as const).map((m) => (
              <div key={m} className="rounded bg-slate-950/60 border border-slate-800/80 p-2">
                <div className="text-slate-100 font-medium">{METAL_INFO[m].name}</div>
                <div className="text-slate-400 text-[10px]">{METAL_INFO[m].source}</div>
              </div>
            ))}
          </div>
          <p className="text-[10px] text-slate-500">
            Illuminant D65: ISO/CIE 11664-2 (5 nm tabulated). Blackbody: Planck law with CODATA 2018{' '}
            <code className="font-mono-num">c₂ = 1.438777 × 10⁷ nm·K</code>.
          </p>
        </section>
      </div>
    </div>
  );
};

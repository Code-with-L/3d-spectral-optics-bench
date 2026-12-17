# Spectral Bench

A browser-based 3D optical rail and physically computed spectral photon tracer built with strict TypeScript, Vite, and raw WebGPU / WGSL (plus a Milestone 7 WebGL2 GLSL ES 3.00 fallback and a CPU reference tracer). Every displayed optical colour comes from continuous per-wavelength transport across `380–780 nm`—no RGB-channel dispersion hacks, no caustic textures, and no bloom inventing light.

**Live demo:** https://code-with-l.github.io/3d-spectral-optics-bench/

---

## Design Note

### Coordinate System & Units

- **Geometry:** millimetres (`mm`), right-handed Y-up. The optical rail lies along `X ∈ [0, 600]`, centered at `Z = 0`, resting on a dark anodized optical breadboard at `Y = 0` (`X ∈ [-80, 680]`, `Z ∈ [-240, 240]`, M6 tapped hole pattern on 25 mm centers).
- **Wavelengths:** nanometres (`nm`), converted to micrometres (`µm`) inside Sellmeier dispersion formulas.
- **Radiant Flux:** Watts (`W`); detector irradiance in `W / mm²`; Beer-Lambert absorption in `mm⁻¹`.
- **Part Pose:** Rigid orthonormal basis `R = R_y(yaw) · R_z(tilt)` with local optical axis `+X`, up `+Y`, transverse `+Z`. Every optical intersection is analytic (planes, spheres, cylinders, 5-half-space prisms, lenses as exact CSG of two spherical caps and a cylinder edge, spherical/flat mirrors, freestanding thin film, slits, iris stops, measurement screen).

### Buffer Layouts (WebGPU)

All shader stages stay within the WebGPU minimum `maxStorageBuffersPerShaderStage = 8` (peak 6 per compute stage):

| Buffer                             | Type / Size                         | Layout                                                                                                                                                                                                                         |
| ---------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `uniforms` / `uniformsRgb`         | `uniform`, 192 B (12 × `vec4`)      | Camera basis, canvas size, part/glass counts, PCG32 seed, batch/frame indices, max depth, flags, exposure, ambient, total power, split divider, up to 4 source indices & power CDF, screen physical sizes (mm), photon totals. |
| `tables`                           | `uniform`, 1008 B (63 × `vec4`)     | Packed ISO/CIE D65 (81 samples, 5 nm), 3200 K Planck blackbody (81 samples, 5 nm), and complex metal indices `(Al_n, Al_k, Ag_n, Ag_k)` (21 samples, 20 nm).                                                                   |
| `parts`                            | `storage read`, `24 × 128 B`        | 8 × `vec4<f32>` per part: position+kind, `bx`+flags, `by`+screenSlot, `bz`+matIdx, geometry params, coating spec, absorption scale + bounding radius, precomputed point-source MIS cone.                                       |
| `glasses`                          | `storage read`, `8 × 80 B`          | 5 × `vec4<f32>` per glass: Sellmeier `B1..B3`, `C1..C3` (`µm²`), and 9-point absorption `α(λ)` (50 nm step, 380–780 nm). Adding a glass requires zero shader changes.                                                          |
| `irradSplat`                       | `storage read_write`, `6.8 MB`      | Per-dispatch `array<atomic<u32>>` (4 `u32` per pixel: `X, Y, Z, hits`) covering Screen 0 (`512×256`), Screen 1 (`512×256`), and Bench (`512×320`).                                                                             |
| `irradAccumSpec` / `irradAccumRgb` | `storage read_write`, `6.8 MB` each | Persistent linear `array<vec4<f32>>` irradiance sums (spectral & parallel 3-channel RGB approximation for instant split-view dragging).                                                                                        |
| `specSplat` / `specAccum`          | `storage read_write`, `2.1 MB` each | `128 × 32 × 64` continuous wavelength histogram (6.25 nm bins across 380–780 nm) per screen slot for the Screen Inspector cursor spectrum.                                                                                     |
| `statsAtomic` / `statsAccum`       | `storage read_write`, `32 B` each   | Photons traced, surface events, deposited photons, emitted flux, depth-cap lost flux, and overflow count.                                                                                                                      |
| `cameraAccum`                      | `storage read_write`, `W×H×16 B`    | Progressive camera path tracer accumulation (`XYZ`, sample count). Reset only on camera/split moves while keeping converged photon maps.                                                                                       |

### Shader Passes (`src/gpu/shaders/`)

1. **`photon.wgsl` (`@workgroup_size(128)`):** Forward photon tracer. Emits from light sources proportional to radiant power, draws a continuous stratified wavelength (64 strata over `[380, 780] nm`), traces specular bounces up to `maxDepth` with Russian roulette from depth 5, and splats onto diffuse receivers (measurement screens and bench top) using fixed-point `atomic<u32>`.
2. **`resolve.wgsl` & `resolve_spec.wgsl` (`@workgroup_size(256)`):** Atomically exchanges each splat back to `0`, scales by `P_total / (A_px · FIXED_SCALE)`, and accumulates into the linear float buffers.
3. **`camera.wgsl` (`@workgroup_size(8, 8)`):** Progressive 3D spectral path tracer. Evaluates exact per-wavelength Fresnel, Sellmeier refraction (with `(n_t / n_i)²` radiance Jacobian), Beer-Lambert absorption, complex metal mirrors, and Airy thin-film reflection on the soap film. On diffuse hits (screen and bench), reads the bilinearly filtered photon irradiance `(ρ / π) · E` plus an optional dim darkroom room light (adjustable down to `0%`). Optical bench sources are never directly evaluated on diffuse hits (zero double-counting).
4. **`display.wgsl` (full-screen render pass):** Averages `cameraAccum`, applies exposure `2^EV`, converts CIE 1931 XYZ → linear sRGB (IEC 61966-2-1), applies out-of-gamut mapping and optional soft Reinhard highlight roll-off, encodes exact sRGB OETF, and draws the split-view divider.

### Fixed-Point Atomic Splatting & Overflow Protection

WGSL has no floating-point atomics. Photons splat _dimensionless normalized_ flux (`Φ_norm ≈ 1`, factored out of `P_total`) multiplied by `FIXED_SCALE = 16384` (`2¹⁴`). Budgets above `65,536` photons/frame are split into separate `≤ 65,536` command submissions with an immediate resolve pass after each chunk. Even if all `65,536` photons hit one pixel at `max(CIE) ≈ 2.0`, the sum is `2.15 × 10⁹ < 2³² − 1`, guaranteeing zero overflow while retaining 14 fractional bits. An explicit `0xE0000000` guard counter also tracks and reports any unexpected saturation.

### Estimator Maths (PDFs & Flux Units)

- Source power selection: `p_src = P_i / P_total` → each emitted photon carries `P_total` W, so dividing accumulated pixel flux by `N_emitted` recovers unbiased power `W`, and dividing by `A_px` (`mm²`) yields irradiance `E` (`W / mm²`).
- Wavelength sampling: `S(λ)` is normalised so `∫₃₈₀⁷⁸⁰ S(λ) dλ = 1 nm⁻¹`. Uniform stratified sampling draws `λ ~ U(380, 780)` with `p(λ) = 1 / 400`, weight `w_λ = 400 · S(λ)` (narrow laser lines importance-sample a Gaussian `σ = 0.2 nm`, `w_λ = 1`).
- CIE XYZ normalisation: using the Wyman–Sloan–Shirley (2013) multi-lobe fit, `∫₃₈₀⁷⁸⁰ ȳ(λ) dλ = 106.8569 nm`. Each photon adds `(Φ / A_px) · (400 / 106.8569) · [x̄(λ), ȳ(λ), z̄(λ)]`, so `1 W/mm²` of equal-energy white gives `Y = 1.0`.
- Point-source MIS: when enabled and a downstream optical part subtends a smaller cone `Ω_tgt < Ω_src`, directions are drawn from a 1-sample balance-heuristic mixture `p(ω) = 0.8 · (1_tgt / Ω_tgt) + 0.2 / Ω_src`, weighted by `(1 / Ω_src) / p(ω)`. Zero bias outside or inside the target cone.
- Flux vs. radiance across dielectrics: forward photons carry radiant **flux** (`Φ`), so `Φ_r + Φ_t = Φ_in` without `(n_t / n_i)²`. Camera rays carry **radiance** (`L`), so refracting multiplies throughput by `(n_t / n_i)²` (which cancels upon exiting back into air).

### Out-of-Gamut Spectral Colour Handling

Pure monochromatic colours lie outside the sRGB gamut triangle and yield negative linear sRGB channels. Naive clamping (`max(rgb, 0)`) shifts hues and inflates luminance. The default **Preserve Y (Desaturate)** mode moves negative-channel linear sRGB linearly toward the achromatic point `(Y, Y, Y)` until `min(R, G, B) = 0`, strictly preserving CIE luminance `Y` and dominant hue toward D65 (`t = Y / (Y - minC)`). A **Linear Clamp** option is included in the Scene panel for comparison.

### WebGL2 Fallback (Milestone 7)

When WebGPU is unavailable or disabled, `src/gpu/webgl2Engine.ts` runs the identical physics in GLSL ES 3.00:

- Packs parts, glasses, and spectral/metal tables into a single `32 × 16 RGBA32F` data texture (`texelFetch`, fitting well below WebGL2's minimum 224 fragment uniform vectors).
- Forward photon tracing runs in a **vertex shader** drawing `GL_POINTS` into a `1024 × 512` `RGBA32F`/`RGBA16F` atlas (Screen 0, Screen 1, Bench) using hardware additive blending (`ONE, ONE`).
- A lightweight 512 photon/frame CPU tap populates the Screen Inspector's 64-bin spectral histogram without stalling the GL pipeline.
- If a browser lacks both WebGPU and float-blended WebGL2, `src/gpu/cpuEngine.ts` runs the exact TypeScript reference tracer progressively.

### Risks & Known Limits

- **Physical limits:** Geometric optics only; unpolarised light transport; no diffraction (slits/irises produce no Airy/Fraunhofer rings); no interference except inside single-layer thin films (complex Airy reflectance, `s` and `p` averaged); sapphire models the ordinary ray (o-ray) only; `n_air = 1.0` (matching SCHOTT Sellmeier convention at 20 °C, 1 atm).
- **Doublet interface:** Touching lenses (like the achromatic doublet) use a tiny `0.05 mm` air gap rather than a cemented glass-to-glass boundary to avoid coplanar intersection ambiguity.
- **WebGL2 `HALF_FLOAT`:** On GPUs without `EXT_color_buffer_float` + `EXT_float_blend`, extreme single-pixel focal spots can clip at `65504` in `RGBA16F`.

---

## Material & Data Sources

- **N-BK7 & N-SF11:** SCHOTT Optical Glass Data Sheets / `refractiveindex.info`.
- **Fused Silica:** I. H. Malitson (1965), _J. Opt. Soc. Am._ 55, 1205–1208.
- **Sapphire (ordinary ray):** I. H. Malitson & M. J. Dodge (1972), _J. Opt. Soc. Am._ 62, 1405.
- **Aluminium (`Al`):** A. D. Rakić (1995), _Appl. Opt._ 34, 4755–4767.
- **Silver (`Ag`):** P. B. Johnson & R. W. Christy (1972), _Phys. Rev. B_ 6, 4370–4379.
- **CIE 1931 2° Fit:** C. Wyman, P.-P. Sloan, P. Shirley (2013), _JCGT_ 2(2).
- **Illuminant D65:** ISO/CIE 11664-2 (5 nm tabulated).

---

## Verification & Untested Items

### Verified in this environment (CPU / Node.js)

Run `npx vitest run` to execute `src/physics/validation.test.ts` (all 10 test suites passing):

- N-BK7 `n_d = 1.51680` (exp `1.5168`), Abbe `V_d = 64.167` (exp `64.17`).
- N-SF11 `n_d = 1.78472` (exp `1.7847`), Abbe `V_d = 25.680` (exp `25.68`).
- 60° prism minimum deviation (actual 3D CPU ray trace) at 486.13 / 587.56 / 656.27 nm:
  - N-BK7: `39.138° / 38.647° / 38.429°` (within `±0.02°` of `39.14° / 38.65° / 38.43°`).
  - N-SF11: `69.179° / 66.343° / 65.240°` (within `±0.02°` of `69.18° / 66.34° / 65.24°`).
- Thin plano-convex N-BK7 lens (`R = 50 mm`, actual 3D CSG ray trace): `95.72 / 96.75 / 97.22 mm` within `±0.03 mm`.
- Reflectance at 550 nm normal incidence: bare N-BK7 `4.241%` (exp `4.24%`), MgF₂ `λ/4` (`n = 1.38`) `1.271%` (exp `1.27%`), reciprocity, TIR, soap film Newton-black limit, Al/Ag conductor reflectance.
- Concave spherical mirror (`R = 200 mm`): paraxial focus `100.00 mm` (`R/2`), marginal ray (`y = 45 mm`) strictly shorter (`< 98 mm`, cusp caustic).
- Closed lossless cavity energy conservation (12,000 photons through MgF₂-coated lossless N-SF11 ball): within `±0.5%`.
- CIE 1931 D65 white-point neutrality, PCG32 determinism, URL state serialization round-trip, and beam alignment across all 6 presets.
- Strict TypeScript type-check (`npx tsc --noEmit`) and production Vite build (`npm run build`).

### Untested in this environment

- **Live WebGPU & WebGL2 execution, WGSL shader compilation in Tint/Naga, GPU-vs-CPU parity test, browser screenshots, and `events/s` throughput benchmarks:** this headless build environment has no Chromium binary or physical GPU adapter. Open the built app in a WebGPU-capable browser (e.g. Chrome/Edge), open the **Verify** tab, and click **Run GPU Check** to measure the live GPU-vs-CPU prism centroid parity and real `M ev/s` throughput on your GPU.

---

## Development

```bash
npm install
npm run dev        # local Vite server
npx vitest run     # run physics unit tests
npx tsc --noEmit   # strict TypeScript check
npm run build      # production static build (dist/)
```

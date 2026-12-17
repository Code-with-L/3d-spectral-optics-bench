export type Vec3 = [number, number, number];

export interface Ray {
  origin: Vec3;
  dir: Vec3; // unit length
}

export type GlassId = 'nbk7' | 'fused-silica' | 'nsf11' | 'sapphire';

export type MetalId = 'aluminum' | 'silver' | 'ideal';

export type CoatingType = 'none' | 'mgf2-550' | 'custom-film';

export type SpectrumType =
  | 'equal-energy'
  | 'd65'
  | 'blackbody-3200k'
  | 'laser-450'
  | 'laser-532'
  | 'laser-650';

export type PartKind =
  | 'collimated-source'
  | 'point-source'
  | 'slit'
  | 'aperture-stop'
  | 'equilateral-prism'
  | 'right-angle-prism'
  | 'biconvex-lens'
  | 'plano-convex-lens'
  | 'concave-lens'
  | 'ball-lens'
  | 'flat-mirror'
  | 'concave-mirror'
  | 'soap-film'
  | 'screen';

export interface CoatingSpec {
  type: CoatingType;
  /** Film thickness in nm (used for custom-film and soap-film) */
  thicknessNm: number;
  /** Film refractive index (1.38 for MgF2, ~1.333 for soap/water) */
  index: number;
  /** Optional linear vertical thickness variation across aperture in nm (e.g., gravity-drained soap film) */
  gradientNm?: number;
}

export interface OpticalPart {
  id: string;
  name: string;
  kind: PartKind;
  enabled: boolean;
  /** Position along the optical rail X axis (mm), typically [0, 600] */
  x: number;
  /** Height of optical center above breadboard Y = 0 (mm), default 65 */
  y: number;
  /** Lateral offset from rail centerline Z = 0 (mm), default 0 */
  z: number;
  /** Rotation around vertical +Y axis (degrees). +yaw rotates +X toward -Z (CCW from above). */
  yaw: number;
  /** Pitch/tilt around part's local transverse +Z axis (degrees). */
  tilt: number;

  // Source parameters
  spectrum: SpectrumType;
  /** Radiant flux in Watts (W) */
  power: number;
  /** Beam aperture diameter (mm) or rectangular width */
  beamWidth: number;
  /** Beam aperture height (mm) */
  beamHeight: number;
  /** Circular vs rectangular emitter aperture */
  beamShape: 'circle' | 'rect';
  /** Point source cone half-angle or collimated divergence (degrees) */
  halfAngle: number;
  /** Enable MIS importance sampling toward first downstream optical element */
  importanceSample: boolean;

  // Slit / aperture parameters
  slitWidth: number;
  slitHeight: number;
  outerSize: number;

  // Prism / screen / film dimensions (mm)
  size: number; // prism side/leg length, or outer width
  height: number; // prism height, or screen height
  width: number; // screen width or plate width
  apexAngle: number; // prism apex angle (degrees, 60 for equilateral)

  // Lens / mirror parameters (mm)
  /** Front surface radius of curvature (+ = convex toward -X, 0 = flat plane) */
  r1: number;
  /** Back surface radius of curvature (- = convex toward +X, 0 = flat plane) */
  r2: number;
  /** Center thickness along local X (mm) */
  thickness: number;
  /** Clear optical diameter (mm) */
  diameter: number;

  // Material & coating
  glass: GlassId;
  /** Multiplier for Beer-Lambert absorption coefficient (1 = datasheet physical, 0 = lossless) */
  absorptionScale: number;
  metal: MetalId;
  coating: CoatingSpec;
}

export interface CameraState {
  target: Vec3;
  /** Horizontal azimuth around Y (radians) */
  yaw: number;
  /** Elevation angle above XZ plane (radians) */
  pitch: number;
  /** Distance from target (mm) */
  distance: number;
  /** Vertical field of view (degrees) */
  fov: number;
}

export type GamutMapMode = 'desaturate' | 'clamp';
export type ToneMapMode = 'reinhard' | 'linear';
export type BackendPreference = 'auto' | 'webgpu' | 'webgl2' | 'cpu';
export type BackendKind = 'webgpu' | 'webgl2' | 'cpu';

export interface RenderSettings {
  seed: number;
  maxDepth: number;
  exposureEV: number;
  /** Subtle darkroom studio overhead ambient (0 = pitch black optical sources only) */
  ambientLevel: number;
  photonsPerFrame: number;
  gamutMap: GamutMapMode;
  toneMap: ToneMapMode;
  showRays: boolean;
  rayDensity: number; // rays per wavelength across beam (1, 3, 5)
  splitRgb: boolean;
  splitPos: number; // 0..1
  snapMm: number; // 0 = off, 1, 5
  backendPref: BackendPreference;
  paused: boolean;
  /** Show subtle 10 mm metric grid on the measurement screen */
  screenGrid: boolean;
}

export interface SceneState {
  presetId: string;
  parts: OpticalPart[];
  camera: CameraState;
  settings: RenderSettings;
}

export interface EngineStats {
  backend: BackendKind;
  backendNote: string;
  photonsTraced: number;
  photonsPerSec: number;
  eventsPerSec: number;
  depositedPhotons: number;
  frameTimeMs: number;
  cameraSamples: number;
  lostEnergyFraction: number;
  overflowCount: number;
  noiseEstimate: number;
  deviceLost: boolean;
}

export interface ScreenBufferData {
  width: number;
  height: number;
  /** Linear CIE XYZ irradiance + raw hit count per pixel (W / mm^2), length = width * height * 4 */
  xyz: Float32Array;
  specW: number;
  specH: number;
  specBins: number;
  /** Spectral irradiance histogram per coarse cell (W / mm^2 / bin), length = specW * specH * specBins */
  spectrum: Float32Array;
  partId: string;
  partName: string;
  physicalWidthMm: number;
  physicalHeightMm: number;
}

export interface ValidationRow {
  id: string;
  category: 'Dispersion' | 'Prism' | 'Lens' | 'Thin Film & Fresnel' | 'Mirror' | 'Conservation' | 'GPU Parity';
  label: string;
  expected: string;
  measured: string;
  error: string;
  tolerance: string;
  status: 'pass' | 'fail' | 'unverified';
  note?: string;
}

export interface RaySegment {
  from: Vec3;
  to: Vec3;
  wavelengthNm: number;
  flux: number;
  isReflected: boolean;
}

export interface PresetDefinition {
  id: string;
  name: string;
  shortDesc: string;
  parts: OpticalPart[];
  camera: CameraState;
  exposureEV?: number;
  showRays?: boolean;
  rayDensity?: number;
  splitRgb?: boolean;
}

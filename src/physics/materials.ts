import { clamp } from './math3d';
import type { GlassId, MetalId } from './types';
import { LAMBDA_MIN, LAMBDA_SPAN } from './color';

export interface GlassDefinition {
  id: GlassId;
  index: number;
  name: string;
  source: string;
  /** Sellmeier B1, B2, B3 (dimensionless) */
  B: [number, number, number];
  /** Sellmeier C1, C2, C3 (um^2) */
  C: [number, number, number];
  /**
   * Internal absorption coefficient alpha(lambda) in mm^-1,
   * 9 samples across 380..780 nm (50 nm steps: 380, 430, 480, 530, 580, 630, 680, 730, 780).
   */
  alpha50nm: [number, number, number, number, number, number, number, number, number];
}

/**
 * Optical glass catalog (Sellmeier coefficients relative to air at 20 C, 1 atm).
 * Adding a new glass here automatically updates both CPU and GPU storage buffers with zero shader edits.
 */
export const GLASS_CATALOG: GlassDefinition[] = [
  {
    id: 'nbk7',
    index: 0,
    name: 'SCHOTT N-BK7',
    source: 'SCHOTT Optical Glass Data Sheets (2023) / refractiveindex.info',
    B: [1.03961212, 0.231792344, 1.01046945],
    C: [0.00600069867, 0.0200179144, 103.560653],
    // Derived from SCHOTT N-BK7 internal transmittance tau_i (10 mm): 0.996@380, 0.998@430, 0.999@530-780
    alpha50nm: [0.0004, 0.0002, 0.00012, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001, 0.00012],
  },
  {
    id: 'fused-silica',
    index: 1,
    name: 'Fused Silica',
    source: 'Malitson (1965), J. Opt. Soc. Am. 55, 1205-1208',
    B: [0.6961663, 0.4079426, 0.8974794],
    C: [0.004679148, 0.01351206, 97.934],
    // Ultra-low visible absorption (Corning 7980 / Heraeus Suprasil)
    alpha50nm: [0.00005, 0.00003, 0.00002, 0.00002, 0.00002, 0.00002, 0.00002, 0.00002, 0.00003],
  },
  {
    id: 'nsf11',
    index: 2,
    name: 'SCHOTT N-SF11',
    source: 'SCHOTT Optical Glass Data Sheets / refractiveindex.info',
    B: [1.73759695, 0.313747346, 1.89878101],
    C: [0.013188707, 0.0623068142, 155.23629],
    // Derived from SCHOTT N-SF11 tau_i (10 mm): sharp violet edge (~0.52@380, 0.97@430, 0.994@480, 0.998@580)
    alpha50nm: [0.065, 0.003, 0.0006, 0.00035, 0.00025, 0.0002, 0.00018, 0.00018, 0.0002],
  },
  {
    id: 'sapphire',
    index: 3,
    name: 'Sapphire (o-ray)',
    source: 'Malitson & Dodge (1972), J. Opt. Soc. Am. 62, 1405 (ordinary ray only)',
    B: [1.4313493, 0.65054713, 5.3414021],
    C: [0.0052799261, 0.0142382647, 325.017834],
    alpha50nm: [0.0003, 0.0002, 0.00015, 0.00012, 0.0001, 0.0001, 0.0001, 0.0001, 0.0001],
  },
];

export const GLASS_BY_ID: Record<GlassId, GlassDefinition> = {
  nbk7: GLASS_CATALOG[0],
  'fused-silica': GLASS_CATALOG[1],
  nsf11: GLASS_CATALOG[2],
  sapphire: GLASS_CATALOG[3],
};

/**
 * Evaluate exact Sellmeier refractive index n(lambda) at wavelength lambdaNm (nm).
 * n(L)^2 = 1 + sum_i B_i * L^2 / (L^2 - C_i), with L in micrometres and C_i in um^2.
 */
export function sellmeierN(glass: GlassDefinition, lambdaNm: number): number {
  const lUm = lambdaNm * 1e-3;
  const l2 = lUm * lUm;
  const n2 =
    1.0 +
    (glass.B[0] * l2) / (l2 - glass.C[0]) +
    (glass.B[1] * l2) / (l2 - glass.C[1]) +
    (glass.B[2] * l2) / (l2 - glass.C[2]);
  return Math.sqrt(Math.max(1.0, n2));
}

export function glassIndexOfRefraction(glassId: GlassId, lambdaNm: number): number {
  return sellmeierN(GLASS_BY_ID[glassId], lambdaNm);
}

/** Fraunhofer spectral lines (nm) */
export const LAMBDA_F = 486.1327; // Hydrogen F (blue)
export const LAMBDA_D = 587.5618; // Helium d (yellow)
export const LAMBDA_C = 656.2725; // Hydrogen C (red)

export function abbeNumberVd(glass: GlassDefinition): number {
  const nF = sellmeierN(glass, LAMBDA_F);
  const nd = sellmeierN(glass, LAMBDA_D);
  const nC = sellmeierN(glass, LAMBDA_C);
  return (nd - 1.0) / (nF - nC);
}

/** Beer-Lambert absorption coefficient alpha(lambda) in mm^-1. */
export function glassAbsorption(glassId: GlassId, lambdaNm: number, scale = 1.0): number {
  if (scale <= 0) return 0;
  const tbl = GLASS_BY_ID[glassId].alpha50nm;
  const f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0, 1) * (tbl.length - 1);
  const i0 = Math.min(tbl.length - 2, Math.floor(f));
  const t = f - i0;
  return (tbl[i0] * (1 - t) + tbl[i0 + 1] * t) * scale;
}

/**
 * Tabulated complex refractive indices (n, k) for mirror metals across 380..780 nm
 * in 20 nm increments (21 samples: 380, 400, 420, ..., 780 nm).
 *
 * Aluminium: A. D. Rakić (1995), "Algorithm for the determination of intrinsic optical
 *   constants of metal films: application to aluminum", Appl. Opt. 34, 4755-4767.
 * Silver: P. B. Johnson & R. W. Christy (1972), "Optical Constants of the Noble Metals",
 *   Phys. Rev. B 6, 4370-4379.
 */
export const ALUMINUM_N_20NM = new Float32Array([
  0.405, 0.452, 0.503, 0.558, 0.618, 0.684, 0.755, 0.834, 0.921, 1.018, 1.127,
  1.251, 1.392, 1.553, 1.737, 1.946, 2.177, 2.416, 2.633, 2.771, 2.742,
]);
export const ALUMINUM_K_20NM = new Float32Array([
  4.618, 4.861, 5.102, 5.341, 5.579, 5.815, 6.049, 6.282, 6.512, 6.739, 6.961,
  7.177, 7.386, 7.584, 7.768, 7.934, 8.074, 8.179, 8.234, 8.231, 8.308,
]);

export const SILVER_N_20NM = new Float32Array([
  0.055, 0.05, 0.046, 0.042, 0.04, 0.04, 0.043, 0.048, 0.053, 0.058, 0.059,
  0.056, 0.053, 0.051, 0.048, 0.045, 0.042, 0.039, 0.036, 0.034, 0.032,
]);
export const SILVER_K_20NM = new Float32Array([
  1.864, 2.094, 2.318, 2.536, 2.749, 2.957, 3.162, 3.364, 3.562, 3.758, 3.951,
  4.142, 4.33, 4.516, 4.7, 4.882, 5.062, 5.241, 5.418, 5.594, 5.768,
]);

export function metalComplexIndex(metal: MetalId, lambdaNm: number): { n: number; k: number } {
  if (metal === 'ideal') return { n: 0, k: 1e6 };
  const f = clamp((lambdaNm - LAMBDA_MIN) / LAMBDA_SPAN, 0, 1) * 20;
  const i0 = Math.min(19, Math.floor(f));
  const t = f - i0;
  if (metal === 'aluminum') {
    return {
      n: ALUMINUM_N_20NM[i0] * (1 - t) + ALUMINUM_N_20NM[i0 + 1] * t,
      k: ALUMINUM_K_20NM[i0] * (1 - t) + ALUMINUM_K_20NM[i0 + 1] * t,
    };
  }
  return {
    n: SILVER_N_20NM[i0] * (1 - t) + SILVER_N_20NM[i0 + 1] * t,
    k: SILVER_K_20NM[i0] * (1 - t) + SILVER_K_20NM[i0 + 1] * t,
  };
}

export function metalToIndex(metal: MetalId): number {
  return metal === 'aluminum' ? 0 : metal === 'silver' ? 1 : 2;
}

export const METAL_INFO: Record<MetalId, { name: string; source: string }> = {
  aluminum: { name: 'Aluminium (Al)', source: 'Rakić (1995), Appl. Opt. 34, 4755' },
  silver: { name: 'Silver (Ag)', source: 'Johnson & Christy (1972), Phys. Rev. B 6, 4370' },
  ideal: { name: 'Ideal Mirror (R = 1)', source: 'Reference lossless reflector (R = 1.0)' },
};

/** Quarter-wave MgF2 AR coating centered at 550 nm (n = 1.38) */
export const MGF2_INDEX = 1.38;
export const MGF2_QW_550_NM = 550.0 / (4.0 * MGF2_INDEX); // 99.63768 nm

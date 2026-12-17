/**
 * Deterministic 32-bit PCG-RXS-M-XS-32 / PCG-Hash RNG.
 * Uses pure 32-bit unsigned integer ops so TS, WGSL, and GLSL produce matching streams.
 */
export class PcgRng {
  private state: number;

  constructor(seed: number) {
    this.state = (seed >>> 0) || 0x9e3779b9;
  }

  nextU32(): number {
    const old = this.state >>> 0;
    this.state = (Math.imul(old, 747796405) + 2891336453) >>> 0;
    const shift = ((old >>> 28) + 4) & 31;
    let word = Math.imul(((old >>> shift) ^ old) >>> 0, 277803737) >>> 0;
    word = ((word >>> 22) ^ word) >>> 0;
    return word;
  }

  /** Uniform float in [0, 1) */
  next(): number {
    return this.nextU32() * (1 / 4294967296);
  }
}

export function pcgHash(input: number): number {
  const state = (Math.imul(input >>> 0, 747796405) + 2891336453) >>> 0;
  const shift = ((state >>> 28) + 4) & 31;
  let word = Math.imul(((state >>> shift) ^ state) >>> 0, 277803737) >>> 0;
  word = ((word >>> 22) ^ word) >>> 0;
  return word;
}

export function hashSeed3(a: number, b: number, c: number): number {
  let h = pcgHash(a ^ 0xa511e9b3);
  h = pcgHash(h ^ Math.imul(b >>> 0, 0x9e3779b1));
  h = pcgHash(h ^ Math.imul(c >>> 0, 0x85ebca77));
  return h >>> 0;
}

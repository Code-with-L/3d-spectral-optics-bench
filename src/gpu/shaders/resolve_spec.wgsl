// ============================================================================
// Spectral Bench — Resolve Spectral Histogram Splats (380-780 nm, 64 bins)
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> specSplat: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> specAccum: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn resolveSpec(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= TOTAL_SPEC_BINS) { return; }
  let rv = atomicExchange(&specSplat[i], 0u);
  if (rv == 0u) { return; }
  let isSlot1 = i >= SPEC_SLOT_LEN;
  let wMm = select(u.screenSizes.x, u.screenSizes.z, isSlot1);
  let hMm = select(u.screenSizes.y, u.screenSizes.w, isSlot1);
  let cellArea = (wMm / f32(SPEC_W)) * (hMm / f32(SPEC_H));
  specAccum[i] = specAccum[i] + (f32(rv) * u.render3.z) / (max(1e-6, cellArea) * FIXED_SCALE);
}

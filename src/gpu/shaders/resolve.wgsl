// ============================================================================
// Spectral Bench — Resolve Fixed-Point Atomic Splats to Linear Float Buffers
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> irradSplat: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> irradAccumSpec: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> irradAccumRgb: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> statsAtomic: array<atomic<u32>, 8>;
@group(0) @binding(5) var<storage, read_write> statsAccum: array<f32, 8>;

@compute @workgroup_size(256, 1, 1)
fn resolveIrrad(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i == 0u && (u.render2.z & 16u) == 0u) {
    for (var k = 0u; k < 6u; k = k + 1u) {
      let v = atomicExchange(&statsAtomic[k], 0u);
      statsAccum[k] = statsAccum[k] + f32(v);
    }
  }
  if (i >= TOTAL_IRRAD_PIXELS) { return; }

  let base = i * 4u;
  let rx = atomicExchange(&irradSplat[base + 0u], 0u);
  let ry = atomicExchange(&irradSplat[base + 1u], 0u);
  let rz = atomicExchange(&irradSplat[base + 2u], 0u);
  let rc = atomicExchange(&irradSplat[base + 3u], 0u);
  if (rc == 0u && rx == 0u && ry == 0u && rz == 0u) { return; }

  // Physical pixel area (mm^2) -> converts accumulated flux (W) to irradiance * N (W / mm^2)
  var pxArea = 1.0;
  if (i < SCREEN_PIXELS) {
    pxArea = (u.screenSizes.x / f32(SCREEN_W)) * (u.screenSizes.y / f32(SCREEN_H));
  } else if (i < 2u * SCREEN_PIXELS) {
    pxArea = (u.screenSizes.z / f32(SCREEN_W)) * (u.screenSizes.w / f32(SCREEN_H));
  } else {
    pxArea = (BENCH_WIDTH / f32(BENCH_W)) * (BENCH_DEPTH / f32(BENCH_H));
  }

  let scale = u.render3.z / (max(1e-6, pxArea) * FIXED_SCALE);
  let delta = vec4<f32>(f32(rx) * scale, f32(ry) * scale, f32(rz) * scale, f32(rc));

  if ((u.render2.z & 16u) != 0u) {
    irradAccumRgb[i] = irradAccumRgb[i] + delta;
  } else {
    irradAccumSpec[i] = irradAccumSpec[i] + delta;
  }
}



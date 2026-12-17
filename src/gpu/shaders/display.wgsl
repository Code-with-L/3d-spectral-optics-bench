// ============================================================================
// Spectral Bench — Display Pass: CIE 1931 XYZ -> linear sRGB -> gamut -> sRGB
// ============================================================================

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> cameraAccum: array<vec4<f32>>;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vsMain(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  var out: VsOut;
  out.pos = vec4<f32>(p[vid], 0.0, 1.0);
  out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
  return out;
}

fn srgbOetf(c: vec3<f32>) -> vec3<f32> {
  let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  let lo = v * 12.92;
  let hi = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055;
  return select(hi, lo, v <= vec3<f32>(0.0031308));
}

@fragment
fn fsMain(in: VsOut) -> @location(0) vec4<f32> {
  let cw = u.render0.x;
  let ch = u.render0.y;
  let px = min(cw - 1u, u32(clamp(in.uv.x, 0.0, 0.999999) * f32(cw)));
  let py = min(ch - 1u, u32(clamp(in.uv.y, 0.0, 0.999999) * f32(ch)));
  let acc = cameraAccum[py * cw + px];
  let xyz = acc.xyz / max(1.0, acc.w);

  // Apply exposure (2^exposureEV) in linear space
  let expGain = exp2(u.render3.x);
  let xE = xyz * expGain;

  // CIE 1931 XYZ (D65) -> linear sRGB (IEC 61966-2-1)
  var rgb = vec3<f32>(
     3.2404542 * xE.x - 1.5371385 * xE.y - 0.4985314 * xE.z,
    -0.9692660 * xE.x + 1.8760108 * xE.y + 0.0415560 * xE.z,
     0.0556434 * xE.x - 0.2040259 * xE.y + 1.0572252 * xE.z
  );

  let flags = u.render2.z;
  let clampMode = (flags & 2u) != 0u;
  let linearTone = (flags & 4u) != 0u;

  if (!clampMode) {
    // Luminance-preserving out-of-gamut desaturation toward achromatic (Y, Y, Y)
    let lum = max(0.0, xE.y);
    let minC = min(rgb.r, min(rgb.g, rgb.b));
    if (minC < 0.0 && lum > 1e-7) {
      let t = lum / (lum - minC);
      rgb = vec3<f32>(lum) + t * (rgb - vec3<f32>(lum));
    } else {
      rgb = max(rgb, vec3<f32>(0.0));
    }
  } else {
    rgb = max(rgb, vec3<f32>(0.0));
  }

  if (!linearTone) {
    let maxC = max(rgb.r, max(rgb.g, rgb.b));
    if (maxC > 1e-7) {
      let scale = 1.0 / (1.0 + maxC);
      let knee = clamp((maxC - 2.5) / 14.0, 0.0, 0.72);
      let mappedMax = maxC * scale;
      rgb = rgb * scale * (1.0 - knee) + vec3<f32>(mappedMax) * knee;
    }
  }

  var outSrgb = srgbOetf(rgb);

  // Subtle vertical split-screen hairline when Spectral vs RGB mode is active
  if ((flags & 1u) != 0u) {
    let distPx = abs(in.uv.x - u.render3.w) * f32(cw);
    if (distPx < 1.1) {
      outSrgb = vec3<f32>(0.98, 0.76, 0.22);
    }
  }

  return vec4<f32>(outSrgb, 1.0);
}

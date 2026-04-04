@group(0) @binding(0) var y_texture: texture_2d<f32>;
@group(0) @binding(1) var uv_texture: texture_2d<f32>;
@group(0) @binding(2) var output: texture_storage_2d<rgba8unorm, write>;

struct ColorParams {
    yuv_to_rgb_0: vec4<f32>,
    yuv_to_rgb_1: vec4<f32>,
    yuv_to_rgb_2: vec4<f32>,
    range_params: vec4<f32>,    // y_offset, y_scale, uv_offset, uv_scale
    transfer_params: vec4<f32>, // transfer_fn, peak_luminance, _, _
    gamut_0: vec4<f32>,
    gamut_1: vec4<f32>,
    gamut_2: vec4<f32>,
};

@group(0) @binding(3) var<uniform> params: ColorParams;

// Transfer function IDs (must match Rust constants)
const TF_SRGB: f32 = 0.0;
const TF_LINEAR: f32 = 1.0;
const TF_PQ: f32 = 2.0;
const TF_HLG: f32 = 3.0;

// sRGB EOTF: nonlinear → linear
fn srgb_eotf(v: f32) -> f32 {
    if v <= 0.04045 {
        return v / 12.92;
    }
    return pow((v + 0.055) / 1.055, 2.4);
}

// sRGB OETF: linear → nonlinear (for display output)
fn srgb_oetf(v: f32) -> f32 {
    if v <= 0.0031308 {
        return v * 12.92;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

// PQ (SMPTE 2084) EOTF: nonlinear → linear luminance [0, 1] (where 1 = 10000 nits)
fn pq_eotf(v: f32) -> f32 {
    let m1: f32 = 0.1593017578125;
    let m2: f32 = 78.84375;
    let c1: f32 = 0.8359375;
    let c2: f32 = 18.8515625;
    let c3: f32 = 18.6875;

    let vp = pow(max(v, 0.0), 1.0 / m2);
    let num = max(vp - c1, 0.0);
    let den = c2 - c3 * vp;
    return pow(num / max(den, 1e-10), 1.0 / m1);
}

// HLG (ARIB STD-B67) inverse OETF: nonlinear → scene-referred linear
fn hlg_oetf_inv(v: f32) -> f32 {
    let a: f32 = 0.17883277;
    let b: f32 = 0.28466892;
    let c: f32 = 0.55991073;
    if v <= 0.5 {
        return (v * v) / 3.0;
    }
    return (exp((v - c) / a) + b) / 12.0;
}

// Linearize a value based on the transfer function
fn linearize(v: f32, tf: f32) -> f32 {
    if tf == TF_LINEAR {
        return v;
    }
    if tf == TF_PQ {
        return pq_eotf(v);
    }
    if tf == TF_HLG {
        return hlg_oetf_inv(v);
    }
    // TF_SRGB and fallback
    return srgb_eotf(v);
}

// Reinhard tone mapping for HDR → SDR
fn tonemap_reinhard(v: f32, peak: f32) -> f32 {
    let scaled = v * peak;
    return scaled / (1.0 + scaled);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(output);
    if gid.x >= dims.x || gid.y >= dims.y {
        return;
    }

    // Sample Y and UV planes
    let y_raw = textureLoad(y_texture, vec2<i32>(gid.xy), 0).r;
    let uv_coord = vec2<i32>(gid.xy) / 2;
    let uv_raw = textureLoad(uv_texture, uv_coord, 0).rg;

    // Apply range scaling:
    // Y:  (raw - y_offset) * y_scale
    // UV: (raw - uv_offset) * uv_scale  (centers around 0)
    let y = (y_raw - params.range_params.x) * params.range_params.y;
    let u = (uv_raw.r - params.range_params.z) * params.range_params.w;
    let v = (uv_raw.g - params.range_params.z) * params.range_params.w;

    // YUV → R'G'B' via color matrix
    let yuv = vec3<f32>(y, u, v);
    var rgb = vec3<f32>(
        dot(params.yuv_to_rgb_0.xyz, yuv),
        dot(params.yuv_to_rgb_1.xyz, yuv),
        dot(params.yuv_to_rgb_2.xyz, yuv),
    );

    // Clamp to valid range before transfer function (avoid NaN from pow of negative)
    rgb = max(rgb, vec3<f32>(0.0));

    // Linearize via inverse transfer function (EOTF)
    let tf = params.transfer_params.x;
    var linear = vec3<f32>(
        linearize(rgb.r, tf),
        linearize(rgb.g, tf),
        linearize(rgb.b, tf),
    );

    // Tone mapping for HDR content (PQ or HLG)
    if tf == TF_PQ || tf == TF_HLG {
        let peak = params.transfer_params.y;
        linear = vec3<f32>(
            tonemap_reinhard(linear.r, peak),
            tonemap_reinhard(linear.g, peak),
            tonemap_reinhard(linear.b, peak),
        );
    }

    // Gamut conversion (e.g. BT.2020 → BT.709, identity for BT.709 content)
    let mapped = vec3<f32>(
        dot(params.gamut_0.xyz, linear),
        dot(params.gamut_1.xyz, linear),
        dot(params.gamut_2.xyz, linear),
    );

    // Encode to sRGB for output (Rgba8Unorm stores values as-is, no auto gamma)
    let clamped = clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0));
    let final_rgb = vec3<f32>(
        srgb_oetf(clamped.r),
        srgb_oetf(clamped.g),
        srgb_oetf(clamped.b),
    );

    textureStore(output, vec2<i32>(gid.xy), vec4<f32>(final_rgb, 1.0));
}

//! Hand-crafted WGSL shaders for ditto3D's Vulkan/Metal `wgpu` viewport renderer.
//!
//! All uniform structs use strictly 16-byte aligned `vec4` / `mat4x4` rows so Rust `#[repr(C)]`
//! `bytemuck::Pod` layouts match WGSL byte-for-byte across Vulkan (Windows/Linux) and Metal (macOS/iOS).
//!
//! Coordinate convention:
//! - `CameraMatrices.projectionMatrix` produces OpenGL clip `z in [-w, +w]` and `+Y` up.
//! - WebGPU/Vulkan/Metal uses `+Y` up in NDC (`y = +1` -> top row `0`, matching Skia top-down with
//!   zero Y-flip) and depth `z in [0, 1]`, so vertex shaders remap `clip.z = (clip.z + clip.w) * 0.5`.

pub const BACKDROP_WGSL: &str = r#"
struct BackdropUniforms {
    top_color: vec4<f32>,
    bottom_color: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> u_backdrop: BackdropUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: VsOut;
    // NDC y = +1 is top (t = 0), NDC y = -1 is bottom (t = 1).
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    out.clip_pos = vec4<f32>(p, 0.9999, 1.0);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let t = clamp(in.uv.y, 0.0, 1.0);
    let rgb = mix(u_backdrop.top_color.rgb, u_backdrop.bottom_color.rgb, t);
    return vec4<f32>(rgb, 1.0);
}
"#;

pub const MESH_WGSL: &str = r#"
struct MeshUniforms {
    view_proj: mat4x4<f32>,
    // xyz = camera_view_dir, w = camera_ortho (0 or 1)
    camera_view_dir_ortho: vec4<f32>,
    // xyz = camera_right, w = shading_mode (0=StudioPbr, 1=MatCap, 2=Wireframe, 3=XRay, 4=SculptClay, 5=SolidSimple)
    camera_right_shading: vec4<f32>,
    // xyz = camera_up, w = channel_solo (0..6)
    camera_up_solo: vec4<f32>,
    // xyz = camera_pos, w = opacity
    camera_pos_opacity: vec4<f32>,
    // x = has_base_color, y = has_aorm, z = has_emissive, w = has_normal; x and z are 2 when sampling gives linear light
    tex_flags: vec4<i32>,
    // x = udim_cols, y = udim_rows, z = has_openpbr_lobes, w = disp_scale_fixed (world_units * 10000)
    udim_grid: vec4<i32>,
}

@group(0) @binding(0) var<uniform> u_mesh: MeshUniforms;
@group(0) @binding(1) var u_sampler: sampler;
@group(0) @binding(2) var u_base_tex: texture_2d<f32>;
@group(0) @binding(3) var u_aorm_tex: texture_2d<f32>;
@group(0) @binding(4) var u_emissive_tex: texture_2d<f32>;
@group(0) @binding(5) var u_normal_tex: texture_2d<f32>;
@group(0) @binding(6) var u_openpbr_tex: texture_2d<f32>;

struct VsIn {
    @location(0) a_pos: vec3<f32>,
    @location(1) a_oct_normal: vec2<f32>,
    @location(2) a_color: vec4<f32>,
    @location(3) a_uv0: vec2<f32>,
}

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) vert_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) disp_h: f32,
}

fn decode_oct(e: vec2<f32>) -> vec3<f32> {
    let ny = 1.0 - abs(e.x) - abs(e.y);
    var xz = e;
    if (ny < 0.0) {
        let sx = select(-1.0, 1.0, xz.x >= 0.0);
        let sy = select(-1.0, 1.0, xz.y >= 0.0);
        xz = (vec2<f32>(1.0) - abs(xz.yx)) * vec2<f32>(sx, sy);
    }
    let n = vec3<f32>(xz.x, ny, xz.y);
    let len = length(n);
    return select(vec3<f32>(0.0, 1.0, 0.0), n / len, len > 1e-5);
}

fn resolve_sample_uv(raw_uv: vec2<f32>) -> vec2<f32> {
    let uv_flipped = vec2<f32>(raw_uv.x, 1.0 - raw_uv.y);
    let grid_x = max(u_mesh.udim_grid.x, 1);
    let grid_y = max(u_mesh.udim_grid.y, 1);
    let multi_tile = grid_x > 1 || grid_y > 1;
    let grid_f = vec2<f32>(f32(grid_x), f32(grid_y));
    let tile = clamp(floor(raw_uv), vec2<f32>(0.0), grid_f - vec2<f32>(1.0));
    let local_uv = clamp(raw_uv - tile, vec2<f32>(0.0005), vec2<f32>(0.9995));
    let tiled_uv = vec2<f32>((tile.x + local_uv.x) / grid_f.x, 1.0 - (tile.y + local_uv.y) / grid_f.y);
    return select(uv_flipped, tiled_uv, multi_tile);
}

fn sample_vertex_height(raw_uv: vec2<f32>) -> f32 {
    let disp_scale = f32(u_mesh.udim_grid.w) * 1e-4;
    if (disp_scale <= 0.0 || u_mesh.tex_flags.y == 0) {
        return 0.5;
    }
    let uv_disp = resolve_sample_uv(raw_uv);
    return textureSampleLevel(u_aorm_tex, u_sampler, uv_disp, 0.0).a;
}

fn height_delta(h: f32) -> f32 {
    let dh = h - 0.5;
    return select(dh, 0.0, abs(dh) < 0.0025);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let vert_n = decode_oct(in.a_oct_normal);
    let disp_scale = f32(u_mesh.udim_grid.w) * 1e-4;
    let h = sample_vertex_height(in.a_uv0);
    let displaced_pos = in.a_pos + vert_n * (height_delta(h) * 2.0 * disp_scale);
    out.world_pos = displaced_pos;
    out.vert_normal = vert_n;
    var vc = in.a_color.rgb;
    if (vc.r > 0.98 && vc.g > 0.98 && vc.b > 0.98) {
        vc = vec3<f32>(0.71, 0.72, 0.74);
    }
    out.color = vc;
    out.uv = in.a_uv0;
    out.disp_h = h;
    var clip = u_mesh.view_proj * vec4<f32>(displaced_pos, 1.0);
    clip.z = (clip.z + clip.w) * 0.5;
    out.clip_pos = clip;
    return out;
}

@vertex
fn vs_outline_mask(in: VsIn) -> @builtin(position) vec4<f32> {
    let vert_n = decode_oct(in.a_oct_normal);
    let disp_scale = f32(u_mesh.udim_grid.w) * 1e-4;
    let h = sample_vertex_height(in.a_uv0);
    let displaced_pos = in.a_pos + vert_n * (height_delta(h) * 2.0 * disp_scale);
    var clip = u_mesh.view_proj * vec4<f32>(displaced_pos, 1.0);
    clip.z = (clip.z + clip.w) * 0.5;
    return clip;
}

@fragment
fn fs_outline_mask() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}

const STUDIO_SOFT1_DIR: vec3<f32> = vec3<f32>(0.5517, 0.7222, 0.4213);
const STUDIO_SOFT2_DIR: vec3<f32> = vec3<f32>(-0.7014, 0.3808, -0.6012);
const KEY_LIGHT_DIR: vec3<f32> = vec3<f32>(0.5767, 0.6596, 0.4797);
const FILL_LIGHT_DIR: vec3<f32> = vec3<f32>(-0.6801, 0.2800, -0.6781);
const RIM_LIGHT_DIR: vec3<f32> = vec3<f32>(-0.1800, 0.5200, -0.8350);

fn perturb_normal(n: vec3<f32>, dp1: vec3<f32>, dp2: vec3<f32>, duv1: vec2<f32>, duv2: vec2<f32>, map_n: vec3<f32>) -> vec3<f32> {
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;
    // `t` and `b` follow the gradients of U and V. Turn them into the unit frame MikkTSpace uses, so
    // stretched or sheared UVs do not change how strongly the map tilts the surface.
    if (dot(t, t) <= 1e-24 || dot(b, b) <= 1e-24) {
        return n;
    }
    let sign_p = select(1.0, -1.0, dot(n, cross(dp1, dp2)) < 0.0);
    let bitangent = normalize(b * sign_p);
    let handedness = select(1.0, -1.0, dot(n, cross(t, b)) < 0.0);
    let tangent = cross(bitangent, n) * handedness;
    let tbn = mat3x3<f32>(tangent, bitangent, n);
    return normalize(tbn * map_n);
}

// Bumps smaller than a pixel average to a shorter normal. The spread they stood for goes into the roughness instead, so
// that highlights keep their size at a distance and do not sparkle. Eight-bit rounding alone shortens normals by 0.008.
fn roughen_for_bumps(rough: f32, normal_length: f32) -> f32 {
    let len = clamp(normal_length + 0.008, 0.1, 1.0);
    let spread = (1.0 - len * len) / (len * (3.0 - len * len));
    let a = rough * rough;
    return sqrt(sqrt(min(a * a + 0.6 * spread, 1.0)));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return mix(lo, hi, step(vec3<f32>(0.04045), c));
}

fn linear_to_srgb(c_in: vec3<f32>) -> vec3<f32> {
    let c = max(c_in, vec3<f32>(0.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return mix(lo, hi, step(vec3<f32>(0.0031308), c));
}

fn pbr_neutral_tone_map(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.76;
    let desaturation = 0.15;
    let x = min(color_in.r, min(color_in.g, color_in.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    var color = color_in - vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

fn d_ggx(ndoth: f32, a2: f32) -> f32 {
    let d = (ndoth * a2 - ndoth) * ndoth + 1.0;
    return a2 / (3.14159265 * d * d + 1e-7);
}

fn v_smith_ggx_correlated(ndotv: f32, ndotl: f32, a2: f32) -> f32 {
    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_open_pbr(vdoth: f32, f0: vec3<f32>, metal: f32) -> vec3<f32> {
    let mu = clamp(vdoth, 0.0, 1.0);
    let u = 1.0 - mu;
    let u2 = u * u;
    let u5 = u2 * u2 * u;
    let schlick = f0 + (vec3<f32>(1.0) - f0) * u5;
    if (metal <= 1e-4) {
        return schlick;
    }
    let mu_bar = 1.0 / 7.0;
    let inv_denom = 1.0 / (mu_bar * pow(1.0 - mu_bar, 6.0));
    let f82_tint = mix(vec3<f32>(0.92), f0, 0.35);
    let f_bar = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - mu_bar, 5.0);
    let b = f_bar * (vec3<f32>(1.0) - f82_tint) * inv_denom;
    let conductor = clamp(schlick - b * mu * (u5 * u), vec3<f32>(0.0), vec3<f32>(1.0));
    return mix(schlick, conductor, metal);
}

fn eval_eon_diffuse(ndotl: f32, ndotv: f32, vdotl: f32, rough: f32) -> f32 {
    let inv_pi = 0.318309886;
    let c1 = 0.5 - 2.0 / (3.0 * 3.14159265);
    let c2 = 2.0 / 3.0 - 28.0 / (15.0 * 3.14159265);
    let s = vdotl - ndotl * ndotv;
    let stinv = select(s, s / max(max(ndotl, ndotv), 1e-4), s > 0.0);
    let af = 1.0 / (1.0 + c1 * rough);
    let f_ss = inv_pi * af * (1.0 + rough * stinv);
    let g_l = c1 * (ndotl - ndotl * ndotl) + c2 * rough * (ndotl * ndotl - ndotl * ndotl * ndotl);
    let g_v = c1 * (ndotv - ndotv * ndotv) + c2 * rough * (ndotv * ndotv - ndotv * ndotv * ndotv);
    let e_avg = af * (1.0 + (c2 / 3.0) * rough);
    let f_ms = inv_pi * max(0.0, 1.0 - af * (1.0 + rough * g_l))
        * max(0.0, 1.0 - af * (1.0 + rough * g_v)) / max(1.0 - e_avg, 1e-4);
    return max(f_ss + f_ms * 0.25, 0.0);
}

fn env_brdf_approx(rough: f32, ndotv: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

fn d_charlie(ndoth: f32, rough: f32) -> f32 {
    let r = clamp(rough, 0.08, 1.0);
    let inv_r = 1.0 / (r * r);
    let sin2h = max(1.0 - ndoth * ndoth, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * 3.14159265);
}

fn v_neubelt(ndotv: f32, ndotl: f32) -> f32 {
    return 1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 1e-4);
}

// OpenPBR Surface v1.0 full layered evaluator:
// Fuzz/Sheen (§6.6) over Coat dielectric + darkening (§6.4) over Metal/Dielectric+Subsurface (§6.3) base slab.
fn eval_open_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    base_lin: vec3<f32>,
    rough: f32,
    metal: f32,
    coat_w: f32,
    coat_r: f32,
    fuzz_w: f32,
    sss_w: f32,
) -> vec3<f32> {
    let raw_ndotl = dot(n, l);
    let ndotl = max(raw_ndotl, 0.0);
    let ndotv = max(dot(n, v), 1e-4);

    // Coat internal multiple-reflection darkening (OpenPBR §6.4.2, coat IOR = 1.5 -> K_r = 0.5733).
    let k_r = 0.573333;
    let base_dark = base_lin * (1.0 - k_r) / max(vec3<f32>(1.0) - k_r * base_lin, vec3<f32>(1e-3));
    let base_under = mix(base_lin, base_dark, coat_w * 0.85);

    var slab = vec3<f32>(0.0);
    if (ndotl > 1e-5) {
        let h = normalize(v + l);
        let ndoth = max(dot(n, h), 0.0);
        let vdoth = max(dot(v, h), 0.0);
        let r = clamp(rough, 0.045, 1.0);
        let a = r * r;
        let a2 = a * a;
        let f0 = mix(vec3<f32>(0.04), base_under, metal);
        let f = f_open_pbr(vdoth, f0, metal);
        let d = d_ggx(ndoth, a2);
        let vis = v_smith_ggx_correlated(ndotv, ndotl, a2);
        let ab_v = env_brdf_approx(r, ndotv);
        let ab_l = env_brdf_approx(r, ndotl);
        let e_ss = clamp(ab_v.x + ab_v.y, 0.08, 1.0);
        let multi_scatter = vec3<f32>(1.0) + f0 * (1.0 / e_ss - 1.0);
        let spec = (d * vis) * f * multi_scatter;
        let e_spec_v = clamp(f0 * ab_v.x + vec3<f32>(ab_v.y), vec3<f32>(0.0), vec3<f32>(1.0));
        let e_spec_l = clamp(f0 * ab_l.x + vec3<f32>(ab_l.y), vec3<f32>(0.0), vec3<f32>(1.0));
        let kd = (vec3<f32>(1.0) - max(e_spec_v, e_spec_l)) * (1.0 - metal);
        let eon_diff = kd * base_under * eval_eon_diffuse(ndotl, ndotv, dot(v, l), r) * ndotl;
        let base_direct = (eon_diff * (1.0 - sss_w) + spec * ndotl);

        // Coat dielectric GGX layer (§6.4, IOR = 1.5 -> F0 = 0.04).
        if (coat_w > 1e-4) {
            let cr = clamp(coat_r, 0.045, 1.0);
            let ca = cr * cr;
            let ca2 = ca * ca;
            let u = 1.0 - vdoth;
            let u2 = u * u;
            let f_coat = 0.04 + 0.96 * (u2 * u2 * u);
            let coat_spec = d_ggx(ndoth, ca2) * v_smith_ggx_correlated(ndotv, ndotl, ca2) * f_coat;
            slab = base_direct * (1.0 - coat_w * f_coat) + vec3<f32>(coat_w * coat_spec * ndotl);
        } else {
            slab = base_direct;
        }

        // Fuzz / Sheen layer (§6.6, Charlie NDF + Neubelt visibility) above Coat.
        if (fuzz_w > 1e-4) {
            let fuzz_col = mix(vec3<f32>(1.0), base_lin * 0.65 + vec3<f32>(0.35), 0.35);
            let e_fuzz = clamp(0.18 + 0.55 * pow(1.0 - ndotv, 2.2), 0.0, 0.85);
            let fuzz_brdf = d_charlie(ndoth, 0.5) * v_neubelt(ndotv, ndotl);
            slab = slab * (1.0 - fuzz_w * e_fuzz) + fuzz_col * (fuzz_w * fuzz_brdf * ndotl);
        }
    }

    // Subsurface scattering (§6.3): wrapped diffuse across terminator + warm backlit transmission.
    if (sss_w > 1e-4 && metal < 0.999) {
        let wrap = 0.55 * sss_w;
        let ndotl_wrap = clamp((raw_ndotl + wrap) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
        let sss_tint = mix(base_under, pow(max(base_under, vec3<f32>(1e-4)), vec3<f32>(0.75)) * vec3<f32>(1.18, 0.86, 0.74), 0.55);
        let back = pow(clamp(dot(v, -l), 0.0, 1.0), 3.0) * 0.25 * sss_w;
        let coat_att = 1.0 - coat_w * 0.04;
        let sss_contrib = (1.0 - metal) * sss_w * coat_att * sss_tint * (ndotl_wrap * 0.318309886 + back * 0.318309886);
        slab = slab + sss_contrib;
    }

    return slab * radiance;
}

fn eval_studio_dome(dir: vec3<f32>) -> vec3<f32> {
    let y = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    let ground = vec3<f32>(0.04, 0.042, 0.048);
    let horizon = vec3<f32>(0.28, 0.29, 0.32);
    let zenith = vec3<f32>(0.56, 0.58, 0.64);
    let sy = smoothstep(0.0, 1.0, y);
    let horiz_glow = exp(-dir.y * dir.y * 5.0);
    return mix(ground, zenith, sy) + (horizon - 0.5 * (ground + zenith)) * horiz_glow;
}

// The studio dome and its two soft lights, averaged over the hemisphere around n: a fit within 1% of the integral.
fn eval_studio_irradiance(n: vec3<f32>) -> vec3<f32> {
    let env = vec3<f32>(0.290, 0.301, 0.332) + vec3<f32>(0.208, 0.215, 0.237) * n.y
        + vec3<f32>(0.005, 0.006, 0.006) * (n.y * n.y);
    let s1 = max(dot(n, STUDIO_SOFT1_DIR), 0.0);
    let s2 = max(dot(n, STUDIO_SOFT2_DIR), 0.0);
    return env + vec3<f32>(0.95, 0.94, 0.92) * (s1 * 0.055) + vec3<f32>(0.45, 0.49, 0.58) * (s2 * 0.052);
}

fn eval_studio_ibl(dir: vec3<f32>, n: vec3<f32>, rough: f32) -> vec3<f32> {
    let env = eval_studio_dome(dir);
    let inv_r = clamp(1.0 - rough, 0.0, 1.0);
    let soft_fade = inv_r * inv_r;
    let lobe_pow = mix(1.5, 48.0, soft_fade);
    let soft1 = pow(max(dot(dir, STUDIO_SOFT1_DIR), 0.0), lobe_pow);
    let soft2 = pow(max(dot(dir, STUDIO_SOFT2_DIR), 0.0), max(1.0, lobe_pow * 0.5));
    let spec_env = env + vec3<f32>(0.95, 0.94, 0.92) * (soft1 * 1.35 * soft_fade)
        + vec3<f32>(0.45, 0.49, 0.58) * (soft2 * 0.65 * soft_fade);
    return mix(eval_studio_irradiance(n), spec_env, inv_r);
}

fn eval_view_space_matcap(n: vec3<f32>, view_dir: vec3<f32>, cam_right: vec3<f32>, cam_up: vec3<f32>, base_lin: vec3<f32>) -> vec3<f32> {
    let vn = normalize(vec3<f32>(dot(n, cam_right), dot(n, cam_up), max(dot(n, view_dir), 0.0)));
    let key = max(dot(vn, normalize(vec3<f32>(-0.35, 0.55, 0.76))), 0.0);
    let fill = max(dot(vn, normalize(vec3<f32>(0.65, -0.25, 0.71))), 0.0);
    let rim = pow(clamp(1.0 - vn.z, 0.0, 1.0), 2.5);
    let spec = pow(max(dot(vn, normalize(vec3<f32>(-0.22, 0.42, 0.88))), 0.0), 28.0);
    let diffuse_light = vec3<f32>(0.24) + vec3<f32>(0.88, 0.87, 0.86) * key + vec3<f32>(0.26, 0.28, 0.32) * fill;
    let hdr = base_lin * diffuse_light + vec3<f32>(0.18) * spec + base_lin * rim * 0.32;
    return linear_to_srgb(pbr_neutral_tone_map(hdr));
}

fn parallax_occlusion_uv(
    sample_uv: vec2<f32>,
    tile_min: vec2<f32>,
    tile_max: vec2<f32>,
    multi_tile: bool,
    grid_f: vec2<f32>,
    n: vec3<f32>,
    view_dir: vec3<f32>,
    dp1: vec3<f32>,
    dp2: vec3<f32>,
    grad_x: vec2<f32>,
    grad_y: vec2<f32>,
    base_h: f32,
    disp_scale: f32,
) -> vec2<f32> {
    let ndv = dot(n, view_dir);
    if (ndv <= 0.05) {
        return sample_uv;
    }
    let v_tan = view_dir - n * ndv;
    let delta_p = v_tan * (2.0 * disp_scale / max(ndv, 0.25));
    let area = dot(n, cross(dp1, dp2));
    if (abs(area) <= 1e-18) {
        return sample_uv;
    }
    let dp2perp = cross(dp2, n);
    let dp1perp = cross(n, dp1);
    let a = dot(dp2perp, delta_p) / area;
    let b = dot(dp1perp, delta_p) / area;
    let max_shift = vec2<f32>(0.04) / grid_f;
    let uv_span = clamp(a * grad_x + b * grad_y, -max_shift, max_shift);
    if (dot(uv_span, uv_span) <= 1e-12) {
        return sample_uv;
    }

    var hi = 1.0;
    var hi_uv = sample_uv + uv_span * (hi - base_h);
    hi_uv = select(hi_uv, clamp(hi_uv, tile_min, tile_max), multi_tile);
    var h_hi = textureSampleLevel(u_aorm_tex, u_sampler, hi_uv, 0.0).a;
    if (h_hi >= hi) {
        return hi_uv;
    }
    var lo = 0.0;
    var h_lo = h_hi;
    let step_h = 0.125;
    for (var i = 1; i <= 8; i = i + 1) {
        let cur = max(1.0 - f32(i) * step_h, 0.0);
        var cur_uv = sample_uv + uv_span * (cur - base_h);
        cur_uv = select(cur_uv, clamp(cur_uv, tile_min, tile_max), multi_tile);
        let h_cur = textureSampleLevel(u_aorm_tex, u_sampler, cur_uv, 0.0).a;
        if (h_cur >= cur) {
            lo = cur;
            h_lo = h_cur;
            break;
        }
        hi = cur;
        h_hi = h_cur;
    }
    for (var r = 0; r < 2; r = r + 1) {
        let mid = 0.5 * (lo + hi);
        var mid_uv = sample_uv + uv_span * (mid - base_h);
        mid_uv = select(mid_uv, clamp(mid_uv, tile_min, tile_max), multi_tile);
        let h_mid = textureSampleLevel(u_aorm_tex, u_sampler, mid_uv, 0.0).a;
        if (h_mid >= mid) {
            lo = mid;
            h_lo = h_mid;
        } else {
            hi = mid;
            h_hi = h_mid;
        }
    }
    let d_lo = max(h_lo - lo, 0.0);
    let d_hi = max(hi - h_hi, 0.0);
    let t = d_lo / max(d_lo + d_hi, 1e-6);
    let final_h = mix(lo, hi, t);
    let shifted = sample_uv + uv_span * (final_h - base_h);
    return select(shifted, clamp(shifted, tile_min, tile_max), multi_tile);
}

@fragment
fn fs_main(in: VsOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    // Compute derivatives unconditionally in uniform control flow for WGSL validity.
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let uv_flipped = vec2<f32>(in.uv.x, 1.0 - in.uv.y);
    let duv1 = dpdx(uv_flipped);
    let duv2 = dpdy(uv_flipped);

    let vert_norm_len = length(in.vert_normal);
    var n: vec3<f32>;
    if (vert_norm_len > 0.2) {
        n = in.vert_normal / vert_norm_len;
    } else {
        // In WebGPU/Vulkan/Metal screen +Y points down, so dpdy points down; cross(dp2, dp1) points outward for CCW.
        let face_n = cross(dp2, dp1);
        let face_len = length(face_n);
        n = select(vec3<f32>(0.0, 1.0, 0.0), face_n / face_len, face_len > 1e-8);
    }

    let ortho = u_mesh.camera_view_dir_ortho.w > 0.5;
    let view_dir = select(
        normalize(u_mesh.camera_pos_opacity.xyz - in.world_pos),
        normalize(u_mesh.camera_view_dir_ortho.xyz),
        ortho,
    );
    var raw_ndotv = dot(n, view_dir);
    if (!front_facing && raw_ndotv < -0.25) {
        n = -n;
        raw_ndotv = -raw_ndotv;
    }
    var ndotv = max(0.0, raw_ndotv);

    var base = in.color;
    var ao = 1.0;
    var rough = 0.48;
    var metal = 0.0;
    var emissive = vec3<f32>(0.0);

    let grid_x = max(u_mesh.udim_grid.x, 1);
    let grid_y = max(u_mesh.udim_grid.y, 1);
    let multi_tile = grid_x > 1 || grid_y > 1;
    let grid_f = vec2<f32>(f32(grid_x), f32(grid_y));
    let tile = clamp(floor(in.uv), vec2<f32>(0.0), grid_f - vec2<f32>(1.0));
    let local_uv = clamp(in.uv - tile, vec2<f32>(0.0005), vec2<f32>(0.9995));
    let tiled_uv = vec2<f32>((tile.x + local_uv.x) / grid_f.x, 1.0 - (tile.y + local_uv.y) / grid_f.y);
    let sample_uv = select(uv_flipped, tiled_uv, multi_tile);
    let grad_x = select(duv1, duv1 / grid_f, multi_tile);
    let grad_y = select(duv2, duv2 / grid_f, multi_tile);

    let tile_min = vec2<f32>((tile.x + 0.0005) / grid_f.x, 1.0 - (tile.y + 0.9995) / grid_f.y);
    let tile_max = vec2<f32>((tile.x + 0.9995) / grid_f.x, 1.0 - (tile.y + 0.0005) / grid_f.y);
    let solo = i32(round(u_mesh.camera_up_solo.w));
    let shading = i32(round(u_mesh.camera_right_shading.w));
    let disp_scale = f32(u_mesh.udim_grid.w) * 1e-4;
    var final_uv = sample_uv;
    if (disp_scale > 0.0 && u_mesh.tex_flags.y != 0 && solo == 0 && shading == 0) {
        final_uv = parallax_occlusion_uv(
            sample_uv,
            tile_min,
            tile_max,
            multi_tile,
            grid_f,
            n,
            view_dir,
            dp1,
            dp2,
            grad_x,
            grad_y,
            in.disp_h,
            disp_scale,
        );
    }

    // Sample with explicit gradients so uniform control flow is never violated on any driver.
    let base_sample = textureSampleGrad(u_base_tex, u_sampler, final_uv, grad_x, grad_y);
    let aorm_sample = textureSampleGrad(u_aorm_tex, u_sampler, final_uv, grad_x, grad_y);
    let emissive_sample = textureSampleGrad(u_emissive_tex, u_sampler, final_uv, grad_x, grad_y);
    let normal_sample = textureSampleGrad(u_normal_tex, u_sampler, final_uv, grad_x, grad_y);
    let openpbr_sample = textureSampleGrad(u_openpbr_tex, u_sampler, final_uv, grad_x, grad_y);

    var tex_alpha = 1.0;
    var height_val = 0.5;
    if (u_mesh.tex_flags.x != 0) {
        base = base_sample.rgb;
        if (u_mesh.tex_flags.x == 2) { base = linear_to_srgb(base); }
        tex_alpha = base_sample.a;
    }
    if (u_mesh.tex_flags.y != 0) {
        ao = aorm_sample.r;
        rough = aorm_sample.g;
        metal = aorm_sample.b;
        height_val = aorm_sample.a;
    }
    if (u_mesh.tex_flags.z != 0) {
        emissive = emissive_sample.rgb;
        if (u_mesh.tex_flags.z == 2) { emissive = linear_to_srgb(emissive); }
    }
    if (u_mesh.tex_flags.w != 0) {
        let map_n = normal_sample.rgb * 2.0 - vec3<f32>(1.0);
        if (dot(map_n.xy, map_n.xy) > 1e-4) {
            n = perturb_normal(n, dp1, -dp2, duv1, -duv2, map_n);
            ndotv = max(0.0, dot(n, view_dir));
        }
        rough = roughen_for_bumps(rough, length(map_n));
    }
    var coat_w = 0.0;
    var coat_r = 0.1;
    var fuzz_w = 0.0;
    var sss_w = 0.0;
    if (u_mesh.udim_grid.z != 0) {
        coat_w = clamp(openpbr_sample.r, 0.0, 1.0);
        coat_r = clamp(openpbr_sample.g, 0.045, 1.0);
        fuzz_w = clamp(openpbr_sample.b, 0.0, 1.0);
        sss_w = clamp(openpbr_sample.a, 0.0, 1.0);
    }

    if (solo == 1) { return vec4<f32>(base, 1.0); }
    if (solo == 2) { return vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0); }
    if (solo == 3) { return vec4<f32>(vec3<f32>(rough), 1.0); }
    if (solo == 4) { return vec4<f32>(vec3<f32>(metal), 1.0); }
    if (solo == 5) { return vec4<f32>(vec3<f32>(ao), 1.0); }
    if (solo == 6) { return vec4<f32>(emissive, 1.0); }
    if (solo == 7) { return vec4<f32>(vec3<f32>(height_val), 1.0); }
    if (solo == 8) { return vec4<f32>(vec3<f32>(tex_alpha), 1.0); }

    if (tex_alpha < 0.01) {
        discard;
    }

    let cam_right = u_mesh.camera_right_shading.xyz;
    let cam_up = u_mesh.camera_up_solo.xyz;
    let base_lin = srgb_to_linear(base);
    let em_lin = srgb_to_linear(emissive);
    let opacity = u_mesh.camera_pos_opacity.w;

    if (shading == 1) {
        let matcap_lit = eval_view_space_matcap(n, view_dir, cam_right, cam_up, base_lin);
        return vec4<f32>(clamp(matcap_lit, vec3<f32>(0.0), vec3<f32>(1.0)), tex_alpha * opacity);
    }
    if (shading == 4) {
        let vn = normalize(vec3<f32>(dot(n, cam_right), dot(n, cam_up), dot(n, view_dir)));
        let key = max(dot(vn, normalize(vec3<f32>(-0.28, 0.62, 0.73))), 0.0);
        let fill = max(dot(vn, normalize(vec3<f32>(0.58, -0.30, 0.76))), 0.0);
        let wrap = clamp(vn.z * 0.5 + 0.5, 0.0, 1.0);
        let spec = pow(max(dot(vn, normalize(vec3<f32>(-0.18, 0.44, 0.88))), 0.0), 14.0);
        let rim = pow(clamp(1.0 - max(vn.z, 0.0), 0.0, 1.0), 3.0);
        let clay_light = vec3<f32>(0.16, 0.165, 0.18) + vec3<f32>(0.76, 0.75, 0.73) * key
            + vec3<f32>(0.22, 0.24, 0.28) * fill + vec3<f32>(0.10) * wrap;
        let hdr_clay = base_lin * clay_light * (0.35 + 0.65 * ao) + vec3<f32>(0.075) * spec
            + base_lin * rim * 0.16 + em_lin * 2.4;
        return vec4<f32>(clamp(linear_to_srgb(pbr_neutral_tone_map(hdr_clay)), vec3<f32>(0.0), vec3<f32>(1.0)), tex_alpha * opacity);
    }
    if (shading == 5) {
        let hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
        let head = clamp(dot(n, view_dir), 0.0, 1.0);
        let simple_light = mix(vec3<f32>(0.28, 0.29, 0.32), vec3<f32>(0.54, 0.55, 0.58), hemi) + vec3<f32>(0.44) * head;
        let hdr_simple = base_lin * simple_light * (0.45 + 0.55 * ao) + em_lin * 2.4;
        return vec4<f32>(clamp(linear_to_srgb(pbr_neutral_tone_map(hdr_simple)), vec3<f32>(0.0), vec3<f32>(1.0)), tex_alpha * opacity);
    }

    let direct = eval_open_pbr_light(n, view_dir, KEY_LIGHT_DIR, vec3<f32>(2.45, 2.42, 2.38), base_lin, rough, metal, coat_w, coat_r, fuzz_w, sss_w)
        + eval_open_pbr_light(n, view_dir, FILL_LIGHT_DIR, vec3<f32>(0.78, 0.82, 0.90), base_lin, rough, metal, coat_w, coat_r, fuzz_w, sss_w)
        + eval_open_pbr_light(n, view_dir, RIM_LIGHT_DIR, vec3<f32>(0.52, 0.55, 0.62), base_lin, rough, metal, coat_w, coat_r, fuzz_w, sss_w);

    let r_clamped = clamp(rough, 0.045, 1.0);
    let k_r_ibl = 0.573333;
    let base_dark_ibl = base_lin * (1.0 - k_r_ibl) / max(vec3<f32>(1.0) - k_r_ibl * base_lin, vec3<f32>(1e-3));
    let base_ibl_albedo = mix(base_lin, base_dark_ibl, coat_w * 0.85);
    let f0 = mix(vec3<f32>(0.04), base_ibl_albedo, metal);
    let env_ab = env_brdf_approx(r_clamped, ndotv);
    let spec_brdf = max(f0 * env_ab.x + vec3<f32>(env_ab.y), vec3<f32>(0.0));
    let kd_ibl = max(vec3<f32>(1.0) - spec_brdf, vec3<f32>(0.0)) * (1.0 - metal);
    let irrad = eval_studio_irradiance(n);
    let refl_dir = reflect(-view_dir, n);
    let smoothness = clamp(1.0 - r_clamped, 0.0, 1.0);
    let spec_dir = normalize(mix(n, refl_dir, smoothness * (sqrt(smoothness) + r_clamped)));
    let prefilt = eval_studio_ibl(spec_dir, n, r_clamped);
    let spec_occ = clamp(pow(ndotv + ao, exp2(-16.0 * r_clamped - 1.0)) - 1.0 + ao, 0.0, 1.0);
    var ibl = kd_ibl * base_ibl_albedo * irrad * ao + spec_brdf * prefilt * spec_occ;

    if (coat_w > 1e-4) {
        let cr = clamp(coat_r, 0.045, 1.0);
        let coat_ab = env_brdf_approx(cr, ndotv);
        let coat_env_f = clamp(0.04 * coat_ab.x + coat_ab.y, 0.0, 1.0);
        let coat_smooth = clamp(1.0 - cr, 0.0, 1.0);
        let coat_dir = normalize(mix(n, refl_dir, coat_smooth * (sqrt(coat_smooth) + cr)));
        let coat_prefilt = eval_studio_ibl(coat_dir, n, cr);
        let coat_occ = clamp(pow(ndotv + ao, exp2(-16.0 * cr - 1.0)) - 1.0 + ao, 0.0, 1.0);
        ibl = ibl * (1.0 - coat_w * coat_env_f) + vec3<f32>(coat_w * coat_env_f) * coat_prefilt * coat_occ;
    }
    if (fuzz_w > 1e-4) {
        let fuzz_col = mix(vec3<f32>(1.0), base_lin * 0.65 + vec3<f32>(0.35), 0.35);
        let e_fuzz = clamp(0.18 + 0.55 * pow(1.0 - ndotv, 2.2), 0.0, 0.85);
        ibl = ibl * (1.0 - fuzz_w * e_fuzz) + fuzz_col * (fuzz_w * e_fuzz) * irrad * ao;
    }

    let hdr = direct * (0.25 + 0.75 * ao) + ibl + em_lin * 2.4;
    let lit = linear_to_srgb(pbr_neutral_tone_map(hdr));
    let xray_fresnel = pow(1.0 - ndotv, 2.2);
    let xray_alpha = mix(0.28, 0.62, xray_fresnel);
    let alpha = select(tex_alpha * opacity, xray_alpha * tex_alpha * opacity, shading == 3);
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
"#;

pub const GRID_WGSL: &str = r#"
struct GridUniforms {
    view_proj: mat4x4<f32>,
    eye_ortho: vec4<f32>,
    fwd_distance: vec4<f32>,
    right_minor_step: vec4<f32>,
    up_fade_radius: vec4<f32>,
    // xy = half_size, zw = center_xz
    half_size_center_xz: vec4<f32>,
    line_color: vec4<f32>,
    axis_x_color: vec4<f32>,
    axis_z_color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_grid: GridUniforms;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

struct FsOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: VsOut;
    out.ndc = p;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    return out;
}

fn grid_ring_alpha(pos: vec2<f32>, fw: vec2<f32>, step_size: f32, ring_fade: f32) -> f32 {
    let max_fw = max(fw.x, fw.y);
    let aa = clamp(1.0 - (max_fw / step_size - 0.14) / 0.36, 0.0, 1.0);
    if (aa <= 0.001) {
        return 0.0;
    }
    let major_step = step_size * 5.0;
    let minor_dist = abs(fract(pos / step_size + vec2<f32>(0.5)) - vec2<f32>(0.5)) * step_size;
    let major_dist = abs(fract(pos / major_step + vec2<f32>(0.5)) - vec2<f32>(0.5)) * major_step;
    let cov_minor = clamp(max(1.0 - minor_dist.x / (fw.x * 1.15), 1.0 - minor_dist.y / (fw.y * 1.15)), 0.0, 1.0);
    let cov_major = clamp(max(1.0 - major_dist.x / (fw.x * 1.35), 1.0 - major_dist.y / (fw.y * 1.35)), 0.0, 1.0);
    return max(cov_minor * 0.16 * aa * ring_fade, cov_major * 0.32 * aa * ring_fade);
}

@fragment
fn fs_main(in: VsOut) -> FsOut {
    let ortho = u_grid.eye_ortho.w > 0.5;
    let eye = u_grid.eye_ortho.xyz;
    let fwd = u_grid.fwd_distance.xyz;
    let dist = u_grid.fwd_distance.w;
    let right = u_grid.right_minor_step.xyz;
    let minor_step = u_grid.right_minor_step.w;
    let up = u_grid.up_fade_radius.xyz;
    let fade_radius = u_grid.up_fade_radius.w;
    let half_size = u_grid.half_size_center_xz.xy;
    let center_xz = u_grid.half_size_center_xz.zw;

    let s = in.ndc * half_size;
    let ro = select(eye, eye + right * (s.x * dist) + up * (s.y * dist), ortho);
    let rd = select(fwd + right * s.x + up * s.y, fwd, ortho);
    let safe_rdy = select(rd.y, 1.0, abs(rd.y) < 1e-5);
    let t = -ro.y / safe_rdy;
    let world_pos = ro + rd * max(t, 0.0);
    let fw = max(fwidth(world_pos.xz), vec2<f32>(1e-5));

    if (abs(rd.y) < 1e-5 || t <= 0.0) {
        discard;
    }

    let clip = u_grid.view_proj * vec4<f32>(world_pos, 1.0);
    if (clip.w <= 1e-4) {
        discard;
    }
    let ndc_z = clip.z / clip.w;
    let depth = clamp(ndc_z * 0.5 + 0.5, 0.0, 1.0);

    let d_xz = world_pos.xz - center_xz;
    let dist_sq = dot(d_xz, d_xz);
    let r0 = max(fade_radius, 1.0);
    let r1 = r0 * 5.0;
    let r2 = r0 * 25.0;
    let f0 = exp(-dist_sq / (r0 * r0));
    let f1 = exp(-dist_sq / (r1 * r1));
    let f2 = exp(-dist_sq / (r2 * r2));
    if (f2 < 0.01) {
        discard;
    }

    let a0 = grid_ring_alpha(world_pos.xz, fw, minor_step, f0);
    let a1 = grid_ring_alpha(world_pos.xz, fw, minor_step * 5.0, f1);
    let a2 = grid_ring_alpha(world_pos.xz, fw, minor_step * 25.0, f2);
    var alpha = max(a0, max(a1, a2));
    var col = u_grid.line_color.rgb;

    let cov_x = clamp(1.0 - abs(world_pos.z) / (fw.y * 1.55), 0.0, 1.0);
    let cov_z = clamp(1.0 - abs(world_pos.x) / (fw.x * 1.55), 0.0, 1.0);
    let a_x = cov_x * 0.85 * f2;
    let a_z = cov_z * 0.85 * f2;
    if (a_x > alpha) {
        col = u_grid.axis_x_color.rgb;
        alpha = a_x;
    }
    if (a_z > alpha) {
        col = u_grid.axis_z_color.rgb;
        alpha = a_z;
    }
    if (alpha < 0.01) {
        discard;
    }

    var out: FsOut;
    out.color = vec4<f32>(col, alpha);
    out.depth = depth;
    return out;
}
"#;

pub const OUTLINE_WGSL: &str = r#"
struct OutlineCompUniforms {
    outline_color: vec4<f32>,
    texel_size: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_comp: OutlineCompUniforms;
@group(0) @binding(1) var u_mask_sampler: sampler;
@group(0) @binding(2) var u_mask_tex: texture_2d<f32>;

struct CompVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_comp(@builtin(vertex_index) vid: u32) -> CompVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: CompVsOut;
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    return out;
}

fn diag4(uv: vec2<f32>, radius: f32) -> f32 {
    let d = u_comp.texel_size.xy * radius;
    let a = max(
        textureSampleLevel(u_mask_tex, u_mask_sampler, uv + d, 0.0).r,
        textureSampleLevel(u_mask_tex, u_mask_sampler, uv - d, 0.0).r,
    );
    let b = max(
        textureSampleLevel(u_mask_tex, u_mask_sampler, uv + vec2<f32>(d.x, -d.y), 0.0).r,
        textureSampleLevel(u_mask_tex, u_mask_sampler, uv + vec2<f32>(-d.x, d.y), 0.0).r,
    );
    return max(a, b);
}

@fragment
fn fs_comp(in: CompVsOut) -> @location(0) vec4<f32> {
    let center = textureSampleLevel(u_mask_tex, u_mask_sampler, in.uv, 0.0).r;
    if (center > 0.5) {
        discard;
    }
    if (diag4(in.uv, 0.75) > 0.20) {
        return vec4<f32>(u_comp.outline_color.rgb, 0.95);
    }
    if (diag4(in.uv, 1.65) <= 0.10) {
        discard;
    }
    return vec4<f32>(u_comp.outline_color.rgb, 0.45);
}
"#;

pub const OVERLAY_WGSL: &str = r#"
struct OverlayUniforms {
    view_proj: mat4x4<f32>,
    // xy = viewport_size, z = depth_bias, w = 0
    viewport_bias: vec4<f32>,
    camera_view_dir: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_ov: OverlayUniforms;

struct LineVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
}

@vertex
fn vs_line(@location(0) a_pos: vec3<f32>, @location(1) a_color: vec4<f32>) -> LineVsOut {
    var out: LineVsOut;
    out.color = a_color;
    var clip = u_ov.view_proj * vec4<f32>(a_pos, 1.0);
    clip.z = (clip.z + clip.w) * 0.5 - u_ov.viewport_bias.z * clip.w;
    out.clip_pos = clip;
    return out;
}

@fragment
fn fs_line(in: LineVsOut) -> @location(0) vec4<f32> {
    return in.color;
}

struct PointVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) corner: vec2<f32>,
    @location(1) color: vec4<f32>,
}

@vertex
fn vs_point(
    @location(0) a_pos: vec3<f32>,
    @location(1) a_corner: vec2<f32>,
    @location(2) a_color: vec4<f32>,
    @location(3) a_size: f32,
) -> PointVsOut {
    var out: PointVsOut;
    out.corner = a_corner;
    out.color = a_color;
    var clip = u_ov.view_proj * vec4<f32>(a_pos, 1.0);
    clip.z = (clip.z + clip.w) * 0.5 - 0.00004 * clip.w;
    let px_to_ndc = vec2<f32>(2.0) / max(u_ov.viewport_bias.xy, vec2<f32>(1.0));
    clip.x += a_corner.x * (a_size * 0.5) * px_to_ndc.x * clip.w;
    clip.y += a_corner.y * (a_size * 0.5) * px_to_ndc.y * clip.w;
    out.clip_pos = clip;
    return out;
}

@fragment
fn fs_point(in: PointVsOut) -> @location(0) vec4<f32> {
    let r = length(in.corner);
    if (r > 1.0) {
        discard;
    }
    let edge = smoothstep(1.0, 0.68, r);
    let border = smoothstep(0.60, 0.88, r);
    let rgb = mix(in.color.rgb, in.color.rgb * 0.25, border * 0.65);
    return vec4<f32>(rgb, in.color.a * edge);
}

struct SymVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) plane_uv: vec2<f32>,
    @location(2) color: vec4<f32>,
}

@vertex
fn vs_sym(
    @location(0) a_pos: vec3<f32>,
    @location(1) a_normal: vec3<f32>,
    @location(2) a_plane_uv: vec2<f32>,
    @location(3) a_color: vec4<f32>,
) -> SymVsOut {
    var out: SymVsOut;
    out.normal = a_normal;
    out.plane_uv = a_plane_uv;
    out.color = a_color;
    var clip = u_ov.view_proj * vec4<f32>(a_pos, 1.0);
    clip.z = (clip.z + clip.w) * 0.5;
    out.clip_pos = clip;
    return out;
}

@fragment
fn fs_sym(in: SymVsOut) -> @location(0) vec4<f32> {
    let r = length(in.plane_uv);
    let edge_fade = smoothstep(1.0, 0.28, r);
    if (edge_fade < 0.004) {
        discard;
    }
    let ndv = abs(dot(normalize(in.normal), normalize(u_ov.camera_view_dir.xyz)));
    let fresnel = pow(1.0 - clamp(ndv, 0.0, 1.0), 2.1);
    let band_a = smoothstep(0.62, 0.96, sin((in.plane_uv.x * 2.2 + in.plane_uv.y * 1.7) * 3.14159) * 0.5 + 0.5);
    let band_b = smoothstep(0.84, 0.99, sin((in.plane_uv.x * 4.8 + in.plane_uv.y * 3.6 + 0.7) * 3.14159) * 0.5 + 0.5);
    let sheen = band_a * 0.18 + band_b * 0.20;
    let spine = exp(-min(abs(in.plane_uv.x), abs(in.plane_uv.y)) * 22.0) * 0.12;
    let mirror_tint = mix(in.color.rgb, vec3<f32>(0.90, 0.95, 1.0), clamp(fresnel * 0.55 + sheen * 0.95, 0.0, 0.85));
    let alpha = (in.color.a + fresnel * 0.14 + sheen * 0.18 + spine) * edge_fade;
    return vec4<f32>(mirror_tint, clamp(alpha, 0.0, 0.55));
}
"#;

pub const BLOOM_WGSL: &str = r#"
struct EmissiveUniforms {
    view_proj: mat4x4<f32>,
    // x = has_emissive (2 when sampling gives linear light), y = udim_cols, z = udim_rows, w = 0
    flags: vec4<i32>,
}

@group(0) @binding(0) var<uniform> u_em: EmissiveUniforms;
@group(0) @binding(1) var u_em_sampler: sampler;
@group(0) @binding(2) var u_em_tex: texture_2d<f32>;

struct EmVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_emissive(@location(0) a_pos: vec3<f32>, @location(3) a_uv0: vec2<f32>) -> EmVsOut {
    var out: EmVsOut;
    out.uv = a_uv0;
    var clip = u_em.view_proj * vec4<f32>(a_pos, 1.0);
    clip.z = (clip.z + clip.w) * 0.5;
    out.clip_pos = clip;
    return out;
}

@fragment
fn fs_emissive(in: EmVsOut) -> @location(0) vec4<f32> {
    let grid_x = max(u_em.flags.y, 1);
    let grid_y = max(u_em.flags.z, 1);
    let multi_tile = grid_x > 1 || grid_y > 1;
    let grid_f = vec2<f32>(f32(grid_x), f32(grid_y));
    let tile = clamp(floor(in.uv), vec2<f32>(0.0), grid_f - vec2<f32>(1.0));
    let local_uv = clamp(in.uv - tile, vec2<f32>(0.0005), vec2<f32>(0.9995));
    let sample_uv = select(
        vec2<f32>(in.uv.x, 1.0 - in.uv.y),
        vec2<f32>((tile.x + local_uv.x) / grid_f.x, 1.0 - (tile.y + local_uv.y) / grid_f.y),
        multi_tile,
    );
    let c = textureSampleLevel(u_em_tex, u_em_sampler, sample_uv, 0.0).rgb;
    if (u_em.flags.x == 0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    let decoded = mix(lo, hi, step(vec3<f32>(0.04045), c));
    let lin = select(decoded, c, u_em.flags.x == 2);
    return vec4<f32>(lin * 2.4, 1.0);
}

struct BlurUniforms {
    // xy = step, z = intensity, w = 0
    step_intensity: vec4<f32>,
}

@group(0) @binding(0) var<uniform> u_blur: BlurUniforms;
@group(0) @binding(1) var u_blur_sampler: sampler;
@group(0) @binding(2) var u_blur_tex: texture_2d<f32>;

struct QuadVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QuadVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: QuadVsOut;
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    return out;
}

@fragment
fn fs_blur(in: QuadVsOut) -> @location(0) vec4<f32> {
    let step_xy = u_blur.step_intensity.xy;
    var acc = textureSampleLevel(u_blur_tex, u_blur_sampler, in.uv, 0.0).rgb * 0.227027;
    acc += (textureSampleLevel(u_blur_tex, u_blur_sampler, in.uv + step_xy * 1.384615, 0.0).rgb
        + textureSampleLevel(u_blur_tex, u_blur_sampler, in.uv - step_xy * 1.384615, 0.0).rgb) * 0.316216;
    acc += (textureSampleLevel(u_blur_tex, u_blur_sampler, in.uv + step_xy * 3.230769, 0.0).rgb
        + textureSampleLevel(u_blur_tex, u_blur_sampler, in.uv - step_xy * 3.230769, 0.0).rgb) * 0.070270;
    return vec4<f32>(acc, 1.0);
}

@fragment
fn fs_comp(in: QuadVsOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(u_blur_tex, u_blur_sampler, in.uv, 0.0).rgb * u_blur.step_intensity.z;
    let c = max(hdr / (vec3<f32>(1.0) + hdr), vec3<f32>(0.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    let srgb = mix(lo, hi, step(vec3<f32>(0.0031308), c));
    return vec4<f32>(srgb, 1.0);
}
"#;

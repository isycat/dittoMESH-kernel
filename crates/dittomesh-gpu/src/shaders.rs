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
const KEY_LIGHT: vec3<f32> = vec3<f32>(2.45, 2.42, 2.38);
const FILL_LIGHT: vec3<f32> = vec3<f32>(0.78, 0.82, 0.90);
const RIM_LIGHT: vec3<f32> = vec3<f32>(0.52, 0.55, 0.62);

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

// Khronos PBR Neutral. It takes away the light that a surface reflects of an evenly bright sky, so that colours look the way
// they were painted. `reflected` is how much of that there is: a dim studio or a view without reflections adds less, and
// taking away more would make dark colours black and garish.
fn pbr_neutral_tone_map(color_in: vec3<f32>, reflected: f32) -> vec3<f32> {
    let start_compression = 0.76;
    let desaturation = 0.15;
    let x = min(color_in.r, min(color_in.g, color_in.b));
    let offset = min(select(0.04, x - 6.25 * x * x, x < 0.08), reflected);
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
    // Never below a2 in exact arithmetic; the bound keeps rounding from inflating the highlight of a smooth surface.
    let d = max((ndoth * a2 - ndoth) * ndoth + 1.0, a2);
    return a2 / (3.14159265 * d * d);
}

fn v_smith_ggx_correlated(ndotv: f32, ndotl: f32, a2: f32) -> f32 {
    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn env_brdf_approx(rough: f32, ndotv: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndotv)) * r.x + r.y;
    return vec2<f32>(-1.04, 1.04) * a004 + r.zw;
}

// OpenPBR's fuzz at roughness 0.5 (Zeltner et al. 2022), from the fits in MaterialX: how much of the light it reflects
// towards the viewer, and how that light is spread. The spread includes the light's cosine.
fn fuzz_albedo(ndotv: f32) -> f32 {
    let t = (ndotv + 0.347684) / 0.428372;
    return exp(-0.5 * t * t) * 0.931299 + 0.018264;
}

fn fuzz_lobe(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, ndotv: f32) -> f32 {
    let across = v - n * ndotv;
    let len = length(across);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let x = select(normalize(cross(up, n)), across / max(len, 1e-5), len > 1e-4);
    let y = cross(n, x);
    let ndotl = dot(n, l);
    let a = (1.29063 * ndotv + 0.203426) / (1.0 + 0.310327 * ndotv * ndotv + 1.30497 * ndotv);
    let b = -0.0625 * sqrt(max(1.0 - ndotv, 0.0)) / (0.335460 + 0.854750 * ndotv);
    let w = vec3<f32>(a * dot(x, l) + b * ndotl, a * dot(y, l), ndotl);
    let q = a / dot(w, w);
    return max(ndotl, 0.0) * 0.318309886 * q * q;
}

// The parts of the OpenPBR layers that depend only on the view and the material, shared by every light.
struct OpenPbrSlab {
    f0: vec3<f32>,
    f90: f32,
    // Restores the light that single-scattering GGX loses on rough surfaces (Turquin 2019).
    spec_scale: vec3<f32>,
    // How much of an evenly lit sky the base reflects as highlight.
    spec_albedo: vec3<f32>,
    diffuse: vec3<f32>,
    subsurface: vec3<f32>,
    // What the coat lets through to the base, darkened by the light it catches inside (OpenPBR coat darkening).
    coat_through: vec3<f32>,
    rough: f32,
    a2: f32,
    coat_w: f32,
    coat_rough: f32,
    coat_a2: f32,
    coat_albedo: f32,
    fuzz: f32,
}

// OpenPBR Surface 1.1 at the defaults ditto3D exports: base diffuse roughness 0, specular IOR 1.5, white specular
// colour, coat IOR 1.5, coat darkening 1, white fuzz of roughness 0.5, subsurface in the base colour.
fn open_pbr_slab(base_lin: vec3<f32>, rough: f32, metal: f32, coat_w: f32, coat_r: f32, fuzz_w: f32, sss_w: f32, ndotv: f32) -> OpenPbrSlab {
    var s: OpenPbrSlab;
    s.coat_w = coat_w;
    s.coat_rough = clamp(coat_r, 0.045, 1.0);
    let cr2 = s.coat_rough * s.coat_rough;
    s.coat_a2 = cr2 * cr2;
    // A rough coat blurs what lies under it.
    let r2 = rough * rough;
    let coated_rough = sqrt(sqrt(min(r2 * r2 + 2.0 * s.coat_a2, 1.0)));
    s.rough = clamp(mix(rough, coated_rough, coat_w), 0.045, 1.0);
    let a = s.rough * s.rough;
    s.a2 = a * a;
    // Coat and base share an index of refraction, so a coated dielectric base reflects nothing of its own.
    let bare = 1.0 - coat_w;
    s.f0 = mix(vec3<f32>(0.04 * bare), base_lin, metal);
    s.f90 = mix(bare, 1.0, metal);
    let env_ab = env_brdf_approx(s.rough, ndotv);
    let e_ss = clamp(env_ab.x + env_ab.y, 0.08, 1.0);
    let f_avg = s.f0 + (vec3<f32>(s.f90) - s.f0) / 21.0;
    s.spec_scale = vec3<f32>(1.0) + f_avg * (1.0 / e_ss - 1.0);
    s.spec_albedo = clamp((s.f0 * env_ab.x + vec3<f32>(s.f90 * env_ab.y)) * s.spec_scale, vec3<f32>(0.0), vec3<f32>(1.0));
    // Only the dielectric part has a diffuse base, and only its own highlight takes light from it.
    let dielectric_albedo = bare * clamp(0.04 * env_ab.x + env_ab.y, 0.0, 1.0);
    let under = base_lin * ((1.0 - dielectric_albedo) * (1.0 - metal));
    s.diffuse = under * (1.0 - sss_w);
    s.subsurface = under * sss_w;
    let coat_ab = env_brdf_approx(s.coat_rough, ndotv);
    s.coat_albedo = coat_w * clamp(0.04 * coat_ab.x + coat_ab.y, 0.0, 1.0);
    // Share of the light under the coat that its inner surface sends back.
    let k_r = 0.573333;
    let darkening = (1.0 - k_r) / (vec3<f32>(1.0) - k_r * min(base_lin, vec3<f32>(1.0)));
    s.coat_through = mix(vec3<f32>(1.0), darkening, coat_w) * (1.0 - s.coat_albedo);
    s.fuzz = fuzz_w * fuzz_albedo(ndotv);
    return s;
}

fn eval_open_pbr_light(n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>, s: OpenPbrSlab) -> vec3<f32> {
    let raw_ndotl = dot(n, l);
    let ndotl = max(raw_ndotl, 0.0);
    let ndotv = max(dot(n, v), 1e-4);
    // Light scattered below the surface reaches a little past the terminator.
    let wrap = 0.1;
    let wrapped = max((raw_ndotl + wrap) / ((1.0 + wrap) * (1.0 + wrap)), 0.0);
    var lit = s.subsurface * (wrapped * 0.318309886);
    var coat = 0.0;
    var fuzz = 0.0;
    if (ndotl > 1e-5) {
        let h = normalize(v + l);
        let ndoth = max(dot(n, h), 0.0);
        let u = 1.0 - max(dot(v, h), 0.0);
        let u2 = u * u;
        let u5 = u2 * u2 * u;
        let f = s.f0 + (vec3<f32>(s.f90) - s.f0) * u5;
        let spec = d_ggx(ndoth, s.a2) * v_smith_ggx_correlated(ndotv, ndotl, s.a2);
        lit += (s.diffuse * 0.318309886 + f * s.spec_scale * spec) * ndotl;
        if (s.coat_w > 1e-4) {
            coat = s.coat_w * d_ggx(ndoth, s.coat_a2) * v_smith_ggx_correlated(ndotv, ndotl, s.coat_a2) * (0.04 + 0.96 * u5) * ndotl;
        }
        if (s.fuzz > 1e-4) {
            fuzz = s.fuzz * fuzz_lobe(n, v, l, ndotv);
        }
    }
    return ((lit * s.coat_through + vec3<f32>(coat)) * (1.0 - s.fuzz) + vec3<f32>(fuzz)) * radiance;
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

// The studio as a surface of this roughness reflects it, dimmed where ambient occlusion hides it.
fn studio_reflection(n: vec3<f32>, refl_dir: vec3<f32>, ndotv: f32, rough: f32, ao: f32) -> vec3<f32> {
    let smoothness = 1.0 - rough;
    let dir = normalize(mix(n, refl_dir, smoothness * (sqrt(smoothness) + rough)));
    let occlusion = clamp(pow(ndotv + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    return eval_studio_ibl(dir, n, rough) * occlusion;
}

fn eval_view_space_matcap(n: vec3<f32>, view_dir: vec3<f32>, cam_right: vec3<f32>, cam_up: vec3<f32>, base_lin: vec3<f32>) -> vec3<f32> {
    let vn = normalize(vec3<f32>(dot(n, cam_right), dot(n, cam_up), max(dot(n, view_dir), 0.0)));
    let key = max(dot(vn, normalize(vec3<f32>(-0.35, 0.55, 0.76))), 0.0);
    let fill = max(dot(vn, normalize(vec3<f32>(0.65, -0.25, 0.71))), 0.0);
    let rim = pow(clamp(1.0 - vn.z, 0.0, 1.0), 2.5);
    let spec = pow(max(dot(vn, normalize(vec3<f32>(-0.22, 0.42, 0.88))), 0.0), 28.0);
    let diffuse_light = vec3<f32>(0.24) + vec3<f32>(0.88, 0.87, 0.86) * key + vec3<f32>(0.26, 0.28, 0.32) * fill;
    let hdr = base_lin * diffuse_light + vec3<f32>(0.18) * spec + base_lin * rim * 0.32;
    return linear_to_srgb(pbr_neutral_tone_map(hdr, 0.18 * spec));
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
            + base_lin * rim * 0.16 + em_lin;
        return vec4<f32>(clamp(linear_to_srgb(pbr_neutral_tone_map(hdr_clay, 0.075 * spec)), vec3<f32>(0.0), vec3<f32>(1.0)), tex_alpha * opacity);
    }
    if (shading == 5) {
        let hemi = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
        let head = clamp(dot(n, view_dir), 0.0, 1.0);
        let simple_light = mix(vec3<f32>(0.28, 0.29, 0.32), vec3<f32>(0.54, 0.55, 0.58), hemi) + vec3<f32>(0.44) * head;
        let hdr_simple = base_lin * simple_light * (0.45 + 0.55 * ao) + em_lin;
        return vec4<f32>(clamp(linear_to_srgb(pbr_neutral_tone_map(hdr_simple, 0.0)), vec3<f32>(0.0), vec3<f32>(1.0)), tex_alpha * opacity);
    }

    let slab = open_pbr_slab(base_lin, rough, metal, coat_w, coat_r, fuzz_w, sss_w, max(ndotv, 1e-4));
    let direct = eval_open_pbr_light(n, view_dir, KEY_LIGHT_DIR, KEY_LIGHT, slab)
        + eval_open_pbr_light(n, view_dir, FILL_LIGHT_DIR, FILL_LIGHT, slab)
        + eval_open_pbr_light(n, view_dir, RIM_LIGHT_DIR, RIM_LIGHT, slab);

    // Ambient occlusion dims only the sky's light, as in glTF. OpenPBR itself has no such input.
    let irrad = eval_studio_irradiance(n) * ao;
    let refl_dir = reflect(-view_dir, n);
    var ibl = (slab.diffuse + slab.subsurface) * irrad + slab.spec_albedo * studio_reflection(n, refl_dir, ndotv, slab.rough, ao);
    ibl *= slab.coat_through;
    if (coat_w > 1e-4) {
        ibl += slab.coat_albedo * studio_reflection(n, refl_dir, ndotv, slab.coat_rough, ao);
    }
    ibl = ibl * (1.0 - slab.fuzz) + slab.fuzz * irrad;

    let glow = em_lin * ((1.0 - slab.coat_albedo) * (1.0 - slab.fuzz));
    let hdr = direct + ibl + glow;
    let studio = max(dot(n, KEY_LIGHT_DIR), 0.0) * KEY_LIGHT + max(dot(n, FILL_LIGHT_DIR), 0.0) * FILL_LIGHT
        + max(dot(n, RIM_LIGHT_DIR), 0.0) * RIM_LIGHT;
    let reflected = max(direct + ibl - (slab.diffuse + slab.subsurface) * (studio * 0.318309886 + irrad), vec3<f32>(0.0));
    let lit = linear_to_srgb(pbr_neutral_tone_map(hdr, min(reflected.r, min(reflected.g, reflected.b))));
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
    let opacity = u_grid.line_color.a;
    return max(cov_minor * opacity * (0.5 + 0.5 * opacity), cov_major * opacity) * aa * ring_fade;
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
    let a_x = cov_x * u_grid.axis_x_color.a * f2;
    let a_z = cov_z * u_grid.axis_z_color.a * f2;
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

// How bright a glow is for the lens that spreads it. A game sets its exposure by the scene, and there strong glows are hundreds
// of times brighter than white; the view's exposure is fixed and its strongest glow is 16. So the light grows with its own
// strength: 16 counts as 256. A faint glow counts four times, or one would not see that it glows.
fn spread_light(light: vec3<f32>) -> vec3<f32> {
    return light * max(max(light.r, max(light.g, light.b)), 4.0);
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
    let c = textureSampleGrad(u_em_tex, u_em_sampler, sample_uv, dpdx(in.uv) / grid_f, dpdy(in.uv) / grid_f).rgb;
    if (u_em.flags.x == 0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    let decoded = mix(lo, hi, step(vec3<f32>(0.04045), c));
    let lin = select(decoded, c, u_em.flags.x == 2);
    return vec4<f32>(spread_light(lin), 1.0);
}

// Spreads the light of glowing surfaces, as a lens does. The light is halved in size several times, each size is blurred
// across and then down, and from the smallest on each is added to the next larger one. So the sum has a bright, narrow
// middle and wide, faint surroundings.

struct BlurUniforms {
    // The way to the next texel, the share of the smaller size that is added, and the number of taps on each side.
    step_smaller_taps: vec4<f32>,
    // How strong this size is, and the weight of the middle.
    strength_middle: vec4<f32>,
    // Two taps in each: how far away in texels, and how heavy.
    taps: array<vec4<f32>, 8>,
}

@group(0) @binding(0) var<uniform> u_blur: BlurUniforms;
@group(0) @binding(1) var u_blur_sampler: sampler;
@group(0) @binding(2) var u_blur_tex: texture_2d<f32>;
@group(0) @binding(3) var u_smaller_tex: texture_2d<f32>;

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

// Outside the picture it is dark, or a glow at its edge would count again for everything beyond.
fn light_at(uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(u_blur_tex));
    let inside = clamp(min(uv, vec2<f32>(1.0) - uv) * size + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
    return textureSampleLevel(u_blur_tex, u_blur_sampler, uv, 0.0).rgb * (inside.x * inside.y);
}

// The mean of 4 by 4 texels, so that small bright spots don't flicker as they move.
@fragment
fn fs_halve(in: QuadVsOut) -> @location(0) vec4<f32> {
    let texel = 1.0 / vec2<f32>(textureDimensions(u_blur_tex));
    let sum = light_at(in.uv + texel * vec2<f32>(-1.0, -1.0)) + light_at(in.uv + texel * vec2<f32>(1.0, -1.0))
        + light_at(in.uv + texel * vec2<f32>(-1.0, 1.0)) + light_at(in.uv + texel * vec2<f32>(1.0, 1.0));
    return vec4<f32>(sum * 0.25, 1.0);
}

fn blurred(uv: vec2<f32>) -> vec3<f32> {
    let step_xy = u_blur.step_smaller_taps.xy;
    var sum = light_at(uv) * u_blur.strength_middle.y;
    for (var i = 0; i < i32(u_blur.step_smaller_taps.w); i++) {
        let two = u_blur.taps[i / 2];
        let tap = select(two.zw, two.xy, i % 2 == 0);
        sum += (light_at(uv + step_xy * tap.x) + light_at(uv - step_xy * tap.x)) * tap.y;
    }
    return sum;
}

@fragment
fn fs_blur(in: QuadVsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(blurred(in.uv), 1.0);
}

@fragment
fn fs_sum(in: QuadVsOut) -> @location(0) vec4<f32> {
    let smaller = textureSampleLevel(u_smaller_tex, u_blur_sampler, in.uv, 0.0).rgb * u_blur.step_smaller_taps.z;
    return vec4<f32>(blurred(in.uv) * u_blur.strength_middle.x + smaller, 1.0);
}
"#;

pub const SHINE_WGSL: &str = r#"
// Adds the light around glowing surfaces to the picture.
//
// Light adds up before it is fitted to what a screen can show, so this takes the picture's colours back to light, adds the
// glow and fits the sum again. A pixel without any glow stays as it is.

@group(0) @binding(0) var u_behind: texture_2d<f32>;
@group(0) @binding(1) var u_shine_sampler: sampler;
@group(0) @binding(2) var u_shine: texture_2d<f32>;

@vertex
fn vs_cover(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = f32(vid & 1u) * 4.0 - 1.0;
    let y = f32(vid >> 1u) * 4.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

fn to_light(c: vec3<f32>) -> vec3<f32> {
    return select(c / 12.92, pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), c > vec3<f32>(0.04045));
}

fn to_screen(c: vec3<f32>) -> vec3<f32> {
    return select(c * 12.92, 1.055 * pow(max(c, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055), c > vec3<f32>(0.0031308));
}

// The part of `pbr_neutral_tone_map` in `MESH_WGSL` that fits bright light to the screen, and its opposite.
const COMPRESSED_FROM: f32 = 0.76;
const DESATURATION: f32 = 0.15;

fn compress(light: vec3<f32>) -> vec3<f32> {
    let peak = max(light.r, max(light.g, light.b));
    if (peak < COMPRESSED_FROM) {
        return light;
    }
    let d = 1.0 - COMPRESSED_FROM;
    let shown = 1.0 - d * d / (peak + d - COMPRESSED_FROM);
    let white = 1.0 - 1.0 / (DESATURATION * (peak - shown) + 1.0);
    return mix(light * (shown / peak), vec3<f32>(shown), white);
}

fn expand(shown_light: vec3<f32>) -> vec3<f32> {
    // The brightest number of the screen stands for everything above it, so it has no opposite of its own.
    let shown = min(max(shown_light.r, max(shown_light.g, shown_light.b)), 0.998);
    if (shown < COMPRESSED_FROM) {
        return shown_light;
    }
    let d = 1.0 - COMPRESSED_FROM;
    let peak = d * d / (1.0 - shown) - d + COMPRESSED_FROM;
    let undo_white = DESATURATION * (peak - shown) + 1.0;
    let coloured = (shown_light - vec3<f32>(shown)) * undo_white + vec3<f32>(shown);
    return coloured * (peak / shown);
}

fn shone(pos: vec4<f32>, picture: vec4<f32>) -> vec4<f32> {
    let uv = pos.xy / vec2<f32>(textureDimensions(u_behind));
    let shine = textureSampleLevel(u_shine, u_shine_sampler, uv, 0.0).rgb;
    if (max(shine.r, max(shine.g, shine.b)) < 1e-5) {
        return picture;
    }
    let sum = to_screen(compress(expand(to_light(picture.rgb)) + shine));
    // Less than one step of an 8-bit colour, so that the fade has no visible rings.
    let noise = fract(52.9829189 * fract(dot(pos.xy, vec2<f32>(0.06711056, 0.00583715)))) - 0.5;
    return vec4<f32>(clamp(sum + noise / 255.0, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

@fragment
fn fs_shine(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return shone(pos, textureLoad(u_behind, vec2<i32>(pos.xy), 0));
}
"#;

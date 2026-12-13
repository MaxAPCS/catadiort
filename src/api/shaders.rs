use super::*;
use crate::utils::texture;

/// What a shader sees at one hit point (rt.h's RtShadeContext, same
/// layout). The renderer fills the inputs; a surface shader edits m (and N,
/// for bump or normal mapping); a cutout shader only reads.
#[repr(C)]
pub(crate) struct RtShadeContext {
    /* inputs */
    pub P: RtPoint, /* the hit point, world space */
    pub Po: RtPoint, /* the same point in the primitive's object space (before the CTM), for solid
                    procedural patterns that stick to the object */
    pub Ng: RtNormal, /* unit geometric normal, world space, on the vertex normals' side, turned to face the
                      incoming ray */
    pub N: RtNormal, /* unit shading normal: the interpolated vertex normal, or Ng; on Ng's side */
    pub dPdu: RtVector, /* world-space tangents dP/du and dP/dv, for normal mapping; a renderer may */
    pub dPdv: RtVector, /*   leave them zero until it needs them */
    pub u: RtFloat, /* texture coordinates: a mesh's st (t = 0 at the top row of a texture), a */
    pub v: RtFloat, /*   sphere's longitude and latitude */
    pub I: RtVector, /* unit direction of the ray that hit, toward P */
    pub time: RtFloat, /* the ray's time in [0, 1): the pixel sample's (rtMotionBegin); 0 when nothing
                       moves, and always under whitted */
    pub depth: RtInt, /* 0 for camera rays, +1 per bounce, -1 for a shadow ray */
    pub params: *const core::ffi::c_void, /* this shader's parameter block, or null */
    /* in and out */
    pub m: RtMaterial, /* in: the material bound when the primitive was drawn; out: what the surface
                       shader leaves */
}

/// A surface shader edits c.m (and may replace c.N); None where a scene
/// passes NULL (the bound material, unchanged).
pub(crate) type RtShaderFn = Option<unsafe extern "C" fn(*mut RtShadeContext)>;

/// A cutout shader returns 0 where the surface does not exist: the ray goes
/// on as if nothing were there. Runs on every candidate hit of every ray,
/// shadow rays included (depth -1), with P, Po, Ng, N, u, v, time, depth and
/// params filled; both roots of a sphere are candidates, so a hole shows its
/// inside. None where a scene passes NULL: solid everywhere.
pub(crate) type RtCutoutFn = Option<unsafe extern "C" fn(*mut RtShadeContext) -> RtInt>;

/// TEXTURED: albedo from an image. albedo_tex is an rtMakeTexture handle
/// (-1: leave the albedo alone). alpha_tex is a second handle whose red
/// channel is the coverage mask, or -1 for the albedo image's own alpha;
/// only ALPHA_CUTOUT reads it. ObjDraw fills this from map_Kd and map_d.
#[repr(C)]
pub struct TexturedParams {
    pub albedo_tex: RtInt,
    pub alpha_tex: RtInt,
}

/// CHECKER: sizex checks across u and sizey across v, alternating two
/// whole materials, a (the check at u = v = 0) and b.
#[repr(C)]
pub struct CheckerParams {
    pub sizex: RtInt,
    pub sizey: RtInt,
    pub a: RtMaterial,
    pub b: RtMaterial,
}

/// ALPHA_CUTOUT: solid where the mask is >= threshold. Reads
/// TexturedParams: alpha_tex's red channel if alpha_tex >= 0, else
/// albedo_tex's alpha.
#[repr(C)]
pub struct CutoutParams {
    pub tex: TexturedParams,
    pub threshold: RtFloat, /* 0.5 is the usual value */
}

/* TEXTURED -------------------------------------------------------------- */

/// The albedo from an image: c.m.albedo = rtTexture(albedo_tex, u, v).rgb,
/// or left alone when albedo_tex is -1. Reads TexturedParams; ignores
/// alpha_tex (that is ALPHA_CUTOUT's).
/// # Safety
/// `c` is the context the renderer filled, its params a TexturedParams.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn TEXTURED(c: *mut RtShadeContext) {
    let ctx = unsafe { &mut *c };
    let par = unsafe { &*(ctx.params as *const TexturedParams) };
    if par.albedo_tex < 0 {
        return;
    }
    let rgba = texture::lookup(par.albedo_tex, ctx.u, ctx.v); /* what rtTexture returns */
    ctx.m.albedo = rgba.into();
}

/* CHECKER --------------------------------------------------------------- */

/* The check (u, v) falls in is (floor(u sizex), floor(v sizey)), with u = 1
 * and v = 1 counted in the last check. Checks where i + j is even get
 * material a, the others material b, whole (albedo, specular, roughness,
 * transmission, everything). Reads CheckerParams. */

/// Which of `size` checks x falls in; x = 1 counts in the last one, and
/// coordinates outside [0, 1] keep tiling.
#[inline]
fn check_index(x: f32, size: i32) -> i32 {
    let i = (x * size as f32).floor() as i32;
    if i == size && x <= 1.0 { size - 1 } else { i }
}

/// True on the a checks (i + j even), false on the b checks.
#[inline]
fn on_check_a(c: &RtShadeContext, p: &CheckerParams) -> bool {
    ((check_index(c.u, p.sizex) + check_index(c.v, p.sizey)) & 1) == 0
}

/// # Safety
/// `c` is the context the renderer filled, its params a CheckerParams.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CHECKER(c: *mut RtShadeContext) {
    let ctx = unsafe { &mut *c };
    let par = unsafe { &*(ctx.params as *const CheckerParams) };
    ctx.m = if on_check_a(ctx, par) { par.a } else { par.b };
}

/* ALPHA_CUTOUT ---------------------------------------------------------- */

/// Solid (1) where the mask is >= threshold, a hole (0) elsewhere. The
/// mask is alpha_tex's red channel when alpha_tex >= 0, else albedo_tex's
/// alpha channel. Reads CutoutParams. Runs on every candidate hit of every
/// ray, shadow rays included, so the holes show in the shadows too.
/// # Safety
/// `c` is the context the renderer filled, its params a CutoutParams.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ALPHA_CUTOUT(c: *mut RtShadeContext) -> RtInt {
    let ctx = unsafe { &*c };
    let par = unsafe { &*(ctx.params as *const CutoutParams) };
    let mask = if par.tex.alpha_tex >= 0 {
        texture::lookup(par.tex.alpha_tex, ctx.u, ctx.v)[0]
    } else if par.tex.albedo_tex >= 0 {
        texture::lookup(par.tex.albedo_tex, ctx.u, ctx.v)[3]
    } else {
        return 1; /* no mask at all: solid */
    };
    (mask >= par.threshold) as RtInt
}

/* CHECKER_CUTOUT -------------------------------------------------------- */

/// The same checks as CHECKER: solid on the a checks, a hole on the b
/// checks. Reads CheckerParams (the two materials are ignored).
/// # Safety
/// `c` is the context the renderer filled, its params a CheckerParams.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CHECKER_CUTOUT(c: *mut RtShadeContext) -> RtInt {
    let ctx = unsafe { &*c };
    let par = unsafe { &*(ctx.params as *const CheckerParams) };
    on_check_a(ctx, par) as RtInt
}

/// Perlin's permutation, from his reference implementation
/// (https://mrl.cs.nyu.edu/~perlin/noise/). Indexed modulo 256.
const PERM: [u8; 256] = [
    151, 160, 137, 91, 90, 15, 131, 13, 201, 95, 96, 53, 194, 233, 7, 225, 140, 36, 103, 30, 69,
    142, 8, 99, 37, 240, 21, 10, 23, 190, 6, 148, 247, 120, 234, 75, 0, 26, 197, 62, 94, 252, 219,
    203, 117, 35, 11, 32, 57, 177, 33, 88, 237, 149, 56, 87, 174, 20, 125, 136, 171, 168, 68, 175,
    74, 165, 71, 134, 139, 48, 27, 166, 77, 146, 158, 231, 83, 111, 229, 122, 60, 211, 133, 230,
    220, 105, 92, 41, 55, 46, 245, 40, 244, 102, 143, 54, 65, 25, 63, 161, 1, 216, 80, 73, 209, 76,
    132, 187, 208, 89, 18, 169, 200, 196, 135, 130, 116, 188, 159, 86, 164, 100, 109, 198, 173,
    186, 3, 64, 52, 217, 226, 250, 124, 123, 5, 202, 38, 147, 118, 126, 255, 82, 85, 212, 207, 206,
    59, 227, 47, 16, 58, 17, 182, 189, 28, 42, 223, 183, 170, 213, 119, 248, 152, 2, 44, 154, 163,
    70, 221, 153, 101, 155, 167, 43, 172, 9, 129, 22, 39, 253, 19, 98, 108, 110, 79, 113, 224, 232,
    178, 185, 112, 104, 218, 246, 97, 228, 251, 34, 242, 193, 238, 210, 144, 12, 191, 179, 162,
    241, 81, 51, 145, 235, 249, 14, 239, 107, 49, 192, 214, 31, 181, 199, 106, 157, 184, 84, 204,
    176, 115, 121, 50, 45, 127, 4, 150, 254, 138, 236, 205, 93, 222, 114, 67, 29, 24, 72, 243, 141,
    128, 195, 78, 66, 215, 61, 156, 180,
];

#[inline]
fn perm(i: i32) -> i32 {
    PERM[(i & 255) as usize] as i32
}
#[inline]
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}
#[inline]
fn lerp(t: f64, a: f64, b: f64) -> f64 {
    a + t * (b - a)
}

/// The gradient for a hash: one of the 12 edge directions of a cube (plus
/// four repeats), dotted with (x, y, z).
#[inline]
fn grad(hash: i32, x: f64, y: f64, z: f64) -> f64 {
    let h = hash & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    (if h & 1 == 0 { u } else { -u }) + (if h & 2 == 0 { v } else { -v })
}

#[inline]
pub fn perlin_noise(x: f64, y: f64, z: f64) -> f64 {
    let (fx, fy, fz) = (x.floor(), y.floor(), z.floor());
    let (xi, yi, zi) = ((fx as i32) & 255, (fy as i32) & 255, (fz as i32) & 255);
    let (x, y, z) = (x - fx, y - fy, z - fz);
    let (u, v, w) = (fade(x), fade(y), fade(z));
    let a = perm(xi) + yi;
    let aa = perm(a) + zi;
    let ab = perm(a + 1) + zi;
    let b = perm(xi + 1) + yi;
    let ba = perm(b) + zi;
    let bb = perm(b + 1) + zi;
    lerp(
        w,
        lerp(
            v,
            lerp(u, grad(perm(aa), x, y, z), grad(perm(ba), x - 1.0, y, z)),
            lerp(
                u,
                grad(perm(ab), x, y - 1.0, z),
                grad(perm(bb), x - 1.0, y - 1.0, z),
            ),
        ),
        lerp(
            v,
            lerp(
                u,
                grad(perm(aa + 1), x, y, z - 1.0),
                grad(perm(ba + 1), x - 1.0, y, z - 1.0),
            ),
            lerp(
                u,
                grad(perm(ab + 1), x, y - 1.0, z - 1.0),
                grad(perm(bb + 1), x - 1.0, y - 1.0, z - 1.0),
            ),
        ),
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn perlinNoise(x: f64, y: f64, z: f64) -> f64 {
    perlin_noise(x, y, z)
}

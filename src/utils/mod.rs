pub mod bsdf;
pub mod ggx_albedo;
pub mod hashing;
pub mod image;
pub mod roughdielectric;
pub mod samplers;
pub mod simdsimplex;
pub mod texture;
pub mod timer;
pub mod warp;

pub fn factor(n: u32) -> u32 {
    let mut factor = 1;
    for x in (2..=n.isqrt()).rev() {
        if n % x == 0 {
            factor = x;
            break;
        }
    }
    debug_assert_eq!(factor * (n / factor), n);
    factor
}

#[inline]
pub fn srgb_lum(c: ultraviolet::Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

#[inline]
pub fn srgb_lum_d(c: ultraviolet::Vec3) -> f64 {
    0.2126 * c.x as f64 + 0.7152 * c.y as f64 + 0.0722 * c.z as f64
}

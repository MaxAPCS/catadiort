//! warp.rs: your warps (the "Warps" handout; workflow step 6). Write each
//! function as the handout derives it, keeping its name and signature: the
//! given warptest.rs calls them. Directions are in a local frame about +z.
//! A constant density takes no point; the others take the direction's
//! cosine (and the lobe its exponent). The caller checks the support.
//! Until you write a warp, it stops the program when called.

use ultraviolet::{Vec2, Vec2x4, Vec3, Vec3x4};
use wide::{CmpEq, CmpGt, f32x4};

#[inline]
pub fn recenter(sample: Vec3, center: Vec3) -> Vec3 {
    let basis = orthonormal_basis(center);
    (sample.x * basis.0 + sample.y * basis.1 + sample.z * basis.2).normalized()
}

#[inline]
pub fn orthonormal_basis(n: Vec3) -> (Vec3, Vec3, Vec3) {
    let a = if n.x.abs() < 0.9 {
        Vec3::unit_x()
    } else {
        Vec3::unit_y()
    };
    let t = a.cross(n).normalized();
    let b = n.cross(t);
    (t, b, n)
}

/// A point in the unit disk, (x, y, 0), by Shirley and Chiu's concentric
/// map. Density 1 / pi over the disk's area.
pub fn sample_concentric_disk(uv: Vec2) -> Vec3 {
    let ab = 2. * uv - Vec2::one();
    if ab == Vec2::zero() {
        return Vec3::zero();
    }
    let (r, phi) = if ab.x.abs() > ab.y.abs() {
        (ab.x, core::f32::consts::FRAC_PI_4 * (ab.y / ab.x))
    } else {
        (
            ab.y,
            core::f32::consts::FRAC_PI_2 - core::f32::consts::FRAC_PI_4 * (ab.x / ab.y),
        )
    };
    let (s, c) = phi.sin_cos();
    Vec3::new(r * c, r * s, 0.)
}
#[inline]
pub fn sample_concentric_diskx4(uv: Vec2x4) -> Vec3x4 {
    let ab = Vec2x4::broadcast(f32x4::splat(2.)) * uv - Vec2x4::one();
    let g = ab.x.abs().cmp_gt(ab.y.abs());
    let r = g.blend(ab.x, ab.y);
    let phi = g.blend(
        f32x4::FRAC_PI_4 * (ab.y / ab.x),
        f32x4::FRAC_PI_2 - f32x4::FRAC_PI_4 * (ab.x / ab.y),
    );
    let (s, c) = phi.sin_cos();

    Vec3x4::blend(
        ab.x.cmp_eq(f32x4::ZERO) & ab.y.cmp_eq(f32x4::ZERO),
        Vec3x4::zero(),
        Vec3x4::new(r * c, r * s, f32x4::ZERO),
    )
}
pub const fn concentric_disk_pdf() -> f32 {
    core::f32::consts::FRAC_1_PI
}

pub fn sample_disk(uv: Vec2) -> Vec2 {
    let rho = uv.x.sqrt();
    let (sphi, cphi) = (2. * core::f32::consts::PI * uv.y).sin_cos();
    Vec2::new(rho * cphi, rho * sphi)
}

/// A direction in the hemisphere about +z with density cos(theta) / pi,
/// by Malley's method.
pub fn sample_cosine_hemisphere(uv: Vec2) -> Vec3 {
    let mut out = sample_concentric_disk(uv);
    out.z = (1. - out.x * out.x - out.y * out.y).max(0.).sqrt();
    out
}
// #[inline]
// pub fn sample_cosine_hemispherex4(uv: Vec2x4) -> Vec3x4 {
//     let mut out = sample_concentric_diskx4(uv);
//     out.z = (1. - out.x * out.x - out.y * out.y)
//         .fast_max(f32x4::ZERO)
//         .sqrt();
//     out
// }
pub const fn cosine_hemisphere_pdf(cos_theta: f32) -> f32 {
    cos_theta.max(0.) * concentric_disk_pdf()
}

#[inline]
fn archimedes(z: f32, phi: f32) -> Vec3 {
    let zs = (1. - z * z).sqrt();
    let (s, c) = phi.sin_cos();
    Vec3::new(zs * c, zs * s, z)
}
// #[inline]
// fn archimedesx4(z: f32x4, phi: f32x4) -> Vec3x4 {
//     let zs = (1. - z * z).sqrt();
//     let (s, c) = phi.sin_cos();
//     Vec3x4::new(zs * c, zs * s, z)
// }
#[inline]
fn archimedesd(z: f64, phi: f64) -> Vec3 {
    let zs = (1. - z * z).sqrt();
    let (s, c) = phi.sin_cos();
    Vec3::new((zs * c) as f32, (zs * s) as f32, z as f32)
}

/// A direction uniform on the unit sphere. Density 1 / (4 pi).
pub fn sample_uniform_sphere(uv: Vec2) -> Vec3 {
    let z = 1. - 2. * uv.x;
    let phi = 2. * core::f32::consts::PI * uv.y;
    archimedes(z, phi)
}
pub const fn uniform_sphere_pdf() -> f32 {
    core::f32::consts::FRAC_1_PI / 4. // 1/4pi
}
pub const fn uniform_sphere_densityinv() -> f32 {
    4. * core::f32::consts::PI
}

/// A direction uniform in the cone about +z whose half-angle has cosine
/// cos_theta_max (in [-1, 1)): the sphere light's sampler.
pub fn sample_uniform_cone(uv: Vec2, one_minus_cos_theta_max: f64) -> Vec3 {
    let z = 1. - uv.x as f64 * one_minus_cos_theta_max;
    let phi = 2. * core::f64::consts::PI * uv.y as f64;
    archimedesd(z, phi)
}
pub const fn uniform_cone_pdf(one_minus_cos_theta_max: f32) -> f32 {
    if one_minus_cos_theta_max <= 0. {
        return 0.;
    }
    core::f32::consts::FRAC_1_PI / (2. * one_minus_cos_theta_max)
}
pub const fn uniform_cone_densityinv(one_minus_cos_theta_max: f64) -> f32 {
    (one_minus_cos_theta_max * 2. * core::f64::consts::PI) as f32
}

/// Barycentric coordinates (b0, b1, b2) uniform over a triangle. Density 2
/// over the (b0, b1) plane.
pub fn sample_uniform_triangle(uv: Vec2) -> Vec3 {
    let s = uv.x.sqrt();
    Vec3::new(1. - s, uv.y * s, (1. - uv.y) * s)
}
pub const fn uniform_triangle_pdf() -> f32 {
    2.
}

/// A direction about +z from the normalized Phong lobe of exponent n.
pub fn sample_phong_lobe(uv: Vec2, n: f32) -> Vec3 {
    let z = uv.x.powf((n + 1.).recip());
    let phi = 2. * core::f32::consts::PI * uv.y;
    archimedes(z, phi)
}
// #[inline]
// pub fn sample_phong_lobex4(uv: Vec2x4, n: f32) -> Vec3x4 {
//     let z = uv.x.powf((n + 1.).recip());
//     let phi = 2. * f32x4::PI * uv.y;
//     archimedesx4(z, phi)
// }
pub fn phong_lobe_pdf(cos_theta: f32, n: f32) -> f32 {
    cos_theta.powf(n) * (n + 1.) * core::f32::consts::FRAC_1_PI / 2.
}

#[inline]
pub fn sample_hg(uv: Vec2, g: f32) -> Vec3 {
    let cos_theta = if g.abs() < 1e-3 {
        1.0 - 2.0 * uv.x
    } else {
        let sqr = (1.0 - g * g) / (1.0 + g - 2.0 * g * uv.x);
        -(1.0 + g * g - sqr * sqr) / (2.0 * g)
    }
    .clamp(-1., 1.);
    let phi = 2. * core::f32::consts::PI * uv.y;
    archimedes(cos_theta, phi)
}

pub mod test {
    //! warptest.rs: --warptest WARP N [PARAM] (the "Warps" handout, Section
    //! 4), given complete: N samples of a warp, one "x y z pdf" line each ("x
    //! y 0 pdf" for the disk, "b0 b1 b2 pdf" for the triangle), each pdf
    //! computed from its point, for tools/warptest.py's chi-square test and
    //! pictures. The 2D samples are the N samples of pixel (0, 0) under
    //! --sampler, independent unless given. It calls your sampler and your
    //! warps by the names sampler.rs and warp.rs fix; your warp_test in rt.rs
    //! calls it.

    use std::io::{BufWriter, Write};

    use super::*;
    use crate::utils::bsdf;
    use crate::{options::Options, utils::samplers::AnySampler};

    pub fn run_warp_test(o: &Options) -> i32 {
        let w = o.warp.as_str();
        let param = o.warp_param;
        if w == "ggx" && !(param > 0.0 && param <= 1.0) {
            eprintln!("--warptest ggx: alpha must be in (0, 1], not {}", param);
            return 1;
        }
        if w == "uniform_cone" && !(param >= -1.0 && param < 1.0) {
            eprintln!(
                "--warptest uniform_cone: cosThetaMax must be in [-1, 1), not {}",
                param
            );
            return 1;
        }
        if w == "phong" && !(param >= 0.0) {
            eprintln!(
                "--warptest phong: the exponent must be at least 0, not {}",
                param
            );
            return 1;
        }
        let stdout = std::io::stdout();
        let mut out = BufWriter::with_capacity(1 << 16, stdout.lock());
        for i in 0..o.warp_count {
            let sampler = AnySampler::pixel(
                0,
                0,
                i as _,
                o.warp_count as _,
                o.seed,
                o.sampler.unwrap_or(crate::options::Sampler::Independent),
            );
            let u = sampler.next2();
            let (p, pdf) = match w {
                "disk" => (sample_concentric_disk(u), concentric_disk_pdf()),
                "cosine_hemisphere" => {
                    let p = sample_cosine_hemisphere(u);
                    (p, cosine_hemisphere_pdf(p.z))
                }
                "uniform_sphere" => (sample_uniform_sphere(u), uniform_sphere_pdf()),
                "uniform_cone" => {
                    let p = sample_uniform_cone(u, 1. - param as f64);
                    let pdf = if p.z >= param {
                        uniform_cone_pdf(1. - param)
                    } else {
                        0.0
                    };
                    (p, pdf)
                }
                "triangle" => (sample_uniform_triangle(u), uniform_triangle_pdf()),
                "phong" => {
                    let p = sample_phong_lobe(u, param);
                    (p, phong_lobe_pdf(p.z, param))
                }
                "ggx" => {
                    /* GGX's visible normals for wo along the normal, where they
                     * are distributed as D(wm) cos(theta_m). */
                    let p = bsdf::sample_ggx_visible_normal(Vec3::unit_z(), param, u);
                    (p, bsdf::ggx_d(p, param) * p.z)
                }
                _ => {
                    eprintln!("--warptest: no warp '{}'", w);
                    return 1;
                }
            };
            if writeln!(out, "{} {} {} {}", p.x, p.y, p.z, pdf).is_err() {
                return 1;
            }
        }
        if out.flush().is_err() {
            return 1;
        }
        0
    }
}

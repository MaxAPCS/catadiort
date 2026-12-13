use core::mem::MaybeUninit;
use image::{ImageBuffer, Luma, Rgb32FImage, imageops};
use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
use ultraviolet::Rotor3;

use super::*;
use crate::utils::{srgb_lum_d, warp};

const UNIFORM_PROB: f64 = 64f64.recip();
const ONE_MINUS_EPSILON: f64 = 1. - f64::EPSILON;

pub enum EnvironmentLight {
    Color(Vec3),
    Uniform {
        tex: Rgb32FImage,
        scale: f32,
        rot: f32,
        /// Cached ∫ L(θ,φ) sinθ dθ dφ / (Δθ Δφ), i.e. Σ lum · sinθ over pixels.
        tlum: f64,
    },
    Importance {
        tex: Rgb32FImage,
        // Environment Scale
        scale: f32,
        // Environment Rotation (radians about +y)
        rot: f32,

        density: Box<[f64]>,
        row_cdf: Box<[f64]>,
        col_cdf: Box<[f64]>,
    },
}

impl Light for EnvironmentLight {
    fn rayto(&self, wpos: Vec3, _: u16, uv: Vec2) -> ray::LightRay {
        match self {
            Self::Color(color) => ray::LightRay::new(
                wpos,
                warp::sample_uniform_sphere(Vec2::new(
                    (uv.x as f32).rem_euclid(1.),
                    (uv.y as f32).min(1. - f32::EPSILON),
                )),
                f32::INFINITY,
                *color,
                warp::uniform_sphere_densityinv(),
            ),
            Self::Uniform {
                tex, scale, rot, ..
            } => {
                let uv = Vec2::new(
                    (uv.x as f32).rem_euclid(1.),
                    (uv.y as f32).min(1. - f32::EPSILON),
                ); // wrap, clamp
                let dir = warp::sample_uniform_sphere(uv);

                let uv = Sphere::bc(dir.rotated_by(Rotor3::from_rotation_xz(*rot)));
                let pix = imageops::sample_bilinear(tex, uv.0, uv.1).unwrap();
                ray::LightRay::new(
                    wpos,
                    dir,
                    f32::INFINITY,
                    Vec3::from(pix.0) * *scale,
                    warp::uniform_sphere_densityinv(),
                )
            }
            Self::Importance {
                tex,
                scale,
                rot,
                density,
                row_cdf,
                col_cdf,
            } => {
                let tlum = *row_cdf.last().unwrap();
                let u = (uv.x as f64).rem_euclid(1.); // wrap
                let v = (uv.y as f64).min(ONE_MINUS_EPSILON); // clamp
                let (w, h) = (tex.width() as f64, tex.height() as f64);

                let (x, y) = if u < UNIFORM_PROB {
                    (v, u / UNIFORM_PROB)
                } else {
                    // Row Sample Indexing Luminance
                    let srlum = ((u - UNIFORM_PROB) / (1. - UNIFORM_PROB)) * tlum;
                    // Row Sampled Index
                    let sridx = row_cdf
                        .partition_point(|&l| l <= srlum)
                        .min(row_cdf.len() - 1);
                    // Next Row Luminance
                    let nrlum = row_cdf[sridx];
                    // Previous Row Luminance
                    let prlum = if sridx == 0 { 0. } else { row_cdf[sridx - 1] };
                    // Sampled Row Residual Luminance
                    let srres = ((srlum - prlum) / (nrlum - prlum)).min(ONE_MINUS_EPSILON);

                    let col_cdf =
                        &col_cdf[sridx * tex.width() as usize..(sridx + 1) * tex.width() as usize];

                    // Column Total Luminance
                    let tclum = *col_cdf.last().unwrap();
                    // Column Sample Indexing Luminance
                    let sclum = v * tclum;
                    // Column Sampled Index
                    let scidx = col_cdf
                        .partition_point(|&l| l <= sclum)
                        .min(col_cdf.len() - 1);
                    // Next Column Luminance
                    let nclum = col_cdf[scidx];
                    // Previous Column Luminance
                    let pclum = if scidx == 0 { 0. } else { col_cdf[scidx - 1] };
                    // Sampled Column Residual Luminance
                    let scres = ((sclum - pclum) / (nclum - pclum)).min(ONE_MINUS_EPSILON);

                    let x = (scidx as f64 + scres) / w;
                    let y = (sridx as f64 + srres) / h;
                    (x, y)
                };

                let px = ((x * w) as usize).min(tex.width() as usize - 1);
                let py = ((y * h) as usize).min(tex.height() as usize - 1);
                let pix_density = (tex.width() * tex.height()) as f64
                    * density[px + py * tex.width() as usize]
                    / tlum;

                let pix = imageops::sample_bilinear(tex, x as _, y as _).unwrap();
                let inv_density = 2.
                    * core::f64::consts::PI
                    * core::f64::consts::PI
                    * (y * core::f64::consts::PI).sin()
                    / (UNIFORM_PROB + (1. - UNIFORM_PROB) * pix_density);
                ray::LightRay::new(
                    wpos,
                    inv_uv_d((x, y)).rotated_by(Rotor3::from_rotation_xz(-rot)),
                    f32::INFINITY,
                    Vec3::from(pix.0) * *scale,
                    inv_density as f32,
                )
            }
        }
    }

    fn cos_angular_radius(&self, _p: Vec3) -> f32 {
        -1.
    }

    #[inline]
    fn densityinv(&self, _rpos: Vec3, dir: Vec3, _pos: Vec3, _norm: Vec3) -> f32 {
        self.densityinv(dir)
    }

    fn power(&self, scene_radius: f32) -> f32 {
        core::f32::consts::PI
            * scene_radius
            * scene_radius
            * match self {
                Self::Color(color) => 4.0 * core::f32::consts::PI * srgb_lum(*color),
                Self::Uniform { tex, tlum, .. } => {
                    let pxls = (tex.width() * tex.height()) as f64;
                    (2.0 * core::f32::consts::PI * core::f32::consts::PI) * (*tlum / pxls) as f32
                }
                Self::Importance { tex, row_cdf, .. } => {
                    let pxls = (tex.width() * tex.height()) as f64;
                    let tlum = *row_cdf.last().unwrap();
                    (2.0 * core::f32::consts::PI * core::f32::consts::PI) * (tlum / pxls) as f32
                }
            }
    }
}

impl EnvironmentLight {
    pub fn densityinv(&self, dir: Vec3) -> f32 {
        match self {
            Self::Importance {
                tex,
                rot,
                density,
                row_cdf,
                ..
            } => {
                let dir = dir.rotated_by(Rotor3::from_rotation_xz(*rot));
                let (dx, dy, dz) = (dir.x as f64, dir.y as f64, dir.z as f64);

                let rho = f64::hypot(dx, dz);
                let u = (f64::atan2(dx, dz) * core::f64::consts::FRAC_1_PI / 2.).rem_euclid(1.);
                let v = f64::atan2(rho, dy) * core::f64::consts::FRAC_1_PI;
                let sinv = rho / f64::hypot(rho, dy);
                if !(sinv > 0.) {
                    return f32::INFINITY;
                }

                let px = ((u * tex.width() as f64) as usize).min(tex.width() as usize - 1);
                let py = ((v * tex.height() as f64) as usize).min(tex.height() as usize - 1);
                let tlum = *row_cdf.last().unwrap();
                let pix_density = (tex.width() * tex.height()) as f64
                    * density[px + py * tex.width() as usize]
                    / tlum;
                ((2. * core::f64::consts::PI * core::f64::consts::PI * sinv)
                    / (UNIFORM_PROB + (1. - UNIFORM_PROB) * pix_density)) as f32
            }
            _ => warp::uniform_sphere_densityinv(),
        }
    }

    pub fn new_importance(tex: Rgb32FImage, scale: f32, rot: f32) -> Self {
        let pixels = (tex.width() * tex.height()) as usize;
        let mut row_cdf = Vec::with_capacity(tex.height() as _);
        let mut col_cdf = vec![MaybeUninit::uninit(); pixels].into_boxed_slice();
        let mut density = vec![MaybeUninit::uninit(); pixels].into_boxed_slice();

        let lum = ImageBuffer::<Luma<f64>, _>::from_vec(
            tex.width(),
            tex.height(),
            tex.par_pixels()
                .map(|p| srgb_lum_d(Vec3::from(p.0) * scale))
                .collect(),
        )
        .unwrap();
        let mut lum = ImageBuffer::from_par_fn(lum.width(), lum.height(), |x, y| {
            let mut max = 0f64;
            let x = x as i32;
            for x in x - 1..=x + 1 {
                for y in y.saturating_sub(1)..=(y + 1).min(lum.height() - 1) {
                    max = max.max(lum.get_pixel(x.rem_euclid(lum.width() as _) as _, y)[0]);
                }
            }
            // Polar Angle
            let theta = core::f64::consts::PI * (y as f64 + 0.5) / lum.height() as f64;
            Luma::from([max * theta.sin()])
        });
        let lumflr = ((lum.as_raw().par_iter().sum::<f64>() / lum.len() as f64) * 1e-6).max(1e-20);
        lum.par_pixels_mut().for_each(|p| p[0] += lumflr);

        let mut alum = 0.0f64;
        for (_, row) in lum.enumerate_rows() {
            // Accumulating Luminance
            let mut arlum = 0.0f64;
            for (x, y, pix) in row {
                arlum += pix[0];
                let idx = x as usize + (y * tex.width()) as usize;
                density[idx].write(pix[0]);
                col_cdf[idx].write(arlum);
            }
            alum += arlum;
            row_cdf.push(alum);
        }

        Self::Importance {
            tex,
            scale,
            rot,
            density: unsafe { density.assume_init() },
            row_cdf: row_cdf.into_boxed_slice(),
            col_cdf: unsafe { col_cdf.assume_init() },
        }
    }

    pub fn new_uniform(tex: Rgb32FImage, scale: f32, rot: f32) -> Self {
        let mut tlum = 0.;
        let h_inv = (tex.height() as f64).recip();
        for (y, row) in tex.enumerate_rows() {
            let theta = core::f64::consts::PI * (y as f64 + 0.5) * h_inv;
            let sintheta = theta.sin();
            for (_, _, pix) in row {
                tlum += srgb_lum_d(pix.0.into()) * scale as f64 * sintheta;
            }
        }
        Self::Uniform {
            tex,
            scale,
            rot,
            tlum,
        }
    }

    #[inline]
    pub fn new_color(color: Vec3) -> Self {
        Self::Color(color)
    }
}

fn inv_uv_d((u, v): (f64, f64)) -> Vec3 {
    let (st, ct) = (v * core::f64::consts::PI).sin_cos();
    let (sp, cp) = (u * core::f64::consts::PI * 2.).sin_cos();
    Vec3::new((st * sp) as f32, ct as f32, (st * cp) as f32)
}

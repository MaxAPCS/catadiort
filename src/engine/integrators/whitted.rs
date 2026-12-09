use ultraviolet::{Vec3, Vec3x4};

use super::{Integrator, RECAST_EPSILON};
use crate::engine::{MEDIUM_IOR, ScreenBasis, World, ray, wider};

pub struct Whitted {
    pub ambient: Vec3,
}

impl Integrator for Whitted {
    #[inline]
    fn screenray(
        &self,
        basis: &ScreenBasis,
        res: (u32, u32, u32),
        i: wide::u32x4,
        j: wide::u32x4,
        _n: wide::u32x4,
        _spls: [&mut crate::utils::samplers::AnySampler; 4],
    ) -> ray::Rayx4 {
        let x = (wider::cast_f32x4(i) + 0.5) / res.0 as f32;
        let y = (wider::cast_f32x4(j) + 0.5) / res.1 as f32;
        ray::Rayx4::new(
            basis.eyepos,
            (basis.fwd + (1. - 2. * y) * basis.totop + (2. * x - 1.) * basis.torgh).normalized(),
            wider::f32x4_NAN,
        )
    }

    #[inline]
    fn integrate(
        &self,
        world: &World,
        wghs: Vec3x4,
        rays: ray::Rayx4,
        _spls: [&crate::utils::samplers::AnySampler; 4],
        depth: u16,
    ) -> (
        [Vec3; 4],
        [smallvec::SmallVec<[(Vec3, Vec3, Vec3, f32); 2]>; 4],
    ) {
        let mut children = [const { smallvec::SmallVec::new_const() }; 4];
        let rwdir = rays.dir;
        let Some(hits) = rays.get() else {
            return ((wghs * world.sample_environmentx4(rwdir)).into(), children);
        };

        let mut contribs = [Vec3::zero(); 4];
        let wghs: [Vec3; 4] = wghs.into();
        let rwdir: [_; 4] = rwdir.into();
        let hits: [_; 4] = hits.into();
        for (i, hit) in hits.into_iter().enumerate() {
            let wgh = wghs[i];

            if wgh.component_max() <= 0. {
                continue;
            }
            if hit.t.is_nan() {
                contribs[i] = wgh * world.sample_environment(rwdir[i]);
                continue;
            }

            // Shade
            let mut hit = world.context(rwdir[i], &hit);
            hit.norm = wider::copysign(hit.norm, -hit.wdir);
            let (norm, matr) = hit.shade(depth);
            hit.norm = wider::copysign(norm.normalized(), -hit.wdir); // write back shader norms

            // Color
            let alpha = (matr.roughness * matr.roughness).clamp(0.05, 1.);
            let phongexp = (2. / (alpha * alpha) - 2.).max(1.);
            let mut diffuse = Vec3::zero();
            let mut specular = Vec3::zero();
            let neerays = world.shadowrays(hit.wpos).filter_map(|mut sr| {
                if sr.occluded() || hit.norm.dot(sr.dir) <= 0.0 {
                    return None;
                }
                let lpos = sr.pos + sr.dir * sr.max_t;
                sr.pos += wider::copysign(hit.wnorm, sr.dir) * RECAST_EPSILON;
                if sr.max_t.is_finite() {
                    let ldir = lpos - sr.pos;
                    let ldst = ldir.mag();
                    sr.dir = ldir / ldst;
                    sr.max_t = ldst - RECAST_EPSILON;
                }
                world.obstruct(&mut sr, u16::MAX);
                if sr.occluded() { None } else { Some(sr) }
            });
            for nr in neerays {
                let nwdir = nr.dir;
                let nirradiance = nr.get();
                diffuse += nirradiance * nwdir.dot(hit.norm).max(0.);
                specular += nirradiance
                    * nwdir
                        .reflected(hit.norm)
                        .dot(hit.wdir)
                        .max(0.)
                        .powf(phongexp)
            }
            contribs[i] = wgh
                * ((1. - matr.transmission)
                    * matr.albedo
                    * (self.ambient + diffuse * core::f32::consts::FRAC_1_PI)
                    + matr.specular * specular
                    + matr.emission);

            let mut child = |nwgh: Vec3, dir: Vec3| {
                let twgh = wgh * nwgh;
                if twgh.component_max() > 0. {
                    children[i].push((
                        twgh,
                        hit.wpos + wider::copysign(hit.wnorm, dir) * RECAST_EPSILON,
                        dir,
                        f32::NAN,
                    ));
                }
            };

            // Reflect
            const SQRT_0D15: f32 = 0.38729835;
            const RECIP_0D15: f32 = 0.15f32.recip();
            if matr.transmission == 0. && matr.roughness < SQRT_0D15 && matr.specs() {
                let reflectdir = hit.wdir.reflected(hit.norm);
                child(
                    matr.specular * (1. - matr.roughness * matr.roughness * RECIP_0D15).max(0.),
                    reflectdir,
                );
            }

            // Refract
            if matr.transmission > 0. {
                let (fresnel, refractdir) =
                    refraction(hit.wdir, hit.norm, matr.ior, hit.wnorm.dot(hit.wdir) <= 0.);
                let reflectdir = hit.wdir.reflected(hit.norm);
                if !refractdir.x.is_nan() {
                    child(matr.specular * fresnel, reflectdir);
                    child(
                        Vec3::broadcast(matr.transmission * (1. - fresnel)),
                        refractdir,
                    );
                } else {
                    child(Vec3::one(), reflectdir);
                }
            }
        }
        (contribs, children)
    }
}

/// Arguments:
/// - dir: normalized, towards surface
/// - norm: normalized, flipped against dir
/// - object_ior: index of refraction of object
///
/// Returns:
/// - reflectwgh: reflection ray weight
/// - refractdir: refraction ray direction, normalized
#[inline]
pub(super) fn refraction(dir: Vec3, norm: Vec3, object_ior: f32, entering: bool) -> (f32, Vec3) {
    if object_ior == MEDIUM_IOR {
        return (0., dir);
    }
    let ndi = norm.dot(dir);
    let (eta, higher) = if entering {
        (MEDIUM_IOR / object_ior, MEDIUM_IOR < object_ior)
    } else {
        (object_ior / MEDIUM_IOR, object_ior < MEDIUM_IOR)
    };
    let k = 1.0 - eta * eta * (1.0 - ndi * ndi);
    (
        if k < 0. {
            1. // TIR
        } else {
            schlick(if higher { -ndi } else { k.sqrt() }, object_ior)
        },
        dir.mul_add(Vec3::broadcast(eta), -(eta * ndi + k.sqrt()) * norm),
    )
}

/// Arguments:
/// - cos: cosine between incoming and surface normal
/// - cos (energy): half cosine between incoming and outgoing
/// - object_ior: index of refraction of object
///
/// Returns:
/// - reflection: reflection ray weight
#[inline]
pub(super) const fn schlick(cos: f32, object_ior: f32) -> f32 {
    let f0 = (object_ior - MEDIUM_IOR) / (object_ior + MEDIUM_IOR);
    let f0 = f0 * f0;
    let t = 1. - cos;
    let t2 = t * t;
    f0 + (1. - f0) * t2 * t2 * t
}

use ultraviolet::{Vec2, Vec3, Vec3x4};

use super::{Light, Primitive, primitivesphere::Sphere};
use crate::engine::{ray, wider};
use crate::utils::warp;

impl Light for Sphere {
    fn rayto(&self, rwpos: Vec3, depth: u16, uv: Vec2) -> ray::LightRay {
        let wcen = self.centroid();
        let wdir = wcen - rwpos;
        let wdstsq = mag_sq_d(wcen, rwpos);
        let wradsq = self.wrad as f64 * self.wrad as f64;
        let ratio = wradsq / wdstsq;
        let wdst = wdstsq.sqrt();
        let wdir = wdir / wdst as f32;

        if uv.x.is_nan() {
            return ray::LightRay::new_delta(
                rwpos,
                wdir,
                wdst as f32 - self.wrad,
                ratio as f32 * core::f32::consts::PI * self.properties.material.emission,
            );
        }

        if wradsq < wdstsq {
            let one_minus_cos_theta_max = ratio / (1. + (1. - ratio).sqrt());
            let wsdir =
                warp::recenter(warp::sample_uniform_cone(uv, one_minus_cos_theta_max), wdir);

            let mut ray =
                ray::Rayx4::new(Vec3x4::splat(rwpos), Vec3x4::splat(wsdir), wider::f32x4_NAN);
            self.intersect(&mut ray, u16::MAX);
            if ray.hits.is_empty() {
                return ray::LightRay::empty();
            };
            let [hit, ..]: [_; 4] = ray.hits.swap_remove(0).into();
            let t = hit.t;
            debug_assert!(t >= 0.);

            let emission = if self.properties.shades() {
                let (_, matr) = self.context(wsdir, &hit).shade(depth);

                matr.emission
            } else {
                self.properties.material.emission
            };

            let densityinv = warp::uniform_cone_densityinv(one_minus_cos_theta_max);
            ray::LightRay::new(rwpos, wsdir, t, emission, densityinv)
        } else {
            let wsend = wcen + warp::recenter(self.wrad * warp::sample_disk(uv).xyz(), -wdir);

            let wsdir = wsend - rwpos;
            let wsdstsq = wsdir.mag_sq();
            let wsdst = wsdstsq.sqrt();
            let wsdir = wsdir / wsdst;

            let scale =
                core::f32::consts::PI * (wdst as f32 / wsdst) * (wdstsq + wradsq) as f32 / wsdstsq;
            ray::LightRay::new_delta(
                rwpos,
                wsdir,
                wsdst,
                self.properties.material.emission * scale,
            )
        }
    }

    fn cos_angular_radius(&self, p: Vec3) -> f32 {
        let dstsq = (p - self.centroid()).mag_sq();
        let radsq = self.wrad * self.wrad;
        if dstsq <= radsq {
            -1.
        } else {
            (1. - radsq / dstsq).sqrt()
        }
    }

    fn densityinv(&self, rpos: Vec3, _rdir: Vec3, _pos: Vec3, _norm: Vec3) -> f32 {
        if !self.properties.material.emits() {
            return f32::NAN;
        }
        let wdstsq = mag_sq_d(rpos, self.centroid());
        let wradsq = self.wrad as f64 * self.wrad as f64;
        let sinthetasq = wradsq / wdstsq;
        if wradsq < wdstsq {
            let one_minus_cos_theta_max = sinthetasq / (1. + (1. - sinthetasq).sqrt());
            warp::uniform_cone_densityinv(one_minus_cos_theta_max)
        } else {
            f32::INFINITY
        }
    }

    fn power(&self, _scene_radius: f32) -> f32 {
        if !self.properties.material.emits() {
            return 0.;
        }
        let area = 4.0 * core::f32::consts::PI * self.wrad * self.wrad;
        core::f32::consts::PI * area * super::srgb_lum(self.properties.material.emission)
    }
}

impl Sphere {
    pub fn islight(&self) -> bool {
        self.properties.material.emits()
    }
}

#[inline]
fn mag_sq_d(a: Vec3, b: Vec3) -> f64 {
    let x = a.x as f64 - b.x as f64;
    let y = a.y as f64 - b.y as f64;
    let z = a.z as f64 - b.z as f64;
    x * x + y * y + z * z
}

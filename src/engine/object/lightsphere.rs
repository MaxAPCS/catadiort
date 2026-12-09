use ultraviolet::{Vec2, Vec3, Vec3x4};

use super::{Light, Primitive, primitivesphere::Sphere};
use crate::engine::{ray, wider};
use crate::utils::warp;

impl Light for Sphere {
    fn rayto(&self, wpos: Vec3, depth: u16, uv: Vec2) -> ray::LightRay {
        let wcen = self.centroid();
        let wdir = wcen - wpos;
        let wdstsq = wider::mag_sq_d(wcen, wpos);
        let wradsq = self.wrad as f64 * self.wrad as f64;
        let ratio = wradsq / wdstsq;
        let wdst = wdstsq.sqrt();
        let wdir = wdir / wdst as f32;

        if uv.x.is_nan() {
            return ray::LightRay::new_delta(
                wpos,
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
                ray::Rayx4::new(Vec3x4::splat(wpos), Vec3x4::splat(wsdir), wider::f32x4_NAN);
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
            ray::LightRay::new(wpos, wsdir, t, emission, densityinv)
        } else {
            let wsend = wcen + warp::recenter(self.wrad * warp::sample_disk(uv).xyz(), -wdir);

            let wsdir = wsend - wpos;
            let wsdstsq = wsdir.mag_sq();
            let wsdst = wsdstsq.sqrt();
            let wsdir = wsdir / wsdst;

            let scale =
                core::f32::consts::PI * (wdst as f32 / wsdst) * (wdstsq + wradsq) as f32 / wsdstsq;
            ray::LightRay::new_delta(
                wpos,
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
        let wdstsq = wider::mag_sq_d(rpos, self.centroid());
        let wradsq = self.wrad as f64 * self.wrad as f64;
        let sinthetasq = wradsq / wdstsq;
        if wradsq < wdstsq {
            let one_minus_cos_theta_max = sinthetasq / (1. + (1. - sinthetasq).sqrt());
            warp::uniform_cone_densityinv(one_minus_cos_theta_max)
        } else {
            f32::INFINITY
        }
    }
}
impl Sphere {
    pub fn islight(&self) -> bool {
        self.properties.material.emits()
    }
}

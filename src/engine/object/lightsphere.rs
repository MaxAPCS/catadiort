use ultraviolet::{Vec2, Vec3, Vec3x4};

use super::{Light, Primitive, primitivesphere::Sphere};
use crate::engine::{ray, wider};
use crate::utils::warp;

impl Light for Sphere {
    fn rayto(&self, wpos: Vec3, uv: Vec2) -> ray::LightRay {
        let wcen = self.centroid();
        let wdir = wcen - wpos;
        let wdstsq = wdir.mag_sq();
        let ratio = self.wrad * self.wrad / wdstsq;
        let wdst = wdstsq.sqrt();
        let wdir = wdir / wdst;

        if uv.x.is_nan() {
            return ray::LightRay::new_delta(
                wpos,
                wdir,
                wdst - self.wrad,
                ratio * core::f32::consts::PI * self.material.prop.emission,
            );
        }

        if self.wrad < wdst {
            let one_minus_cos_theta_max = ratio / (1. + (1. - ratio).sqrt());
            let wsdir =
                warp::recenter(warp::sample_uniform_cone(uv, one_minus_cos_theta_max), wdir);

            let mut ray =
                ray::Rayx4::new(Vec3x4::splat(wpos), Vec3x4::splat(wsdir), wider::f32x4_NAN);
            self.intersect(&mut ray, u16::MAX);
            if ray.hits.is_empty() {
                return ray::LightRay::empty();
            };
            let hits: [_; 4] = ray.hits.swap_remove(0).into();
            let hit = &hits[0];

            let (_, matr) = hit.shade(1); // fixme use source depth + 1

            let density_inv = warp::uniform_cone_pdf(one_minus_cos_theta_max).recip();
            ray::LightRay::new(wpos, wsdir, hit.t, matr.emission, density_inv)
        } else {
            let wsend = wcen + warp::recenter(self.wrad * warp::sample_disk(uv).xyz(), -wdir);

            let wsdir = wsend - wpos;
            let wsdstsq = wsdir.mag_sq();
            let wsdst = wsdstsq.sqrt();
            let wsdir = wsdir / wsdst;

            let scale =
                core::f32::consts::PI * (wdst / wsdst) * (wdstsq + self.wrad * self.wrad) / wsdstsq;
            ray::LightRay::new_delta(wpos, wsdir, wsdst, self.material.prop.emission * scale)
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

    fn density_inv(&self, rpos: Vec3, _dir: Vec3, pos: Vec3, _norm: Vec3) -> f32 {
        let wdstsq = (rpos - pos).mag_sq();
        let sinthetasq = self.wrad * self.wrad / wdstsq;
        if self.wrad * self.wrad < wdstsq {
            let one_minus_cos_theta_max = sinthetasq / (1. + (1. - sinthetasq).sqrt());
            warp::uniform_cone_pdf(one_minus_cos_theta_max).recip()
        } else {
            0.
        }
    }
}
impl Sphere {
    pub fn islight(&self) -> bool {
        self.material.prop.emits()
    }
}

use super::{primitivemesh::*, *};
use crate::engine::integrators::RECAST_EPSILON;
use crate::utils::{hashing::ONE_MINUS_EPSILON, warp};

impl Light for Mesh {
    fn rayto(&self, rwpos: Vec3, depth: u16, uv: Vec2) -> ray::LightRay {
        // Total Worldspace Area
        let twarea = *self.warea.last().unwrap();

        // Stand-ins
        if uv.x.is_nan() {
            let dir = self.wcen - rwpos;
            let dst_sq = dir.mag_sq();
            let dst = dst_sq.sqrt();
            let dir = dir / dst;
            if self.wnorm.x.is_nan() {
                // Point Light
                return ray::LightRay::new_delta(
                    rwpos,
                    dir,
                    dst - self.wrad,
                    self.properties.material.emission * twarea * (1. / 4.) / dst_sq,
                );
            } else {
                // Plane Light
                let cos = self.wnorm.dot(-dir);
                return ray::LightRay::new_delta(
                    rwpos,
                    dir,
                    dst - RECAST_EPSILON / cos,
                    self.properties.material.emission * twarea * cos.max(0.) / dst_sq,
                );
            }
        }

        // Sample Indexing Worldspace Area
        let swarea = (uv.x * twarea).min(twarea);
        // Sampled Index
        let sidx = self
            .warea
            .partition_point(|&c| c <= swarea)
            .min(self.warea.len() - 1);
        // Sampled Objectspace Triangle
        let sotri = &self.tris[sidx];
        // Previous Triangle Worldspace Area
        let pwarea = if sidx == 0 { 0. } else { self.warea[sidx - 1] };

        // Sampled Triangle Barycentric Coordinaates
        let sbc = warp::sample_uniform_triangle(Vec2::new(
            ((swarea - pwarea) / (self.warea[sidx] - pwarea)).min(ONE_MINUS_EPSILON),
            uv.y,
        ));
        // Sampled Objectspace Position
        let sopos = sotri.opos((sbc.y, sbc.z));
        // Sampled Worldspace Position
        let swpos = self.owtrans.transform_point3(sopos);

        let wdir = swpos - rwpos;
        let wdst2 = wdir.mag_sq();
        let wdst = wdst2.sqrt();
        let wdir = wdir / wdst;
        let wnorm = self.owtrans_dual.transform_vec3(sotri.onorm).normalized();

        let cos = wnorm.dot(-wdir);
        if cos <= 0. {
            return ray::LightRay::empty();
        }

        let ropos = self.wotrans.transform_point3(rwpos);
        let odir = sopos - ropos;
        let odst = odir.mag();
        let odir = odir / odst;

        let emission = if self.properties.cuts() || self.properties.shades() {
            let mut hit = sotri.context(
                odir,
                &ray::Hit {
                    t: odst,
                    bc: (sbc.y, sbc.z),
                    prim: u32::MAX,
                    tri: u32::MAX,
                },
            );
            hit.opos = sopos;
            hit.wpos = swpos;
            hit.wdir = wdir;
            hit.wnorm = wnorm;
            hit.norm = self.owtrans_dual.transform_vec3(hit.norm).normalized();
            hit.wtang.0 = self.owtrans_dual.transform_vec3(hit.wtang.0);
            hit.wtang.1 = self.owtrans_dual.transform_vec3(hit.wtang.1);
            hit.properties = &self.properties;
            if !self.properties.cutout(&hit, u16::MAX) {
                return ray::LightRay::empty();
            }
            let (_, matr) = hit.shade(depth);

            matr.emission
        } else {
            self.properties.material.emission
        };

        let densityinv = twarea * cos / wdst2;
        ray::LightRay::new(rwpos, wdir, wdst, emission, densityinv)
    }

    fn cos_angular_radius(&self, wpos: Vec3) -> f32 {
        let wrad2 = self.wrad * self.wrad;
        let wdst2 = (wpos - self.wcen).mag_sq();
        if wdst2 > wrad2 {
            (1. - wrad2 / wdst2).sqrt()
        } else {
            -1.
        }
    }

    fn densityinv(&self, rpos: Vec3, rdir: Vec3, pos: Vec3, norm: Vec3) -> f32 {
        let twarea = *self.warea.last().unwrap();
        (twarea * norm.dot(rdir).abs()) / (rpos - pos).mag_sq()
    }

    fn power(&self, _scene_radius: f32) -> f32 {
        let area = *self.warea.last().unwrap();
        core::f32::consts::PI * area * srgb_lum(self.properties.material.emission)
    }
}

impl Mesh {
    pub fn islight(&self) -> bool {
        self.properties.material.emits()
    }
}

use std::sync::Arc;
use ultraviolet::{Mat4, Vec3, Vec3x4};
use wide::{CmpGe, CmpLt, CmpNe, f32x4, f64x4, u32x4};

use super::Primitive;
use crate::engine::{Cutout, HitContext, Material, ray, wider};

pub struct Sphere {
    id: u32,
    cutout: Cutout,
    pub(super) material: Arc<Material>,

    /// World to Object Transform
    wotrans: Mat4,
    /// Object to World Transform
    owtrans: Mat4,
    /// Dual of Object to World Transform
    owtrans_dual: Mat4,

    pub(super) wrad: f32,
}

impl Primitive for Sphere {
    #[inline]
    fn id(&mut self, id: u32) {
        self.id = id;
    }

    #[inline]
    fn bounds(&self) -> (Vec3, Vec3) {
        let center = self.centroid();
        let owtrans3 = self.owtrans.truncate();
        let half = Vec3::new(
            owtrans3.cols[0].mag(),
            owtrans3.cols[1].mag(),
            owtrans3.cols[2].mag(),
        );
        (center - half, center + half)
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        self.owtrans.extract_translation()
    }

    fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        let ropos = self.wotrans.transform_point3(ray.pos);
        let rodir = self.wotrans.transform_vec3(ray.dir);

        let a = rodir.mag_sq();
        let b = ropos.dot(rodir);
        let c = ropos.mag_sq() - 1.;
        let discrim = b * b - a * c;

        if discrim < 0. {
            return;
        }

        {
            let t1 = (-b - discrim.sqrt()) / a;
            if t1 >= ray.max_t {
                return;
            }
            if t1 > 0. {
                if !self.cutout.cuts() || {
                    let opos1 = ropos + rodir * t1;
                    let wpos1 = ray.pos + ray.dir * t1;
                    let wnorm1 = self.owtrans_dual.transform_vec3(opos1).normalized();
                    self.cutout.cutout(
                        &HitContext {
                            wpos: wpos1,
                            wdir: ray.dir,
                            wnorm: wnorm1,
                            opos: opos1,
                            t: t1,
                            uv: Self::bc(opos1),
                            norm: wnorm1,
                            wtang: Self::wtang(opos1),
                            color: Vec3::broadcast(f32::NAN),
                            material: self.material.clone(),
                        },
                        depth,
                    )
                } {
                    ray.hit(&self.material);
                    return;
                }
            }
        }

        if discrim == 0. {
            return;
        }

        {
            let t2 = (-b + discrim.sqrt()) / a;
            if t2 >= ray.max_t {
                return;
            }
            if t2 > 0. {
                if !self.cutout.cuts() || {
                    let opos2 = ropos + rodir * t2;
                    let wpos2 = ray.pos + ray.dir * t2;
                    let wnorm2 = self.owtrans_dual.transform_vec3(opos2).normalized();
                    self.cutout.cutout(
                        &HitContext {
                            wpos: wpos2,
                            wdir: ray.dir,
                            wnorm: wnorm2,
                            opos: opos2,
                            t: t2,
                            uv: Self::bc(opos2),
                            norm: wnorm2,
                            wtang: Self::wtang(opos2),
                            color: Vec3::broadcast(f32::NAN),
                            material: self.material.clone(),
                        },
                        depth,
                    )
                } {
                    ray.hit(&self.material);
                }
            }
        }
    }

    fn intersect(&self, rays: &mut ray::Rayx4, depth: u16) {
        let ropos = wider::transform_pointx4d(&self.wotrans, &rays.pos);
        let rodir = wider::transform_vecx4d(&self.wotrans, &rays.dir);

        let a = rodir.mag_sq();
        let b = ropos.dot(rodir);
        let c = ropos.mag_sq() - 1.;
        let discrim = b * b - a * c;

        if discrim.cmp_lt(f64x4::ZERO).all() {
            return;
        }

        let ropos = wider::cast_s(ropos);
        let rodir = wider::cast_s(rodir);

        let t1 = wider::cast_f32((-b - discrim.sqrt()) / a);
        let mut m1 = t1.cmp_ge(f32x4::ZERO);
        let opos1 = ropos + rodir * t1;
        let uv1 = Self::bcx4(opos1);
        if self.cutout.cuts() {
            m1 &= self.cutoutx4(rays.pos + rays.dir * t1, rays.dir, t1, opos1, uv1, depth)
        }

        if m1.all() {
            if rays.mask(t1).any() {
                rays.hit(ray::Hitx4 {
                    t: t1,
                    bc: uv1,
                    prim: u32x4::splat(self.id),
                    tri: u32x4::MAX,
                });
            }
            return;
        }

        let t2 = wider::cast_f32((-b + discrim.sqrt()) / a);
        let mut m2 = wider::cast_f32(discrim.cmp_ne(f64x4::ZERO)) & t2.cmp_ge(f32x4::ZERO);
        let opos2 = ropos + rodir * t2;
        let uv2 = Self::bcx4(opos2);
        if self.cutout.cuts() {
            m2 &= self.cutoutx4(rays.pos + rays.dir * t2, rays.dir, t2, opos2, uv2, depth);
        }

        let t = m1.blend(t1, m2.blend(t2, wider::f32x4_NAN));
        if rays.mask(t).any() {
            rays.hit(ray::Hitx4 {
                t,
                bc: (
                    f32x4::blend(m1, uv1.0, uv2.0),
                    f32x4::blend(m1, uv1.1, uv2.1),
                ),
                prim: u32x4::splat(self.id),
                tri: u32x4::MAX,
            })
        }
    }

    fn context(&self, dir: Vec3, hit: &ray::Hit) -> HitContext {
        let opos = Self::opos(hit.bc);
        let wnorm = self.owtrans_dual.transform_vec3(opos).normalized();
        HitContext {
            wpos: self.owtrans.transform_point3(opos),
            wdir: dir,
            wnorm,
            opos,
            t: hit.t,
            uv: hit.bc,
            norm: wnorm,
            wtang: Self::wtang(opos),
            color: Vec3::broadcast(f32::NAN),
            material: self.material.clone(),
        }
    }
}

impl Sphere {
    #[inline]
    fn cutoutx4(
        &self,
        wpos: Vec3x4,
        wdir: Vec3x4,
        t: f32x4,
        opos: Vec3x4,
        uv: (f32x4, f32x4),
        depth: u16,
    ) -> f32x4 {
        if self.cutout.cutout.is_none() {
            return !f32x4::ZERO;
        };

        let wpos: [Vec3; 4] = wpos.into();
        let wdir: [Vec3; 4] = wdir.into();
        let wnorm: [Vec3; 4] = wider::transform_vecx4(&self.owtrans_dual, opos)
            .normalized()
            .into();
        let tang = Self::tangx4(opos);
        let opos: [Vec3; 4] = opos.into();
        let t = t.as_array_ref();
        let (ut, vt): ([_; 4], [_; 4]) = (tang.0.into(), tang.1.into());
        let (u, v) = (uv.0.as_array_ref(), uv.1.as_array_ref());

        let mut out = [u32::MAX; 4];
        for i in 0..4 {
            if t[i] >= 0.
                && !self.cutout.cutout(
                    &HitContext {
                        wpos: wpos[i],
                        wdir: wdir[i],
                        wnorm: wnorm[i],
                        t: t[i],
                        opos: opos[i],
                        norm: wnorm[i],
                        wtang: (ut[i], vt[i]),
                        uv: (u[i], v[i]),
                        color: Vec3::broadcast(f32::NAN),
                        material: self.material.clone(),
                    },
                    depth,
                )
            {
                out[i] = 0
            }
        }
        let out: u32x4 = out.into();
        bytemuck::cast(out)
    }

    #[inline]
    pub fn opos(bc: (f32, f32)) -> Vec3 {
        let (st, ct) = (bc.1 * core::f32::consts::PI).sin_cos();
        let (sp, cp) = (bc.0 * core::f32::consts::PI * 2.).sin_cos();
        Vec3::new(st * sp, ct, st * cp)
    }

    #[inline]
    pub fn bc(opos: Vec3) -> (f32, f32) {
        (
            (f32::atan2(opos.x, opos.z) * core::f32::consts::FRAC_1_PI * 0.5).rem_euclid(1.),
            f32::acos(opos.y.clamp(-1., 1.)) * core::f32::consts::FRAC_1_PI,
        )
    }

    #[inline]
    pub fn bcx4(opos: Vec3x4) -> (f32x4, f32x4) {
        let mut u = f32x4::atan2(opos.x, opos.z) * f32x4::FRAC_1_PI * 0.5;
        u = u - u.floor();
        let v = f32x4::acos(opos.y.fast_min(f32x4::ONE).fast_max(-f32x4::ONE)) * f32x4::FRAC_1_PI;
        (u, v)
    }

    #[inline]
    pub fn wtang(opos: Vec3) -> (Vec3, Vec3) {
        let du = Vec3::new(
            2.0 * core::f32::consts::PI * opos.z,
            0.0,
            -2.0 * core::f32::consts::PI * opos.x,
        );
        let s = (opos.x * opos.x + opos.z * opos.z).sqrt();
        let dv = if s < f32::EPSILON {
            Vec3::zero()
        } else {
            core::f32::consts::PI * Vec3::new(opos.y * opos.x / s, -s, opos.y * opos.z / s)
        };

        (du, dv)
    }

    #[inline]
    pub fn tangx4(opos: Vec3x4) -> (Vec3x4, Vec3x4) {
        let du = Vec3x4::new(
            2.0 * f32x4::PI * opos.z,
            f32x4::ZERO,
            -2.0 * f32x4::PI * opos.x,
        );
        let s = (opos.x * opos.x + opos.z * opos.z).sqrt();
        let dv = Vec3x4::blend(
            s.cmp_lt(f32::EPSILON),
            Vec3x4::zero(),
            f32x4::PI * Vec3x4::new(opos.y * opos.x / s, -s, opos.y * opos.z / s),
        );

        (du, dv)
    }

    #[inline]
    pub(in crate::engine) fn create(
        id: u32,
        owtrans: Mat4,
        cutout: Cutout,
        material: Arc<Material>,
    ) -> Self {
        let wotrans = owtrans.inversed();
        Self {
            id,
            wotrans,
            owtrans,
            owtrans_dual: wotrans.transposed(),
            cutout,
            material,
            wrad: owtrans.truncate().cols.iter().fold(0., |a, c| a + c.mag()) / 3.,
        }
    }
}

#[cfg(not(feature = "bvh"))]
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::sync::Arc;
use ultraviolet::{Mat4, Vec2, Vec3, Vec3x4};
use wide::{CmpGe, CmpLe, f32x4, f64x4, u32x4};

use super::Primitive;
#[cfg(feature = "bvh")]
use crate::engine::bvh::BVH;
use crate::engine::{HitContext, Properties, ray, wider};

pub struct Mesh {
    id: u32,
    pub(super) properties: Arc<Properties>,

    /// World to Object Transform
    pub(super) wotrans: Mat4,
    /// Object to World Transform
    pub(super) owtrans: Mat4,
    /// Dual of Object to World Transform
    pub(super) owtrans_dual: Mat4,

    /// Worldspace area-weighted Centroid
    pub(super) wcen: Vec3,
    /// Worldspace Extent
    pub(super) wrad: f32,
    /// Worldspace cumulative Area
    pub(super) warea: Box<[f32]>,
    /// Worldspace Normal (NaN if not flat)
    pub(super) wnorm: Vec3,

    #[cfg(not(feature = "bvh"))]
    pub(super) tris: Arc<[Tri]>,
    #[cfg(feature = "bvh")]
    pub(super) tris: Arc<BVH<Tri>>,
}

pub(crate) struct MeshReference {
    pub properties: Arc<Properties>,
    pub owtrans: Mat4,
    pub triref: usize,
}

macro_rules! make_corners {
    ($x1:expr, $x2:expr, $y1:expr, $y2:expr, $z1:expr, $z2:expr) => {
        [
            Vec3::new($x1, $y1, $z1),
            Vec3::new($x2, $y1, $z1),
            Vec3::new($x1, $y2, $z1),
            Vec3::new($x2, $y2, $z1),
            Vec3::new($x1, $y1, $z2),
            Vec3::new($x2, $y1, $z2),
            Vec3::new($x1, $y2, $z2),
            Vec3::new($x2, $y2, $z2),
        ]
    };
}

impl Primitive for Mesh {
    #[inline]
    fn id(&mut self, id: u32) {
        self.id = id;
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        #[cfg(not(feature = "bvh"))]
        let (min, max) = self
            .tris
            .par_iter()
            .flat_map_iter(|tri| tri.oposs())
            .fold(
                || {
                    const {
                        (
                            Vec3::broadcast(f32::INFINITY),
                            Vec3::broadcast(f32::NEG_INFINITY),
                        )
                    }
                },
                |a, x| {
                    (
                        Vec3::min_by_component(a.0, x),
                        Vec3::max_by_component(a.1, x),
                    )
                },
            )
            .reduce(
                || {
                    const {
                        (
                            Vec3::broadcast(f32::INFINITY),
                            Vec3::broadcast(f32::NEG_INFINITY),
                        )
                    }
                },
                |a, b| {
                    (
                        Vec3::min_by_component(a.0, b.0),
                        Vec3::max_by_component(a.1, b.1),
                    )
                },
            );
        #[cfg(feature = "bvh")]
        let (min, max) = self.tris.bounds();

        let mut wmin = Vec3::broadcast(f32::INFINITY);
        let mut wmax = Vec3::broadcast(f32::NEG_INFINITY);
        for ocorn in make_corners!(min.x, max.x, min.y, max.y, min.z, max.z) {
            let wcorn = self.owtrans.transform_point3(ocorn);
            wmin = wmin.min_by_component(wcorn);
            wmax = wmax.max_by_component(wcorn);
        }
        (wmin, wmax)
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        self.wcen
    }

    fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        let mut oray = ray.transformed(&self.wotrans);
        #[cfg(not(feature = "bvh"))]
        {
            for triangle in self.tris.as_ref() {
                triangle.obstruct(&mut oray, depth);
            }
        }
        #[cfg(feature = "bvh")]
        {
            self.tris.obstruct(&mut oray, depth);
        }
        for mut hit in oray.hits {
            hit.prim = hit.tri;
            hit.tri = u32::MAX;
            if !self.properties.cuts()
                || self.properties.cutout(&self.context(ray.dir, &hit), depth)
            {
                ray.hit(&self.properties);
            }
        }
    }

    fn intersect(&self, ray: &mut ray::Rayx4, depth: u16) {
        let mut oray = ray.transformed(&self.wotrans);
        #[cfg(not(feature = "bvh"))]
        {
            for triangle in self.tris.as_ref() {
                triangle.intersect(&mut oray, depth);
            }
        }
        #[cfg(feature = "bvh")]
        {
            self.tris.intersect(&mut oray, depth);
        }
        let wdir: [_; 4] = ray.dir.into();
        for hit in oray.hits {
            let mut hits: [_; 4] = hit.into();
            let mut present = false;
            for i in 0..4 {
                let tri = hits[i].tri;
                if !self.properties.cuts()
                    || (!hits[i].t.is_nan() && {
                        hits[i].prim = hits[i].tri;
                        hits[i].tri = u32::MAX;
                        self.properties
                            .cutout(&self.context(wdir[i], &hits[i]), depth)
                    })
                {
                    present = true;
                } else {
                    hits[i].t = f32::NAN
                }
                hits[i].tri = tri;
                hits[i].prim = self.id;
            }
            if present {
                ray.hit(hits.into());
            }
        }
    }

    fn context<'a>(&'a self, dir: Vec3, hit: &ray::Hit) -> HitContext<'a> {
        #[cfg(not(feature = "bvh"))]
        let hitcontext =
            self.tris[hit.prim as usize].context(self.wotrans.transform_vec3(dir), hit);
        #[cfg(feature = "bvh")]
        let hitcontext = self.tris.context(self.wotrans.transform_vec3(dir), hit);
        HitContext {
            wpos: self.owtrans.transform_point3(hitcontext.opos),
            wdir: dir,
            wnorm: self
                .owtrans_dual
                .transform_vec3(hitcontext.wnorm)
                .normalized(),
            opos: hitcontext.opos,
            uv: hitcontext.uv,
            norm: self
                .owtrans_dual
                .transform_vec3(hitcontext.norm)
                .normalized(),
            wtang: (
                self.owtrans_dual.transform_vec3(hitcontext.wtang.0),
                self.owtrans_dual.transform_vec3(hitcontext.wtang.1),
            ),
            color: hitcontext.color,
            properties: &self.properties,
        }
    }
}

impl Mesh {
    pub fn tricreate(
        indexes: &[[i32; 3]],
        positions: Vec<Vec3>,
        normals: Option<Vec<Vec3>>,
        colors: Option<Vec<Vec3>>,
        bcs: Option<Vec<[f32; 2]>>,
    ) -> Box<[Tri]> {
        let details = Arc::new(TriData {
            normals,
            colors,
            bcs,
        });
        indexes
            .into_par_iter()
            .enumerate()
            .map(move |(id, idxs)| {
                let idxs = idxs.map(|i| i as usize);
                Tri::new(
                    id as _,
                    positions[idxs[0]],
                    positions[idxs[1]],
                    positions[idxs[2]],
                    idxs,
                    details.bcs.as_ref().map(|bcs| idxs.map(|i| bcs[i])),
                    &details,
                )
            })
            .collect()
    }

    #[cfg(not(feature = "bvh"))]
    pub fn tricentroid(triangles: &[Tri]) -> Vec3 {
        let (numer, denom) = triangles
            .par_iter()
            .fold(
                || (Vec3::zero(), 0.),
                |(numer, denom), tri| {
                    let area2 = tri.oarea2();
                    (numer + tri.centroid() * area2, denom + area2)
                },
            )
            .reduce(|| (Vec3::zero(), 0.), |a, b| (a.0 + b.0, a.1 + b.1));
        numer / denom
    }

    #[inline]
    pub fn create(
        id: u32,
        #[cfg(not(feature = "bvh"))] tris: Arc<[Tri]>,
        #[cfg(feature = "bvh")] tris: Arc<BVH<Tri>>,
        meshref: MeshReference,
    ) -> Self {
        let owtrans = meshref.owtrans;
        let wotrans = meshref.owtrans.inversed();
        let owtrans_dual = wotrans.transposed();

        // Worldspace first normal
        let wnorm0 = owtrans_dual.transform_vec3(tris[0].onorm).normalized();
        let mut flat = true;

        // Worldspace vertices
        let mut wverts = Vec::with_capacity(tris.len() * 3);

        // Worldspace area-accumulating triangles
        let mut warea = Vec::with_capacity(tris.len());
        let mut awarea = 0.;

        // Worldspace area-accumulating centroid
        let mut awcen = Vec3::zero();

        for tri in tris.iter() {
            let wv = tri.oposs().map(|v| owtrans.transform_point3(v));
            let wperp = (wv[1] - wv[0]).cross(wv[2] - wv[0]);
            let w2area = wperp.mag();

            awarea += w2area / 2.;
            warea.push(awarea);
            awcen += (wv[0] + wv[1] + wv[2]) * (w2area / 6.);
            wverts.extend_from_slice(&wv);

            if w2area > 0. && (wperp / w2area).dot(wnorm0) <= 0.9998 {
                flat = false;
            }
        }

        // Worldspace centroid & extent
        let wcen = awcen / awarea;
        let wrad = wverts
            .into_par_iter()
            .fold(
                || f32::NEG_INFINITY,
                |arad2, wv| arad2.max((wv - wcen).mag_sq()),
            )
            .reduce(|| f32::NEG_INFINITY, f32::max)
            .sqrt();

        Self {
            id,
            properties: meshref.properties,

            wotrans,
            owtrans,
            owtrans_dual,

            wcen,
            wrad,
            warea: warea.into_boxed_slice(),
            wnorm: if flat {
                wnorm0
            } else {
                Vec3::broadcast(f32::NAN)
            },

            tris,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Tri {
    id: u32,

    o: Vec3,
    e1: Vec3,
    e2: Vec3,
    pub onorm: Vec3,
    otang: (Vec3, Vec3),

    idxs: [usize; 3],
    details: Arc<TriData>,
}

struct TriData {
    normals: Option<Vec<Vec3>>,
    colors: Option<Vec<Vec3>>,
    bcs: Option<Vec<[f32; 2]>>,
}

impl Primitive for Tri {
    #[inline]
    fn id(&mut self, id: u32) {
        self.id = id;
    }

    #[inline]
    fn bounds(&self) -> (Vec3, Vec3) {
        self.oposs().iter().fold(
            const {
                (
                    Vec3::broadcast(f32::INFINITY),
                    Vec3::broadcast(f32::NEG_INFINITY),
                )
            },
            |a, &x| {
                (
                    Vec3::min_by_component(a.0, x),
                    Vec3::max_by_component(a.1, x),
                )
            },
        )
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        self.o + (self.e1 + self.e2) / 3.
    }

    fn obstruct(&self, ray: &mut ray::LightRay, _: u16) {
        let ray_cross_e2 = ray.dir.cross(self.e2);
        let det = self.e1.dot(ray_cross_e2);
        if det == 0. {
            // 285
            return; // This ray is parallel to this triangle.
        }
        let inv_det = det.recip();

        let s = ray.pos - self.o;
        let b = inv_det * s.dot(ray_cross_e2);
        if !(b >= 0. && b <= 1.) {
            return;
        }

        let s_cross_e1 = s.cross(self.e1);
        let c = inv_det * ray.dir.dot(s_cross_e1);
        if !(c >= 0. && (b + c) <= 1.) {
            return;
        }

        let t = inv_det * self.e2.dot(s_cross_e1);
        if !(t > 0. && ray.mask(t)) {
            return;
        }

        // Slow Path: pre-cutout
        ray.hits.push(ray::Hit {
            t,
            bc: (b, c),
            prim: u32::MAX,
            tri: self.id,
        })
    }

    fn intersect(&self, ray: &mut ray::Rayx4, _: u16) {
        let o = wider::cast_d(Vec3x4::splat(self.o));
        let e1 = wider::cast_d(Vec3x4::splat(self.e1));
        let e2 = wider::cast_d(Vec3x4::splat(self.e2));
        let rwpos = wider::cast_d(ray.pos);
        let rwdir = wider::cast_d(ray.dir);

        let ray_cross_e2 = rwdir.cross(e2);
        let det = e1.dot(ray_cross_e2);
        let mut m = det.cmp_le(-f64::EPSILON) | det.cmp_ge(f64::EPSILON);
        if m.none() {
            return; // This ray is parallel to this triangle.
        }
        let inv_det = f64x4::ONE / det;

        let s = rwpos - o;
        let b = inv_det * s.dot(ray_cross_e2);
        m &= b.cmp_ge(f64x4::ZERO) & b.cmp_le(f64x4::ONE);
        if m.none() {
            return;
        }

        let s_cross_e1 = s.cross(e1);
        let c = inv_det * rwdir.dot(s_cross_e1);
        m &= c.cmp_ge(f64x4::ZERO) & (b + c).cmp_le(f64x4::ONE);
        if m.none() {
            return;
        }

        let t = wider::cast_f32(inv_det * e2.dot(s_cross_e1));
        let m = wider::cast_m32(m) & t.cmp_ge(f32x4::ZERO) & ray.mask(t);
        if m.none() {
            return;
        }

        // Slow Path: pre-cutout
        ray.hits.push(ray::Hitx4 {
            t: f32x4::blend(m, t, wider::f32x4_NAN),
            bc: (wider::cast_f32(b), wider::cast_f32(c)),
            prim: u32x4::MAX,
            tri: u32x4::splat(self.id),
        })
    }

    fn context(&self, dir: Vec3, hit: &ray::Hit) -> HitContext<'static> {
        let bc = hit.bc;
        HitContext {
            wpos: Vec3::broadcast(f32::NAN),
            wdir: dir,
            wnorm: self.onorm,
            opos: self.opos(bc),
            uv: self
                .uvs()
                .map_or(bc, |uvs| trilerp(bc, uvs.map(Vec2::from)).into()),
            norm: self
                .norms()
                .map_or(self.onorm, |normals| trilerp(bc, normals).normalized()),
            wtang: self.otang,
            color: self
                .colors()
                .map_or(Vec3::broadcast(f32::NAN), |colors| trilerp(bc, colors)),
            properties: Properties::default(),
        }
    }
}

impl Tri {
    #[inline]
    fn new(
        id: u32,
        o0: Vec3,
        o1: Vec3,
        o2: Vec3,
        idxs: [usize; 3],
        bcs: Option<[[f32; 2]; 3]>,
        details: &Arc<TriData>,
    ) -> Self {
        let e1 = o1 - o0;
        let e2 = o2 - o0;
        let onorm = Vec3::cross(&e1, e2).normalized();
        let otang = 'otang: {
            if let Some([st0, st1, st2]) = bcs {
                let (du1, dv1) = (st1[0] - st0[0], st1[1] - st0[1]);
                let (du2, dv2) = (st2[0] - st0[0], st2[1] - st0[1]);
                let det = du1 * dv2 - dv1 * du2;
                if det.abs() > 1e-12 {
                    break 'otang ((e1 * dv2 - e2 * dv1) / det, (e2 * du1 - e1 * du2) / det);
                }
            }
            let a = if onorm.x.abs() < 0.9 {
                Vec3::unit_x()
            } else {
                Vec3::unit_y()
            };
            let dpdu = a.cross(onorm).normalized();
            (dpdu, onorm.cross(dpdu))
        };
        Self {
            id,
            o: o0,
            e1,
            e2,
            onorm,
            otang,
            idxs,
            details: details.clone(),
        }
    }

    #[inline]
    fn oposs(&self) -> [Vec3; 3] {
        [self.o, self.o + self.e1, self.o + self.e2]
    }

    #[inline]
    pub(super) fn opos(&self, bc: (f32, f32)) -> Vec3 {
        self.o + bc.0 * self.e1 + bc.1 * self.e2
    }

    #[inline]
    fn norms(&self) -> Option<[Vec3; 3]> {
        self.details
            .normals
            .as_ref()
            .map(|normals| self.idxs.map(|idx| normals[idx]))
    }

    #[inline]
    fn uvs(&self) -> Option<[[f32; 2]; 3]> {
        self.details
            .bcs
            .as_ref()
            .map(|uvs| self.idxs.map(|idx| uvs[idx]))
    }

    #[inline]
    fn colors(&self) -> Option<[Vec3; 3]> {
        self.details
            .colors
            .as_ref()
            .map(|colors| self.idxs.map(|idx| colors[idx]))
    }

    #[cfg(not(feature = "bvh"))]
    #[inline]
    fn oarea2(&self) -> f32 {
        Vec3::cross(&self.e1, self.e2).mag()
    }
}

/// Arguments:
/// - bc: last two barycentric weights
#[inline]
fn trilerp<T, U>((b, c): (U, U), values: [T; 3]) -> T
where
    T: Copy + core::ops::Sub<Output = T> + core::ops::Add<Output = T>,
    U: core::ops::Mul<T, Output = T>,
{
    values[0] + b * (values[1] - values[0]) + c * (values[2] - values[0])
}

use rayon::iter::{IndexedParallelIterator, ParallelDrainRange, ParallelIterator};
use std::sync::Arc;
use ultraviolet::{Mat4, Rotor3, Rotor3x4, Vec2, Vec3, Vec3x4, Vec4x4};
use wide::f32x4;

#[cfg(feature = "bvh")]
use super::bvh::BVH;
use super::{Cutout, HitContext, Light, Material, Primitive, object, ray};
use crate::utils::{self, samplers, texture};

pub(crate) const MEDIUM_IOR: f32 = 1.0;

pub(crate) struct World {
    pub directionallights: Vec<object::DirectionalLight>,
    pub environmentlight: Option<object::EnvironmentLight>,
    pub pointlights: Vec<object::PointLight>,
    pub spotlights: Vec<object::SpotLight>,

    meshtris: Vec<(u64, Box<[object::Tri]>)>,
    meshinstances: Vec<object::MeshReference>,
    meshlightidxs: Vec<usize>,
    meshlights: Vec<(u64, Option<object::MeshLight>)>,
    #[cfg(not(feature = "bvh"))]
    meshes: Vec<object::Mesh>,
    #[cfg(feature = "bvh")]
    meshbvh: Option<BVH<object::Mesh>>,

    spherelightidxs: Vec<usize>,
    spheres: Vec<object::Sphere>,
    #[cfg(feature = "bvh")]
    spherebvh: Option<BVH<object::Sphere>>,

    pub environmentuniform: bool,
    pub environmentcolor: Vec3,
    pub environmenttex: i32,
    pub environmentscale: f32,
    pub environmentrotation: f32,
}

impl World {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            directionallights: Vec::new(),
            environmentlight: None,
            pointlights: Vec::new(),
            spotlights: Vec::new(),

            meshtris: Vec::new(),
            meshinstances: Vec::new(),
            meshlightidxs: Vec::new(),
            meshlights: Vec::new(),
            #[cfg(not(feature = "bvh"))]
            meshes: Vec::new(),
            #[cfg(feature = "bvh")]
            meshbvh: None,

            spherelightidxs: Vec::new(),
            spheres: Vec::new(),
            #[cfg(feature = "bvh")]
            spherebvh: None,

            environmentuniform: false,
            environmentcolor: Vec3::broadcast(0.),
            environmenttex: -1,
            environmentscale: 1.,
            environmentrotation: 0.,
        }
    }

    pub fn sphere_create(&mut self, owtrans: Mat4, cutout: Cutout, material: Arc<Material>) {
        self.spheres.push(object::Sphere::create(
            self.spheres.len() as _,
            owtrans,
            cutout,
            material,
        ));
    }

    pub fn mesh_create(
        &mut self,
        hash: u64,
        owtrans: Mat4,
        cutout: Cutout,
        material: Arc<Material>,
        triangles: Box<[object::Tri]>,
    ) {
        self.meshinstances.push(object::MeshReference {
            owtrans,
            cutout,
            material,
            triref: self.meshtris.len(),
        });
        self.meshtris.push((hash, triangles));
    }

    pub fn mesh_instance(
        &mut self,
        hash: u64,
        owtrans: Mat4,
        cutout: &Cutout,
        material: Arc<Material>,
    ) -> bool {
        let Some(triref) = self.meshtris.iter().position(|mt| mt.0 == hash) else {
            return false;
        };
        self.meshinstances.push(object::MeshReference {
            owtrans,
            cutout: cutout.clone(),
            material,
            triref,
        });
        true
    }

    /// Build acceleration structures, emissive lights
    pub fn finish(&mut self, bvh_midpoint: bool) {
        self.environmentlight = if self.environmenttex >= 0 {
            texture::with_texture(self.environmenttex, |envtex| {
                envtex.map(|envtex| {
                    if self.environmentuniform {
                        object::EnvironmentLight::new_uniform(
                            envtex.into(),
                            self.environmentscale,
                            self.environmentrotation,
                        )
                    } else {
                        object::EnvironmentLight::new_importance(
                            envtex.into(),
                            self.environmentscale,
                            self.environmentrotation,
                        )
                    }
                })
            })
        } else if self.environmentcolor != Vec3::zero() {
            Some(object::EnvironmentLight::new_color(self.environmentcolor))
        } else {
            None
        };
        for meshref in &self.meshinstances {
            let (hash, triangles) = &self.meshtris[meshref.triref];
            match self.meshlights.iter().position(|(h, _)| h == hash) {
                Some(instance) if let Some(instance) = self.meshlights[instance].1.as_ref() => {
                    self.meshlights.push((
                        *hash,
                        object::MeshLight::from_emissive(instance.otris.clone(), &meshref),
                    ));
                }
                _ => self.meshlights.push((
                    *hash,
                    object::MeshLight::from_emissive(triangles.clone().into(), &meshref),
                )),
            };
        }

        #[cfg(not(feature = "bvh"))]
        let tris: Vec<Arc<[_]>> = self.meshtris.drain(..).map(|(_, m)| Arc::from(m)).collect();
        #[cfg(feature = "bvh")]
        let bvhs: Vec<_> = self
            .meshtris
            .par_drain(..)
            .enumerate()
            .map(|(id, (_, m))| Arc::new(BVH::create(id as _, m, bvh_midpoint)))
            .collect();
        let meshes = self
            .meshinstances
            .par_drain(..)
            .enumerate()
            .map(|(id, meshref)| {
                let triref = meshref.triref;
                object::Mesh::create(
                    id as _,
                    meshref,
                    #[cfg(not(feature = "bvh"))]
                    tris[triref].clone(),
                    #[cfg(feature = "bvh")]
                    bvhs[triref].clone(),
                )
            })
            .collect();
        #[cfg(not(feature = "bvh"))]
        {
            self.meshes = meshes;
            self.spherelightidxs = self
                .spheres
                .iter()
                .enumerate()
                .filter_map(|(i, l)| if l.islight() { Some(i) } else { None })
                .collect();
        }
        #[cfg(feature = "bvh")]
        {
            self.meshbvh = Some(BVH::create(u32::MAX, meshes, bvh_midpoint));
            self.spherebvh = Some(BVH::create(
                u32::MAX,
                core::mem::take(&mut self.spheres).into_boxed_slice(),
                bvh_midpoint,
            ));
            let mut old: Vec<_> = core::mem::take(&mut self.meshlights);
            self.meshlights = self
                .meshbvh
                .as_ref()
                .unwrap()
                .primitives
                .iter()
                .map(|m| core::mem::take(&mut old[m.oid as usize]))
                .collect();
            self.spherelightidxs = self
                .spherebvh
                .as_ref()
                .unwrap()
                .primitives
                .iter()
                .enumerate()
                .filter_map(|(i, l)| if l.islight() { Some(i) } else { None })
                .collect();
        }
        self.meshlightidxs = self
            .meshlights
            .iter()
            .enumerate()
            .filter_map(|(i, (_, l))| if l.is_some() { Some(i) } else { None })
            .collect();
    }

    #[inline]
    fn spherelights(&self) -> impl IntoIterator<Item = &object::Sphere> {
        #[cfg(not(feature = "bvh"))]
        let spheres = &self.spheres;
        #[cfg(feature = "bvh")]
        let spheres = &self.spherebvh.as_ref().unwrap().primitives;
        self.spherelightidxs.iter().map(move |&li| &spheres[li])
    }

    #[inline]
    fn meshlights(&self) -> impl IntoIterator<Item = &object::MeshLight> {
        self.meshlightidxs.iter().map(move |&li| {
            self.meshlights[li]
                .1
                .as_ref()
                .expect("World::meshlights called before finish")
        })
    }

    pub(super) fn sample_environment(&self, dir: Vec3) -> Vec3 {
        if dir.x.is_nan() {
            return Vec3::zero();
        }
        if self.environmenttex < 0 {
            return self.environmentcolor;
        }
        let (u, v) =
            object::Sphere::bc(dir.rotated_by(Rotor3::from_rotation_xz(self.environmentrotation)));
        let tex = texture::lookup_lat_long(self.environmenttex, u, v);
        tex.xyz() * tex.w * self.environmentscale
    }

    pub(super) fn sample_environmentx4(&self, dir: Vec3x4) -> Vec3x4 {
        if dir.x.is_nan().all() {
            return Vec3x4::zero();
        }
        if self.environmenttex < 0 {
            return Vec3x4::splat(self.environmentcolor);
        }
        let (u, v) = object::Sphere::bcx4(dir.rotated_by(Rotor3x4::from_rotation_xz(
            f32x4::splat(self.environmentrotation),
        )));
        let (u, v) = (u.as_array_ref(), v.as_array_ref());
        let tex = Vec4x4::from(core::array::from_fn(|i| {
            texture::lookup_lat_long(self.environmenttex, u[i], v[i])
        }));
        Vec3x4::blend(
            dir.x.is_nan(),
            Vec3x4::zero(),
            tex.xyz() * tex.w * f32x4::splat(self.environmentscale),
        )
    }
}

impl World {
    #[inline]
    pub(super) fn num_lights(&self, samples: usize) -> usize {
        self.pointlights.len()
            + self.directionallights.len()
            + self.spotlights.len()
            + (self.spherelightidxs.len()
                + self.meshlightidxs.len()
                + if self.environmentlight.is_some() {
                    1
                } else {
                    0
                })
                * samples
    }

    pub(super) fn shadowrays(&self, point: Vec3) -> impl Iterator<Item = ray::LightRay> {
        const NANUV: Vec2 = Vec2::broadcast(f32::NAN);
        core::iter::chain(
            core::iter::chain(
                self.pointlights
                    .iter()
                    .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                core::iter::chain(
                    self.meshlights()
                        .into_iter()
                        .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                    self.spherelights()
                        .into_iter()
                        .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                ),
            ),
            core::iter::chain(
                self.directionallights
                    .iter()
                    .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                self.spotlights
                    .iter()
                    .map(move |l| l.rayto(point, u16::MAX, NANUV)),
            ),
        )
    }

    // cookism
    pub(super) fn lightrays(
        &self,
        point: &Vec3,
        depth: u16,
        uv: &samplers::AnySampler,
        samples: u16,
    ) -> Vec<(ray::LightRay, f32)> {
        let mut out = Vec::with_capacity(self.num_lights(samples as _));
        let samplesinv = (samples as f32).recip();
        let n = utils::factor(samples);
        let m = samples / n;
        if let Some(l) = &self.environmentlight {
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, depth, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        for l in self.pointlights.iter() {
            out.push((
                l.rayto(*point, depth, uv.next2()),
                l.cos_angular_radius(*point),
            ));
        }
        for l in self.spotlights.iter() {
            out.push((
                l.rayto(*point, depth, uv.next2()),
                l.cos_angular_radius(*point),
            ));
        }
        for l in self.directionallights.iter() {
            out.push((
                l.rayto(*point, depth, uv.next2()),
                l.cos_angular_radius(*point),
            ));
        }
        for l in self.meshlights() {
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, depth, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        for l in self.spherelights() {
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, depth, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        out
    }

    pub(super) fn brightray(&self, point: &Vec3, depth: u16, idx: f32, uv: Vec2) -> ray::LightRay {
        let n = self.num_lights(1);
        if n == 0 {
            return ray::LightRay::empty();
        }

        let idx = ((idx * n as f32).floor() as usize).min(n - 1);
        let mut i = 0;
        for l in self.pointlights.iter() {
            if idx == i {
                return l.rayto(*point, depth, uv) / n as f32;
            }
            i += 1;
        }
        for l in self.spotlights.iter() {
            if idx == i {
                return l.rayto(*point, depth, uv) / n as f32;
            }
            i += 1;
        }
        for l in self.directionallights.iter() {
            if idx == i {
                return l.rayto(*point, depth, uv) / n as f32;
            }
            i += 1;
        }
        for l in self.meshlights() {
            if idx == i {
                return l.rayto(*point, depth, uv) / n as f32;
            }
            i += 1;
        }
        for l in self.spherelights() {
            if idx == i {
                return l.rayto(*point, depth, uv) / n as f32;
            }
            i += 1;
        }
        if let Some(l) = &self.environmentlight {
            if idx == i {
                return l.rayto(*point, depth, uv) / n as f32;
            }
        }
        unreachable!()
    }

    pub(super) fn light_densityinv(
        &self,
        prim: u32,
        tri: u32,
        rpos: Vec3,
        rdir: Vec3,
        pos: Vec3,
        norm: Vec3,
    ) -> f32 {
        if tri == u32::MAX {
            #[cfg(not(feature = "bvh"))]
            return self.spheres[prim as usize].densityinv(rpos, rdir, pos, norm);
            #[cfg(feature = "bvh")]
            self.spherebvh
                .as_ref()
                .expect("World::light_densityinv called before World::finish")
                .light_densityinv(prim, rpos, rdir, pos, norm)
        } else {
            self.meshlights[prim as usize]
                .1
                .as_ref()
                .map_or(f32::NAN, |l| l.densityinv(rpos, rdir, pos, norm))
        }
    }
}

impl World {
    #[cfg(not(feature = "bvh"))]
    pub(super) fn intersect(&self, ray: &mut ray::Rayx4, depth: u16) {
        for s in &self.spheres {
            s.intersect(ray, depth);
        }
        for m in &self.meshes {
            m.intersect(ray, depth);
        }
    }
    #[cfg(feature = "bvh")]
    pub(super) fn intersect(&self, ray: &mut ray::Rayx4, depth: u16) {
        self.spherebvh
            .as_ref()
            .expect("World::intersect called before World::finish")
            .intersect(ray, depth);
        self.meshbvh
            .as_ref()
            .expect("World::intersect called before World::finish")
            .intersect(ray, depth);
    }

    #[cfg(not(feature = "bvh"))]
    pub(super) fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        for s in &self.spheres {
            s.obstruct(ray, depth);
            if ray.occluded() {
                return;
            }
        }
        for m in &self.meshes {
            m.obstruct(ray, depth);
            if ray.occluded() {
                return;
            }
        }
    }
    #[cfg(feature = "bvh")]
    pub(super) fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        self.spherebvh
            .as_ref()
            .expect("World::obstruct called before World::finish")
            .obstruct(ray, depth);
        if ray.occluded() {
            return;
        }
        self.meshbvh
            .as_ref()
            .expect("World::obstruct called before World::finish")
            .obstruct(ray, depth);
    }

    #[cfg(not(feature = "bvh"))]
    pub(super) fn context(&self, dir: Vec3, hit: &ray::Hit) -> HitContext {
        let prim = hit.prim as usize;
        if hit.tri == u32::MAX {
            self.spheres[prim].context(dir, hit)
        } else {
            let mut hit = *hit;
            hit.prim = hit.tri;
            hit.tri = u32::MAX;
            self.meshes[prim].context(dir, &hit)
        }
    }
    #[cfg(feature = "bvh")]
    pub(super) fn context(&self, dir: Vec3, hit: &ray::Hit) -> HitContext {
        if hit.tri == u32::MAX {
            self.spherebvh
                .as_ref()
                .expect("World::context called before World::finish")
                .context(dir, hit)
        } else {
            self.meshbvh
                .as_ref()
                .expect("World::context called before World::finish")
                .context(dir, hit)
        }
    }
}

impl Default for World {
    fn default() -> Self {
        Self::empty()
    }
}

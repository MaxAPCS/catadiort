#[cfg(feature = "bvh")]
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::sync::Arc;
use ultraviolet::{Mat4, Rotor3, Rotor3x4, Vec2, Vec3, Vec3x4, Vec4, Vec4x4};
use wide::f32x4;

#[cfg(feature = "bvh")]
use super::bvh::BVH;
use super::{Light, Material, Primitive, object, ray};
use crate::api::RtCutoutFn;
use crate::utils::{self, samplers, texture};

pub(crate) const MEDIUM_IOR: f32 = 1.0;

pub(crate) struct World {
    pub directionallights: Vec<object::DirectionalLight>,
    pub environmentlight: Option<object::EnvironmentLight>,
    meshlights: Vec<(u64, Option<object::MeshLight>)>,
    pub pointlights: Vec<object::PointLight>,
    spherelights: Vec<usize>,
    pub spotlights: Vec<object::SpotLight>,

    #[cfg(not(feature = "bvh"))]
    meshes: Box<[object::Mesh]>,
    #[cfg(feature = "bvh")]
    meshbvh: Option<BVH<object::Mesh>>,

    meshtris: Vec<(u64, Box<[object::Tri]>)>,
    meshinstances: Vec<object::MeshReference>,

    pub spheres: Vec<object::Sphere>,
    #[cfg(feature = "bvh")]
    spherebvh: Option<BVH<object::Sphere>>,

    pub ambientcolor: Vec3,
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
            meshlights: Vec::new(),
            pointlights: Vec::new(),
            spherelights: Vec::new(),
            spotlights: Vec::new(),

            #[cfg(not(feature = "bvh"))]
            meshes: Vec::new(),
            #[cfg(feature = "bvh")]
            meshbvh: None,

            meshtris: Vec::new(),
            meshinstances: Vec::new(),

            spheres: Vec::new(),
            #[cfg(feature = "bvh")]
            spherebvh: None,

            ambientcolor: Vec3::broadcast(0.),
            environmentuniform: false,
            environmentcolor: Vec3::broadcast(0.),
            environmenttex: -1,
            environmentscale: 1.,
            environmentrotation: 0.,
        }
    }

    pub fn sphere_create(
        &mut self,
        owtrans: Mat4,
        cutout: RtCutoutFn,
        cutoutparams: Option<Arc<[u8]>>,
        material: Arc<Material>,
    ) {
        self.spheres.push(object::Sphere::create(
            owtrans,
            cutout,
            cutoutparams,
            material,
        ));
    }

    pub fn mesh_create(
        &mut self,
        hash: u64,
        owtrans: Mat4,
        cutout: RtCutoutFn,
        cutoutparams: Option<Arc<[u8]>>,
        material: Arc<Material>,
        triangles: Box<[object::Tri]>,
    ) {
        self.meshinstances.push(object::MeshReference {
            owtrans,
            cutout,
            cutoutparams,
            material,
            triref: self.meshtris.len(),
        });
        self.meshtris.push((hash, triangles));
    }

    pub fn mesh_instance(
        &mut self,
        hash: u64,
        owtrans: Mat4,
        cutout: RtCutoutFn,
        cutoutparams: Option<Arc<[u8]>>,
        material: Arc<Material>,
    ) -> bool {
        let Some(triref) = self.meshtris.iter().position(|mt| mt.0 == hash) else {
            return false;
        };
        self.meshinstances.push(object::MeshReference {
            owtrans,
            cutout,
            cutoutparams,
            material,
            triref,
        });
        true
    }

    /// Build acceleration structures, emissive lights
    pub fn finish(&mut self) {
        self.environmentlight = if self.environmenttex >= 0 {
            texture::with_texture(self.environmenttex, |envtex| {
                envtex.map(|envtex| {
                    if self.environmentuniform {
                        object::EnvironmentLight::new_uniform(envtex.into())
                    } else {
                        object::EnvironmentLight::new_importance(
                            envtex.into(),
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
            match self.meshlights.iter().position(|ml| ml.0 == *hash) {
                Some(instance) if let Some(instance) = self.meshlights[instance].1.as_ref() => {
                    self.meshlights.push((
                        *hash,
                        object::MeshLight::from_emissive(instance.otris.clone(), &meshref),
                    ))
                }
                _ => self.meshlights.push((
                    *hash,
                    object::MeshLight::from_emissive(triangles.clone().into(), &meshref),
                )),
            };
        }
        self.meshlights = core::mem::take(&mut self.meshlights)
            .into_iter()
            .filter(|l| l.1.is_some())
            .collect();

        #[cfg(not(feature = "bvh"))]
        let tris: Vec<Arc<[_]>> = self.meshtris.drain(..).map(|(_, m)| Arc::from(m)).collect();
        #[cfg(feature = "bvh")]
        let bvhs: Vec<_> = core::mem::take(&mut self.meshtris)
            .into_par_iter()
            .map(|(_, m)| Arc::new(BVH::create(m)))
            .collect();
        let meshes = self
            .meshinstances
            .drain(..)
            .map(|meshref| {
                let triref = meshref.triref;
                object::Mesh::create(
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
        }
        #[cfg(feature = "bvh")]
        {
            self.meshbvh = Some(BVH::create(meshes));
            self.spherebvh = Some(BVH::create(
                core::mem::take(&mut self.spheres).into_boxed_slice(),
            ))
        }
        self.spherelights = self
            .spheres()
            .iter()
            .enumerate()
            .filter_map(|(i, l)| if l.islight() { Some(i) } else { None })
            .collect();
    }

    #[inline]
    fn spheres(&self) -> &[object::Sphere] {
        #[cfg(not(feature = "bvh"))]
        return self.spheres;
        #[cfg(feature = "bvh")]
        &self.spherebvh.as_ref().unwrap().primitives
    }

    pub(super) fn intersect(&self, ray: &mut ray::Rayx4, depth: u16) {
        #[cfg(not(feature = "bvh"))]
        {
            for s in &self.spheres {
                s.intersect(ray, depth);
            }
            for m in &self.meshes {
                m.intersect(ray, depth);
            }
        }
        #[cfg(feature = "bvh")]
        {
            self.spherebvh
                .as_ref()
                .expect("World::intersect called before World::finish")
                .intersect(ray, depth);
            self.meshbvh
                .as_ref()
                .expect("World::intersect called before World::finish")
                .intersect(ray, depth);
        }
    }

    pub(super) fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        #[cfg(not(feature = "bvh"))]
        {
            for s in &self.spheres {
                s.obstruct(ray, depth);
            }
            for m in &self.meshes {
                m.obstruct(ray, depth);
            }
        }
        #[cfg(feature = "bvh")]
        {
            self.spherebvh
                .as_ref()
                .expect("World::obstruct called before World::finish")
                .obstruct(ray, depth);
            self.meshbvh
                .as_ref()
                .expect("World::obstruct called before World::finish")
                .obstruct(ray, depth);
        }
    }

    // whittedism
    pub(super) fn shadowrays(&self, point: Vec3) -> impl Iterator<Item = ray::LightRay> {
        let nanuv = Vec2::broadcast(f32::NAN);
        core::iter::chain(
            core::iter::chain(
                self.pointlights.iter().map(move |l| l.rayto(point, nanuv)),
                core::iter::chain(
                    self.meshlights.iter().map(move |l| {
                        l.1.as_ref()
                            .expect("World::shadowrays called before World::finish")
                            .rayto(point, nanuv)
                    }),
                    self.spherelights
                        .iter()
                        .map(move |&li| self.spheres()[li].rayto(point, nanuv)),
                ),
            ),
            core::iter::chain(
                self.directionallights
                    .iter()
                    .map(move |l| l.rayto(point, nanuv)),
                self.spotlights.iter().map(move |l| l.rayto(point, nanuv)),
            ),
        )
    }

    // cookism
    pub(super) fn lightrays(
        &self,
        point: &Vec3,
        uv: &mut samplers::AnySampler,
        samples: u16,
    ) -> Vec<(ray::LightRay, f32)> {
        let mut out = Vec::with_capacity(
            (if self.environmentlight.is_some() {
                1
            } else {
                0
            } + self.spherelights.len()
                + self.meshlights.len())
                * samples as usize
                + self.pointlights.len()
                + self.directionallights.len()
                + self.spotlights.len(),
        );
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
                    let r = l.rayto(*point, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        for l in self.pointlights.iter() {
            out.push((l.rayto(*point, uv.next2()), l.cos_angular_radius(*point)));
        }
        for l in self.spotlights.iter() {
            out.push((l.rayto(*point, uv.next2()), l.cos_angular_radius(*point)));
        }
        for l in self.directionallights.iter() {
            out.push((l.rayto(*point, uv.next2()), l.cos_angular_radius(*point)));
        }
        for l in self.meshlights.iter() {
            let l =
                &l.1.as_ref()
                    .expect("World::lightrays called before World::finish");
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        for &li in self.spherelights.iter() {
            let l = &self.spheres()[li];
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        out
    }

    // kajiyaism
    pub(super) fn brightray(&self, point: &Vec3, idx: f32, uv: Vec2) -> ray::LightRay {
        let n = self.num_lights();
        let idx = ((idx * n as f32).floor() as usize).min(n - 1);

        let mut x = 0;
        for l in self.pointlights.iter() {
            if idx == x {
                return l.rayto(*point, uv) / n as f32;
            }
            x += 1;
        }
        for l in self.spotlights.iter() {
            if idx == x {
                return l.rayto(*point, uv) / n as f32;
            }
            x += 1;
        }
        for l in self.directionallights.iter() {
            if idx == x {
                return l.rayto(*point, uv) / n as f32;
            }
            x += 1;
        }
        for (_, l) in self.meshlights.iter() {
            if idx == x {
                let l = &l
                    .as_ref()
                    .expect("World::brightray called before World::finish");
                return l.rayto(*point, uv) / n as f32;
            }
            x += 1;
        }
        for &li in self.spherelights.iter() {
            let l = &self.spheres()[li];
            if !l.islight() {
                continue;
            }
            if idx == x {
                return l.rayto(*point, uv) / n as f32;
            }
            x += 1;
        }
        if let Some(l) = &self.environmentlight {
            if idx == x {
                return l.rayto(*point, uv) / n as f32;
            }
        }
        unreachable!()
    }

    #[inline]
    pub(super) fn num_lights(&self) -> usize {
        self.spherelights.len()
            + self.meshlights.len()
            + self.pointlights.len()
            + self.directionallights.len()
            + self.spotlights.len()
            + if self.environmentlight.is_some() {
                1
            } else {
                0
            }
    }

    pub(super) fn sample_environment(&self, dir: Vec3) -> Vec3 {
        if dir.x.is_nan() {
            return Vec3::zero();
        }
        if self.environmenttex < 0 {
            return self.environmentcolor;
        }
        let (u, v) =
            object::Sphere::uv(dir.rotated_by(Rotor3::from_rotation_xz(self.environmentrotation)));
        let tex = texture::lookup_lat_long(self.environmenttex, u, v) * self.environmentscale;
        Vec3::from_homogeneous_point(tex) + self.environmentcolor * (1. - tex.w)
    }

    pub(super) fn sample_environmentx4(&self, dir: Vec3x4) -> Vec3x4 {
        if dir.x.is_nan().all() {
            return Vec3x4::zero();
        }
        if self.environmenttex < 0 {
            return Vec3x4::splat(self.environmentcolor);
        }
        let (u, v) = object::Sphere::uvx4(
            dir.rotated_by(Rotor3x4::from_rotation_xz(self.environmentrotation.into())),
        );
        let (u, v): ([f32; 4], [f32; 4]) = (u.into(), v.into());
        let tex: [Vec4; 4] =
            core::array::from_fn(|i| texture::lookup_lat_long(self.environmenttex, u[i], v[i]));
        let tex: Vec4x4 = tex.into();
        Vec3x4::blend(
            dir.x.is_nan(),
            Vec3x4::zero(),
            Vec3x4::from_homogeneous_point(tex * f32x4::splat(self.environmentscale))
                + Vec3x4::splat(self.environmentcolor) * (f32x4::ONE - tex.w),
        )
    }
}

impl Default for World {
    fn default() -> Self {
        Self::empty()
    }
}

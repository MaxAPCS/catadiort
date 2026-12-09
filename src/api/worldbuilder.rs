use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use std::sync::Arc;
use ultraviolet::Vec3;

use super::*;
#[cfg(feature = "bvh")]
use crate::engine::bvh::BVH;
use crate::engine::{Properties, World, object};
use crate::utils::texture;

pub(super) struct WorldBuilder {
    shader: RtShaderFn,
    shaderparams: Option<Box<[u8]>>,
    cutout: RtCutoutFn,
    cutoutparams: Option<Box<[u8]>>,
    material: RtMaterial,
    properties: Option<Arc<Properties>>,

    pub directionallights: Vec<object::DirectionalLight>,
    pub pointlights: Vec<object::PointLight>,
    pub spotlights: Vec<object::SpotLight>,

    pub spheres: Vec<object::Sphere>,
    pub meshtris: Vec<(u64, Box<[object::Tri]>)>,
    pub meshinstances: Vec<object::MeshReference>,

    pub environmentcolor: Vec3,
    pub environmenttex: i32,
    pub environmentscale: f32,
    pub environmentrotation: f32,
    pub environmentportal: Option<[Vec3; 4]>,
}

impl WorldBuilder {
    pub const fn default() -> Self {
        Self {
            shader: None,
            shaderparams: None,
            cutout: None,
            cutoutparams: None,
            material: RtMaterial::default(),
            properties: None,

            spheres: Vec::new(),
            meshtris: Vec::new(),
            meshinstances: Vec::new(),
            pointlights: Vec::new(),
            directionallights: Vec::new(),
            spotlights: Vec::new(),

            environmentcolor: Vec3::broadcast(0.),
            environmenttex: -1,
            environmentscale: 1.0,
            environmentrotation: 0.0,
            environmentportal: None,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    #[inline]
    pub fn reset(&mut self) -> Self {
        core::mem::replace(
            self,
            Self {
                // rtBackground should persist
                environmentcolor: self.environmentcolor,
                // rtEnvironment should persist
                environmenttex: self.environmenttex,
                environmentscale: self.environmentscale,
                environmentrotation: self.environmentrotation,
                ..Self::default()
            },
        )
    }

    pub fn build(self, bvh_midpoint: bool, env_uniform: bool) -> World {
        let mut meshlights: Vec<(u64, Option<object::MeshLight>)> = Vec::new();
        for meshref in &self.meshinstances {
            let (hash, triangles) = &self.meshtris[meshref.triref];
            match meshlights.iter().position(|(h, _)| h == hash) {
                Some(instance) if let Some(instance) = meshlights[instance].1.as_ref() => {
                    meshlights.push((
                        *hash,
                        object::MeshLight::from_emissive(instance.otris.clone(), &meshref),
                    ));
                }
                _ => meshlights.push((
                    *hash,
                    object::MeshLight::from_emissive(triangles.clone().into(), &meshref),
                )),
            };
        }

        #[cfg(not(feature = "bvh"))]
        let tris: Vec<Arc<[_]>> = self
            .meshtris
            .into_par_iter()
            .map(|(_, m)| Arc::from(m))
            .collect();
        #[cfg(feature = "bvh")]
        let bvhs: Vec<_> = self
            .meshtris
            .into_par_iter()
            .enumerate()
            .map(|(id, (_, m))| Arc::new(BVH::create(id as _, m, bvh_midpoint)))
            .collect();

        let meshes = self
            .meshinstances
            .into_par_iter()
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
        World::new(
            self.directionallights,
            self.pointlights,
            self.spotlights,
            if self.environmenttex >= 0 {
                texture::with_texture(self.environmenttex, |envtex| {
                    envtex.map(|envtex| {
                        if env_uniform {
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
            },
            self.environmentcolor,
            self.environmenttex,
            self.environmentscale,
            self.environmentrotation,
            meshlights.into_iter().map(|(_, l)| l).collect(),
            #[cfg(not(feature = "bvh"))]
            meshes,
            #[cfg(feature = "bvh")]
            BVH::create(u32::MAX, meshes, bvh_midpoint),
            #[cfg(not(feature = "bvh"))]
            self.spheres,
            #[cfg(feature = "bvh")]
            BVH::create(u32::MAX, self.spheres.into_boxed_slice(), bvh_midpoint),
        )
    }

    pub fn set_material(&mut self, material: RtMaterial) {
        self.material = material;
        self.properties = None;
    }

    pub fn set_shader(&mut self, shader: RtShaderFn, shaderparams: Option<Box<[u8]>>) {
        self.shader = shader;
        self.shaderparams = shaderparams;
        self.properties = None;
    }

    pub fn set_cutout(&mut self, cutout: RtCutoutFn, cutoutparams: Option<Box<[u8]>>) {
        self.cutout = cutout;
        self.cutoutparams = cutoutparams;
        self.properties = None;
    }

    pub fn properties(&mut self) -> Arc<Properties> {
        if let Some(properties) = self.properties.as_ref() {
            return properties.clone();
        }
        let properties = Arc::new(Properties::new(
            self.shader.clone(),
            self.shaderparams.clone(),
            self.cutout.clone(),
            self.cutoutparams.clone(),
            self.material,
        ));
        self.properties = Some(properties.clone());
        properties
    }
}

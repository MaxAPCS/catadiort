pub(super) use super::{HitContext, ray};
pub(super) use crate::utils::srgb_lum;
pub(super) use ultraviolet::{Vec2, Vec3};

mod lightdirectional;
mod lightenvironment;
mod lightmesh;
mod lightpoint;
mod lightsphere;
mod lightspot;
mod primitivemesh;
mod primitivesphere;
mod primitivevolume;

pub(crate) use lightdirectional::*;
pub(crate) use lightenvironment::*;
pub(crate) use lightpoint::*;
pub(crate) use lightspot::*;
pub(crate) use primitivemesh::*;
pub(crate) use primitivesphere::*;
pub(crate) use primitivevolume::*;

pub(super) trait Primitive {
    fn id(&mut self, id: u32);
    fn bounds(&self) -> (Vec3, Vec3);
    fn centroid(&self) -> Vec3;

    fn obstruct(&self, ray: &mut ray::LightRay, depth: u16);
    fn intersect(&self, rays: &mut ray::Rayx4, depth: u16);
    fn context<'a>(&'a self, dir: Vec3, hit: &ray::Hit) -> HitContext<'a>;
}

pub(super) trait Light {
    fn rayto(&self, pos: Vec3, depth: u16, uv: Vec2) -> ray::LightRay;

    // cookism
    fn cos_angular_radius(&self, p: Vec3) -> f32 {
        let _ = p;
        1.
    }

    fn densityinv(&self, rpos: Vec3, rdir: Vec3, pos: Vec3, norm: Vec3) -> f32 {
        let _ = (rpos, rdir, pos, norm);
        0.
    }

    fn power(&self, scene_radius: f32) -> f32;
}

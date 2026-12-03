use ultraviolet::{Vec2, Vec3};

mod lightdirectional;
mod lightenvironment;
mod lightmesh;
mod lightpoint;
mod lightsphere;
mod lightspot;
mod primitivemesh;
mod primitivesphere;

pub(crate) use lightdirectional::*;
pub(crate) use lightenvironment::*;
pub(crate) use lightmesh::*;
pub(crate) use lightpoint::*;
pub(crate) use lightspot::*;
pub(crate) use primitivemesh::*;
pub(crate) use primitivesphere::*;

pub(super) trait Primitive {
    fn bounds(&self) -> (Vec3, Vec3);
    fn centroid(&self) -> Vec3;

    fn obstruct(&self, ray: &mut super::ray::LightRay, depth: u16);
    fn intersect(&self, rays: &mut super::ray::Rayx4, depth: u16);
}

pub(super) trait Light {
    fn rayto(&self, pos: Vec3, uv: Vec2) -> super::ray::LightRay;

    // cookism
    fn cos_angular_radius(&self, p: Vec3) -> f32 {
        let _ = p;
        1.
    }

    fn density_inv(&self, rpos: Vec3, dir: Vec3, pos: Vec3, norm: Vec3) -> f32 {
        let _ = (rpos, dir, pos, norm);
        0.
    }
}

use std::sync::Arc;
use ultraviolet::Vec3;

use crate::api::{RtCutoutFn, RtMaterial, RtShadeContext, RtShaderFn};

#[cfg(feature = "bvh")]
mod bvh;
pub(crate) mod integrators;
mod object;
mod ray;
mod screen;
mod wider;
mod world;

pub(crate) use object::*;
pub(crate) use screen::*;
pub(crate) use world::*;

pub(super) struct HitContext {
    wpos: Vec3,
    wdir: Vec3,
    wnorm: Vec3,
    opos: Vec3,
    t: f32,

    uv: (f32, f32),
    norm: Vec3,
    wtang: (Vec3, Vec3),
    color: Vec3,

    material: Arc<Material>,
}

impl HitContext {
    #[inline]
    pub fn shade(&self, depth: u16) -> (Vec3, RtMaterial) {
        self.material.shade(self, depth)
    }
}

#[derive(Clone)]
pub(crate) struct Material {
    /// Surface Shader Reference
    shader: RtShaderFn,
    shaderparams: Option<Arc<[u8]>>,

    pub prop: RtMaterial, // for api::world
}

impl Material {
    pub(crate) const fn new(
        shader: RtShaderFn,
        shaderparams: Option<Arc<[u8]>>,
        prop: RtMaterial,
    ) -> Self {
        Self {
            shader,
            shaderparams,
            prop,
        }
    }

    pub(crate) const fn default() -> Self {
        Self::new(None, None, RtMaterial::default())
    }

    #[inline]
    pub(super) fn shades(&self) -> bool {
        self.shader.is_some()
    }

    fn shade(&self, hitcontext: &HitContext, depth: u16) -> (Vec3, RtMaterial) {
        let mut matr = self.prop;
        if !hitcontext.color.x.is_nan() {
            matr.albedo = hitcontext.color;
        };
        let Some(shader) = self.shader else {
            return (hitcontext.norm, matr);
        };
        let mut ctx = RtShadeContext {
            P: hitcontext.wpos,
            Po: hitcontext.opos,
            Ng: hitcontext.wnorm,
            N: hitcontext.norm,
            dPdu: hitcontext.wtang.0,
            dPdv: hitcontext.wtang.1,
            u: hitcontext.uv.0,
            v: hitcontext.uv.1,
            I: hitcontext.wdir,
            time: hitcontext.t,
            depth: if depth == u16::MAX { -1 } else { depth as _ },
            params: self
                .shaderparams
                .as_ref()
                .map_or(core::ptr::null(), |p| p.as_ptr().cast()),
            m: matr,
        };
        unsafe { shader(&mut ctx) };
        (ctx.N, ctx.m)
    }
}

#[derive(Clone)]
pub(crate) struct Cutout {
    /// Cutout Shader Reference
    pub cutout: RtCutoutFn,
    pub cutoutparams: Option<Arc<[u8]>>,
}

impl Cutout {
    #[inline]
    pub(super) fn cuts(&self) -> bool {
        self.cutout.is_some()
    }

    /// Returns: is surface present
    pub(super) fn cutout(&self, hitcontext: &HitContext, depth: u16) -> bool {
        let Some(shader) = self.cutout else {
            return true;
        };
        let mut ctx = RtShadeContext {
            P: hitcontext.wpos,
            Po: hitcontext.opos,
            Ng: hitcontext.wnorm,
            N: hitcontext.norm,
            dPdu: hitcontext.wtang.0,
            dPdv: hitcontext.wtang.1,
            u: hitcontext.uv.0,
            v: hitcontext.uv.1,
            I: hitcontext.wdir,
            time: hitcontext.t,
            depth: if depth == u16::MAX { -1 } else { depth as _ },
            params: self
                .cutoutparams
                .as_ref()
                .map_or(core::ptr::null(), |p| p.as_ptr().cast()),
            m: hitcontext.material.prop,
        };
        unsafe { shader(&mut ctx) != 0 }
    }
}

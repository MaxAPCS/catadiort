use ultraviolet::Vec3;

use crate::api::{RtCutoutFn, RtMaterial, RtShadeContext, RtShaderFn};

#[cfg(feature = "bvh")]
pub(crate) mod bvh;
pub(crate) mod integrators;
pub(crate) mod object;
mod ray;
mod screen;
mod wider;
mod world;

pub(crate) use screen::*;
pub(crate) use world::*;

pub(super) struct HitContext<'a> {
    wpos: Vec3,
    wdir: Vec3,
    wnorm: Vec3,
    opos: Vec3,

    uv: (f32, f32),
    norm: Vec3,
    wtang: (Vec3, Vec3),
    color: Vec3,

    properties: &'a Properties,
}

impl HitContext<'_> {
    #[inline]
    pub fn shade(&self, depth: u16) -> (Vec3, RtMaterial) {
        self.properties.shade(self, depth)
    }
}

pub(crate) struct Properties {
    /// Surface Shader Reference
    shader: RtShaderFn,
    shaderparams: Option<Box<[u8]>>,

    /// Cutout Shader Reference
    cutout: RtCutoutFn,
    cutoutparams: Option<Box<[u8]>>,

    material: RtMaterial,
}

impl Properties {
    #[inline]
    pub(crate) const fn new(
        shader: RtShaderFn,
        shaderparams: Option<Box<[u8]>>,
        cutout: RtCutoutFn,
        cutoutparams: Option<Box<[u8]>>,
        material: RtMaterial,
    ) -> Self {
        Self {
            shader,
            shaderparams,
            cutout,
            cutoutparams,
            material,
        }
    }

    #[inline]
    pub(crate) const fn default() -> &'static Self {
        static DEFAULT: Properties = Properties {
            shader: None,
            shaderparams: None,
            cutout: None,
            cutoutparams: None,
            material: RtMaterial::default(),
        };
        &DEFAULT
    }

    #[inline]
    pub(super) fn shades(&self) -> bool {
        self.shader.is_some()
    }

    fn shade(&self, hitcontext: &HitContext, depth: u16) -> (Vec3, RtMaterial) {
        let mut matr = hitcontext.properties.material;
        if !hitcontext.color.x.is_nan() {
            matr.albedo = hitcontext.color;
        };
        let norm = wider::copysign(hitcontext.norm, -hitcontext.wdir);
        let Some(shader) = self.shader else {
            return (norm, matr);
        };
        let mut ctx = RtShadeContext {
            P: hitcontext.wpos,
            Po: hitcontext.opos,
            Ng: wider::copysign(hitcontext.wnorm, -hitcontext.wdir),
            N: norm,
            dPdu: hitcontext.wtang.0,
            dPdv: hitcontext.wtang.1,
            u: hitcontext.uv.0,
            v: hitcontext.uv.1,
            I: hitcontext.wdir,
            time: 0.,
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

    #[inline]
    pub(super) fn cuts(&self) -> bool {
        self.cutout.is_some()
    }

    /// Returns: is surface present
    pub(super) fn cutout(&self, hitcontext: &HitContext, depth: u16) -> bool {
        let Some(shader) = self.cutout else {
            return true;
        };
        let mut matr = hitcontext.properties.material;
        if !hitcontext.color.x.is_nan() {
            matr.albedo = hitcontext.color;
        };
        let mut ctx = RtShadeContext {
            P: hitcontext.wpos,
            Po: hitcontext.opos,
            Ng: wider::copysign(hitcontext.wnorm, -hitcontext.wdir),
            N: wider::copysign(hitcontext.norm, -hitcontext.wdir),
            dPdu: hitcontext.wtang.0,
            dPdv: hitcontext.wtang.1,
            u: hitcontext.uv.0,
            v: hitcontext.uv.1,
            I: hitcontext.wdir,
            time: 0.,
            depth: if depth == u16::MAX { -1 } else { depth as _ },
            params: self
                .cutoutparams
                .as_ref()
                .map_or(core::ptr::null(), |p| p.as_ptr().cast()),
            m: matr,
        };
        // cutout returns 0 where the surface does not exist
        unsafe { shader(&mut ctx) != 0 }
    }
}

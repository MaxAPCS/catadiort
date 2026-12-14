use ultraviolet::{Mat4, Vec3, Vec3x4};
use wide::{CmpLe, CmpLt, f32x4, u32x4};

use super::{Properties, wider};

pub(super) struct Rayx4 {
    /// Worldspace Ray Origin
    pub pos: Vec3x4,
    /// Worldspace Ray Direction
    pub dir: Vec3x4,
    /// Hit Record, flattened post-cutout
    pub hits: smallvec::SmallVec<[Hitx4; 1]>,
    /// Maximum Depth, post-cutout
    max_t: f32x4,

    /// Ray Source Density Reciprocal, or NaN for delta
    pub densityinv: f32x4,
}

impl Rayx4 {
    #[inline]
    pub const fn new(pos: Vec3x4, dir: Vec3x4, densityinv: f32x4) -> Self {
        Self {
            pos,
            dir,
            hits: smallvec::SmallVec::new_const(),
            max_t: f32x4::new([f32::INFINITY; _]),
            densityinv,
        }
    }

    #[inline]
    pub fn transformed(&self, trans: &Mat4) -> Self {
        Self {
            pos: wider::transform_pointx4(trans, &self.pos),
            dir: wider::transform_vecx4(trans, self.dir),
            hits: smallvec::SmallVec::new_const(),
            max_t: self.max_t,
            densityinv: self.densityinv,
        }
    }

    #[inline]
    /// Get post-cutout front hit mask
    pub fn mask(&self, t: f32x4) -> f32x4 {
        !t.is_nan() & t.cmp_lt(self.max_t)
    }

    #[inline]
    /// Apply post-cutout hit to front
    ///
    /// pre-cutout hits use the slow path: `.hits.push()`
    pub fn hit(&mut self, hit: Hitx4) {
        self.max_t = self.max_t.min(hit.t);
        match self.hits.last_mut() {
            Some(lhit) => lhit.apply(hit),
            None => self.hits.push(hit),
        }
    }

    #[inline]
    /// Get post-cutout front
    pub fn get(mut self) -> Option<Hitx4> {
        debug_assert!(self.hits.len() <= 1);
        self.hits.pop()
    }

    #[inline]
    pub fn peek(&self) -> Option<&Hitx4> {
        debug_assert!(self.hits.len() <= 1);
        self.hits.last()
    }
}

pub(super) struct LightRay {
    /// Worldspace Ray Origin
    pub pos: Vec3,
    /// Worldspace Ray Direction
    pub dir: Vec3,
    /// Hit Record, empty post-cutout
    pub hits: Vec<Hit>,
    /// Maximum Depth
    max_t: f32,

    /// 1 / p_jk
    pub densityinv: f32,
    /// N_j * L_jk * S_jk
    radiance: Vec3,

    pub delta: bool,
}

impl LightRay {
    #[inline]
    pub const fn new(pos: Vec3, dir: Vec3, max_t: f32, radiance: Vec3, densityinv: f32) -> Self {
        Self {
            pos,
            dir,
            max_t,
            hits: Vec::new(),
            radiance,
            densityinv,
            delta: false,
        }
    }

    #[inline]
    pub const fn new_delta(pos: Vec3, dir: Vec3, max_t: f32, radiance: Vec3) -> Self {
        Self {
            pos,
            dir,
            max_t,
            hits: Vec::new(),
            radiance,
            densityinv: 1.,
            delta: true,
        }
    }

    #[inline]
    pub const fn empty() -> Self {
        Self {
            pos: Vec3::broadcast(f32::NAN),
            dir: Vec3::broadcast(f32::NAN),
            max_t: f32::NAN,
            hits: Vec::new(),
            radiance: Vec3::broadcast(0.),
            densityinv: 0.,
            delta: true,
        }
    }

    #[inline]
    pub fn transformed(&self, trans: &Mat4) -> Self {
        Self {
            pos: trans.transform_point3(self.pos),
            dir: trans.transform_vec3(self.dir),
            max_t: self.max_t,
            hits: Vec::new(),
            radiance: self.radiance,
            densityinv: self.densityinv,
            delta: self.delta,
        }
    }

    #[inline]
    /// Get post-cutout obstruction
    pub fn occluded(&self) -> bool {
        self.radiance.x <= 0. && self.radiance.y <= 0. && self.radiance.z <= 0.
    }

    #[inline]
    /// Get hit mask (no nan check)
    pub fn mask(&self, t: f32) -> bool {
        t < self.max_t
    }

    #[inline]
    /// Apply post-cutout hit to radiance
    ///
    /// pre-cutout hits use the slow path: `.hits.push()`
    pub fn hit(&mut self, properties: &Properties) {
        #[cfg(feature = "shadow_tint")]
        {
            self.radiance *= properties.material.albedo * properties.material.transmission;
        }
        #[cfg(not(feature = "shadow_tint"))]
        {
            let _ = properties;
            self.radiance = Vec3::zero();
        }
    }

    #[inline]
    // for primitivevolume
    pub fn attenuate(&mut self, f: f32) {
        self.radiance *= f;
    }

    #[inline]
    /// Get post-cutout radiance
    pub fn get(self) -> Vec3 {
        debug_assert!(self.hits.is_empty());
        self.radiance
    }

    #[inline]
    pub fn offset(&mut self, wnorm: Vec3) {
        self.pos += wider::copysign(wnorm, self.dir) * super::integrators::RECAST_EPSILON;
        self.max_t -= 0.01; // 285
    }
}

impl core::ops::Div<f32> for LightRay {
    type Output = Self;

    fn div(mut self, rhs: f32) -> Self::Output {
        self.densityinv *= rhs;
        self
    }
}

#[derive(Clone, Copy)] // for AOV
pub(super) struct Hitx4 {
    pub t: f32x4,
    pub bc: (f32x4, f32x4),

    pub prim: u32x4,
    pub tri: u32x4,
}

impl Hitx4 {
    fn apply(&mut self, other: Self) {
        let me = (!self.t.is_nan()) & (other.t.is_nan() | self.t.cmp_le(other.t));

        self.t = f32x4::blend(me, self.t, other.t);
        self.bc.0 = f32x4::blend(me, self.bc.0, other.bc.0);
        self.bc.1 = f32x4::blend(me, self.bc.1, other.bc.1);

        let me = bytemuck::cast(me);
        self.prim = u32x4::blend(me, self.prim, other.prim);
        self.tri = u32x4::blend(me, self.tri, other.tri);
    }
}

#[derive(Clone, Copy)] // for BVH
pub(super) struct Hit {
    pub t: f32,
    pub bc: (f32, f32),

    pub prim: u32,
    pub tri: u32,
}

impl Into<[Hit; 4]> for Hitx4 {
    fn into(self) -> [Hit; 4] {
        let t = self.t.as_array_ref();
        let b = self.bc.0.as_array_ref();
        let c = self.bc.1.as_array_ref();
        let prim = self.prim.as_array_ref();
        let tri = self.tri.as_array_ref();

        core::array::from_fn(|i| Hit {
            t: t[i],
            bc: (b[i], c[i]),
            prim: prim[i],
            tri: tri[i],
        })
    }
}

impl From<[Hit; 4]> for Hitx4 {
    fn from(value: [Hit; 4]) -> Self {
        Self {
            t: core::array::from_fn(|i| value[i].t).into(),
            bc: (
                core::array::from_fn(|i| value[i].bc.0).into(),
                core::array::from_fn(|i| value[i].bc.1).into(),
            ),
            prim: core::array::from_fn(|i| value[i].prim).into(),
            tri: core::array::from_fn(|i| value[i].tri).into(),
        }
    }
}

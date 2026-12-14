use ultraviolet::{Vec3, Vec3x4};
use wide::{CmpLe, CmpLt, f32x4, u32x4};

use super::*;
use crate::api::RtMaterial;
use crate::engine::Properties;
use crate::utils::hashing::{CounterRng, mix64};
use crate::utils::simdsimplex::simplex_3d;

const MAX_DEPTH: usize = 16;

pub struct Volume {
    id: u32,
    properties: Properties,

    bounds: (Vec3, Vec3),

    /// Monochrome Absorption Coefficient
    absorption: f32,
    /// Monochrome Scattering Coefficient
    scattering: f32,

    /// FBM Octaves
    detail: u8,
    /// Fade End Edge Distance
    edgefade: f32,
}

impl Primitive for Volume {
    fn id(&mut self, id: u32) {
        self.id = id;
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        self.bounds
    }

    fn centroid(&self) -> Vec3 {
        (self.bounds.0 + self.bounds.1) / 2.
    }

    fn obstruct(&self, ray: &mut ray::LightRay, _depth: u16) {
        let (mut 近, mut 远) = (f32::NEG_INFINITY, f32::INFINITY);
        let dirinv = Vec3::one() / ray.dir;
        for axis in 0..3 {
            let tl = (self.bounds.0[axis] - ray.pos[axis]) * dirinv[axis];
            let th = (self.bounds.1[axis] - ray.pos[axis]) * dirinv[axis];
            近 = 近.max(tl.min(th));
            远 = 远.min(tl.max(th));
        }
        近 = 近.max(0.);
        if !(近 <= 远) {
            return;
        }

        let mut rng = self.rng(ray.pos, ray.dir);
        let mut t = 近;
        let transmittinginv = (self.absorption + self.scattering).recip();
        while !ray.occluded() {
            t += -(1.0 - rng.next_f32()).ln() * transmittinginv;
            if !(t <= 远 && ray.mask(t)) {
                break;
            }
            ray.attenuate(1.0 - self.density(ray.pos + ray.dir * t));
        }
    }

    fn intersect(&self, rays: &mut ray::Rayx4, _depth: u16) {
        let (mut 近, mut 远) = (f32x4::splat(f32::NEG_INFINITY), f32x4::splat(f32::INFINITY));
        let dirinv = Vec3x4::one() / rays.dir;
        for axis in 0..3 {
            let tl = (self.bounds.0[axis] - rays.pos[axis]) * dirinv[axis];
            let th = (self.bounds.1[axis] - rays.pos[axis]) * dirinv[axis];
            近 = 近.max(tl.min(th));
            远 = 远.min(tl.max(th));
        }
        近 = 近.fast_max(f32x4::ZERO);
        let m = 近.cmp_le(远);
        if m.none() {
            return;
        }

        let rpos: [_; 4] = rays.pos.into();
        let rdir: [_; 4] = rays.dir.into();
        let mut rng: [_; 4] = core::array::from_fn(|i| self.rng(rpos[i], rdir[i]));
        let mut uniform = || f32x4::from(core::array::from_fn(|i| rng[i].next_f32()));

        let transmittinginv = (self.absorption + self.scattering).recip();
        let volumeinv = Vec3x4::splat(Vec3::one() / (self.bounds.1 - self.bounds.0));

        let mut ht = f32x4::splat(f32::NAN);
        let mut hbc = (f32x4::splat(f32::NAN), f32x4::splat(f32::NAN));
        let mut htri = u32x4::splat(u32::MAX);

        let mut t = 近;
        for _ in 0..MAX_DEPTH {
            t += -(1. - uniform()).ln() * transmittinginv;
            let mut m = t.cmp_lt(远) & rays.mask(t);
            if m.none() {
                break;
            }
            let pos = rays.pos + rays.dir * t;
            m &= uniform().cmp_lt(self.densityx4(pos)) & ht.is_nan();
            if m.any() {
                let opos = (pos - Vec3x4::splat(self.bounds.0)) * volumeinv;
                ht = m.blend(t, ht);
                hbc.0 = m.blend(opos.x, hbc.0);
                hbc.1 = m.blend(opos.y, hbc.1);
                htri = u32x4::blend(
                    bytemuck::cast(m),
                    bytemuck::cast(
                        (opos.z.fast_max(f32x4::ZERO).fast_min(f32x4::ONE) * u32::MAX as f32)
                            .fast_trunc_int(),
                    ),
                    htri,
                );
                break;
            }
        }

        let ht = f32x4::from(ht);
        if ht.is_nan().all() {
            return;
        }
        rays.hit(ray::Hitx4 {
            t: ht,
            bc: (hbc.0.into(), hbc.1.into()),
            prim: self.id.into(),
            tri: htri.into(),
        });
    }

    fn context<'a>(&'a self, wdir: Vec3, hit: &ray::Hit) -> HitContext<'a> {
        let opos = Vec3::new(hit.bc.0, hit.bc.1, hit.tri as f32 / u32::MAX as f32);
        let wpos = self.bounds.0 + (self.bounds.1 - self.bounds.0) * opos;
        HitContext {
            wpos,
            wdir,
            wnorm: Vec3::broadcast(f32::NAN),
            opos,
            uv: (f32::NAN, f32::NAN),
            norm: Vec3::broadcast(f32::NAN),
            wtang: (Vec3::broadcast(f32::NAN), Vec3::broadcast(f32::NAN)),
            color: Vec3::broadcast(f32::NAN),
            properties: &self.properties,
        }
    }
}

impl Volume {
    pub fn create(
        id: u32,
        bounds: (Vec3, Vec3),
        absorption: f32,
        scattering: f32,
        detail: u8,
        edgefade: f32,
        asymmetry: f32,
    ) -> Self {
        let sigma_t = absorption + scattering;
        let albedo = if sigma_t > 0.0 {
            scattering / sigma_t
        } else {
            0.0
        };
        Self {
            id,
            bounds,
            absorption,
            scattering,
            detail,
            edgefade,
            properties: Properties::new(
                None,
                None,
                None,
                None,
                RtMaterial {
                    albedo: Vec3::broadcast(albedo),
                    specular: Vec3::broadcast(asymmetry),
                    roughness: 0.0,
                    metallic: f32::NAN, // sentinel
                    transmission: 0.0,
                    ior: 0.0,
                    emission: Vec3::zero(),
                },
            ),
        }
    }

    #[inline]
    fn rng(&self, pos: Vec3, dir: Vec3) -> CounterRng {
        let mut h = self.id as u64;
        for v in [pos.x, pos.y, pos.z, dir.x, dir.y, dir.z] {
            h = mix64(h ^ (v.to_bits() as u64));
        }
        CounterRng::new(h)
    }

    fn density(&self, pos: Vec3) -> f32 {
        let volumeinv = Vec3::one() / (self.bounds.1 - self.bounds.0);
        let edge = f32::min(
            ((pos - self.bounds.0) * volumeinv).component_min(),
            ((self.bounds.1 - pos) * volumeinv).component_min(),
        );
        if edge < 0. {
            return 0.;
        }
        let edgewgh = if self.edgefade == 0. {
            1.
        } else {
            edge.min(self.edgefade) / self.edgefade
        };

        let noise = if self.detail == 0 {
            1.
        } else {
            let scale = 2.0 * (1.0 - (-(self.detail as f32)).exp2());

            let mut h = 0.0;
            let mut ampl = 1.0;
            let mut freq = pos;

            for _ in 0..self.detail {
                h += simplex_3d(
                    freq.x.into(),
                    freq.y.into(),
                    freq.z.into(),
                    self.id.cast_signed(),
                )
                .to_array()[0]
                    * ampl;
                ampl *= 0.5;
                freq *= 2.0;
            }

            h / scale
        };

        (edgewgh * noise).clamp(0., 1.)
    }

    fn densityx4(&self, pos: Vec3x4) -> f32x4 {
        let volumeinv = Vec3x4::splat(Vec3::one() / (self.bounds.1 - self.bounds.0));
        let edge = f32x4::min(
            ((pos - Vec3x4::splat(self.bounds.0)) * volumeinv).component_min(),
            ((Vec3x4::splat(self.bounds.1) - pos) * volumeinv).component_min(),
        );
        if edge.cmp_lt(0.).all() {
            return f32x4::ZERO;
        }
        let edgewgh = if self.edgefade == 0. {
            f32x4::ONE
        } else {
            let edgefade = f32x4::splat(self.edgefade);
            edge.fast_min(edgefade) / edgefade
        };

        let noise = if self.detail == 0 {
            f32x4::ONE
        } else {
            let scale = 2.0 * (1.0 - (-(self.detail as f32)).exp2());

            let mut h = f32x4::ZERO;
            let mut ampl = 1.0;
            let mut freq = pos;

            for _ in 0..self.detail {
                h += simplex_3d(freq.x, freq.y, freq.z, self.id.cast_signed()) * ampl;
                ampl *= 0.5;
                freq *= f32x4::splat(2.0);
            }

            h / scale
        };

        (edgewgh * noise).fast_max(f32x4::ZERO).fast_min(f32x4::ONE)
    }
}

/// Henyey–Greenstein p = (1-g²)/(4π(1+g²+2g ωₒ·ωᵢ)^{3/2})
/// `wo` and `wi` both pointing **away** from the point.
#[inline]
pub fn hg_phaseinv(wo: Vec3, wi: Vec3, g: f32) -> f32 {
    let g2 = g * g;
    let denom = 1.0 + g2 + 2.0 * g * wo.dot(wi);
    (4. * core::f32::consts::PI * denom * denom.sqrt()) / (1.0 - g2)
}

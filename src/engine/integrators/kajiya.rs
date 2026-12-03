use std::sync::Mutex;

use ultraviolet::{Vec2x4, Vec3, Vec3x4};
use wide::{CmpEq, f32x4};

use super::{Integrator, RECAST_EPSILON};
use crate::engine::{ScreenBasis, World, ray, wider};
use crate::utils::{bsdf, samplers, warp};

pub struct Kajiya {
    pub lens_radius: f32,
    pub focus_distance: f32,
    pub samplestrategy: crate::options::SampleStrategy,
}

impl Integrator for Kajiya {
    #[inline]
    fn screenray(
        &self,
        basis: &ScreenBasis,
        res: (u32, u32, u32),
        i: wide::u32x4,
        j: wide::u32x4,
        _n: wide::u32x4,
        spls: [&mut samplers::AnySampler; 4],
    ) -> ray::Rayx4 {
        let film: Vec2x4 = core::array::from_fn(|i| spls[i].next2()).into();
        let x = (wider::cast_f32x4(i) + film.x) / res.0 as f32;
        let y = (wider::cast_f32x4(j) + film.y) / res.1 as f32;

        let mut raysrc = basis.eyepos;
        let mut raydir =
            (basis.tofwd + (1. - 2. * y) * basis.totop + (2. * x - 1.) * basis.torgh).normalized();

        let lens = warp::sample_concentric_diskx4(core::array::from_fn(|i| spls[i].next2()).into());
        if self.lens_radius > 0. {
            raysrc = basis.eyepos
                + (basis.totop * lens.y + basis.torgh * lens.x) * f32x4::splat(self.lens_radius);
            let lensdst = basis.eyepos + raydir * (self.focus_distance / (raydir.dot(basis.tofwd)));
            raydir = (lensdst - raysrc).normalized();
        }

        let _time: f32x4 = core::array::from_fn(|i| spls[i].next1()).into();

        ray::Rayx4::new(raysrc, raydir, wider::f32x4_NAN)
    }

    #[inline]
    fn integrate(
        &self,
        world: &World,
        wghs: Vec3x4,
        rays: ray::Rayx4,
        spls: [&Mutex<samplers::AnySampler>; 4],
        depth: u16,
    ) -> (
        [Vec3; 4],
        [smallvec::SmallVec<[(Vec3, Vec3, Vec3, f32); 2]>; 4],
    ) {
        let mut children = [const { smallvec::SmallVec::new_const() }; 4];
        let rwdir = rays.dir;
        let rdensityinv = rays.prev_density_inv;
        let envpick = (world.num_lights() as f32).recip();
        let Some(hits) = rays.get() else {
            let wmis = Self::power_heuristicx4(
                world.environmentlight.as_ref().map_or_default(|l| {
                    let rwdir: [_; 4] = rwdir.into();
                    rwdir.map(|rwdir| l.density_inv(rwdir)).into()
                }),
                rdensityinv.is_nan().blend(f32x4::ONE, rdensityinv),
            );
            return (
                (wghs * wmis * f32x4::splat(envpick) * world.sample_environmentx4(rwdir)).into(),
                children,
            );
        };

        let mut contribs = [Vec3::zero(); 4];
        let wghs: [_; 4] = wghs.into();
        let rdensityinv = rdensityinv.as_array_ref();
        let hits: [_; 4] = hits.into();
        for (i, mut hit) in hits.into_iter().enumerate() {
            let wgh = wghs[i];
            if wgh.component_max() <= 0. {
                continue;
            }
            if hit.t.is_nan() {
                let wmis = Self::power_heuristic(
                    world
                        .environmentlight
                        .as_ref()
                        .map_or_default(|l| l.density_inv(hit.wdir)),
                    if rdensityinv[i].is_nan() {
                        1.
                    } else {
                        rdensityinv[i]
                    },
                );
                contribs[i] = wgh * wmis * envpick * world.sample_environment(hit.wdir);
                continue;
            }

            // Shade
            hit.norm = wider::copysign(hit.norm, -hit.wdir);
            let (norm, matr) = hit.shade(depth);

            // Normal Convention
            // norm flip against wdir
            hit.norm = wider::copysign(norm.normalized(), -hit.wdir);
            // wnorm is against wdir? (to norm?)
            let entering = hit.wnorm.dot(hit.wdir) <= 0.;
            // wnorm flip against wdir (to norm)
            let wnormf = wider::copysign(hit.wnorm, -hit.wdir);
            // bsdf follows norm convention
            let bsdf = bsdf::Bsdf::new(&matr, hit.norm, wnormf, hit.tang.0, entering);

            // Sample RNG
            let mut spl = spls[i].lock().unwrap();
            let lightidx = spl.next1();
            let lightuv = spl.next2();
            let bsdfsample = bsdf.sample(-hit.wdir, spl.next1(), spl.next2());
            let roulette = spl.next1();
            core::mem::drop(spl);

            // Compute Emission
            if entering && matr.emits() {
                contribs[i] += wgh * matr.emission
            }

            // Sample Lights
            'light: {
                if bsdf.has_non_delta() {
                    let mut nr = world.brightray(&hit.wpos, lightidx, lightuv);
                    if nr.occluded() {
                        break 'light;
                    }
                    let bsdfthru = bsdf.eval(hit.wdir, nr.dir);
                    if bsdfthru == Vec3::zero() {
                        break 'light;
                    }
                    let bsdfdensityinv = bsdf.pdf(hit.wdir, nr.dir).recip();
                    let costheta = nr.dir.dot(norm).abs();

                    let lpos = nr.pos + nr.dir * nr.max_t;
                    nr.pos += wider::copysign(hit.wnorm, nr.dir) * RECAST_EPSILON;
                    if nr.max_t.is_finite() {
                        let ldir = lpos - nr.pos;
                        let ldst = ldir.mag();
                        nr.dir = ldir / ldst;
                        nr.max_t = ldst - RECAST_EPSILON;
                    }

                    world.obstruct(&mut nr, u16::MAX);
                    let wmis = if nr.delta {
                        1.
                    } else {
                        Self::power_heuristic(bsdfdensityinv, nr.densityinv)
                    };
                    contribs[i] += wgh * wmis * bsdfthru * costheta * nr.densityinv * nr.get()
                }
            }

            // Sample BSDF
            if let Some(bsdfsample) = bsdfsample {
                let density_inv = bsdfsample.pdf.recip();
                let mut twgh = wgh * bsdfsample.f * bsdfsample.wi.dot(norm).abs() * density_inv;

                // Russian Roulette (you won't get bored!)
                if depth < 2 || {
                    let q = twgh.component_max().min(1.);
                    twgh /= q; // mutate twgh
                    roulette < q
                } {
                    children[i].push((
                        twgh,
                        hit.wpos + wider::copysign(hit.wnorm, bsdfsample.wi) * RECAST_EPSILON,
                        bsdfsample.wi,
                        if bsdfsample.delta {
                            f32::NAN
                        } else {
                            density_inv
                        },
                    ));
                }
            }
        }
        (contribs, children)
    }
}
impl Kajiya {
    #[inline]
    fn power_heuristic(a: f32, b: f32) -> f32 {
        if a == 0. && b == 0. {
            return 0.;
        }
        a * a / (a * a + b * b)
    }
    #[inline]
    fn power_heuristicx4(a: f32x4, b: f32x4) -> f32x4 {
        (a.cmp_eq(0.) & b.cmp_eq(0.)).blend(f32x4::ZERO, a * a / (a * a + b * b))
    }
}

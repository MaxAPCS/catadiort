use ultraviolet::{Vec2x4, Vec3, Vec3x4};
use wide::{CmpEq, f32x4};

use super::{Integrator, RECAST_EPSILON};
use crate::engine::object::hg_phaseinv;
use crate::engine::{ScreenBasis, World, ray, wider};
use crate::utils::{bsdf, samplers, warp};

pub struct Kajiya {
    pub lens_radius: f32,
    pub focus_distance: f32,
    pub samplestrategy: crate::options::SampleStrategy,
    pub max_depth: u16,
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
            (basis.fwd + (1. - 2. * y) * basis.totop + (2. * x - 1.) * basis.torgh).normalized();

        let lens = core::array::from_fn(|i| spls[i].next2()).into();
        if self.lens_radius > 0. {
            let lens = warp::sample_concentric_diskx4(lens);
            raysrc = basis.eyepos
                + (basis.top * lens.y + basis.rgh * lens.x) * f32x4::splat(self.lens_radius);
            let lensdst = basis.eyepos + raydir * (self.focus_distance / (raydir.dot(basis.fwd)));
            raydir = (lensdst - raysrc).normalized();
        }

        ray::Rayx4::new(raysrc, raydir, wider::f32x4_NAN)
    }

    #[inline]
    fn integrate(
        &self,
        world: &World,
        wghs: Vec3x4,
        rays: ray::Rayx4,
        spls: [&samplers::AnySampler; 4],
        depth: u16,
    ) -> (
        [Vec3; 4],
        [smallvec::SmallVec<[(Vec3, Vec3, Vec3, f32); 2]>; 4],
    ) {
        let mut children = [const { smallvec::SmallVec::new_const() }; 4];
        let rwpos = rays.pos;
        let rwdir = rays.dir;
        let rdensityinv = rays.densityinv;
        let Some(hits) = rays.get() else {
            let wmis = if self.samplestrategy.onlybsdf() {
                f32x4::ONE
            } else {
                rdensityinv.is_nan().blend(
                    f32x4::ONE,
                    if self.samplestrategy.dobsdf() {
                        let rwdir: [_; 4] = rwdir.into();
                        let envdensityinv =
                            f32x4::from(rwdir.map(|rwdir| world.env_densityinv(rwdir)));
                        envdensityinv.is_nan().blend(
                            f32x4::ONE,
                            Self::power_heuristicx4(envdensityinv, rdensityinv),
                        )
                    } else {
                        f32x4::ZERO
                    },
                )
            };
            let contribs = wghs * wmis * world.env_colorx4(rwdir);

            debug_assert!(
                contribs.as_array().iter().all(|c| c.is_finite().all()),
                "{} -> {:?}",
                wmis,
                contribs
            );
            return (contribs.into(), children);
        };

        let mut contribs = [Vec3::zero(); 4];
        let wghs: [_; 4] = wghs.into();
        let rwpos: [_; 4] = rwpos.into();
        let rwdir: [_; 4] = rwdir.into();
        let rdensityinv = rdensityinv.as_array_ref();
        let hits: [_; 4] = hits.into();
        for (i, hit) in hits.into_iter().enumerate() {
            if hit.t.is_nan() {
                // Compute Environment
                let wmis = if self.samplestrategy.onlybsdf() || rdensityinv[i].is_nan() {
                    // A delta lobe made the current ray
                    1.
                } else if self.samplestrategy.dobsdf() {
                    let envdensityinv = world.env_densityinv(rwdir[i]);
                    if envdensityinv.is_nan() {
                        // The environment is black
                        1.
                    } else {
                        Self::power_heuristic(envdensityinv, rdensityinv[i])
                    }
                } else {
                    0.
                };
                contribs[i] = wghs[i] * wmis * world.env_color(rwdir[i]);
                continue;
            }

            // Shade
            let hitc = world.context(rwdir[i], &hit);

            if hitc.properties.material.metallic.is_nan() {
                let lightidx = spls[i].next1();
                let lightuv = spls[i].next2();
                let _hgidx = spls[i].next1();
                let hguv = spls[i].next2();
                let roulette = spls[i].next1();

                let wpos = rwpos[i] + rwdir[i] * hit.t;
                let g = hitc.properties.material.specular.x;
                let albedo = hitc.properties.material.albedo;

                if self.samplestrategy.dolight() {
                    'light: {
                        let mut nr = world.brightray(wpos, depth + 1, lightidx, lightuv);
                        if nr.occluded() {
                            break 'light;
                        }
                        let phasethru = hg_phaseinv(-hitc.wdir, nr.dir, g).recip() * albedo;
                        if phasethru == Vec3::zero() {
                            break 'light;
                        }
                        let wmis = if self.samplestrategy.onlylight() || nr.delta {
                            // The light sample is of a delta light
                            1.
                        } else {
                            let phasedensityinv = hg_phaseinv(-hitc.wdir, nr.dir, g);
                            Self::power_heuristic(phasedensityinv, nr.densityinv)
                        };

                        world.obstruct(&mut nr, u16::MAX);

                        contribs[i] += wghs[i] * wmis * phasethru * nr.densityinv * nr.get()
                    }
                }

                if depth == self.max_depth {
                    continue;
                }

                let wo = -rwdir[i];
                let wi = warp::recenter(warp::sample_hg(hguv, g), wo);
                let densityinv = hg_phaseinv(wo, wi, g);

                let mut twgh = wghs[i] * albedo;
                if twgh.component_max() > 0. {
                    // Russian Roulette (you won't get bored!)
                    if depth < 2 || {
                        let q = twgh.component_max().min(1.);
                        twgh /= q; // mutate twgh
                        roulette < q
                    } {
                        children[i].push((twgh, wpos, wi, densityinv));
                    }
                }
                continue;
            }

            let (norm, matr) = hitc.shade(depth);
            let entering = hitc.wnorm.dot(hitc.wdir) <= 0.;
            let wnorm = wider::copysign(hitc.wnorm, -hitc.wdir);

            if self.samplestrategy.dobsdf() || rdensityinv[i].is_nan() {
                // Compute Emission
                if entering && matr.emits() {
                    let lightdensityinv = world
                        .light_densityinv(hit.prim, hit.tri, rwpos[i], rwdir[i], hitc.wpos, norm);
                    let wmis = if self.samplestrategy.onlybsdf()
                        || lightdensityinv.is_nan()
                        || rdensityinv[i].is_nan()
                    {
                        // the emission belongs to no light in the list or a delta lobe made the current ray
                        1.
                    } else {
                        Self::power_heuristic(lightdensityinv, rdensityinv[i])
                    };
                    contribs[i] += wghs[i] * wmis * matr.emission
                }
            }

            if depth == self.max_depth {
                continue;
            }

            // Sample RNG
            let lightidx = spls[i].next1();
            let lightuv = spls[i].next2();
            let bsdfidx = spls[i].next1();
            let bsdfuv = spls[i].next2();
            let roulette = spls[i].next1();

            // Build BSDF
            let bsdf = bsdf::Bsdf::new(&matr, norm, wnorm, hitc.wtang.0, entering);

            if self.samplestrategy.dolight() {
                // Sample Lights
                if bsdf.has_non_delta() {
                    'light: {
                        let mut nr = world.brightray(hitc.wpos, depth + 1, lightidx, lightuv);
                        if nr.occluded() {
                            break 'light;
                        }
                        let bsdfthru = bsdf.eval(-hitc.wdir, nr.dir);
                        if bsdfthru == Vec3::zero() {
                            break 'light;
                        }
                        let wmis = if self.samplestrategy.onlylight() || nr.delta {
                            // The light sample is of a delta light
                            1.
                        } else {
                            let bsdfdensityinv = bsdf.pdf(-hitc.wdir, nr.dir).recip();
                            Self::power_heuristic(bsdfdensityinv, nr.densityinv)
                        };
                        let costheta = nr.dir.dot(norm).abs();

                        nr.offset(wnorm);
                        world.obstruct(&mut nr, u16::MAX);

                        contribs[i] +=
                            wghs[i] * wmis * bsdfthru * costheta * nr.densityinv * nr.get()
                    }
                }
            }

            // Sample BSDF
            if let Some(bsdfsample) = bsdf.sample(-hitc.wdir, bsdfidx, bsdfuv) {
                let densityinv = bsdfsample.pdf.recip();
                let mut twgh = wghs[i] * bsdfsample.f * bsdfsample.wi.dot(norm).abs() * densityinv;
                if twgh.component_max() > 0. {
                    // Russian Roulette (you won't get bored!)
                    if depth < 2 || {
                        let q = twgh.component_max().min(1.);
                        twgh /= q; // mutate twgh
                        roulette < q
                    } {
                        children[i].push((
                            twgh,
                            hitc.wpos + wider::copysign(wnorm, bsdfsample.wi) * RECAST_EPSILON,
                            bsdfsample.wi,
                            if bsdfsample.delta {
                                f32::NAN
                            } else {
                                densityinv
                            },
                        ));
                    }
                }
            }
        }

        debug_assert!(
            contribs
                .iter()
                .flat_map(|c| c.as_array())
                .all(|c| c.is_finite())
        );
        (contribs, children)
    }
}
impl Kajiya {
    #[inline]
    fn power_heuristic(a: f32, b: f32) -> f32 {
        if a.is_infinite() {
            if b.is_infinite() { 0. } else { 1. }
        } else if a == 0. && b == 0. {
            0.
        } else {
            a * a / (a * a + b * b)
        }
    }

    #[inline]
    fn power_heuristicx4(a: f32x4, b: f32x4) -> f32x4 {
        a.is_inf().blend(
            b.is_inf().blend(f32x4::ZERO, f32x4::ONE),
            (a.cmp_eq(0.) & b.cmp_eq(0.)).blend(f32x4::ZERO, a * a / (a * a + b * b)),
        )
    }
}

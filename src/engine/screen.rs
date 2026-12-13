use core::ops::Range;
use rayon::iter::{
    IntoParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator, ParallelDrainRange,
    ParallelIterator,
};
use ultraviolet::{Vec3, Vec3x4};
use wide::{f32x4, u32x4};

use super::{integrators::Integrator, ray, wider, world};
use crate::{options::aov, utils::samplers::AnySampler};

/// [(idxs, wghs, rays, spls)]
type RayBuf = Vec<([u32; 4], Vec3x4, ray::Rayx4, [u64; 4])>;

pub(crate) struct Screen<'a, I> {
    integrator: &'a I,
    samplers: Vec<AnySampler>,
    weight: f32,

    raysone: RayBuf,
    raystwo: RayBuf,
}

pub(crate) struct ScreenBasis {
    /// Camera position
    pub(super) eyepos: Vec3x4,
    /// Unit Forward direction (into screen)
    pub(super) fwd: Vec3x4,
    /// Top direction (to screen top)
    pub(super) totop: Vec3x4,
    /// Right direction (to screen right)
    pub(super) torgh: Vec3x4,
    /// Unit Top direction
    pub(super) top: Vec3x4,
    /// Unit Right direction
    pub(super) rgh: Vec3x4,
}

impl ScreenBasis {
    pub fn new_normalize(eye: Vec3, lookat: Vec3, up: Vec3, fovy: f32, ar: f32) -> Self {
        let halfheight = (fovy / 2.).tan();

        let fwd = (lookat - eye).normalized();
        let top = fwd.cross(up).cross(fwd).normalized();
        let totop = halfheight * top;
        let rgh = fwd.cross(top);
        let torgh = halfheight * ar * rgh;

        Self {
            eyepos: Vec3x4::splat(eye),
            fwd: Vec3x4::splat(fwd),
            totop: Vec3x4::splat(totop),
            torgh: Vec3x4::splat(torgh),
            top: Vec3x4::splat(top),
            rgh: Vec3x4::splat(rgh),
        }
    }
}

#[allow(private_bounds)] // integrator shouldn't be callable outside engine
impl<'a, I: Integrator> Screen<'a, I> {
    /// Arguments:
    /// - basis: worldpsace camera basis
    /// - res: (width, height, samples)
    /// - hslice: range of heights
    pub fn create(
        integrator: &'a I,
        sampler: crate::options::Sampler,
        seed: u64,
        basis: &ScreenBasis,
        res: (u32, u32, u32),
        hslice: Range<u32>,
    ) -> Self {
        debug_assert!(hslice.end <= res.1);
        debug_assert!((res.0 * hslice.len() as u32 * res.2) % 4 == 0);

        let y0 = hslice.start;
        let sppx4 = res.2.into();
        let (raysone, samplers): (_, Vec<_>) = trirangex4(res.0, hslice, res.2)
            .into_par_iter()
            .map(|[x, y, n]| {
                let mut spls = {
                    let x = x.as_array_ref();
                    let y = y.as_array_ref();
                    let n = n.as_array_ref();
                    core::array::from_fn(|i| {
                        AnySampler::pixel(x[i], y[i], n[i], res.2, seed, sampler)
                    })
                };
                (
                    (
                        (y * res.0 + x).into(),
                        Vec3x4::one(),
                        integrator.screenray(basis, res, x, y, n, spls.each_mut()),
                        (((y - y0) * res.0 + x).mul_widen(sppx4) + n.mul_widen(u32x4::ONE)).into(),
                    ),
                    spls,
                )
            })
            .unzip();

        Self {
            integrator,
            samplers: samplers.into_flattened(),
            weight: (res.2 as f32).recip(),
            raysone,
            raystwo: Vec::new(),
        }
    }

    pub fn process(&mut self, frame: &mut [Vec3], world: &world::World, max_depth: u16) {
        for depth in (0..=max_depth).step_by(2) {
            Self::_pass(
                self.integrator,
                &self.samplers,
                &mut self.raysone,
                &mut self.raystwo,
                self.weight,
                frame,
                world,
                depth,
                depth == max_depth,
            );
            if self.raystwo.is_empty() || depth == max_depth {
                break;
            }
            Self::_pass(
                self.integrator,
                &self.samplers,
                &mut self.raystwo,
                &mut self.raysone,
                self.weight,
                frame,
                world,
                depth + 1,
                depth + 1 == max_depth,
            );
            if self.raysone.is_empty() {
                break;
            }
        }
    }

    fn _pass(
        integrator: &I,
        samplers: &[AnySampler],
        src: &mut RayBuf,
        dst: &mut RayBuf,
        weight: f32,
        frame: &mut [Vec3],
        world: &world::World,
        depth: u16,
        last_pass: bool,
    ) {
        debug_assert!(!src.is_empty() && dst.is_empty());

        // Process Intersections (idempotent)
        src.par_iter_mut()
            .for_each(|(_, _, rays, _)| world.intersect(rays, depth));

        // Run Integrator
        let dst_est = src.len() * 2;
        let outputs = src
            .par_drain(..)
            .map(|(idxs, wghs, rays, spls)| {
                let (contribs, children) = integrator.integrate(
                    &world,
                    wghs,
                    rays,
                    spls.map(|i| &samplers[i as usize]),
                    depth,
                );
                let mut idxchilds: smallvec::SmallVec<[_; 2 * 4]> = smallvec::SmallVec::new_const();
                for i in 0..4 {
                    for &child in &children[i] {
                        idxchilds.push((idxs[i], spls[i], child));
                    }
                }
                ((idxs, contribs), idxchilds)
            })
            .collect_vec_list();

        // Write Colors, Collect Children
        dst.reserve(dst_est.saturating_sub(dst.len()));
        let mut childaccum = ChildAccum::new();
        for output in outputs {
            for ((idxs, contribs), children) in output {
                for i in 0..4 {
                    frame[idxs[i] as usize] += weight * contribs[i];
                }
                if last_pass {
                    continue;
                }
                for (idx, spl, (wgh, pos, dir, prev_densityinv)) in children {
                    if childaccum.push(idx, wgh, pos, dir, prev_densityinv, spl) {
                        let (idxs, wghs, poss, dirs, prev_densityinv, spls) = childaccum.pop();
                        dst.push((
                            idxs,
                            wghs.into(),
                            ray::Rayx4::new(poss.into(), dirs.into(), prev_densityinv.into()),
                            spls,
                        ));
                    }
                }
            }
        }
        if let Some((idxs, wghs, poss, dirs, prev_densityinv, spls)) = childaccum.flush() {
            dst.push((
                idxs,
                wghs.into(),
                ray::Rayx4::new(poss.into(), dirs.into(), prev_densityinv.into()),
                spls,
            ));
        }

        // Finish Pass
        #[cfg(debug_assertions)]
        println!("screen: children {}", dst.len());
    }

    pub fn aov(&mut self, frame: &mut [Vec3], world: &world::World, aov: &aov::AOV) {
        // Process Intersections (idempotent)
        self.raysone
            .par_iter_mut()
            .for_each(|(_, _, rays, _)| world.intersect(rays, 0));

        // Run AOVs
        let contribs = self
            .raysone
            .par_iter()
            .map(|(idxs, _, rays, _)| {
                let out: [Vec3; 4] = match aov {
                    aov::AOV::WDIR => {
                        (f32x4::HALF * rays.dir + Vec3x4::broadcast(f32x4::HALF)).into()
                    }
                    aov::AOV::COLOR => rays.peek().map_or_default(|hits| {
                        let hits: [_; 4] = hits.clone().into();
                        let dirs: [_; 4] = rays.dir.into();
                        core::array::from_fn(|i| {
                            if hits[i].t.is_nan() {
                                return Vec3::zero();
                            }
                            let hitcontext = world.context(dirs[i], &hits[i]);
                            let (_, matr) = hitcontext.shade(0);
                            matr.albedo
                        })
                    }),
                    aov::AOV::WNORM => rays.peek().map_or_default(|hits| {
                        let hits: [_; 4] = hits.clone().into();
                        let dirs: [_; 4] = rays.dir.into();
                        core::array::from_fn(|i| {
                            if hits[i].t.is_nan() {
                                return Vec3::zero();
                            }
                            let hitcontext = world.context(dirs[i], &hits[i]);
                            0.5 * hitcontext.wnorm + Vec3::broadcast(0.5)
                        })
                    }),
                    aov::AOV::NORM => rays.peek().map_or_default(|hits| {
                        let hits: [_; 4] = hits.clone().into();
                        let dirs: [_; 4] = rays.dir.into();
                        core::array::from_fn(|i| {
                            if hits[i].t.is_nan() {
                                return Vec3::zero();
                            }
                            let hitcontext = world.context(dirs[i], &hits[i]);
                            let (norm, _) = hitcontext.shade(0);
                            // norm flip against wdir
                            let norm = wider::copysign(norm.normalized(), -hitcontext.wdir);
                            0.5 * norm + Vec3::broadcast(0.5)
                        })
                    }),
                    aov::AOV::T => rays.peek().map_or_default(|hits| {
                        Vec3x4::broadcast(
                            wide::CmpGt::cmp_gt(hits.t, 0.).blend(hits.t.recip(), f32x4::ZERO),
                        )
                        .into()
                    }),
                    aov::AOV::UV => rays.peek().map_or_default(|hits| {
                        let hits: [_; 4] = hits.clone().into();
                        let dirs: [_; 4] = rays.dir.into();
                        core::array::from_fn(|i| {
                            if hits[i].t.is_nan() {
                                return Vec3::zero();
                            }
                            let hitcontext = world.context(dirs[i], &hits[i]);
                            Vec3::new(hitcontext.uv.0, hitcontext.uv.1, 0.)
                        })
                    }),
                    #[cfg(all(debug_assertions, feature = "bvh"))]
                    aov::AOV::COST => todo!(),
                    /*
                    pub fn aov_cost_color(cost: i32) -> [f32; 3] {
                        let v = cost as f32 / 512.0;
                        [v, v, v]
                    } */
                    _ => unimplemented!(),
                };
                (idxs, out)
            })
            .collect_vec_list();

        // Write Colors
        for contribs in contribs {
            for (idxs, out) in contribs {
                for i in 0..4 {
                    frame[idxs[i] as usize] += self.weight * out[i];
                }
            }
        }

        // Finish Pass
        #[cfg(debug_assertions)]
        println!("screen: aov {:?}", aov);
    }
}

wider::make_accum4!(ChildAccum; wgh: Vec3, pos: Vec3, dir: Vec3, prev_densityinv: f32, spl: u64);

fn trirangex4(x: u32, y: Range<u32>, n: u32) -> Vec<[u32x4; 3]> {
    debug_assert_eq!((x as u64 * y.len() as u64) % 4, 0);
    let mut out = Vec::with_capacity(((x as u64 * y.len() as u64) / 4 * n as u64) as _);

    let mut xs = [0; 4];
    let mut ys = [0; 4];
    let mut ns = [0; 4];
    let mut lane = 0;

    for yi in y {
        for xi in 0..x {
            for ni in 0..n {
                xs[lane] = xi;
                ys[lane] = yi;
                ns[lane] = ni;
                lane += 1;
                if lane == 4 {
                    out.push([u32x4::new(xs), u32x4::new(ys), u32x4::new(ns)]);
                    xs = [0u32; 4];
                    ys = [0u32; 4];
                    ns = [0u32; 4];
                    lane = 0;
                }
            }
        }
    }

    out
}

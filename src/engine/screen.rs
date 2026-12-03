use core::ops::Range;
use rayon::iter::{
    IntoParallelIterator, IntoParallelRefMutIterator, ParallelBridge, ParallelIterator,
};
use std::sync::Mutex;
use ultraviolet::{Vec3, Vec3x4};
use wide::f32x4;

use super::{integrators::Integrator, ray, wider, world};
use crate::{engine::wider::Chunku32x4, utils::samplers::AnySampler};

/// [(idxs, wghs, rays, spls)]
type RayBuf = Vec<([u32; 4], Vec3x4, ray::Rayx4, [u64; 4])>;

pub(crate) struct Screen {
    frame: Box<[Vec3]>,
    samplers: Vec<Mutex<AnySampler>>,

    raysone: RayBuf,
    raystwo: RayBuf,
}

pub(crate) struct ScreenBasis {
    /// Camera position
    pub(super) eyepos: Vec3x4,
    /// Forward direction (into screen)
    pub(super) tofwd: Vec3x4,
    /// Top direction (to screen top)
    pub(super) totop: Vec3x4,
    /// Right direction (to screen right)
    pub(super) torgh: Vec3x4,
}

impl ScreenBasis {
    pub fn new_normalize(eye: Vec3, lookat: Vec3, up: Vec3, fovy: f32, ar: f32) -> Self {
        let halfheight = (fovy / 2.).tan();

        let tofwd = (lookat - eye).normalized();
        let up = tofwd.cross(up).cross(tofwd).normalized();
        let totop = halfheight * up;
        let torgh = halfheight * ar * tofwd.cross(up);

        Self {
            eyepos: Vec3x4::splat(eye),
            tofwd: Vec3x4::splat(tofwd),
            totop: Vec3x4::splat(totop),
            torgh: Vec3x4::splat(torgh),
        }
    }
}

#[allow(private_bounds)] // integrator shouldn't be callable outside engine
impl Screen {
    /// Arguments:
    /// - frame: persistent frame
    /// - basis: worldpsace camera basis
    /// - res: (width, height, sqrt(samples))
    /// - hslice: range of heights
    pub fn create<I: Integrator>(
        integrator: &I,
        sampler: crate::options::Sampler,
        seed: u64,
        frame: Box<[Vec3]>,
        basis: &ScreenBasis,
        res: (u32, u32, u32),
        hslice: Range<u32>,
    ) -> Self {
        debug_assert!(hslice.end <= res.1);
        debug_assert!((res.0 * hslice.len() as u32 * res.2 * res.2) % 4 == 0);
        debug_assert_eq!(frame.len() as u32, res.0 * res.1);
        #[cfg(feature = "gaussian_mix")]
        let weights = wider::gaussian_weights(res.2 as _);
        #[cfg(not(feature = "gaussian_mix"))]
        let weights = Vec3x4::broadcast(f32x4::splat(((res.2 * res.2) as f32).recip()));

        let y0 = hslice.start;
        let spp = (res.2 * res.2) as _;
        let sppx4 = (res.2 * res.2).into();
        let onex4 = 1.into();
        let (raysone, samplers): (Vec<_>, Vec<_>) = Chunku32x4::from(hslice.flat_map(|y| {
            (0..res.0).flat_map(move |x| (0..res.2 * res.2).map(move |n| [x, y, n]))
        }))
        .par_bridge()
        .map(|[x, y, n]| {
            let mut spls = {
                let x = x.as_array_ref();
                let y = y.as_array_ref();
                let n = n.as_array_ref();
                core::array::from_fn(|i| AnySampler::pixel(x[i], y[i], n[i], spp, seed, sampler))
            };
            (
                (
                    (y * res.0 + x).into(),
                    #[cfg(feature = "gaussian_mix")]
                    Vec3x4::broadcast(n.as_array_ref().map(|n| weights[n as usize]).into()),
                    #[cfg(not(feature = "gaussian_mix"))]
                    weights,
                    integrator.screenray(basis, res, x, y, n, spls.each_mut()),
                    (((y - y0) * res.0 + x).mul_widen(sppx4) + n.mul_widen(onex4)).into(),
                ),
                spls.map(|spl| Mutex::new(spl)),
            )
        })
        .unzip();

        Self {
            frame,
            samplers: samplers.into_flattened(),
            raysone,
            raystwo: Vec::new(),
        }
    }

    pub fn process<I: Integrator>(&mut self, integrator: &I, world: &world::World, max_depth: u16) {
        #[cfg(any(
            feature = "aovraydir",
            feature = "aovdepth",
            feature = "aovnormal",
            feature = "aovalbedo"
        ))]
        {
            self._aov(world);
            return;
        }
        for depth in (0..=max_depth).step_by(2) {
            Self::_pass(
                integrator,
                &mut self.frame,
                &mut self.samplers,
                &mut self.raysone,
                &mut self.raystwo,
                world,
                depth,
                depth == max_depth,
            );
            if self.raystwo.is_empty() || depth == max_depth {
                break;
            }
            Self::_pass(
                integrator,
                &mut self.frame,
                &mut self.samplers,
                &mut self.raystwo,
                &mut self.raysone,
                world,
                depth + 1,
                depth + 1 == max_depth,
            );
            if self.raysone.is_empty() {
                break;
            }
        }
    }

    pub fn write(self) -> Box<[Vec3]> {
        self.frame
    }

    fn _pass<I: Integrator>(
        integrator: &I,
        frame: &mut [Vec3],
        samplers: &mut [Mutex<AnySampler>],
        src: &mut RayBuf,
        dst: &mut RayBuf,
        world: &world::World,
        depth: u16,
        last_pass: bool,
    ) {
        debug_assert!(!src.is_empty() && dst.is_empty());

        // Process Intersections
        src.par_iter_mut()
            .for_each(|(_, _, rays, _)| world.intersect(rays, depth));

        // Run Integrator
        let dst_est = src.len() * 2;
        let outputs = core::mem::take(src)
            .into_par_iter()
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
        dst.reserve(dst_est.saturating_sub(dst.len()));

        // Write Colors, Collect Children
        let mut childaccum = ChildAccum::new();
        for output in outputs {
            for ((idxs, contribs), children) in output {
                for i in 0..4 {
                    frame[idxs[i] as usize] += contribs[i];
                }
                if last_pass {
                    continue;
                }
                for (idx, spl, (wgh, pos, dir, prev_density_inv)) in children {
                    if childaccum.push(idx, wgh, pos, dir, prev_density_inv, spl) {
                        let (idxs, wghs, poss, dirs, prev_density_inv, spls) = childaccum.pop();
                        dst.push((
                            idxs,
                            wghs.into(),
                            ray::Rayx4::new(poss.into(), dirs.into(), prev_density_inv.into()),
                            spls,
                        ));
                    }
                }
            }
        }
        if let Some((idxs, wghs, poss, dirs, prev_density_inv, spls)) = childaccum.flush() {
            dst.push((
                idxs,
                wghs.into(),
                ray::Rayx4::new(poss.into(), dirs.into(), prev_density_inv.into()),
                spls,
            ));
        }

        // Finish Pass
        #[cfg(debug_assertions)]
        println!("screen: pass count dst {}", dst.len() * 4);
    }

    #[allow(unused_variables, unused_mut)]
    fn _aov(&mut self, world: &world::World) {
        self.raysone
            .par_iter_mut()
            .for_each(|(_, _, rays, _)| world.intersect(rays, 0));
        self.raysone.iter_mut().for_each(|(idxs, _, rays, _)| {
            let mut out = [Vec3::zero(); 4];
            #[cfg(feature = "aovraydir")]
            {
                out = (f32x4::HALF * rays.dir + Vec3x4::broadcast(f32x4::HALF)).into();
            }
            #[cfg(feature = "aovdepth")]
            {
                if let Some(hits) = rays.get() {
                    out = Vec3x4::broadcast(hits.t.cmp_gt(0.).blend(hits.t.recip(), f32x4::ZERO))
                        .into();
                }
            }
            #[cfg(feature = "aovnormal")]
            {
                if let Some(hits) = rays.get() {
                    out = (f32x4::HALF * hits.norm + Vec3x4::broadcast(f32x4::HALF)).into();
                }
            }
            #[cfg(feature = "aovalbedo")]
            {
                if let Some(hits) = rays.get() {
                    let color: [Vec3; 4] = hits.color.into();
                    let t = hits.t.as_array_ref();
                    for i in 0..4 {
                        if color[i].x.is_nan() && !t[i].is_nan() {
                            out[i] = hits.material[i].as_deref().map_or(
                                const { crate::api::RtMaterial::default_material().albedo },
                                |m| m.prop.albedo,
                            );
                        } else {
                            out[i] = color[i];
                        }
                    }
                }
            }
            for i in 0..4 {
                self.frame[idxs[i] as usize] = out[i];
            }
        });
        self.raysone.clear();
    }
}

wider::make_accum4!(ChildAccum; wgh: Vec3, pos: Vec3, dir: Vec3, prev_density_inv: f32, spl: u64);

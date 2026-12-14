use ultraviolet::{Rotor3, Rotor3x4, Vec2, Vec3, Vec3x4, Vec4x4};
use wide::f32x4;

#[cfg(feature = "bvh")]
use super::bvh::BVH;
use super::object::{self, Light, Primitive};
use super::{HitContext, ray};
use crate::utils::{self, samplers, texture};

pub(crate) const MEDIUM_IOR: f32 = 1.0;

pub(crate) struct World {
    directionallights: Box<[object::DirectionalLight]>,
    pointlights: Box<[object::PointLight]>,
    spotlights: Box<[object::SpotLight]>,

    environmentlight: Option<object::EnvironmentLight>,
    environmentcolor: Vec3,
    environmenttex: i32,
    environmentscale: f32,
    environmentrotation: f32,

    meshlightidxs: Box<[usize]>,
    #[cfg(not(feature = "bvh"))]
    meshes: Vec<object::Mesh>,
    #[cfg(feature = "bvh")]
    meshes: BVH<object::Mesh>,

    spherelightidxs: Box<[usize]>,
    #[cfg(not(feature = "bvh"))]
    spheres: Vec<object::Sphere>,
    #[cfg(feature = "bvh")]
    spheres: BVH<object::Sphere>,

    volumes: Box<[object::Volume]>,

    /// Light Pick CDF (point, spot, directional, mesh, sphere, environment).
    pick_cdf: Box<[f32]>,
    /// Light Pick PDF Reciprocal
    pick_densityinv: Box<[f32]>,
    /// Per-Sphere Pick PDF Reciprocal
    spherepick_densityinv: Box<[f32]>,
    /// Per-Mesh Pick PDF Reciprocal
    meshpick_densityinv: Box<[f32]>,
    /// Environment Pick PDF Reciprocal
    environmentpick_densityinv: f32,
}

impl World {
    #[inline]
    pub fn new(
        light_importance: bool,
        directionallights: Box<[object::DirectionalLight]>,
        pointlights: Box<[object::PointLight]>,
        spotlights: Box<[object::SpotLight]>,
        environmentlight: Option<object::EnvironmentLight>,
        environmentcolor: Vec3,
        environmenttex: i32,
        environmentscale: f32,
        environmentrotation: f32,
        #[cfg(not(feature = "bvh"))] meshes: Vec<object::Mesh>,
        #[cfg(feature = "bvh")] meshes: BVH<object::Mesh>,
        #[cfg(not(feature = "bvh"))] spheres: Vec<object::Sphere>,
        #[cfg(feature = "bvh")] spheres: BVH<object::Sphere>,
        mut volumes: Box<[object::Volume]>,
    ) -> Self {
        let meshlightidxs: Vec<_> = meshes
            .iter()
            .enumerate()
            .filter_map(|(i, l)| if l.islight() { Some(i) } else { None })
            .collect();
        let spherelightidxs: Vec<_> = spheres
            .iter()
            .enumerate()
            .filter_map(|(i, l)| if l.islight() { Some(i) } else { None })
            .collect();

        let numlights = pointlights.len()
            + spotlights.len()
            + directionallights.len()
            + meshlightidxs.len()
            + spherelightidxs.len()
            + if environmentlight.is_some() { 1 } else { 0 };
        let uniform = (numlights as f64).recip();

        let (
            pick_density,
            pick_densityinv,
            meshpick_densityinv,
            spherepick_densityinv,
            environmentpick_densityinv,
        ) = if light_importance {
            #[cfg(not(feature = "bvh"))]
            let (min, max) = {
                let mut min = Vec3::broadcast(f32::INFINITY);
                let mut max = Vec3::broadcast(f32::NEG_INFINITY);
                for s in &spheres {
                    let (smin, smax) = s.bounds();
                    min = min.min_by_component(smin);
                    max = max.max_by_component(smax);
                }
                for m in &meshes {
                    let (mmin, mmax) = m.bounds();
                    min = min.min_by_component(mmin);
                    max = max.max_by_component(mmax);
                }
                (min, max)
            };
            #[cfg(feature = "bvh")]
            let (min, max) = {
                let (smin, smax) = spheres.bounds();
                let (mmin, mmax) = meshes.bounds();
                (
                    Vec3::min_by_component(smin, mmin),
                    Vec3::max_by_component(smax, mmax),
                )
            };
            let scene_radius = (max - min).mag() * 0.5;

            let mut powers = Vec::with_capacity(numlights);
            for l in pointlights.iter() {
                powers.push(l.power(scene_radius) as f64);
            }
            for l in spotlights.iter() {
                powers.push(l.power(scene_radius) as f64);
            }
            for l in directionallights.iter() {
                powers.push(l.power(scene_radius) as f64);
            }
            let meshpoweridx = powers.len();
            for &li in meshlightidxs.iter() {
                powers.push(meshes[li].power(scene_radius) as f64);
            }
            let spherepoweridx = powers.len();
            for &li in spherelightidxs.iter() {
                powers.push(spheres[li].power(scene_radius) as f64);
            }
            let environmentpoweridx = powers.len();
            if let Some(l) = &environmentlight {
                powers.push(l.power(scene_radius) as f64);
            }
            let tpowerinv = powers.iter().sum::<f64>().recip();

            if tpowerinv > 0. {
                for power in &mut powers {
                    *power = 0.9 * *power * tpowerinv + 0.1 * uniform;
                }
            } else {
                powers.fill(uniform);
            }

            let pick_densityinv = Vec::from_fn(powers.len(), |i| powers[i].recip() as _);
            let mut meshpick_densityinv = vec![f32::NAN; meshes.len()];
            for (i, &li) in meshlightidxs.iter().enumerate() {
                meshpick_densityinv[li] = pick_densityinv[meshpoweridx + i];
            }
            let mut spherepick_densityinv = vec![f32::NAN; spheres.len()];
            for (i, &li) in spherelightidxs.iter().enumerate() {
                spherepick_densityinv[li] = pick_densityinv[spherepoweridx + i];
            }
            let environmentpick_densityinv = pick_densityinv
                .get(environmentpoweridx)
                .copied()
                .unwrap_or(f32::NAN);

            (
                powers,
                pick_densityinv,
                meshpick_densityinv,
                spherepick_densityinv,
                environmentpick_densityinv,
            )
        } else {
            let uniforminv = uniform.recip() as _;
            (
                vec![uniform; numlights],
                vec![uniforminv; numlights],
                vec![uniforminv; meshes.len()],
                vec![uniforminv; spheres.len()],
                uniforminv,
            )
        };

        let mut pick_cdf = Vec::with_capacity(numlights);
        let mut acc = 0.;
        for &p in &pick_density {
            acc += p;
            pick_cdf.push(acc as f32);
        }

        for (i, volume) in volumes.iter_mut().enumerate() {
            volume.id((meshes.len() + i) as _);
        }

        Self {
            directionallights,
            pointlights,
            spotlights,
            meshlightidxs: meshlightidxs.into_boxed_slice(),
            meshes,
            spherelightidxs: spherelightidxs.into_boxed_slice(),
            spheres,
            volumes,
            environmentlight,
            environmentcolor,
            environmenttex,
            environmentscale,
            environmentrotation,

            pick_cdf: pick_cdf.into_boxed_slice(),
            pick_densityinv: pick_densityinv.into_boxed_slice(),
            spherepick_densityinv: spherepick_densityinv.into_boxed_slice(),
            meshpick_densityinv: meshpick_densityinv.into_boxed_slice(),
            environmentpick_densityinv,
        }
    }
}

impl World {
    pub(super) fn env_color(&self, dir: Vec3) -> Vec3 {
        if dir.x.is_nan() {
            return Vec3::zero();
        }
        if self.environmenttex < 0 {
            return self.environmentcolor;
        }
        let (u, v) =
            object::Sphere::bc(dir.rotated_by(Rotor3::from_rotation_xz(self.environmentrotation)));
        let tex = texture::lookup_lat_long(self.environmenttex, u, v);
        tex.xyz() * tex.w * self.environmentscale
    }

    pub(super) fn env_colorx4(&self, dir: Vec3x4) -> Vec3x4 {
        if dir.x.is_nan().all() {
            return Vec3x4::zero();
        }
        if self.environmenttex < 0 {
            return Vec3x4::blend(
                dir.x.is_nan(),
                Vec3x4::zero(),
                Vec3x4::splat(self.environmentcolor),
            );
        }
        let (u, v) = object::Sphere::bcx4(dir.rotated_by(Rotor3x4::from_rotation_xz(
            f32x4::splat(self.environmentrotation),
        )));
        let (u, v) = (u.as_array_ref(), v.as_array_ref());
        let mask = dir.x.as_array_ref();
        let tex = Vec4x4::from(core::array::from_fn(|i| {
            if mask[i].is_nan() {
                return ultraviolet::Vec4::zero();
            }
            texture::lookup_lat_long(self.environmenttex, u[i], v[i])
        }));
        tex.xyz() * tex.w * f32x4::splat(self.environmentscale)
    }

    #[inline]
    fn spherelights(&self) -> impl IntoIterator<Item = &object::Sphere> {
        self.spherelightidxs
            .iter()
            .map(move |&li| &self.spheres[li])
    }

    #[inline]
    fn meshlights(&self) -> impl IntoIterator<Item = &object::Mesh> {
        self.meshlightidxs.iter().map(move |&li| &self.meshes[li])
    }

    pub(super) fn shadowrays(&self, point: Vec3) -> impl Iterator<Item = ray::LightRay> {
        const NANUV: Vec2 = Vec2::broadcast(f32::NAN);
        core::iter::chain(
            core::iter::chain(
                self.pointlights
                    .iter()
                    .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                core::iter::chain(
                    self.meshlights()
                        .into_iter()
                        .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                    self.spherelights()
                        .into_iter()
                        .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                ),
            ),
            core::iter::chain(
                self.directionallights
                    .iter()
                    .map(move |l| l.rayto(point, u16::MAX, NANUV)),
                self.spotlights
                    .iter()
                    .map(move |l| l.rayto(point, u16::MAX, NANUV)),
            ),
        )
    }

    // cookism
    pub(super) fn lightrays(
        &self,
        point: &Vec3,
        depth: u16,
        uv: &samplers::AnySampler,
        samples: u16,
    ) -> Vec<(ray::LightRay, f32)> {
        let mut out = Vec::with_capacity(
            self.pointlights.len()
                + self.directionallights.len()
                + self.spotlights.len()
                + (self.spherelightidxs.len()
                    + self.meshlightidxs.len()
                    + if self.environmentlight.is_some() {
                        1
                    } else {
                        0
                    })
                    * samples as usize,
        );
        let samplesinv = (samples as f32).recip();
        let samples = samples as u32;
        let n = utils::factor(samples);
        let m = samples / n;
        if let Some(l) = &self.environmentlight {
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, depth, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        for l in self.pointlights.iter() {
            out.push((
                l.rayto(*point, depth, uv.next2()),
                l.cos_angular_radius(*point),
            ));
        }
        for l in self.spotlights.iter() {
            out.push((
                l.rayto(*point, depth, uv.next2()),
                l.cos_angular_radius(*point),
            ));
        }
        for l in self.directionallights.iter() {
            out.push((
                l.rayto(*point, depth, uv.next2()),
                l.cos_angular_radius(*point),
            ));
        }
        for l in self.meshlights() {
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, depth, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        for l in self.spherelights() {
            let c = l.cos_angular_radius(*point);
            let sample = uv.next2();
            for i in 0..m {
                for j in 0..n {
                    let uv = Vec2::new(
                        ((i as f32 + sample.x) / m as f32).min(1.),
                        ((j as f32 + sample.y) / n as f32).min(1.),
                    );
                    let r = l.rayto(*point, depth, uv) / samplesinv;
                    out.push((r, c));
                }
            }
        }
        out
    }

    pub(super) fn brightray(&self, point: Vec3, depth: u16, idx: f32, uv: Vec2) -> ray::LightRay {
        let n = self.pick_cdf.len();
        if n == 0 {
            return ray::LightRay::empty();
        }
        let idx = self.pick_cdf.partition_point(|&c| c <= idx).min(n - 1);

        let mut i = 0;
        for l in self.directionallights.iter() {
            if idx == i {
                return l.rayto(point, depth, uv) / self.pick_densityinv[i];
            }
            i += 1;
        }
        for l in self.pointlights.iter() {
            if idx == i {
                return l.rayto(point, depth, uv) / self.pick_densityinv[i];
            }
            i += 1;
        }
        for l in self.spotlights.iter() {
            if idx == i {
                return l.rayto(point, depth, uv) / self.pick_densityinv[i];
            }
            i += 1;
        }
        for l in self.meshlights() {
            if idx == i {
                return l.rayto(point, depth, uv) / self.pick_densityinv[i];
            }
            i += 1;
        }
        for l in self.spherelights() {
            if idx == i {
                return l.rayto(point, depth, uv) / self.pick_densityinv[i];
            }
            i += 1;
        }
        if let Some(l) = &self.environmentlight {
            if idx == i {
                return l.rayto(point, depth, uv) / self.pick_densityinv[i];
            }
        }
        ray::LightRay::empty()
    }

    pub(super) fn env_densityinv(&self, rdir: Vec3) -> f32 {
        self.environmentlight.as_ref().map_or(f32::NAN, |l| {
            l.densityinv(rdir) * self.environmentpick_densityinv
        })
    }

    pub(super) fn light_densityinv(
        &self,
        prim: u32,
        tri: u32,
        rpos: Vec3,
        rdir: Vec3,
        pos: Vec3,
        norm: Vec3,
    ) -> f32 {
        #[cfg(not(feature = "bvh"))]
        if tri == u32::MAX {
            self.spheres[prim as usize].densityinv(rpos, rdir, pos, norm)
                * self.spherepick_densityinv[prim as usize];
        } else {
            self.meshes[prim as usize].densityinv(rpos, rdir, pos, norm)
                * self.meshpick_densityinv[prim as usize]
        }
        #[cfg(feature = "bvh")]
        if tri == u32::MAX {
            self.spheres.light_densityinv(prim, rpos, rdir, pos, norm)
                * self.spherepick_densityinv[prim as usize]
        } else {
            self.meshes.light_densityinv(prim, rpos, rdir, pos, norm)
                * self.meshpick_densityinv[prim as usize]
        }
    }
}

impl World {
    #[cfg(not(feature = "bvh"))]
    pub(super) fn intersect(&self, rays: &mut ray::Rayx4, depth: u16) {
        for s in &self.spheres {
            s.intersect(rays, depth);
        }
        for m in &self.meshes {
            m.intersect(rays, depth);
        }
        for v in &self.volumes {
            v.intersect(rays, depth);
        }
    }
    #[cfg(feature = "bvh")]
    pub(super) fn intersect(&self, rays: &mut ray::Rayx4, depth: u16) {
        self.spheres.intersect(rays, depth);
        self.meshes.intersect(rays, depth);
        for v in &self.volumes {
            v.intersect(rays, depth);
        }
    }

    #[cfg(not(feature = "bvh"))]
    pub(super) fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        for s in &self.spheres {
            s.obstruct(ray, depth);
            if ray.occluded() {
                return;
            }
        }
        for m in &self.meshes {
            m.obstruct(ray, depth);
            if ray.occluded() {
                return;
            }
        }
        for v in &self.volumes {
            v.obstruct(ray, depth);
        }
    }
    #[cfg(feature = "bvh")]
    pub(super) fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        self.spheres.obstruct(ray, depth);
        if ray.occluded() {
            return;
        }
        self.meshes.obstruct(ray, depth);
        if ray.occluded() {
            return;
        }
        for v in &self.volumes {
            v.obstruct(ray, depth);
        }
    }

    #[cfg(not(feature = "bvh"))]
    pub(super) fn context<'a>(&'a self, dir: Vec3, hit: &ray::Hit) -> HitContext<'a> {
        let prim = hit.prim as usize;
        if hit.tri == u32::MAX {
            self.spheres[prim].context(dir, hit)
        } else {
            let mut hit = *hit;
            hit.prim = hit.tri;
            hit.tri = u32::MAX;
            self.meshes[prim].context(dir, &hit)
        }
    }
    #[cfg(feature = "bvh")]
    pub(super) fn context<'a>(&'a self, dir: Vec3, hit: &ray::Hit) -> HitContext<'a> {
        if hit.tri == u32::MAX {
            self.spheres.context(dir, hit)
        } else if (hit.prim as usize) < self.meshes.len() {
            self.meshes.context(dir, hit)
        } else {
            self.volumes[hit.prim as usize - self.meshes.len()].context(dir, hit)
        }
    }
}

#![cfg(feature = "bvh")]
#![allow(private_bounds)]

use core::num::NonZeroU32;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use ultraviolet::{Vec3, Vec3x4};
use wide::{CmpGe, CmpLe, f32x4};

use super::object::{Light, Primitive};
use super::{HitContext, ray, wider};

const LEAF_SIZE: usize = 4;
const BOX_PAD: f32 = 1.0 + 4.0 * f32::EPSILON;
const NUM_BINS: usize = 16;

pub(crate) struct BVH<P: Primitive> {
    primitives: Box<[P]>,
    nodes: Vec<Node>,
}

impl<P: Primitive + Send> BVH<P> {
    pub fn create(mut primitives: Box<[P]>, midpoint: bool) -> Self {
        let mut nodes = Vec::with_capacity(primitives.len().saturating_mul(2));
        if !primitives.is_empty() {
            let mut prim_geom: Box<[_]> = primitives
                .par_iter_mut()
                .map(|prim| (Bounds::from(prim.bounds()), prim.centroid()))
                .collect();
            Self::build(&mut primitives, &mut prim_geom, &mut nodes, 0, midpoint);
        }
        primitives
            .par_iter_mut()
            .enumerate()
            .for_each(|(id, p)| p.id(id as _));
        Self { primitives, nodes }
    }

    fn build(
        primitives: &mut [P],
        prim_geom: &mut [(Bounds, Vec3)],
        nodes: &mut Vec<Node>,
        start: usize,
        midpoint: bool,
    ) -> u32 {
        let mut bounds = Bounds::empty();
        let mut centroid_bounds = Bounds::empty();
        for prim_geom in prim_geom.iter() {
            bounds = bounds.union(prim_geom.0);
            centroid_bounds = centroid_bounds.expand(prim_geom.1);
        }

        let idx = nodes.len() as u32;
        nodes.push(Node {
            bounds,
            kind: NodeKind::Leaf {
                start: start as u32,
                len: unsafe { NonZeroU32::new_unchecked(primitives.len() as _) },
            },
        });

        if primitives.len() <= LEAF_SIZE {
            return idx;
        }

        let (axis, split) = split_primitive(primitives, prim_geom, &centroid_bounds, midpoint);
        let primitives = primitives.split_at_mut(split);
        let prim_geom = prim_geom.split_at_mut(split);

        let lft = Self::build(primitives.0, prim_geom.0, nodes, start, midpoint);
        let rgh = Self::build(primitives.1, prim_geom.1, nodes, start + split, midpoint);
        debug_assert_eq!(lft, idx + 1);
        nodes[idx as usize].kind = NodeKind::Internal {
            rgh,
            axis: Axis::from(axis),
        };
        idx
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.primitives.len()
    }

    #[inline]
    pub fn iter<'a>(&'a self) -> core::slice::Iter<'a, P> {
        self.primitives.iter()
    }
}

impl<P: Primitive> core::ops::Index<usize> for BVH<P> {
    type Output = P;

    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        self.primitives.index(index)
    }
}

impl<P: Primitive> Primitive for BVH<P> {
    #[inline]
    fn id(&mut self, _id: u32) {}

    #[inline]
    fn bounds(&self) -> (Vec3, Vec3) {
        self.nodes.first().map_or(
            (Vec3::broadcast(f32::NAN), Vec3::broadcast(f32::NAN)),
            |n| n.bounds.bounds(),
        )
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        self.nodes
            .first()
            .map_or(Vec3::broadcast(f32::NAN), |n| n.bounds.centroid())
    }

    fn obstruct(&self, ray: &mut ray::LightRay, depth: u16) {
        if self.nodes.is_empty() {
            return;
        }
        let dirinv = Vec3::one() / ray.dir;

        let mut stack = smallvec::SmallVec::<[u32; 64]>::from_slice(&[0]);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            let ixt = node.bounds.intersect(ray.pos, dirinv);
            if ixt.is_nan() || !ray.mask(ixt) {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, len } => {
                    let start = start as usize;
                    for prim in &self.primitives[start..start + len.get() as usize] {
                        prim.obstruct(ray, depth);
                        if ray.occluded() {
                            return;
                        }
                    }
                }
                NodeKind::Internal { rgh, .. } => {
                    stack.push(idx + 1);
                    stack.push(rgh);
                }
            }
        }
    }

    fn intersect(&self, rays: &mut ray::Rayx4, depth: u16) {
        if self.nodes.is_empty() {
            return;
        }
        let dirinv = Vec3x4::one() / rays.dir;

        let mut stack = smallvec::SmallVec::<[u32; 64]>::from_slice(&[0]);
        while let Some(idx) = stack.pop() {
            let node = &self.nodes[idx as usize];
            let ixt = node.bounds.intersectx4(rays.pos, dirinv);
            if rays.mask(ixt).none() {
                continue;
            }
            match node.kind {
                NodeKind::Leaf { start, len } => {
                    let start = start as usize;
                    for prim in &self.primitives[start..start + len.get() as usize] {
                        prim.intersect(rays, depth);
                    }
                }
                NodeKind::Internal { rgh, axis } => {
                    if rays.dir[axis as usize].as_array_ref()[0] >= 0. {
                        stack.push(rgh);
                        stack.push(idx + 1);
                    } else {
                        stack.push(idx + 1);
                        stack.push(rgh);
                    }
                }
            }
        }
    }

    fn context<'a>(&'a self, dir: Vec3, &(mut hit): &ray::Hit) -> HitContext<'a> {
        let prim = hit.prim as usize;
        hit.prim = hit.tri;
        hit.tri = u32::MAX;
        self.primitives[prim].context(dir, &hit)
    }
}

impl<P: Primitive + Light> BVH<P> {
    #[inline]
    pub fn light_densityinv(
        &self,
        prim: u32,
        rpos: Vec3,
        rdir: Vec3,
        pos: Vec3,
        norm: Vec3,
    ) -> f32 {
        self.primitives[prim as usize].densityinv(rpos, rdir, pos, norm)
    }
}

#[derive(Clone, Copy)]
struct Node {
    kind: NodeKind,
    bounds: Bounds,
}

#[derive(Clone, Copy)]
enum NodeKind {
    /// Primitive Index Start & Length
    Leaf { start: u32, len: NonZeroU32 },
    /// Child Indexes
    Internal { rgh: u32, axis: Axis },
}

#[repr(u8)]
#[derive(Clone, Copy)]
enum Axis {
    X = 0,
    Y = 1,
    Z = 2,
}

impl From<usize> for Axis {
    fn from(value: usize) -> Self {
        match value {
            0 => Self::X,
            1 => Self::Y,
            2 => Self::Z,
            _ => panic!(),
        }
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    min: Vec3,
    max: Vec3,
}

impl Bounds {
    /// Returns: near hit t, or NaN
    fn intersect(&self, pos: Vec3, dirinv: Vec3) -> f32 {
        let (mut 近, mut 远) = (f32::NEG_INFINITY, f32::INFINITY);
        for axis in 0..3 {
            let tl = (self.min[axis] - pos[axis]) * dirinv[axis];
            let th = (self.max[axis] - pos[axis]) * dirinv[axis];
            近 = 近.max(tl.min(th));
            远 = 远.min(tl.max(th));
        }
        远 *= BOX_PAD;
        if (近 <= 远) && (0. <= 远) {
            近
        } else {
            f32::NAN
        }
    }

    /// Returns: near hit t, or NaN
    fn intersectx4(&self, pos: Vec3x4, dirinv: Vec3x4) -> f32x4 {
        let (mut 近, mut 远) = (f32x4::splat(f32::NEG_INFINITY), f32x4::splat(f32::INFINITY));
        for axis in 0..3 {
            let tl = (self.min[axis] - pos[axis]) * dirinv[axis];
            let th = (self.max[axis] - pos[axis]) * dirinv[axis];
            近 = 近.max(tl.min(th));
            远 = 远.min(tl.max(th));
        }
        远 *= f32x4::splat(BOX_PAD);
        let m = 近.cmp_le(远) & 远.cmp_ge(f32x4::ZERO);
        m.blend(近, wider::f32x4_NAN)
    }

    #[inline]
    fn empty() -> Self {
        Self {
            min: Vec3::broadcast(f32::INFINITY),
            max: Vec3::broadcast(f32::NEG_INFINITY),
        }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min_by_component(other.min),
            max: self.max.max_by_component(other.max),
        }
    }

    #[inline]
    fn expand(self, p: Vec3) -> Self {
        Self {
            min: self.min.min_by_component(p),
            max: self.max.max_by_component(p),
        }
    }

    #[inline]
    fn bounds(&self) -> (Vec3, Vec3) {
        (self.min, self.max)
    }

    #[inline]
    fn centroid(&self) -> Vec3 {
        (self.min + self.max) / 2.
    }

    #[inline]
    fn surface(&self) -> f32 {
        let Vec3 { x, y, z } = self.max - self.min;
        2. * (x * y + y * z + z * x)
    }
}

impl From<(Vec3, Vec3)> for Bounds {
    fn from((min, max): (Vec3, Vec3)) -> Self {
        let m = min.abs().max_by_component(max.abs());
        let e = m * (16. * f32::EPSILON);
        Self {
            min: min - e,
            max: max + e,
        }
    }
}
#[inline]
fn split_primitive<P: Primitive>(
    primitives: &mut [P],
    prim_geom: &mut [(Bounds, Vec3)],
    centroid_bounds: &Bounds,
    midpoint: bool,
) -> (usize, usize) {
    let centroid_extent = centroid_bounds.max - centroid_bounds.min;
    let axis = if centroid_extent.x >= centroid_extent.y && centroid_extent.x >= centroid_extent.z {
        0
    } else if centroid_extent.y >= centroid_extent.z {
        1
    } else {
        2
    };

    if !midpoint && let Some(split) = sah_split(primitives, prim_geom, centroid_bounds, axis) {
        return (axis, split);
    }
    let split = midpoint_split(primitives, prim_geom, centroid_bounds, axis);
    (axis, split)
}

fn midpoint_split<P: Primitive>(
    primitives: &mut [P],
    prim_geom: &mut [(Bounds, Vec3)],
    centroid_bounds: &Bounds,
    axis: usize,
) -> usize {
    let total = primitives.len();

    let midpoint = 0.5 * (centroid_bounds.min[axis] + centroid_bounds.max[axis]);
    let split =
        pair_partition_unstable_by(primitives, prim_geom, |_, geom| geom.1[axis] < midpoint);
    if split == 0 || split == total {
        return total / 2;
    }
    split
}

fn sah_split<P: Primitive>(
    primitives: &mut [P],
    prim_geom: &mut [(Bounds, Vec3)],
    centroid_bounds: &Bounds,
    axis: usize,
) -> Option<usize> {
    let total = primitives.len() as u32;

    let min = centroid_bounds.min[axis];
    let extent = centroid_bounds.max[axis] - min;
    if extent <= 0.0 || !extent.is_finite() {
        return None;
    }

    let bin =
        |pos: Vec3| (((pos[axis] - min) * (NUM_BINS as f32 / extent)) as usize).min(NUM_BINS - 1);

    let mut bin_bounds = [Bounds::empty(); NUM_BINS];
    let mut bin_counts = [0u32; NUM_BINS];
    for (bounds, centroid) in prim_geom.iter() {
        let bin = bin(*centroid);
        bin_bounds[bin] = bin_bounds[bin].union(*bounds);
        bin_counts[bin] += 1;
    }

    let mut best_cost = f32::INFINITY;
    let mut split_bin = 0;

    let mut right_area = [0.; NUM_BINS];
    let mut right_acc = Bounds::empty();
    for i in (1..NUM_BINS).rev() {
        right_acc = right_acc.union(bin_bounds[i]);
        right_area[i] = right_acc.surface();
    }

    let mut left_count = 0;
    let mut left_acc = Bounds::empty();
    for i in 1..NUM_BINS {
        left_acc = left_acc.union(bin_bounds[i - 1]);
        left_count += bin_counts[i - 1];

        let right_count = total - left_count;
        if left_count == 0 || right_count == 0 {
            continue;
        }

        let cost = left_acc.surface() * left_count as f32 + right_area[i] * right_count as f32;
        if cost < best_cost {
            best_cost = cost;
            split_bin = i;
        }
    }

    if !best_cost.is_finite() {
        return None;
    }

    let split = pair_partition_unstable_by(primitives, prim_geom, |_, geom| {
        let bin = bin(geom.1);
        bin < split_bin
    });
    if split == 0 || split == total as _ {
        return None;
    }
    Some(split)
}

fn pair_partition_unstable_by<T, U, F>(a: &mut [T], b: &mut [U], mut pred: F) -> usize
where
    F: FnMut(&T, &U) -> bool,
{
    debug_assert_eq!(
        a.len(),
        b.len(),
        "pair_partition_unstable_by called with unequal slices"
    );

    let mut lo = 0;
    let mut hi = a.len();
    while lo < hi {
        if pred(&a[lo], &b[lo]) {
            lo += 1;
        } else {
            hi -= 1;
            if lo < hi {
                // fix order
                a.swap(lo, hi);
                b.swap(lo, hi);
            }
        }
    }
    lo
}

use core::ops::Range;

use ultraviolet::{DVec3x4, DVec4x4, Mat4, Vec3, Vec3x4, Vec4x4};
use wide::{f32x4, f64x4, u32x4};

#[allow(non_upper_case_globals)]
pub const f32x4_NAN: f32x4 = f32x4::new([f32::NAN; _]);

#[inline]
pub fn transform_pointx4(mat: &Mat4, p: &Vec3x4) -> Vec3x4 {
    let mut out = Vec4x4::zero();

    for (k, slot) in out.as_mut_array().iter_mut().enumerate() {
        *slot = p.x.mul_add(
            f32x4::splat(mat.cols[0][k]),
            p.y.mul_add(
                f32x4::splat(mat.cols[1][k]),
                p.z.mul_add(f32x4::splat(mat.cols[2][k]), f32x4::splat(mat.cols[3][k])),
            ),
        );
    }

    Vec3x4::from_homogeneous_point(out)
}

#[inline]
pub fn transform_pointx4d(mat: &Mat4, p: &Vec3x4) -> DVec3x4 {
    let p = cast_d(*p);
    let mut out = DVec4x4::zero();

    for (k, slot) in out.as_mut_array().iter_mut().enumerate() {
        *slot = p.x.mul_add(
            f64x4::splat(mat.cols[0][k] as _),
            p.y.mul_add(
                f64x4::splat(mat.cols[1][k] as _),
                p.z.mul_add(
                    f64x4::splat(mat.cols[2][k] as _),
                    f64x4::splat(mat.cols[3][k] as _),
                ),
            ),
        );
    }

    DVec3x4::from_homogeneous_point(out)
}

#[inline]
pub fn transform_vecx4(mat: &Mat4, v: Vec3x4) -> Vec3x4 {
    let mut out = Vec4x4::zero();

    for (k, slot) in out.as_mut_array().iter_mut().enumerate() {
        *slot = v.x.mul_add(
            f32x4::splat(mat.cols[0][k]),
            v.y.mul_add(
                f32x4::splat(mat.cols[1][k]),
                v.z * f32x4::splat(mat.cols[2][k]),
            ),
        );
    }

    Vec3x4::from_homogeneous_vector(out)
}

#[inline]
pub fn transform_vecx4d(mat: &Mat4, v: &Vec3x4) -> DVec3x4 {
    let v = cast_d(*v);
    let mut out = DVec4x4::zero();

    for (k, slot) in out.as_mut_array().iter_mut().enumerate() {
        *slot = v.x.mul_add(
            f64x4::splat(mat.cols[0][k] as _),
            v.y.mul_add(
                f64x4::splat(mat.cols[1][k] as _),
                v.z * f64x4::splat(mat.cols[2][k] as _),
            ),
        );
    }

    DVec3x4::from_homogeneous_vector(out)
}

#[inline]
pub fn copysign(vec: Vec3, sign: Vec3) -> Vec3 {
    if vec.dot(sign) >= 0. { vec } else { -vec }
}

#[inline]
pub fn mag_sq_d(a: Vec3, b: Vec3) -> f64 {
    let x = a.x as f64 - b.x as f64;
    let y = a.y as f64 - b.y as f64;
    let z = a.z as f64 - b.z as f64;
    x * x + y * y + z * z
}

#[inline]
pub fn cast_f32x4(a: u32x4) -> f32x4 {
    f32x4::from_i32x4(bytemuck::cast(a))
}

#[inline]
pub fn cast_d(a: Vec3x4) -> DVec3x4 {
    DVec3x4::from(a.as_array().map(cast_f64))
}

#[inline]
pub fn cast_s(a: DVec3x4) -> Vec3x4 {
    Vec3x4::from(a.as_array().map(cast_f32))
}

#[inline]
fn cast_f64(a: f32x4) -> f64x4 {
    f64x4::from(a.as_array_ref().map(|x| x as _))
}

#[inline]
pub fn cast_f32(a: f64x4) -> f32x4 {
    f32x4::from(a.as_array_ref().map(|x| x as _))
}

#[inline]
pub fn cast_m32(a: f64x4) -> f32x4 {
    let bits = a.move_mask();
    f32x4::from([
        f32::from_bits(if bits & 1 != 0 { u32::MAX } else { 0 }),
        f32::from_bits(if bits & 2 != 0 { u32::MAX } else { 0 }),
        f32::from_bits(if bits & 4 != 0 { u32::MAX } else { 0 }),
        f32::from_bits(if bits & 8 != 0 { u32::MAX } else { 0 }),
    ])
}
macro_rules! make_accum4 {
    (
        $name:ident;
        $( $field:ident : $ty:ident ),+ $(,)?
    ) => {
        struct $name {
            n: usize,
            a: [u32; 4],
            $( $field: [core::mem::MaybeUninit<$ty>; 4], )+
        }

        impl $name {
            pub fn new() -> Self {
                Self {
                    n: 0,
                    a: [0; 4],
                    $( $field: [const { core::mem::MaybeUninit::uninit() }; 4], )+
                }
            }

            /// Returns: is buffer full?
            pub fn push(&mut self, a: u32, $($field: $ty),+) -> bool {
                debug_assert!(self.n < 4);
                self.a[self.n] = a;
                $( self.$field[self.n].write($field); )+
                self.n += 1;
                self.n == 4
            }

            pub fn pop(&mut self) -> ([u32; 4], $( [$ty; 4] ),+) {
                debug_assert_eq!(self.n, 4);
                self.n = 0;
                (
                    self.a,
                    $(
                        unsafe {
                            Self::assume_init_array(core::mem::replace(
                                &mut self.$field,
                                [const { core::mem::MaybeUninit::uninit() }; 4],
                            ))
                        }
                    ),+
                )
            }

            // pub fn peek(&self) -> Option<(u32, $(&$ty),+)> {
            //     if self.n == 0 {
            //         None
            //     } else {
            //         Some((
            //             self.a[self.n - 1],
            //             $( unsafe { self.$field[self.n - 1].assume_init_ref() }, )+
            //         ))
            //     }
            // }

            #[inline]
            unsafe fn assume_init_array<T, const N: usize>(
                arr: [core::mem::MaybeUninit<T>; N],
            ) -> [T; N] {
                unsafe { core::ptr::read(&arr as *const _ as *const [T; N]) }
            }
        }

        impl $name {
            pub fn flush(&mut self) -> Option<([u32; 4], $( [$ty; 4] ),+)> {
                if self.n == 0 {
                    return None;
                }
                $(
                    for empty in &mut self.$field[self.n..] {
                        empty.write(<$ty as Default>::default());
                    }
                )+
                self.n = 4;
                Some(self.pop())
            }
        }

        impl Drop for $name {
            fn drop(&mut self) {
                for i in 0..self.n {
                    unsafe {
                        $( self.$field[i].assume_init_drop(); )+
                    }
                }
            }
        }
    }
}
pub(crate) use make_accum4;

pub fn trirangex4(x: u32, y: Range<u32>, n: u32) -> Vec<[u32x4; 3]> {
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

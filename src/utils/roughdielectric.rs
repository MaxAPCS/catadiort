//! roughdielectric.rs: frosted glass, given complete (HW4 handout: frosted
//! glass); the twin of the C++ kit's roughdielectric.h and .cpp. A
//! transmissive material with roughness above 0 has a GGX microfacet
//! interface (Walter et al. 2007) in place of the smooth interface's two
//! deltas: a reflection and a transmission of finite width, and the pigment
//! under it when transmission is below 1. You do not write it. Your Bsdf
//! hands such a material over whole:
//!   - in `Bsdf::new`, once your frame is built, ask
//!     `RoughDielectric::applies(m)` and keep
//!     `RoughDielectric::new(m, t, b, n, ng, entering)` when it is true;
//!   - open `eval`, `pdf` and `sample` with: if frosted, return this
//!     type's;
//!   - `has_non_delta` is true for it, and `delta_masses` gives zeros.
//! It calls your `ggx_d`, `ggx_lambda` and `sample_ggx_visible_normal`
//! (bsdf.rs) and your `sample_cosine_hemisphere` (warp.rs), so it is right
//! when they are. Declare it in `main.rs` beside the other modules
//! (`mod roughdielectric;`). The pigment's coat is the interface's
//! reflected directional albedo, tabulated over roughness, index ratio and
//! direction in rough_dielectric_albedo.bin, which this file embeds.

use super::bsdf::{MIRROR_ALPHA, ggx_d, ggx_lambda, sample_ggx_visible_normal};
use super::warp::sample_cosine_hemisphere;
use crate::api::RtMaterial;
use crate::utils::bsdf::BsdfSample;
use ultraviolet::{Vec2, Vec3};

const PI: f32 = 3.14159265358979323846;

fn luminance(c: Vec3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

fn clamp01(x: f32) -> f32 {
    x.max(0.0).min(1.0)
}

fn max_component(v: Vec3) -> f32 {
    v.x.max(v.y.max(v.z))
}

/// The exact Fresnel reflectance of a smooth dielectric for unpolarized
/// light arriving at cos(theta_i) from the side of index eta_i; 1 under
/// total internal reflection. (This file's own copy, so that it needs
/// nothing of yours but the GGX functions.)
fn interface_fresnel(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
    if eta_i == eta_t {
        return 0.0;
    }
    let c = (cos_theta_i as f64).max(0.0).min(1.0);
    let eta = eta_i as f64 / eta_t as f64;
    let sin2_t = eta * eta * (1.0 - c * c);
    if sin2_t >= 1.0 {
        return 1.0; /* total internal reflection */
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let rs = (eta * c - cos_t) / (eta * c + cos_t);
    let rp = (c - eta * cos_t) / (c + eta * cos_t);
    (0.5 * (rs * rs + rp * rp)) as f32
}

/// The color the glass gives the light it transmits (HW3 and HW4 handouts,
/// the body tint): 1 - (max(kd) - kd) per channel.
fn interface_body_tint(kd: Vec3) -> Vec3 {
    let c = Vec3::new(clamp01(kd.x), clamp01(kd.y), clamp01(kd.z));
    let top = max_component(c);
    Vec3::new(1.0 - (top - c.x), 1.0 - (top - c.y), 1.0 - (top - c.z))
}

/* The table and its grid --------------------------------------------------- */

const R: usize = 64;
const ETA: usize = 257;
const MU: usize = 129;

/// Little-endian: E as R x ETA x MU f32, then the moments as R x ETA x 3 f64.
static TABLE: &[u8] = include_bytes!("rough_dielectric_albedo.bin");
const MOMENTS_AT: usize = R * ETA * MU * 4;
const _: () = assert!(
    TABLE.len() == MOMENTS_AT + R * ETA * 3 * 8,
    "rough_dielectric_albedo.bin does not fit the grid"
);

/// E at node k of row (roughness i, index j), row = i ETA + j.
fn table_e(row: usize, k: usize) -> f64 {
    let at = (row * MU + k) * 4;
    f32::from_le_bytes([TABLE[at], TABLE[at + 1], TABLE[at + 2], TABLE[at + 3]]) as f64
}

fn table_moment(row: usize, k: usize) -> f64 {
    let at = MOMENTS_AT + (row * 3 + k) * 8;
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&TABLE[at..at + 8]);
    f64::from_le_bytes(bytes)
}

fn roughness_at(i: usize) -> f64 {
    let minimum = (0.001f64).sqrt();
    let x = i as f64 / (R - 1) as f64;
    minimum + (1.0 - minimum) * x * x
}

/// A bounded index coordinate: rho = (eta_i - eta_t) / (eta_i + eta_t).
/// Cubic spacing resolves nearly matched indices as well as the limits
/// eta_i / eta_t = 0 and infinity, whose Fresnel reflectance is 1.
fn rho_at(j: usize) -> f64 {
    let x = 2.0 * j as f64 / (ETA - 1) as f64 - 1.0;
    x * x * x
}

fn critical_cosine(rho: f64) -> f64 {
    if !(rho > 0.0) {
        return 0.0;
    }
    let inv_eta = (1.0 - rho) / (1.0 + rho);
    (1.0 - inv_eta * inv_eta).max(0.0).sqrt()
}

/// Rational cubic spacing resolves polished critical-angle transitions at
/// both endpoints of each segment.
fn clustered(x: f64) -> f64 {
    let a = x * x * x;
    let b = (1.0 - x) * (1.0 - x) * (1.0 - x);
    a / (a + b)
}

fn unclustered(y: f64) -> f64 {
    let a = y.max(0.0).cbrt();
    let b = (1.0 - y).max(0.0).cbrt();
    a / (a + b)
}

fn mu_at(k: usize, critical: f64) -> f64 {
    if !(critical > 0.0) {
        return clustered(k as f64 / (MU - 1) as f64);
    }
    let middle = (MU - 1) / 2;
    if k <= middle {
        critical * clustered(k as f64 / middle as f64)
    } else {
        critical + (1.0 - critical) * clustered((k - middle) as f64 / middle as f64)
    }
}

fn mu_coordinate(mu: f64, critical: f64) -> f64 {
    let mu = mu.max(0.0).min(1.0);
    if !(critical > 0.0) {
        return (MU - 1) as f64 * unclustered(mu);
    }
    let middle = ((MU - 1) / 2) as f64;
    if mu <= critical {
        middle * unclustered(mu / critical)
    } else {
        middle + middle * unclustered((mu - critical) / (1.0 - critical))
    }
}

/* The interface's reflected directional albedo ------------------------------ */

#[derive(Clone, Copy, Debug)]
struct RoughDielectricCoat {
    rows: [usize; 4],
    weights: [f64; 4],
    critical: f64,
    denominator: f64,
}

impl RoughDielectricCoat {
    fn none() -> RoughDielectricCoat {
        RoughDielectricCoat {
            rows: [0; 4],
            weights: [0.0; 4],
            critical: 0.0,
            denominator: 1.0,
        }
    }

    fn new(roughness: f32, eta_i: f32, eta_t: f32) -> RoughDielectricCoat {
        let rho = (eta_i as f64 - eta_t as f64) / (eta_i as f64 + eta_t as f64);
        let minimum = roughness_at(0);
        let r = (roughness as f64).max(minimum).min(1.0);
        let x = ((r - minimum) / (1.0 - minimum)).sqrt() * (R - 1) as f64;
        let y = (rho.cbrt() + 1.0) * 0.5 * (ETA - 1) as f64;
        let i = (x as usize).min(R - 2);
        let j = (y as usize).min(ETA - 2);
        let fx = (r - roughness_at(i)) / (roughness_at(i + 1) - roughness_at(i));
        let fy = (rho - rho_at(j)) / (rho_at(j + 1) - rho_at(j));
        let critical = critical_cosine(rho);
        let mut coat = RoughDielectricCoat {
            rows: [0; 4],
            weights: [0.0; 4],
            critical,
            denominator: 1.0,
        };
        let mut average = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                let k = 2 * a + b;
                let row = (i + a) * ETA + (j + b);
                coat.rows[k] = row;
                coat.weights[k] =
                    (if a == 1 { fx } else { 1.0 - fx }) * (if b == 1 { fy } else { 1.0 - fy });
                let mean = if rho > 0.0 {
                    critical * critical * table_moment(row, 0)
                        + 2.0 * critical * (1.0 - critical) * table_moment(row, 1)
                        + (1.0 - critical) * (1.0 - critical) * table_moment(row, 2)
                } else {
                    table_moment(row, 0)
                };
                average += coat.weights[k] * mean;
            }
        }
        coat.denominator = 1.0 - average;
        coat
    }

    fn albedo(&self, mu: f32) -> f64 {
        let m = (mu as f64).max(0.0).min(1.0);
        let j = (mu_coordinate(m, self.critical) as usize).min(MU - 2);
        let a = mu_at(j, self.critical);
        let b = mu_at(j + 1, self.critical);
        let f = if b > a { (m - a) / (b - a) } else { 0.0 };
        let mut e = 0.0;
        for k in 0..4 {
            let e0 = table_e(self.rows[k], j);
            let e1 = table_e(self.rows[k], j + 1);
            e += self.weights[k] * (e0 + f * (e1 - e0));
        }
        e
    }

    fn factor(&self, mu_o: f32, mu_i: f32) -> f32 {
        if self.denominator > 1e-12 {
            ((1.0 - self.albedo(mu_o)) * (1.0 - self.albedo(mu_i)) / self.denominator) as f32
        } else {
            0.0
        }
    }
}

/* The material -------------------------------------------------------------- */

#[derive(Clone, Copy, Debug)]
pub struct RoughDielectric {
    // t: Vec3,
    // b: Vec3,
    // n: Vec3,
    // ng: Vec3,
    pigment: Vec3, /* albedo (1 - metallic) (1 - kt): the diffuse before the coat's factor */
    has_pigment: bool,
    coat: RoughDielectricCoat, /* the interface's reflected directional albedo, the pigment's coat */
    alpha: f32,                /* GGX alpha = roughness^2 */
    kt: f32,                   /* transmission */
    reflect_tint: Vec3,        /* specular */
    transmit_tint: Vec3,       /* kt times the body tint */
    eta_i: f32,                /* the index on wo's side (the side the ray came from) */
    eta_t: f32,                /* and the other */
}

impl RoughDielectric {
    /// Whether material m is frosted glass: transmission above 0, alpha =
    /// roughness^2 at or above MIRROR_ALPHA, and an index of refraction that
    /// differs from 1 (an interface between media of one index bends
    /// nothing, rough or not: it stays your smooth interface). At nearly
    /// matched indices the transmitted lobe is narrower than float
    /// directions can resolve, and Walter's transmission term is singular
    /// at equal ones (its Jacobian divides by eta_i cos_o + eta_t cos_i,
    /// which vanishes), so such an interface stays the smooth pass-through,
    /// as pbrt treats eta = 1.
    pub fn applies(m: &RtMaterial) -> bool {
        let roughness = clamp01(m.roughness);
        let contrast = (1.0f32 - m.ior).abs() / m.ior.max(1.0);
        clamp01(m.transmission) > 0.0 && !(roughness * roughness < MIRROR_ALPHA || contrast <= 1e-4)
    }

    /// The interface at a hit, from what your Bsdf's constructor has: the
    /// material, your frame (t, b and n orthonormal, n the shading normal),
    /// the geometric normal, and whether the ray arrived at the front of
    /// the surface. The two-case rule of every transmissive material:
    /// specular tints the interface's reflection (1 on real glass); the
    /// transmitted light takes the body tint and the transmission's share;
    /// the pigment under the interface the rest.
    pub fn new(
        m: &RtMaterial,
        // t: Vec3,
        // b: Vec3,
        // n: Vec3,
        // ng: Vec3,
        entering: bool,
    ) -> RoughDielectric {
        let kt = clamp01(m.transmission);
        let albedo = m.albedo;
        let pigment = albedo * (1.0 - clamp01(m.metallic)) * (1.0 - kt);
        let eta_i = if entering { 1.0 } else { m.ior };
        let eta_t = if entering { m.ior } else { 1.0 };
        let has_pigment = max_component(pigment) > 0.0;
        let roughness = clamp01(m.roughness);
        RoughDielectric {
            // t,
            // b,
            // n,
            // ng,
            pigment,
            has_pigment,
            coat: if has_pigment {
                RoughDielectricCoat::new(roughness, eta_i, eta_t)
            } else {
                RoughDielectricCoat::none()
            },
            alpha: roughness * roughness,
            kt,
            reflect_tint: m.specular,
            transmit_tint: interface_body_tint(albedo) * kt,
            eta_i,
            eta_t,
        }
    }

    // fn to_local(&self, v: Vec3) -> Vec3 {
    //     Vec3::new(v.dot(self.t), v.dot(self.b), v.dot(self.n))
    // }

    // fn to_world(&self, v: Vec3) -> Vec3 {
    //     self.t * v.x + self.b * v.y + self.n * v.z
    // }

    /* The three functions ------------------------------------------------- */

    // /// As Bsdf's three, directions in world space pointing away from the
    // /// surface: f without the cosine.
    // pub fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
    //     let (lo, li) = (self.to_local(wo), self.to_local(wi));
    //     if !(lo.z > 0.0) || !(self.ng.dot(wo) > 0.0) {
    //         return Vec3::new(0.0, 0.0, 0.0);
    //     }
    //     /* A rough interface reflects (wi above N and Ng) or transmits (wi
    //      * below both); a direction across one normal only gives nothing. */
    //     if if li.z > 0.0 {
    //         !(self.ng.dot(wi) > 0.0)
    //     } else {
    //         !(li.z < 0.0 && self.ng.dot(wi) < 0.0)
    //     } {
    //         return Vec3::new(0.0, 0.0, 0.0);
    //     }
    //     self.eval_local(lo, li)
    // }

    // /// The density sample() draws wi with.
    // pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
    //     let (lo, li) = (self.to_local(wo), self.to_local(wi));
    //     if !(lo.z > 0.0) || !(self.ng.dot(wo) > 0.0) {
    //         return 0.0;
    //     }
    //     if if li.z > 0.0 {
    //         !(self.ng.dot(wi) > 0.0)
    //     } else {
    //         !(li.z < 0.0 && self.ng.dot(wi) < 0.0)
    //     } {
    //         return 0.0;
    //     }
    //     self.pdf_local(lo, li)
    // }

    /// One direction from the rough interface or the pigment (never a
    /// delta): the pigment with its own directional budget
    /// (interface_probability), a cosine-weighted direction; otherwise a
    /// visible normal wm, then reflected off it with the probability of the
    /// Fresnel term at wm and refracted through it otherwise (never
    /// refused: total internal reflection at the facet is F = 1), so that a
    /// transmission the macro normal forbids past its critical angle is
    /// still reached through a tilted facet. u1 is reused within the
    /// interface. None when no direction comes out.
    pub fn sample(&self, lo: Vec3, u1: f32, u2: Vec2) -> BsdfSample {
        // Option<BsdfSample>
        // let lo = self.to_local(wo);
        // if !(lo.z > 0.0) || !(self.ng.dot(wo) > 0.0) {
        //     return None;
        // }
        let p_interface = self.interface_probability(lo.z);
        let li;
        if u1 < p_interface {
            let wm = sample_ggx_visible_normal(lo, self.alpha, u2);
            let cos_o = lo.dot(wm);
            if !(cos_o > 0.0) {
                return BsdfSample::empty();
            }
            let f = interface_fresnel(cos_o, self.eta_i, self.eta_t);
            if u1 / p_interface < f {
                li = wm * (2.0 * cos_o) - lo;
                // if !(li.z > 0.0) {
                //     return None;
                // }
            } else {
                let eta = self.eta_i as f64 / self.eta_t as f64;
                let sin2_t = eta * eta * (1.0 - cos_o as f64 * cos_o as f64).max(0.0);
                if sin2_t >= 1.0 {
                    return BsdfSample::empty();
                    // return None; /* unreachable: F is 1 there */
                }
                let q = eta * cos_o as f64 - (1.0 - sin2_t).sqrt();
                li = Vec3::new(
                    (-eta * lo.x as f64 + q * wm.x as f64) as f32,
                    (-eta * lo.y as f64 + q * wm.y as f64) as f32,
                    (-eta * lo.z as f64 + q * wm.z as f64) as f32,
                );
                // if !(li.z < 0.0) {
                //     return None;
                // }
            }
        } else {
            if !self.has_pigment {
                return BsdfSample::empty();
            }
            li = sample_cosine_hemisphere(u2);
            // if !(li.z > 0.0) {
            //     return None;
            // }
        }
        if !(li.z > 0.) {
            return BsdfSample::empty();
        }
        BsdfSample {
            wi: li,
            f: self.eval_local(lo, li),
            pdf: self.pdf_local(lo, li),
            delta: false,
        }
        // let wi = self.to_world(li);
        // if if li.z > 0.0 {
        //     !(self.ng.dot(wi) > 0.0)
        // } else {
        //     !(self.ng.dot(wi) < 0.0)
        // } {
        //     return None;
        // }
        // let pdf = self.pdf_local(lo, li);
        // let f = self.eval_local(lo, li);
        // if pdf > 0.0 {
        //     Some(BsdfSample {
        //         wi,
        //         f,
        //         pdf,
        //         delta: false,
        //     })
        // } else {
        //     None
        // }
    }

    /* In the local frame -------------------------------------------------- */

    /// How often sample() takes the interface rather than the pigment. Both
    /// proposals keep support even beyond the macro critical angle, where
    /// tilted facets still transmit and expose the pigment.
    fn interface_probability(&self, mu: f32) -> f32 {
        if !self.has_pigment {
            return 1.0;
        }
        let er = self.coat.albedo(mu) as f32;
        let wd = luminance(self.pigment) * (1.0 - er);
        let wi = er + self.kt * (1.0 - er);
        if !(wd > 0.0) {
            return 1.0;
        }
        (wi / (wi + wd)).max(0.25).min(0.75)
    }

    /// The microfacet normal that takes wo (above) to wi, in the upper
    /// hemisphere: the half vector for a reflection, the generalized one
    /// normalize(eta_i wo + eta_t wi) turned up for a transmission. None for
    /// a pair no facet connects (wo behind the facet, or wi on the wrong
    /// side of it: a backfacing microfacet).
    fn half_vector(&self, lo: Vec3, li: Vec3) -> Option<Vec3> {
        let reflect = li.z > 0.0;
        let (ei, et) = (self.eta_i as f64, self.eta_t as f64);
        let x = if reflect {
            lo.x as f64 + li.x as f64
        } else {
            lo.x as f64 * ei + li.x as f64 * et
        };
        let y = if reflect {
            lo.y as f64 + li.y as f64
        } else {
            lo.y as f64 * ei + li.y as f64 * et
        };
        let z = if reflect {
            lo.z as f64 + li.z as f64
        } else {
            lo.z as f64 * ei + li.z as f64 * et
        };
        let norm = (x * x + y * y + z * z).sqrt();
        if !(norm > 0.0) {
            return None;
        }
        let mut wm = Vec3::new((x / norm) as f32, (y / norm) as f32, (z / norm) as f32);
        if wm.z < 0.0 {
            wm = -wm;
        }
        let (cos_o, cos_i) = (lo.dot(wm), li.dot(wm));
        if !(cos_o > 0.0) {
            return None;
        }
        if if reflect { cos_i > 0.0 } else { cos_i < 0.0 } {
            Some(wm)
        } else {
            None
        }
    }

    /// f of the rough interface and the pigment under it, wo above, wi on
    /// either side: the pigment (wi above) under the rough reflection's
    /// coat; the reflection F D G2 / (4 cos_o cos_i) tinted by specular, F
    /// the exact Fresnel term at the facet; the transmission (wi below),
    /// Walter's equation 21 for the radiance leaving toward wo,
    ///   |wi . wm| |wo . wm| / (|wi . n| |wo . n|) eta_i^2 (1 - F) G2 D
    ///   / (eta_i (wo . wm) + eta_t (wi . wm))^2,
    /// which carries the (eta_i / eta_t)^2 of the smooth refraction in its
    /// eta_i^2 (the smooth limit is (1 - F) (eta_i / eta_t)^2), tinted by
    /// the body color and the transmission's share.
    pub fn eval_local(&self, lo: Vec3, li: Vec3) -> Vec3 {
        let mut f = Vec3::new(0.0, 0.0, 0.0);
        if li.z > 0.0 && self.has_pigment {
            f = self.pigment * (self.coat.factor(lo.z, li.z) / PI);
        }
        let wm = match self.half_vector(lo, li) {
            Some(wm) => wm,
            None => return f,
        };
        let (cos_o, cos_i) = (lo.dot(wm), li.dot(wm));
        let fresnel = interface_fresnel(cos_o, self.eta_i, self.eta_t);
        let d = ggx_d(wm, self.alpha);
        let g2 = 1.0 / (1.0 + ggx_lambda(lo, self.alpha) + ggx_lambda(li, self.alpha));
        if li.z > 0.0 {
            f = f + self.reflect_tint * (fresnel * d * g2 / (4.0 * lo.z * li.z));
        } else if fresnel < 1.0 {
            let denom = self.eta_i as f64 * cos_o as f64 + self.eta_t as f64 * cos_i as f64;
            if denom != 0.0 {
                let value = ((1.0 - fresnel) * d * g2) as f64
                    * (cos_o as f64 * cos_i as f64).abs()
                    * self.eta_i as f64
                    * self.eta_i as f64
                    / (denom * denom * lo.z as f64 * li.z.abs() as f64);
                f = f + self.transmit_tint * (value as f32);
            }
        }
        f
    }

    /// The density of sample(): the pigment's share times cos / pi above;
    /// the interface's share times the visible-normal density of wm,
    /// G1(wo) (wo . wm) D(wm) / (wo . n), times F and the reflection's
    /// Jacobian 1 / (4 wo . wm) above, times 1 - F and the refraction's
    /// Jacobian eta_t^2 |wi . wm| / (eta_i (wo . wm) + eta_t (wi . wm))^2
    /// below.
    pub fn pdf_local(&self, lo: Vec3, li: Vec3) -> f32 {
        let p_interface = self.interface_probability(lo.z);
        let mut p = 0.0;
        if li.z > 0.0 && self.has_pigment {
            p += (1.0 - p_interface) * li.z / PI;
        }
        let wm = match self.half_vector(lo, li) {
            Some(wm) => wm,
            None => return p,
        };
        let (cos_o, cos_i) = (lo.dot(wm), li.dot(wm));
        let fresnel = interface_fresnel(cos_o, self.eta_i, self.eta_t);
        let pm = ggx_d(wm, self.alpha) * cos_o / ((1.0 + ggx_lambda(lo, self.alpha)) * lo.z);
        if li.z > 0.0 {
            p += p_interface * fresnel * pm / (4.0 * cos_o);
        } else if fresnel < 1.0 {
            let denom = self.eta_i as f64 * cos_o as f64 + self.eta_t as f64 * cos_i as f64;
            if denom != 0.0 {
                p += ((p_interface * (1.0 - fresnel) * pm) as f64
                    * self.eta_t as f64
                    * self.eta_t as f64
                    * cos_i.abs() as f64
                    / (denom * denom)) as f32;
            }
        }
        p
    }
}

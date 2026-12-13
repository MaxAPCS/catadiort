//! bsdf.rs: your BSDF (HW4 handout), one per shading point from the
//! material the surface shader leaves. The public names are fixed: the
//! given bsdftest.rs, warptest.rs and roughdielectric.rs call them. The
//! fields and everything private are yours. Opaque (transmission 0): one
//! GGX lobe with Schlick's Fresnel, F0 = specular (the reflectance head on
//! under every integrator), over a pigment albedo (1 - metallic) / pi that
//! sees the coat's factor (the given ggx_albedo.rs, as under cook: what the
//! coat lets through to it and back), so that coat and pigment together
//! never return more than 1; metallic only removes the pigment, and the
//! ior is for refraction alone. GGX alpha = roughness^2; below MIRROR_ALPHA
//! the lobe is a mirror (a delta). Transmissive (transmission kt > 0): a
//! mixture of two materials over one smooth interface of index ior,
//! (1 - kt) of a coated pigment and kt of a dielectric: the interface's
//! reflection, a delta with the exact Fresnel term tinted by specular (1 on
//! real glass; a lower value takes a reflection away); its refraction, a
//! delta with 1 - F scaled by (eta_i / eta_t)^2 and tinted by the body
//! color, weighted kt; and the pigment weighted 1 - kt under the
//! interface's own factor. kt = 1 is plain glass, kt = 0 the opaque case.
//! A transmissive material with roughness above 0 (alpha at or above
//! MIRROR_ALPHA) is frosted: its interface is a GGX microfacet dielectric
//! (Walter et al. 2007), given complete in roughdielectric.rs, which the
//! Bsdf hands such a material to whole (RoughDielectric::applies, then its
//! eval, pdf and sample): the lines that hand it over are already here.
//! Directions are world space, pointing away from the surface; f is
//! without the cosine; the local frame is the orthonormal basis about N
//! (z along N), which no model here needs a tangent for.
//! Sidedness: wo and wi on the same side of N but opposite sides of Ng, or
//! the reverse, give nothing. Declare it in `main.rs` beside the other
//! modules (`mod bsdf;`). Until you write the rest, every other material
//! is black and --bsdftest fails it.

use crate::{api::RtMaterial, utils::warp};
use ultraviolet::{Vec2, Vec3};
use variant::BSDFVariant;
pub use variant::MIRROR_ALPHA;

/// One sampled direction. For a delta lobe pdf is the probability of
/// choosing it and f is set so that f |cos(theta_i)| / pdf is the
/// throughput; otherwise both are densities per steradian.
pub struct BsdfSample {
    pub wi: Vec3,
    pub f: Vec3,
    pub pdf: f32,
    pub delta: bool,
}

impl BsdfSample {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            wi: Vec3::broadcast(f32::NAN),
            f: Vec3::broadcast(f32::NAN),
            pdf: 0.,
            delta: true,
        }
    }
}

/* GGX ----------------------------------------------------------------------- */

/// GGX, isotropic, in a local frame with z along the normal (called by
/// --warptest ggx, --bsdftest and roughdielectric.rs).
pub fn ggx_d(wm: Vec3, alpha: f32) -> f32 {
    if wm.z <= 0. {
        return 0.;
    }
    let alphasq = alpha * alpha;
    let sthetasq = wm.x * wm.x + wm.y * wm.y;
    let cthetasq = wm.z * wm.z;
    core::f32::consts::FRAC_1_PI * alphasq / (alphasq * cthetasq + sthetasq).powi(2)
}

/// Smith's Lambda(w), from which G1 = 1 / (1 + Lambda(w)) and the
/// height-correlated G2 = 1 / (1 + Lambda(wo) + Lambda(wi)).
pub fn ggx_lambda(w: Vec3, alpha: f32) -> f32 {
    if w.z == 0. {
        return f32::INFINITY;
    }
    let sthetasq = w.x * w.x + w.y * w.y;
    let cthetasq = w.z * w.z;
    let tthetasq = sthetasq / cthetasq;
    (1. + alpha * alpha * tthetasq).sqrt() * 0.5 - 0.5
}

/// A microfacet normal from the distribution of normals visible from wo
/// (Heitz 2018, "Sampling the GGX Distribution of Visible Normals"), wo in
/// the upper hemisphere; its density is G1(wo) max(wo . wm, 0) D(wm) /
/// wo.z. stretch wo to the configuration where the distribution is
/// the hemisphere of radius 1, sample the projected area of the visible
/// half-disk, and unstretch.
pub fn sample_ggx_visible_normal(wo: Vec3, alpha: f32, uv: Vec2) -> Vec3 {
    let v = Vec3::new(alpha * wo.x, alpha * wo.y, wo.z).normalized();
    let xysq = v.x * v.x + v.y * v.y;
    let t1 = if xysq != 0. {
        Vec3::new(-v.y, v.x, 0.) / xysq.sqrt()
    } else {
        Vec3::unit_x()
    };
    let t2 = v.cross(t1);
    let disk = {
        let s = 0.5 * (1. + v.z);
        let disk = warp::sample_disk(uv);
        Vec2::new(
            disk.x,
            (1. - s) * (1. - disk.x * disk.x).sqrt() + s * disk.y,
        )
    };
    let hemi =
        disk.x * t1 + disk.y * t2 + (1. - disk.x * disk.x - disk.y * disk.y).max(0.).sqrt() * v;
    Vec3::new(alpha * hemi.x, alpha * hemi.y, hemi.z.max(1e-6)).normalized()
}

/* Bsdf ---------------------------------------------------------------------- */

mod variant {
    use ultraviolet::{Vec2, Vec3};

    use crate::{
        api::RtMaterial,
        utils::{bsdf, ggx_albedo, roughdielectric, srgb_lum, warp},
    };

    /// Below this alpha (roughness^2) a lobe is a mirror, a delta (HW4 handout).
    pub const MIRROR_ALPHA: f32 = 0.001;

    pub(super) trait BSDFVariant {
        fn new(matr: &RtMaterial, entering: bool) -> Option<Self>
        where
            Self: Sized;

        /// lobe has infinity
        fn alldelta(&self) -> bool;
        #[cfg(test)]
        fn delta_masses(&self, 出: Vec3) -> (Vec3, Vec3);

        /// Arguments:
        /// - Surfacespace Normal = unit Z
        /// - 进: Surfacespace Entrance Direction, points to light, towards norm
        /// - 出: Surfacespace Exit Direction, points to camera, towards norm
        fn color(&self, 进: Vec3, 出: Vec3) -> Vec3;
        fn density(&self, 进: Vec3, 出: Vec3) -> f32;

        fn sample(&self, 出: Vec3, x: f32, uv: Vec2) -> bsdf::BsdfSample;
    }

    #[allow(private_interfaces)]
    pub(super) enum Variant {
        UncoatConductive(UncoatConductive),
        Conductive(Conductive),
        SmoothConductive(SmoothConductive),
        Dielectric(Dielectric),
        SmoothDielectric(SmoothDielectric),
    }

    impl BSDFVariant for Variant {
        fn new(matr: &RtMaterial, entering: bool) -> Option<Self>
        where
            Self: Sized,
        {
            if let Some(v) = UncoatConductive::new(matr, entering) {
                return Some(Self::UncoatConductive(v));
            }
            if let Some(v) = SmoothConductive::new(matr, entering) {
                return Some(Self::SmoothConductive(v));
            }
            if let Some(v) = Conductive::new(matr, entering) {
                return Some(Self::Conductive(v));
            }
            if let Some(v) = SmoothDielectric::new(matr, entering) {
                return Some(Self::SmoothDielectric(v));
            }
            if let Some(v) = Dielectric::new(matr, entering) {
                return Some(Self::Dielectric(v));
            }
            None
        }

        fn alldelta(&self) -> bool {
            match self {
                Self::UncoatConductive(v) => v.alldelta(),
                Self::Conductive(v) => v.alldelta(),
                Self::SmoothConductive(v) => v.alldelta(),
                Self::Dielectric(v) => v.alldelta(),
                Self::SmoothDielectric(v) => v.alldelta(),
            }
        }

        #[cfg(test)]
        fn delta_masses(&self, 出: Vec3) -> (Vec3, Vec3) {
            match self {
                Self::UncoatConductive(v) => v.delta_masses(出),
                Self::Conductive(v) => v.delta_masses(出),
                Self::SmoothConductive(v) => v.delta_masses(出),
                Self::Dielectric(v) => v.delta_masses(出),
                Self::SmoothDielectric(v) => v.delta_masses(出),
            }
        }

        fn color(&self, 进: Vec3, 出: Vec3) -> Vec3 {
            match self {
                Self::UncoatConductive(v) => v.color(进, 出),
                Self::Conductive(v) => v.color(进, 出),
                Self::SmoothConductive(v) => v.color(进, 出),
                Self::Dielectric(v) => v.color(进, 出),
                Self::SmoothDielectric(v) => v.color(进, 出),
            }
        }

        fn density(&self, 进: Vec3, 出: Vec3) -> f32 {
            match self {
                Self::UncoatConductive(v) => v.density(进, 出),
                Self::Conductive(v) => v.density(进, 出),
                Self::SmoothConductive(v) => v.density(进, 出),
                Self::Dielectric(v) => v.density(进, 出),
                Self::SmoothDielectric(v) => v.density(进, 出),
            }
        }

        fn sample(&self, 出: Vec3, x: f32, uv: Vec2) -> bsdf::BsdfSample {
            match self {
                Self::UncoatConductive(v) => v.sample(出, x, uv),
                Self::Conductive(v) => v.sample(出, x, uv),
                Self::SmoothConductive(v) => v.sample(出, x, uv),
                Self::Dielectric(v) => v.sample(出, x, uv),
                Self::SmoothDielectric(v) => v.sample(出, x, uv),
            }
        }
    }
    impl Variant {
        #[inline]
        pub fn can_all_refract(&self) -> bool {
            matches!(self, Self::Dielectric(_))
        }
    }

    /// Opaque, Nonspecular
    struct UncoatConductive {
        // roughness: any,
        // transmission: 0,
        pigment: Vec3,
        // specular: 0,
    }
    impl BSDFVariant for UncoatConductive {
        fn new(matr: &RtMaterial, _: bool) -> Option<Self>
        where
            Self: Sized,
        {
            if !(matr.transmission == 0. && !matr.specs()) {
                return None;
            }
            Some(Self {
                pigment: matr.albedo * (1. - matr.metallic),
            })
        }
        fn alldelta(&self) -> bool {
            self.pigment == Vec3::zero()
        }
        #[cfg(test)]
        fn delta_masses(&self, _出: Vec3) -> (Vec3, Vec3) {
            (Vec3::zero(), Vec3::zero())
        }

        fn color(&self, _进: Vec3, _出: Vec3) -> Vec3 {
            self.pigment * core::f32::consts::FRAC_1_PI
        }
        fn density(&self, 进: Vec3, _出: Vec3) -> f32 {
            if self.pigment == Vec3::zero() {
                0.
            } else {
                core::f32::consts::FRAC_1_PI * 进.z
            }
        }

        fn sample(&self, 出: Vec3, _x: f32, uv: Vec2) -> bsdf::BsdfSample {
            if self.pigment == Vec3::zero() {
                bsdf::BsdfSample::empty()
            } else {
                let 进 = warp::sample_cosine_hemisphere(uv);
                bsdf::BsdfSample {
                    wi: 进,
                    f: self.color(进, 出),
                    pdf: self.density(进, 出),
                    delta: false,
                }
            }
        }
    }

    /// Opaque, Specular, Rough - "#3 Opaque Material"
    struct Conductive {
        roughness: f32,
        // transmission: 0,
        pigment: Vec3,
        specular: Vec3,

        denominv: Vec3,
    }
    impl BSDFVariant for Conductive {
        fn new(matr: &RtMaterial, _: bool) -> Option<Self>
        where
            Self: Sized,
        {
            if !(matr.transmission == 0.
                && matr.roughness * matr.roughness >= MIRROR_ALPHA
                && matr.specs())
            {
                return None;
            }

            // BRDF Total Weight
            let 总数 = ggx_albedo::ggx_albedo_average(matr.roughness, matr.specular);

            let mut denominv = Vec3::one() - 总数;
            denominv.apply(|c| if c > 1e-7 { c.recip() } else { 0. });

            Some(Self {
                roughness: matr.roughness,
                pigment: matr.albedo * (1. - matr.metallic),
                specular: matr.specular,
                denominv,
            })
        }
        fn alldelta(&self) -> bool {
            false
        }
        #[cfg(test)]
        fn delta_masses(&self, _出: Vec3) -> (Vec3, Vec3) {
            (Vec3::zero(), Vec3::zero())
        }

        fn color(&self, 进: Vec3, 出: Vec3) -> Vec3 {
            let pigment = {
                // BRDF Entrance Weight
                let 进数 = ggx_albedo::ggx_albedo(self.roughness, 进.z, self.specular);
                // BRDF Exit Weight
                let 出数: Vec3 = ggx_albedo::ggx_albedo(self.roughness, 出.z, self.specular);
                // BRDF Normalized "Unused" Weight
                let 省 = (Vec3::one() - 进数) * (Vec3::one() - 出数) * self.denominv;

                // Ray Direction Albedo
                self.pigment * core::f32::consts::FRAC_1_PI * 省
            };
            let coat = {
                let alpha = self.roughness * self.roughness;
                let half = (进 + 出).normalized();
                let ggx = bsdf::ggx_d(half, alpha)
                    / (1. + bsdf::ggx_lambda(进, alpha) + bsdf::ggx_lambda(出, alpha));
                schlick(self.specular, half.dot(出)) * ggx / (4. * 进.z * 出.z)
            };
            pigment + coat
        }
        fn density(&self, 进: Vec3, 出: Vec3) -> f32 {
            self._density(进, 出, self.coatwgh(出))
        }

        fn sample(&self, 出: Vec3, x: f32, uv: Vec2) -> bsdf::BsdfSample {
            let coatwgh = self.coatwgh(出);
            let 进 = if x < coatwgh {
                let norm = bsdf::sample_ggx_visible_normal(出, self.roughness * self.roughness, uv);
                -出.reflected(norm)
            } else {
                warp::sample_cosine_hemisphere(uv)
            };
            bsdf::BsdfSample {
                wi: 进,
                f: self.color(进, 出),
                pdf: self._density(进, 出, coatwgh),
                delta: false,
            }
        }
    }
    impl Conductive {
        #[inline]
        fn coatwgh(&self, 出: Vec3) -> f32 {
            let flecwgh = ggx_albedo::ggx_albedo(self.roughness, 出.z, self.specular);
            let coatwgh = srgb_lum(flecwgh);
            let pigmentwgh = srgb_lum(self.pigment * (Vec3::one() - flecwgh));

            if pigmentwgh == 0. {
                1.
            } else if coatwgh == 0. {
                0.
            } else {
                (coatwgh / (coatwgh + pigmentwgh)).clamp(0.25, 0.75)
            }
        }

        #[inline]
        fn _density(&self, 进: Vec3, 出: Vec3, coatwgh: f32) -> f32 {
            let pigment = if self.pigment == Vec3::zero() || coatwgh == 1. {
                0.
            } else {
                (1. - coatwgh) * core::f32::consts::FRAC_1_PI * 进.z
            };
            let coat = if coatwgh == 0. {
                0.
            } else {
                let alpha = self.roughness * self.roughness;
                let half = (进 + 出).normalized();
                let ggx = bsdf::ggx_d(half, alpha) / (1. + bsdf::ggx_lambda(出, alpha));
                coatwgh * ggx / (4. * 出.z)
            };
            pigment + coat
        }
    }

    /// Opaque, Specular, Smooth - "Perfect Mirror"
    struct SmoothConductive {
        // roughness: 0,
        // transmission: 0,
        pigment: Vec3,
        specular: Vec3,

        denominv: Vec3,
    }
    impl BSDFVariant for SmoothConductive {
        fn new(matr: &RtMaterial, _: bool) -> Option<Self>
        where
            Self: Sized,
        {
            if !(matr.transmission == 0.
                && matr.roughness * matr.roughness < MIRROR_ALPHA
                && matr.specs())
            {
                return None;
            }

            let 总数 = schlickavg(matr.specular);

            let mut denominv = Vec3::one() - 总数;
            denominv.apply(|c| if c > 1e-7 { c.recip() } else { 0. });

            Some(Self {
                pigment: matr.albedo * (1. - matr.metallic),
                specular: matr.specular,
                denominv,
            })
        }
        fn alldelta(&self) -> bool {
            self.pigment == Vec3::zero()
        }
        #[cfg(test)]
        fn delta_masses(&self, 出: Vec3) -> (Vec3, Vec3) {
            (schlick(self.specular, 出.z), Vec3::zero())
        }

        fn color(&self, 进: Vec3, 出: Vec3) -> Vec3 {
            let 进数 = schlick(self.specular, 进.z);
            let 出数 = schlick(self.specular, 出.z);
            let 省 = (Vec3::one() - 进数) * (Vec3::one() - 出数) * self.denominv;

            self.pigment * core::f32::consts::FRAC_1_PI * 省
        }
        fn density(&self, 进: Vec3, 出: Vec3) -> f32 {
            self._density(进, self.coatwgh(出))
        }

        fn sample(&self, 出: Vec3, x: f32, uv: Vec2) -> bsdf::BsdfSample {
            let coatwgh = self.coatwgh(出);
            if x < coatwgh {
                let 进 = Vec3::new(-出.x, -出.y, 出.z);
                let flecwgh = schlick(self.specular, 出.z);
                bsdf::BsdfSample {
                    wi: 进,
                    f: flecwgh / 出.z,
                    pdf: coatwgh,
                    delta: true,
                }
            } else {
                let 进 = warp::sample_cosine_hemisphere(uv);
                bsdf::BsdfSample {
                    wi: 进,
                    f: self.color(进, 出),
                    pdf: self._density(进, coatwgh),
                    delta: false,
                }
            }
        }
    }
    impl SmoothConductive {
        #[inline]
        fn coatwgh(&self, 出: Vec3) -> f32 {
            let flecwgh = schlick(self.specular, 出.z);
            let coatwgh = srgb_lum(flecwgh);
            let pigmentwgh = srgb_lum(self.pigment * (Vec3::one() - flecwgh));

            if pigmentwgh == 0. {
                1.
            } else if coatwgh == 0. {
                0.
            } else {
                (coatwgh / (coatwgh + pigmentwgh)).clamp(0.25, 0.75)
            }
        }

        #[inline]
        fn _density(&self, 进: Vec3, coatwgh: f32) -> f32 {
            if self.pigment == Vec3::zero() {
                0.
            } else {
                (1. - coatwgh) * core::f32::consts::FRAC_1_PI * 进.z
            }
        }
    }

    /// Transmissive, Rough - "#1 Frosted Glass"
    struct Dielectric {
        rd: roughdielectric::RoughDielectric,
    }
    impl BSDFVariant for Dielectric {
        fn new(matr: &RtMaterial, entering: bool) -> Option<Self>
        where
            Self: Sized,
        {
            if !roughdielectric::RoughDielectric::applies(matr) {
                return None;
            }
            Some(Self {
                rd: roughdielectric::RoughDielectric::new(matr, entering),
            })
        }
        fn alldelta(&self) -> bool {
            false
        }
        #[cfg(test)]
        fn delta_masses(&self, _出: Vec3) -> (Vec3, Vec3) {
            (Vec3::zero(), Vec3::zero())
        }

        fn color(&self, 进: Vec3, 出: Vec3) -> Vec3 {
            self.rd.eval_local(出, 进)
        }

        fn density(&self, 进: Vec3, 出: Vec3) -> f32 {
            self.rd.pdf_local(出, 进)
        }

        fn sample(&self, 出: Vec3, x: f32, uv: Vec2) -> bsdf::BsdfSample {
            self.rd.sample(出, x, uv)
        }
    }

    /// Transmissive, Smooth - "#2 Smooth Interface", "Clear Glass"
    struct SmoothDielectric {
        // roughness: 0,
        transmission: f32,
        pigment: Vec3,
        specular: Vec3,

        denominv: f32,
        tint: Vec3,
        ior: f32,
        entering: bool,
    }
    impl BSDFVariant for SmoothDielectric {
        fn new(matr: &RtMaterial, entering: bool) -> Option<Self>
        where
            Self: Sized,
        {
            if !(matr.transmission > 0.
                && (matr.ior == 1. || matr.roughness * matr.roughness < MIRROR_ALPHA))
            {
                return None;
            }

            let 总数 = {
                let (nu_i, nu_t) = if entering {
                    (1., matr.ior)
                } else {
                    (matr.ior, 1.)
                };

                let mu_c = if nu_i > nu_t {
                    (1. - nu_t * nu_t / (nu_i * nu_i)).sqrt()
                } else {
                    0.
                };

                let mut integral = 0.;
                const FRAC_1_32: f32 = 32.0f32.recip();
                for i in 0..=32 {
                    let coefficient = if i == 0 || i == 32 {
                        1
                    } else {
                        2 * (i % 2) + 2
                    } as f32;
                    let s = i as f32 * FRAC_1_32;
                    let mu = mu_c + (1. - mu_c) * s * s;
                    let fresnel = fresnel(matr.ior, entering, mu).2;
                    let g = 2. * fresnel * mu * 2. * (1. - mu_c) * s;
                    integral += coefficient * g
                }
                integral * FRAC_1_32 / 3. + mu_c * mu_c
            };

            let mut denominv = 1. - 总数;
            if denominv > 1e-7 {
                denominv = denominv.recip()
            } else {
                denominv = 0.
            }

            Some(Self {
                transmission: matr.transmission,
                pigment: matr.albedo * (1. - matr.metallic),
                specular: matr.specular,
                denominv,
                tint: Vec3::one() - (Vec3::broadcast(matr.albedo.component_max()) - matr.albedo),
                ior: matr.ior,
                entering,
            })
        }
        fn alldelta(&self) -> bool {
            self.pigment == Vec3::zero() || self.transmission == 1.
        }
        #[cfg(test)]
        fn delta_masses(&self, 出: Vec3) -> (Vec3, Vec3) {
            let fresnel = fresnel(self.ior, self.entering, 出.z).2;
            (
                self.specular * fresnel,
                self.transmission * self.tint * (1. - fresnel),
            )
        }

        fn color(&self, 进: Vec3, 出: Vec3) -> Vec3 {
            let 进数 = fresnel(self.ior, self.entering, 进.z).2;
            let 出数 = fresnel(self.ior, self.entering, 出.z).2;
            let 省 = (1. - 进数) * (1. - 出数) * self.denominv;

            (1. - self.transmission) * self.pigment * core::f32::consts::FRAC_1_PI * 省
        }
        fn density(&self, 进: Vec3, 出: Vec3) -> f32 {
            if self.transmission == 1. {
                return 0.;
            }
            let (fracwgh, flecwgh) = self.fracflecwgh(fresnel(self.ior, self.entering, 出.z).2);
            (1. - fracwgh - flecwgh).max(0.) * core::f32::consts::FRAC_1_PI * 进.z
        }

        fn sample(&self, 出: Vec3, x: f32, uv: Vec2) -> bsdf::BsdfSample {
            let (c, nu_r, fresnel) = fresnel(self.ior, self.entering, 出.z);
            let (fracwgh, flecwgh) = self.fracflecwgh(fresnel);
            if x < flecwgh {
                let 进 = Vec3::new(-出.x, -出.y, 出.z);
                if 出.z == 0. {
                    bsdf::BsdfSample::empty()
                } else {
                    bsdf::BsdfSample {
                        wi: 进,
                        f: self.specular * fresnel / 出.z.abs(),
                        pdf: flecwgh,
                        delta: true,
                    }
                }
            } else if x < flecwgh + fracwgh {
                let 进 = Vec3::new(-nu_r * 出.x, -nu_r * 出.y, -出.z.signum() * c).normalized();
                bsdf::BsdfSample {
                    wi: 进,
                    f: self.transmission * self.tint * (1. - fresnel) * nu_r * nu_r / c.max(1e-6),
                    pdf: fracwgh,
                    delta: true,
                }
            } else {
                let 进 = warp::sample_cosine_hemisphere(uv);
                bsdf::BsdfSample {
                    wi: 进,
                    f: self.color(进, 出),
                    pdf: self.density(进, 出),
                    delta: false,
                }
            }
        }
    }
    impl SmoothDielectric {
        #[inline]
        fn fracflecwgh(&self, fresnel: f32) -> (f32, f32) {
            let pigmwgh = srgb_lum(self.pigment) * (1. - fresnel);
            (
                self.transmission * (1. - fresnel),
                self.transmission * fresnel
                    + (1. - self.transmission)
                        * if self.pigment == Vec3::zero() {
                            1.
                        } else if fresnel == 0. || fresnel == 1. {
                            fresnel
                        } else {
                            (fresnel / (fresnel + pigmwgh)).clamp(0.25, 0.75)
                        },
            )
        }
    }

    #[inline]
    fn schlick(specular: Vec3, dot: f32) -> Vec3 {
        specular + (Vec3::one() - specular) * (1. - dot).powi(5)
    }
    #[inline]
    fn schlickavg(specular: Vec3) -> Vec3 {
        specular + (Vec3::one() - specular) / 21.
    }

    #[inline]
    fn fresnel(ior: f32, entering: bool, mu: f32) -> (f32, f32, f32) {
        let (nu_i, nu_t) = if entering {
            (1., ior as f64)
        } else {
            (ior as f64, 1.)
        };

        let c = mu.abs() as f64;
        let nu_r = nu_i / nu_t;
        if nu_i == nu_t {
            return (c as f32, nu_r as f32, 0.); // Same IOR
        }

        let sin2 = nu_r * nu_r * (1. - c * c);
        if sin2 >= 1. {
            return (0., nu_r as f32, 1.); // TIR
        }
        let cos = (1. - sin2).sqrt();
        let (rs, rp) = (
            (nu_r * c - cos) / (nu_r * c + cos),
            (c - nu_r * cos) / (c + nu_r * cos),
        );
        (cos as f32, nu_r as f32, (0.5 * (rs * rs + rp * rp)) as f32)
    }
}

pub struct Bsdf {
    /* Yours: add what your models need. What is here is a start: the
     * frame, and what hands frosted glass to the given RoughDielectric. */
    t: Vec3, /* the local frame: your orthonormal basis about N, */
    b: Vec3,
    n: Vec3,  /* z along N, */
    ng: Vec3, /* and the geometric normal */
    transmits: bool,
    variant: variant::Variant,
}

impl Bsdf {
    /// The BSDF at a hit: the material, the shading and geometric normals
    /// (ng facing the incoming ray, n on its side), dpdu (not used: every
    /// model here is isotropic, and the frame is your basis about n), and
    /// whether the ray arrived at the front of the surface (for a
    /// dielectric's sides).
    pub fn new(m: &RtMaterial, n: Vec3, ng: Vec3, _dpdu: Vec3, entering: bool) -> Self {
        let (t, b, n) = warp::orthonormal_basis(n);
        Self {
            t,
            b,
            n,
            ng,
            transmits: m.transmission > 0.,
            variant: variant::Variant::new(&m.clamped(), entering)
                .expect(&format!("Bsdf::new called with invalid material {:?}", m)),
        }
    }

    #[inline]
    fn to_local(&self, v: Vec3) -> Vec3 {
        Vec3::new(v.dot(self.t), v.dot(self.b), v.dot(self.n))
    }

    #[inline]
    fn to_world(&self, v: Vec3) -> Vec3 {
        self.t * v.x + self.b * v.y + self.n * v.z
    }

    /// The finite part of f (the pigment and the rough lobe); the deltas are sample()'s alone.
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Vec3 {
        let (lo, li) = (self.to_local(wo), self.to_local(wi));
        if !(lo.z > 0. && self.ng.dot(wo) > 0.) {
            return Vec3::zero();
        }
        if if li.z > 0. {
            !(self.ng.dot(wi) > 0.)
        } else {
            !(self.variant.can_all_refract() && self.ng.dot(wi) < 0.)
        } {
            return Vec3::zero();
        }
        self.variant.color(li, lo)
    }

    /// The density per steradian with which sample() draws a finite-density
    /// direction wi (the deltas' probabilities are not in it).
    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        let (lo, li) = (self.to_local(wo), self.to_local(wi));
        if !(lo.z > 0. && self.ng.dot(wo) > 0.) {
            return 0.;
        }
        if if li.z > 0. {
            !(self.ng.dot(wi) > 0.)
        } else {
            !(self.variant.can_all_refract() && self.ng.dot(wi) < 0.)
        } {
            return 0.;
        }
        self.variant.density(li, lo)
    }

    /// u1 picks the lobe, u2 the direction in it. None when no direction
    /// comes out (wo below the surface, a sample below the horizon).
    pub fn sample(&self, wo: Vec3, u1: f32, u2: Vec2) -> Option<BsdfSample> {
        let lo = self.to_local(wo);
        if !(lo.z > 0. && self.ng.dot(wo) > 0.) {
            return None;
        }
        let sample = self.variant.sample(lo, u1, u2);
        if !(sample.pdf > 0.) {
            return None;
        }
        let wi = self.to_world(sample.wi);
        if if sample.wi.z > 0. {
            !(self.ng.dot(wi) > 0.)
        } else {
            // only delta can refract in transmitting medium, unless otherwise stated
            !(((sample.delta && self.transmits) || self.variant.can_all_refract())
                && self.ng.dot(wi) < 0.)
        } {
            return None;
        }
        Some(BsdfSample {
            wi,
            f: sample.f,
            pdf: sample.pdf,
            delta: sample.delta,
        })
    }

    /// Whether any lobe is not a delta, so that next-event estimation can
    /// reach it (delta BSDFs skip NEE; HW4 handout).
    pub fn has_non_delta(&self) -> bool {
        !self.variant.alldelta()
    }

    /// The deltas' masses for wo, per channel, (reflected, transmitted):
    /// what a mirror or an interface reflects and what an interface
    /// transmits (the transmitted mass as power, without the (eta_i /
    /// eta_t)^2 of its radiance). For --bsdftest, which sums them with the
    /// finite part's albedo.
    #[cfg(test)]
    pub fn delta_masses(&self, wo: Vec3) -> (Vec3, Vec3) {
        self.variant.delta_masses(wo)
    }
}

#[cfg(test)]
mod test {
    //! bsdftest.rs: --bsdftest [N] (HW4 handout), given complete: the checks
    //! of each BSDF's energy and of its sampling against its pdf, N samples a
    //! row (default 400,000). For every model at several roughnesses and
    //! angles: the integrals of pdf and of f cos over the sphere by quadrature,
    //! the albedo against what the model must return (a white pigment under
    //! any coat exactly 1; without a closed form, the reference renderer's
    //! value within 1 percent), the samples' mean throughput (the albedo again,
    //! by Monte Carlo), and the chi-square test of the sampled directions against
    //! the pdf; then the transmissive materials, from both sides. It calls your
    //! Bsdf and your sampler by the names bsdf.rs and sampler.rs fix; your
    //! bsdf_test in rt.rs calls it.

    use super::{Bsdf, MIRROR_ALPHA};
    use crate::api::RtMaterial;
    use crate::options::Sampler;
    use crate::utils::ggx_albedo::{ggx_albedo, ggx_albedo_average};
    use crate::utils::samplers::AnySampler;
    use crate::utils::srgb_lum;
    use ultraviolet::Vec3;

    const PI: f32 = 3.14159265358979323846;

    /// The exact Fresnel reflectance of a smooth dielectric for unpolarized
    /// light arriving at cos(theta_i) from the side of index eta_i; 1 under
    /// total internal reflection. The table's Fresnel column.
    fn exact_fresnel(cos_theta_i: f32, eta_i: f32, eta_t: f32) -> f32 {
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

    /// ln Gamma(x) for x >= 1/2, by Lanczos's approximation (g = 7, nine
    /// terms), good to about 15 digits: what the chi-square p-value needs.
    fn ln_gamma(x: f64) -> f64 {
        const C: [f64; 9] = [
            0.99999999999980993,
            676.5203681218851,
            -1259.1392167224028,
            771.32342877765313,
            -176.61502916214059,
            12.507343278686905,
            -0.13857109526572012,
            9.9843695780195716e-6,
            1.5056327351493116e-7,
        ];
        let x = x - 1.0;
        let t = x + 7.5;
        let mut a = C[0];
        for (i, c) in C.iter().enumerate().skip(1) {
            a += c / (x + i as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }

    /// Q(a, x), the regularized upper incomplete gamma function, for the
    /// chi-square p-value (Numerical Recipes, 6.2).
    fn gamma_q(a: f64, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        let front = (-x + a * x.ln() - ln_gamma(a)).exp();
        if x < a + 1.0 {
            let mut term = 1.0 / a;
            let mut total = term;
            let mut ap = a;
            let mut i = 0;
            while i < 100000 && term.abs() > total.abs() * 1e-15 {
                ap += 1.0;
                term *= x / ap;
                total += term;
                i += 1;
            }
            return (1.0 - total * front).max(0.0);
        }
        let tiny = 1e-300;
        let mut bb = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / bb;
        let mut h = d;
        for i in 1..100000 {
            let an = -(i as f64) * (i as f64 - a);
            bb += 2.0;
            d = an * d + bb;
            if d.abs() < tiny {
                d = tiny;
            }
            c = bb + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-15 {
                break;
            }
        }
        front * h
    }

    /// Pearson's chi-square over bins pooled from the least expected up until
    /// each pool expects at least 5: (the p-value, the statistic, the degrees
    /// of freedom). Bins expecting nothing must hold nothing, or the test
    /// fails outright (p = 0).
    fn chi_square_p(observed: &[f64], expected: &[f64]) -> (f64, f64, i32) {
        let mut bins: Vec<(f64, f64)> = Vec::new(); /* (expected, observed) */
        for i in 0..observed.len() {
            if expected[i] <= 1e-9 {
                if observed[i] > 0.0 {
                    return (0.0, f64::INFINITY, 0);
                }
                continue;
            }
            bins.push((expected[i], observed[i]));
        }
        /* By the expected count alone, ties in bin order (sort_by is stable): a
         * pool must not be chosen by what it holds. (Sorting the pairs would
         * put equally expected bins in the order of their counts, the empty
         * ones together, and a distribution symmetric about the normal, whose
         * rings of bins tie, would fail at a low N.) */
        bins.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut pooled: Vec<(f64, f64)> = Vec::new();
        let (mut e, mut o) = (0.0, 0.0);
        for bin in &bins {
            e += bin.0;
            o += bin.1;
            if e >= 5.0 {
                pooled.push((e, o));
                e = 0.0;
                o = 0.0;
            }
        }
        if e > 0.0 {
            if let Some(last) = pooled.last_mut() {
                last.0 += e;
                last.1 += o;
            } else {
                pooled.push((e, o));
            }
        }
        let mut stat = 0.0;
        for p in &pooled {
            stat += (p.1 - p.0) * (p.1 - p.0) / p.0;
        }
        let dof = pooled.len() as i32 - 1;
        let p = if dof > 0 {
            gamma_q(dof as f64 / 2.0, stat / 2.0)
        } else {
            1.0
        };
        (p, stat, dof)
    }

    /// A number as C's "%.3g" prints it: three significant digits, in
    /// scientific notation below 1e-4 and from 1000 up, trailing zeros dropped.
    fn g3(x: f64) -> String {
        if x.is_nan() {
            return "nan".to_string();
        }
        if x.is_infinite() {
            return if x > 0.0 { "inf" } else { "-inf" }.to_string();
        }
        if x == 0.0 {
            return "0".to_string();
        }
        let scientific = format!("{:.2e}", x);
        let (mantissa, exponent) = scientific.split_once('e').expect("an exponent");
        let exponent: i32 = exponent.parse().expect("an integer exponent");
        if exponent < -4 || exponent >= 3 {
            let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
            return format!(
                "{}e{}{:02}",
                mantissa,
                if exponent < 0 { '-' } else { '+' },
                exponent.abs()
            );
        }
        let fixed = format!("{:.*}", (2 - exponent) as usize, x);
        if fixed.contains('.') {
            fixed
                .trim_end_matches('0')
                .trim_end_matches('.')
                .to_string()
        } else {
            fixed
        }
    }

    /// One opaque model to test: the material, and the albedo expected at each
    /// of the four angles, the finite part by quadrature plus the mirror's
    /// mass. A white pigment under any coat expects exactly 1; the conductor
    /// at alpha 1, F0 1 expects the closed form 1 - mu ln((1 + mu) / mu); a
    /// model without a closed form expects the reference renderer's albedo,
    /// and passes within the tolerance plus the fraction `relative` of it.
    struct BsdfCase {
        model: &'static str,
        m: RtMaterial,
        expect: [f64; 4],
        tolerance: f64,
        relative: f64,
        /// alpha under 0.02: the lobe is narrower than the quadrature's cells,
        /// so only the Monte Carlo mean is judged (the quadrature columns are
        /// printed as they come out)
        mc_only: bool,
    }

    const ANGLES: [f32; 4] = [0.0, 30.0, 60.0, 80.0];

    /// The chi-square test's significance level per case. With some hundred
    /// cases a correct BSDF still fails one run in about a hundred by chance,
    /// with p a little below this; a mistake gives p near 0 at every seed.
    const CHI2_ALPHA: f64 = 1e-4;

    /// A model without a closed form expects the reference renderer's own
    /// number (the tables above run_bsdf_test) and passes within this fraction
    /// of it: a BSDF written to the HW4 handout's model returns the same
    /// number, and a black or a dark one fails.
    const MATCH: f64 = 0.01;

    /// The chi-square grid over the sphere, 3 x 3 degree bins in (theta, phi).
    const BINS_T: usize = 60;
    const BINS_P: usize = 120;

    /// The quadrature of a BSDF's finite part at wo over the sphere, in
    /// (theta, phi): the integrals of pdf and of f cos (luminance), and the pdf
    /// binned on the chi-square grid when bins is given.
    fn integrate_finite(
        bsdf: &Bsdf,
        wo: Vec3,
        mut bins: Option<&mut Vec<f64>>,
        below_scale: f64,
    ) -> (f64, f64) {
        const SUB_T: usize = 60; /* 0.05 x 0.25 degree cells inside 3 x 3 degree bins */
        const SUB_P: usize = 12;
        let (n_t, n_p) = (BINS_T * SUB_T, BINS_P * SUB_P);
        let (mut pdf_integral, mut albedo) = (0.0f64, 0.0f64);
        for i in 0..n_t {
            let theta = (i as f64 + 0.5) * PI as f64 / n_t as f64;
            let d_omega = theta.sin() * (PI / n_t as f32) as f64 * (2.0 * PI / n_p as f32) as f64;
            let (z, s) = (theta.cos() as f32, theta.sin() as f32);
            for j in 0..n_p {
                let phi = (j as f64 + 0.5) * 2.0 * PI as f64 / n_p as f64;
                let wi = Vec3::new(s * phi.cos() as f32, s * phi.sin() as f32, z);
                let p = bsdf.pdf(wo, wi) as f64;
                pdf_integral += p * d_omega;
                albedo += (srgb_lum(bsdf.eval(wo, wi)) * z.abs()) as f64
                    * d_omega
                    * if z < 0.0 { below_scale } else { 1.0 };
                if let Some(bins) = bins.as_deref_mut() {
                    bins[(i / SUB_T) * BINS_P + j / SUB_P] += p * d_omega;
                }
            }
        }
        (pdf_integral, albedo)
    }

    /// The chi-square bin of a direction, by its polar angle from +z and its
    /// azimuth.
    fn bin_of(wi: Vec3) -> usize {
        let theta = wi.z.max(-1.0).min(1.0).acos() as f64;
        let mut phi = wi.y.atan2(wi.x) as f64;
        if phi < 0.0 {
            phi += (2.0 * PI) as f64;
        }
        let mut bi = ((theta / PI as f64 * BINS_T as f64) as usize).min(BINS_T - 1);
        /* A direction a hair above the horizon has an angle that rounds to
         * pi / 2. It still belongs to the upper half's last ring, where the
         * pdf put it, and one a hair below to the lower half's first. */
        if wi.z > 0.0 {
            bi = bi.min(BINS_T / 2 - 1);
        } else if wi.z < 0.0 {
            bi = bi.max(BINS_T / 2);
        }
        let bj = ((phi / (2.0 * PI) as f64 * BINS_P as f64) as usize).min(BINS_P - 1);
        bi * BINS_P + bj
    }

    /// One opaque BSDF at one angle: the integrals above; the albedo, finite
    /// part plus the mirror's mass, against what the case expects; the fraction
    /// of samples sample() refuses against the pdf's missing mass; the mean
    /// throughput of the samples (f cos / pdf, deltas included), which is the
    /// albedo again by Monte Carlo; and the chi-square test of the sampled
    /// directions against the pdf.
    fn test_one(c: &BsdfCase, angle: usize, count: i32, seed: u64) -> bool {
        let n = Vec3::new(0.0, 0.0, 1.0);
        let bsdf = Bsdf::new(&c.m, n, n, Vec3::new(0.0, 0.0, 0.0), true);
        let to = ANGLES[angle] * PI / 180.0;
        let wo = Vec3::new(to.sin(), 0.0, to.cos());

        let mut expected = vec![0.0f64; BINS_T * BINS_P];
        let (pdf_integral, finite) = integrate_finite(&bsdf, wo, Some(&mut expected), 1.0);
        let (reflected, _transmitted) = bsdf.delta_masses(wo);
        let albedo = finite + srgb_lum(reflected) as f64;

        let mut observed = vec![0.0f64; expected.len()];
        let (mut refused, mut deltas) = (0, 0);
        let mut throughput = 0.0f64;
        for k in 0..count {
            let sampler = AnySampler::pixel(k as _, 1, 0, 1, seed, Sampler::Independent);
            let u1 = sampler.next1();
            let u2 = sampler.next2();
            let Some(bs) = bsdf.sample(wo, u1, u2) else {
                refused += 1;
                continue;
            };
            throughput += (srgb_lum(bs.f) * bs.wi.z.abs() / bs.pdf) as f64;
            if bs.delta {
                deltas += 1; /* the mirror: not on the pdf's grid */
                continue;
            }
            observed[bin_of(bs.wi)] += 1.0;
        }
        for e in expected.iter_mut() {
            *e *= count as f64;
        }
        let (p, stat, dof) = chi_square_p(&observed, &expected);
        throughput /= count as f64;

        /* The refused fraction is a binomial proportion: within 4 standard
         * errors of the pdf's missing mass. A mirror coat's samples are in
         * neither the pdf nor the refusals, so their share comes out first. */
        let lost_finite = (1.0 - pdf_integral - deltas as f64 / count as f64).max(0.0);
        let refused_fraction = refused as f64 / count as f64;
        let se = ((lost_finite * (1.0 - lost_finite)).max(1e-12) / count as f64).sqrt();
        let lost_ok = (refused_fraction - lost_finite).abs() <= 4.0 * se + 3e-3;
        let expect = c.expect[angle];
        let tolerance = c.tolerance + c.relative * expect;
        let albedo_ok = (albedo - expect).abs() <= tolerance;
        let mc_ok = (throughput - expect).abs() <= tolerance + 0.01;
        let ok = if c.mc_only {
            mc_ok
        } else {
            pdf_integral <= 1.002 && albedo_ok && mc_ok && lost_ok && p > CHI2_ALPHA
        };
        println!(
            "{:<11} {:5.2} {:5.0}   {:7.4}  {:7.4} {:7.4}   {:7.4} {:7.4}  {:7.4}   {:8.1} {:5} {:>9}   {}{}",
            c.model,
            c.m.roughness as f64,
            ANGLES[angle] as f64,
            pdf_integral,
            lost_finite,
            refused_fraction,
            albedo,
            expect,
            throughput,
            stat,
            dof,
            g3(p),
            if ok { "PASS" } else { "FAIL" },
            if c.mc_only {
                " (MC mean only: the lobe is narrower than the quadrature's cells)"
            } else {
                ""
            }
        );
        ok
    }

    /// A transmissive material at one side and angle: the exact Fresnel term,
    /// the finite part by quadrature (the pigment; a rough interface's
    /// reflection and transmission too, the transmitted radiance scaled to
    /// power by (eta_t / eta_i)^2) and the two deltas' masses when the interface
    /// is smooth, the transmitted one as power; their sum against what the case
    /// expects (1 for a white pigment under specular 1 at any transmission;
    /// for every other material the reference renderer's total: a rough
    /// interface loses to masking like the conductor); the same sum by Monte
    /// Carlo from the samples' throughputs; the fraction reflected; and for a
    /// rough interface the chi-square test of the sampled directions against
    /// the pdf over the whole sphere and the refused fraction against the
    /// pdf's missing mass, as test_one does. row is the side and angle: 0 to 4
    /// outside, 5 to 9 inside.
    struct DielectricCase {
        model: &'static str,
        m: RtMaterial,
        /// the ten power totals the reference renderer returns, outside at the
        /// five angles and then inside, matched within MATCH and the 0.003 of
        /// the quadrature and the rough coat's lookup; None: exactly 1 at
        /// every angle and side
        expect: Option<&'static [f64; 10]>,
    }

    fn test_dielectric(
        c: &DielectricCase,
        entering: bool,
        degrees: f32,
        row: usize,
        count: i32,
        seed: u64,
    ) -> bool {
        let n = Vec3::new(0.0, 0.0, 1.0);
        let bsdf = Bsdf::new(&c.m, n, n, Vec3::new(0.0, 0.0, 0.0), entering);
        let to = degrees * PI / 180.0;
        let wo = Vec3::new(to.sin(), 0.0, to.cos());
        let (eta_i, eta_t) = if entering {
            (1.0, c.m.ior)
        } else {
            (c.m.ior, 1.0)
        };
        let fresnel = exact_fresnel(to.cos(), eta_i, eta_t);
        let rough = c.m.roughness * c.m.roughness >= MIRROR_ALPHA;
        let eta_scale = (eta_t / eta_i) as f64 * (eta_t / eta_i) as f64; /* radiance to power across the interface */

        let mut expected = vec![0.0f64; BINS_T * BINS_P];
        let (pdf_integral, finite) = integrate_finite(
            &bsdf,
            wo,
            if rough { Some(&mut expected) } else { None },
            eta_scale,
        );
        let (reflected, transmitted) = bsdf.delta_masses(wo);
        let total = finite + srgb_lum(reflected) as f64 + srgb_lum(transmitted) as f64;

        let mut observed = vec![0.0f64; expected.len()];
        let (mut reflects, mut refused, mut deltas) = (0, 0, 0);
        let (mut power, mut power2) = (0.0f64, 0.0f64);
        for k in 0..count {
            let sampler = AnySampler::pixel(k as _, 2, 0, 1, seed, Sampler::Independent);
            let u1 = sampler.next1();
            let u2 = sampler.next2();
            let Some(bs) = bsdf.sample(wo, u1, u2) else {
                refused += 1;
                continue;
            };
            let mut w = (srgb_lum(bs.f) * bs.wi.z.abs() / bs.pdf) as f64;
            if bs.wi.z < 0.0 {
                w *= eta_scale;
            }
            if bs.wi.z > 0.0 && (bs.delta || rough) {
                reflects += 1;
            }
            power += w;
            power2 += w * w;
            if bs.delta {
                deltas += 1;
                continue;
            }
            if rough {
                observed[bin_of(bs.wi)] += 1.0;
            }
        }
        let mc = power / count as f64;
        let se = ((power2 / count as f64 - mc * mc).max(0.0) / count as f64).sqrt();
        let fraction = reflects as f64 / count as f64;
        let expect = match c.expect {
            Some(totals) => totals[row],
            None => 1.0,
        };
        let total_ok = (total - expect).abs()
            <= if c.expect.is_some() {
                0.003 + MATCH * expect
            } else {
                1e-3
            };
        let mc_ok = (mc - total).abs() <= 4.0 * se + 1e-3;
        let mut ok = pdf_integral <= 1.002 && total_ok && mc_ok;
        let mut tail = String::new();
        if rough {
            for e in expected.iter_mut() {
                *e *= count as f64;
            }
            let (p, stat, dof) = chi_square_p(&observed, &expected);
            let lost_finite = (1.0 - pdf_integral - deltas as f64 / count as f64).max(0.0);
            let refused_fraction = refused as f64 / count as f64;
            let se2 = ((lost_finite * (1.0 - lost_finite)).max(1e-12) / count as f64).sqrt();
            let lost_ok = (refused_fraction - lost_finite).abs() <= 4.0 * se2 + 3e-3;
            ok = ok && lost_ok && p > CHI2_ALPHA;
            tail = format!(
                "   chi2 {:8.1} dof {:4} p {:>9}  refused {:.4} of {:.4} missing",
                stat,
                dof,
                g3(p),
                refused_fraction,
                lost_finite
            );
        }
        println!(
            "{:<9} {:5.2} {:<7} {:5.0}   {:7.4}   {:7.4} {:7.4} {:7.4}   {:7.4} {:7.4}   {:7.4}   {:7.4}   {}{}",
            c.model,
            c.m.roughness as f64,
            if entering { "outside" } else { "inside" },
            degrees as f64,
            fresnel as f64,
            srgb_lum(reflected) as f64,
            srgb_lum(transmitted) as f64,
            finite,
            total,
            expect,
            mc,
            fraction,
            if ok { "PASS" } else { "FAIL" },
            tail
        );
        ok
    }

    /* What the reference renderer returns where the model has no closed form
     * (the HW4 handout's model, by the quadrature above): the opaque models'
     * albedos at 0, 30, 60 and 80 degrees, and the transmissive materials'
     * totals outside at 0, 30, 45, 60 and 80 degrees and then inside. Your
     * BSDF returns the same numbers, within MATCH. */
    const CONDUCTOR: [[f64; 4]; 4] = [
        [0.9983, 0.9980, 0.9955, 0.9681], /* roughness 0.2 */
        [0.9819, 0.9785, 0.9543, 0.8819], /* 0.35 */
        [0.9158, 0.9041, 0.8573, 0.8556], /* 0.5 */
        [0.6269, 0.6280, 0.6632, 0.7889], /* 0.75 */
    ];
    const COATED: [[f64; 4]; 3] = [
        [0.9991, 0.9990, 0.9977, 0.9844], /* roughness 0.2 */
        [0.9580, 0.9521, 0.9286, 0.9281], /* 0.5 */
        [0.6534, 0.6676, 0.7253, 0.8341], /* 1 */
    ];
    const DARK: [f64; 4] = [0.2317, 0.2318, 0.2561, 0.4218];
    const BLACK_HALF: [f64; 10] = [
        0.5200, 0.5208, 0.5251, 0.5446, 0.6939, 0.5200, 0.5276, 1.0000, 1.0000, 1.0000,
    ];
    const HONEY_HALF: [f64; 10] = [
        0.6906, 0.6911, 0.6939, 0.7064, 0.8026, 0.6906, 0.6955, 1.0000, 1.0000, 1.0000,
    ];
    const DULL_HALF: [f64; 10] = [
        0.9600, 0.9585, 0.9498, 0.9108, 0.6123, 0.9600, 0.9448, 0.0000, 0.0000, 0.0000,
    ];
    const INDEX_ONE: [f64; 10] = [
        0.9000, 0.9000, 0.9000, 0.9000, 0.9000, 0.9000, 0.9000, 0.9000, 0.9000, 0.9000,
    ];
    const FROST_20: [f64; 10] = [
        1.0002, 0.9997, 0.9995, 0.9988, 0.9826, 0.9985, 0.9978, 0.9949, 0.9947, 0.9661,
    ];
    const FROST_35: [f64; 10] = [
        0.9983, 0.9973, 0.9951, 0.9885, 0.9361, 0.9833, 0.9774, 0.9576, 0.9455, 0.8641,
    ];
    const FROST_50: [f64; 10] = [
        0.9921, 0.9880, 0.9797, 0.9608, 0.9128, 0.9292, 0.9064, 0.8642, 0.8271, 0.7955,
    ];
    const FROST_100: [f64; 10] = [
        0.8933, 0.8545, 0.8022, 0.7422, 0.7086, 0.4171, 0.4550, 0.4949, 0.5128, 0.4969,
    ];
    const FROST_HALF: [f64; 10] = [
        0.9961, 0.9958, 0.9952, 0.9934, 0.9704, 0.9921, 0.9904, 0.9846, 0.9817, 0.9435,
    ];
    const HONEY_FROST: [f64; 10] = [
        0.6880, 0.6884, 0.6909, 0.7012, 0.7433, 0.6858, 0.7027, 0.9221, 0.9714, 0.9228,
    ];
    const WATER: [f64; 10] = [
        0.6530, 0.6521, 0.6527, 0.6557, 0.6785, 0.6522, 0.6522, 0.6661, 0.7478, 0.7389,
    ];

    /// A material from its albedo, specular, roughness, metallic, transmission
    /// and ior, with no emission.
    const fn material(
        albedo: Vec3,
        specular: Vec3,
        roughness: f32,
        metallic: f32,
        transmission: f32,
        ior: f32,
    ) -> RtMaterial {
        RtMaterial {
            albedo,
            specular,
            roughness,
            metallic,
            transmission,
            ior,
            emission: Vec3::broadcast(0.),
        }
    }

    /// The sample count (default 400,000, overridable with `BSDF_TEST_N`).
    fn test_count() -> i32 {
        std::env::var("BSDF_TEST_N")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(400000)
    }

    /// The sample seed (default 0, overridable with `BSDF_TEST_SEED`), so a
    /// lone chi-square failure can be retried with another seed.
    fn test_seed() -> u64 {
        std::env::var("BSDF_TEST_SEED")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0)
    }

    /// The HW4 handout's BSDF test: every opaque model at several roughnesses
    /// and angles, N samples each (default 400,000), the white pigments
    /// expecting exactly 1, the closed form at alpha 1, F0 1, the other
    /// models the reference renderer's albedo; then the transmissive
    /// materials, the smooth interface's deltas and the pigment under it,
    /// from both sides.
    #[test]
    fn bsdf_test() {
        let count = test_count();
        let seed = test_seed();

        const ONE: [f64; 4] = [1.0; 4];
        const HALF: [f64; 4] = [0.5; 4];
        let mut closed_form = [0.0f64; 4];
        for a in 0..4 {
            let mu = (ANGLES[a] * PI / 180.0).cos() as f64;
            closed_form[a] = 1.0 - mu * ((1.0 + mu) / mu).ln(); /* E_s at alpha 1, F = 1 */
        }
        let mut cases: Vec<BsdfCase> = Vec::new();
        let mut add = |model: &'static str,
                       m: RtMaterial,
                       expect: [f64; 4],
                       tolerance: f64,
                       relative: f64| {
            /* The quadrature's cells are 0.05 x 0.25 degrees; a lobe of alpha
             * under 0.02 (about a degree wide) is not resolved by them, and
             * its rows are judged by the Monte Carlo mean alone. */
            let alpha = m.roughness * m.roughness;
            let mc_only = m.specular[0] > 0.0 && alpha >= MIRROR_ALPHA && alpha < 0.02;
            cases.push(BsdfCase {
                model,
                m,
                expect,
                tolerance,
                relative,
                mc_only,
            });
        };
        /* The table's lookup is good to 0.005; the quadrature here to about
         * 0.001. */
        const TABLE: f64 = 0.006;
        const EXACT: f64 = 0.002;
        let (black, white, grey) = (Vec3::zero(), Vec3::one(), Vec3::broadcast(0.5));
        let f04 = Vec3::broadcast(0.04);
        add(
            "lambert",
            material(white, black, 1.0, 0.0, 0.0, 1.5),
            ONE,
            EXACT,
            0.0,
        );
        add(
            "lambert",
            material(grey, black, 0.3, 0.0, 0.0, 1.5),
            HALF,
            EXACT,
            0.0,
        );
        const CONDUCTOR_ROUGHNESS: [f32; 4] = [0.2, 0.35, 0.5, 0.75];
        for i in 0..4 {
            /* no closed form: the reference renderer's albedo */
            add(
                "conductor",
                material(black, white, CONDUCTOR_ROUGHNESS[i], 1.0, 0.0, 1.5),
                CONDUCTOR[i],
                EXACT,
                MATCH,
            );
        }
        add(
            "conductor",
            material(black, white, 1.0, 1.0, 0.0, 1.5),
            closed_form,
            EXACT,
            0.0,
        ); /* 1 - mu ln((1 + mu) / mu) */
        const COATED_ROUGHNESS: [f32; 3] = [0.2, 0.5, 1.0];
        for i in 0..3 {
            add(
                "coated",
                material(grey, white, COATED_ROUGHNESS[i], 0.0, 0.0, 1.5),
                COATED[i],
                EXACT,
                MATCH,
            );
        }
        for r in [0.1, 0.15, 0.2, 0.5, 1.0] {
            /* the white pigment under a 0.04 coat: exactly 1 */
            add(
                "white/04",
                material(white, f04, r, 0.0, 0.0, 1.5),
                ONE,
                TABLE,
                0.0,
            );
        }
        for r in [0.2, 1.0] {
            /* under a fully reflecting rough coat: the pigment supplies the loss */
            add(
                "white/1",
                material(white, white, r, 0.0, 0.0, 1.5),
                ONE,
                TABLE,
                0.0,
            );
        }
        add(
            "white/04",
            material(white, f04, 0.0, 0.0, 0.0, 1.5),
            ONE,
            EXACT,
            0.0,
        ); /* the mirror coat */
        add(
            "white/1",
            material(white, white, 0.0, 0.0, 0.0, 1.5),
            ONE,
            EXACT,
            0.0,
        ); /* nothing reaches the pigment */
        add(
            "white/rgb",
            material(white, Vec3::new(1.0, 0.5, 0.0), 0.0, 0.0, 0.0, 1.5),
            ONE,
            EXACT,
            0.0,
        ); /* a channel at each endpoint */
        add(
            "white/rgb",
            material(white, Vec3::new(1.0, 0.5, 0.0), 0.5, 0.0, 0.0, 1.5),
            ONE,
            TABLE,
            0.0,
        );
        add(
            "dark/04",
            material([0.2; 3].into(), f04, 0.3, 0.0, 0.0, 1.5),
            DARK,
            EXACT,
            MATCH,
        );
        add(
            "white/04",
            material(white, f04, 0.032, 0.0, 0.0, 1.5),
            ONE,
            TABLE,
            0.0,
        ); /* just above the mirror threshold */
        add(
            "white/04",
            material(white, f04, 0.031, 0.0, 0.0, 1.5),
            ONE,
            EXACT,
            0.0,
        ); /* just below it */

        print!(
            "Opaque BSDFs: the integrals of pdf and of f cos (luminance) over the sphere by quadrature, the\n\
         pdf's missing mass against the fraction of samples refused, the albedo (f cos plus a mirror's\n\
         mass) against what the model expects, the mean throughput of {} samples (the albedo again,\n\
         by Monte Carlo), and the chi-square test of the sampled directions against the pdf. A white\n\
         pigment under any coat returns exactly 1; the conductor at roughness 1 the closed form\n\
         1 - mu ln((1 + mu) / mu) (0.3069 head on); the other conductors, the grey pigment under a coat\n\
         (coated, dark/04) the reference renderer's albedo, which yours must match within 1 percent.\n\n",
            count
        );
        println!(
            "model       rough theta   int pdf  missing refused    albedo  expect   MC mean       chi2   dof         p"
        );
        let mut failed = 0;
        for c in &cases {
            for a in 0..4 {
                if !test_one(c, a, count, seed) {
                    failed += 1;
                }
            }
        }

        /* The table and the coupling at the closed form: E_s(1) and Ebar at
         * alpha 1, F0 1 straight from the lookup. */
        {
            let e1 = ggx_albedo(1.0, 1.0, Vec3::one()).x as f64;
            let ebar = ggx_albedo_average(1.0, Vec3::one()).x as f64;
            let ln2 = 2.0f64.ln();
            println!(
                "\nThe table at roughness 1, F0 1: E_s(1) {:.5} (closed form 1 - ln 2 = {:.5}), Ebar {:.5} (4/3 (1 - ln 2) = \
             {:.5}); 1 - Ebar = {:.4}, the denominator of a fully reflecting rough coat, far from 0",
                e1,
                1.0 - ln2,
                ebar,
                4.0 / 3.0 * (1.0 - ln2),
                1.0 - ebar
            );
            if (e1 - (1.0 - ln2)).abs() > 0.003 || (ebar - 4.0 / 3.0 * (1.0 - ln2)).abs() > 0.003 {
                println!("  FAIL: the table disagrees with the closed form");
                failed += 1;
            }
        }

        /* Transmissive materials: the pigment by quadrature, the deltas' masses
         * (transmission as power), and the samples' throughputs. */
        let honey = Vec3::new(0.9f32, 0.6, 0.1);
        let glass = [
            DielectricCase {
                model: "glass",
                m: material(black, white, 0.0, 0.0, 1.0, 1.5),
                expect: None,
            },
            DielectricCase {
                model: "blend/.5",
                m: material(white, white, 0.0, 0.0, 0.5, 1.5),
                expect: None,
            },
            DielectricCase {
                model: "blend/.001",
                m: material(white, white, 0.0, 0.0, 0.001, 1.5),
                expect: None,
            },
            DielectricCase {
                model: "blend/.999",
                m: material(white, white, 0.0, 0.0, 0.999, 1.5),
                expect: None,
            },
            DielectricCase {
                model: "black/.5",
                m: material(black, white, 0.0, 0.0, 0.5, 1.5),
                expect: Some(&BLACK_HALF),
            },
            DielectricCase {
                model: "honey/.5",
                m: material(honey, white, 0.0, 0.0, 0.5, 1.5),
                expect: Some(&HONEY_HALF),
            },
            /* specular 0: the reflection taken away */
            DielectricCase {
                model: "dull/.5",
                m: material(white, black, 0.0, 0.0, 0.5, 1.5),
                expect: Some(&DULL_HALF),
            },
            DielectricCase {
                model: "blend/1.1",
                m: material(white, white, 0.0, 0.0, 0.5, 1.1),
                expect: None,
            },
            /* index 1, as the picture glass of BarbershopSunOnly: the given
             * frosted glass refuses it whatever the roughness, so it is the
             * smooth interface with F = 0. Nothing is reflected, 0.8 goes
             * straight through, and the grey pigment returns the rest, 0.2 x 0.5. */
            DielectricCase {
                model: "ior1/.8",
                m: material([0.5; 3].into(), white, 0.49, 0.0, 0.8, 1.0),
                expect: Some(&INDEX_ONE),
            },
            /* rough interfaces: plain frosted glass at four roughnesses, under
             * 1 (masking's loss, as the conductor's), a white pigment under a
             * rough interface, honey, and water seen at a pool's angles */
            DielectricCase {
                model: "frost",
                m: material(black, white, 0.2, 0.0, 1.0, 1.5),
                expect: Some(&FROST_20),
            },
            DielectricCase {
                model: "frost",
                m: material(black, white, 0.35, 0.0, 1.0, 1.5),
                expect: Some(&FROST_35),
            },
            DielectricCase {
                model: "frost",
                m: material(black, white, 0.5, 0.0, 1.0, 1.5),
                expect: Some(&FROST_50),
            },
            DielectricCase {
                model: "frost",
                m: material(black, white, 1.0, 0.0, 1.0, 1.5),
                expect: Some(&FROST_100),
            },
            DielectricCase {
                model: "frost/.5",
                m: material(white, white, 0.3, 0.0, 0.5, 1.5),
                expect: Some(&FROST_HALF),
            },
            DielectricCase {
                model: "honeyfr",
                m: material(honey, white, 0.3, 0.0, 0.5, 1.5),
                expect: Some(&HONEY_FROST),
            },
            DielectricCase {
                model: "water",
                m: material(black, [0.75; 3].into(), 0.16, 0.0, 0.65, 1.33),
                expect: Some(&WATER),
            },
        ];
        print!(
            "\nTransmissive materials, ior as given: the exact Fresnel term F at wo; the masses of the two deltas\n\
         (ks F reflected, kt (1 - F) transmitted, as power) and the finite part's albedo by quadrature (the\n\
         pigment; a rough interface's reflection and transmission too, the latter as power); their sum\n\
         against what the model expects (a white pigment under a smooth interface of specular 1 totals 1\n\
         at every transmission, from both sides, total internal reflection included; every other\n\
         material the reference renderer's total, which yours must match within 1 percent and the 0.003\n\
         of the quadrature and the rough coat's lookup); the\n\
         same by Monte Carlo (the samples' throughputs, the refracted ones scaled to\n\
         power); the fraction reflected; for a rough interface the chi-square test of the sampled\n\
         directions against the pdf over the sphere, and the refused fraction against the pdf's missing\n\
         mass.\n\n"
        );
        println!(
            "model     rough side    theta   Fresnel   reflect transmit  finite     total expect   MC mean   reflected"
        );
        const GLASS_ANGLES: [f32; 5] = [0.0, 30.0, 45.0, 60.0, 80.0];
        for c in &glass {
            for side in 0..2 {
                for a in 0..5 {
                    if !test_dielectric(c, side == 0, GLASS_ANGLES[a], side * 5 + a, count, seed) {
                        failed += 1;
                    }
                }
            }
        }

        println!(
            "\n{}",
            if failed > 0 {
                "SOME TESTS FAILED (a lone chi-square failure with p near 1e-4 can be chance: rerun with another BSDF_TEST_SEED)"
            } else {
                "all pass"
            }
        );
        assert_eq!(failed, 0, "{} BSDF test(s) failed", failed);
    }
}

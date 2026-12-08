//! options.rs: the options the command line sets (cmdline.rs) and the renderer
//! reads at rtWorldEnd, and RT_HOMEWORK. Every option overrides what the
//! scene file set, so the benchmark and the studies can be scripted without
//! editing scenes; the "unset" value means "as the scene said". Complete;
//! the twin of the C++ kit's options.h. Nothing to change here but
//! RT_HOMEWORK, once per homework.

use std::num::NonZeroU16;
use std::sync::RwLock;

/// Arbitrary Output Variables
pub mod aov {
    #[repr(u8)]
    #[derive(Clone, Copy)]
    pub enum AOV {
        /// Screen Ray Direction (raydir)
        WDIR = 0,
        /// Hit Vertex / Material Color (albedo)
        COLOR = 1,
        /// Hit Normal (ng)
        WNORM = 2,
        /// Hit Shading Normal (normal)
        NORM = 3,
        /// Hit Depth (depth)
        T = 4,
        /// Hit UV (uv)
        UV = 5,
        /// Hit NEE Shadow Ray Proportion
        SHADOW = 6,
        /// Screen Ray BVH Cost
        #[cfg(all(debug_assertions, feature = "bvh"))]
        COST = 7,
    }

    impl Into<AOVs> for AOV {
        fn into(self) -> AOVs {
            AOVs(1 << self as u8)
        }
    }

    impl<'a> TryFrom<&'a str> for AOV {
        type Error = &'a str;

        fn try_from(value: &'a str) -> Result<Self, Self::Error> {
            Ok(match value {
                "raydir" => Self::WDIR,
                "albedo" => Self::COLOR,
                "ng" => Self::WNORM,
                "normal" => Self::NORM,
                "depth" => Self::T,
                "uv" => Self::UV,
                "shadow" => Self::SHADOW,
                "cost" => Self::COST,
                _ => return Err(value),
            })
        }
    }

    impl core::fmt::Debug for AOV {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(match self {
                Self::WDIR => "raydir",
                Self::COLOR => "albedo",
                Self::WNORM => "ng",
                Self::NORM => "normal",
                Self::T => "depth",
                Self::UV => "uv",
                Self::SHADOW => "shadow",
                Self::COST => "cost",
            })
        }
    }

    #[derive(PartialEq, Eq)]
    pub struct AOVs(u8);

    impl AOVs {
        #[inline]
        pub const fn default() -> Self {
            AOVs(0)
        }

        #[inline]
        pub const fn beauty(&self) -> bool {
            self.0 == 0
        }

        pub fn list(&self) -> impl IntoIterator<Item = AOV> {
            [
                AOV::WDIR,
                AOV::COLOR,
                AOV::WNORM,
                AOV::NORM,
                AOV::T,
                AOV::UV,
                AOV::SHADOW,
                AOV::COST,
            ]
            .into_iter()
            .filter(move |aov| self & *aov)
        }
    }

    impl core::ops::BitAnd<AOV> for &AOVs {
        type Output = bool;

        #[inline]
        fn bitand(self, rhs: AOV) -> Self::Output {
            let rhs: AOVs = rhs.into();
            self.0 & rhs.0 != 0
        }
    }

    impl<'a> TryFrom<&'a str> for AOVs {
        type Error = &'a str;

        fn try_from(value: &'a str) -> Result<Self, Self::Error> {
            let mut aov = 0;
            for value in value.split(",") {
                let rhs: AOVs = AOV::try_from(value)?.into();
                aov |= rhs.0
            }
            Ok(Self(aov))
        }
    }

    impl core::fmt::Debug for AOVs {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.0 == 0 {
                return f.debug_list().entry(&"none").finish();
            }
            let mut f = f.debug_list();
            for aov in self.list() {
                f.entry(&aov);
            }
            f.finish()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Debug)]
pub enum Integrator {
    /// Whitted 1980
    Whitted = 2,
    /// Cook, Porter and Carpenter 1984 (distributed raytracing)
    Cook = 3,
    /// Kajiya 1986 (path tracing)
    Kajiya = 4,
}

impl Integrator {
    #[inline]
    pub const fn default() -> Self {
        Self::Kajiya
    }

    #[inline]
    pub const fn folder(&self) -> &str {
        match self {
            Integrator::Whitted => "1_Whitted",
            Integrator::Cook => "2_Cook",
            Integrator::Kajiya => "3_Kajiya",
        }
    }
}

impl<'a> TryFrom<&'a str> for Integrator {
    type Error = &'a str;

    fn try_from(value: &'a str) -> Result<Self, Self::Error> {
        Ok(match value {
            "whitted" => Self::Whitted,
            "cook" => Self::Cook,
            "kajiya" => Self::Kajiya,
            _ => return Err(value),
        })
    }
}

impl ToString for Integrator {
    fn to_string(&self) -> String {
        match self {
            Self::Whitted => "whitted".to_string(),
            Self::Cook => "cook".to_string(),
            Self::Kajiya => "kajiya".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Sampler {
    Center,
    Independent,
    Stratified,
    Halton,
    Sobol,
}

impl TryFrom<&str> for Sampler {
    type Error = ();

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Ok(match value {
            "center" => Self::Center,
            "independent" => Self::Independent,
            "stratified" => Self::Stratified,
            "halton" => Self::Halton,
            "sobol" => Self::Sobol,
            _ => return Err(()),
        })
    }
}

impl ToString for Sampler {
    fn to_string(&self) -> String {
        match self {
            Self::Center => "center".to_string(),
            Self::Independent => "independent".to_string(),
            Self::Stratified => "stratified".to_string(),
            Self::Halton => "halton".to_string(),
            Self::Sobol => "sobol".to_string(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum SampleStrategy {
    LightImportance,
    BSDFImportance,
    MultiImportance,
}

impl SampleStrategy {
    #[inline]
    pub const fn default() -> Self {
        Self::MultiImportance
    }

    #[inline]
    pub const fn dolight(&self) -> bool {
        !matches!(self, Self::BSDFImportance)
    }

    #[inline]
    pub const fn onlylight(&self) -> bool {
        matches!(self, Self::LightImportance)
    }

    #[inline]
    pub const fn dobsdf(&self) -> bool {
        !matches!(self, Self::LightImportance)
    }

    #[inline]
    pub const fn onlybsdf(&self) -> bool {
        matches!(self, Self::BSDFImportance)
    }
}

impl TryFrom<&str> for SampleStrategy {
    type Error = ();

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        Ok(match value {
            "mis" => Self::MultiImportance,
            "light" => Self::LightImportance,
            "bsdf" => Self::BSDFImportance,
            _ => return Err(()),
        })
    }
}

impl ToString for SampleStrategy {
    fn to_string(&self) -> String {
        match self {
            Self::MultiImportance => "mis".to_string(),
            Self::LightImportance => "light".to_string(),
            Self::BSDFImportance => "bsdf".to_string(),
        }
    }
}

#[derive(Debug)]
pub struct Options {
    /// --aov raydir|normal|ng|depth|uv|albedo|shadow|cost|ao
    pub aov: aov::AOVs,
    /// --integrator whitted|cook|kajiya
    pub integrator: Integrator,
    /// --ambient R G B: ka of the shading formula [whitted, cook]
    pub ambient: Option<[f32; 3]>,
    /// --sampler independent|stratified|halton|sobol [cook, kajiya]
    pub sampler: Option<Sampler>,
    /// --seed N [cook, kajiya]
    pub seed: u64,
    /// --lens R (-1: the scene's) [cook, kajiya]
    pub lens: f32,
    /// --light-samples N [cook]
    pub light_samples: u16,
    /// --strategy mis|light|bsdf [kajiya]
    pub strategy: SampleStrategy,
    /// --env-sampling importance|uniform [cook, kajiya]
    pub env_uniform: bool,
    /// --bvh sah|midpoint
    pub bvh_midpoint: bool,

    /// --width W
    pub width: Option<NonZeroU16>,
    /// --height H
    pub height: Option<NonZeroU16>,
    /// --spp N
    pub spp: Option<NonZeroU16>,
    /// --max-depth N (0: no secondary rays)
    pub max_depth: Option<u16>,
    /// --frames A-B: render frames A to B of a movie only (the worlds since rtBegin, from 0)
    pub frames: Option<(u16, u16)>,

    /// --threads N; 0: all cores
    pub threads: usize,
    /// --time-limit S: stop handing out tiles after S seconds of rendering and print the LIMIT line (HW2 handout: timing); 0: render everything
    pub time_limit: f64,
    /// --progress: a line on stderr every two seconds while rendering (timer.rs)
    pub progress: bool,
    /// the name of the scene being run, for the TIME line
    pub scene: String,

    /// --tonemap none|reinhard|aces|filmic: the PNG's tone map; "": the scene's rtTonemap */
    pub tonemap: String,
    /// --exposure EV: stops added before the tone map
    pub exposure: Option<f32>,
    /// --pfm: also write the linear float image
    pub pfm: bool,
    /// --format png|jpg: the image's file type; the PFM of --pfm is separate
    pub format: image::ImageFormat,
    /// --out PATH: write PATH.ext; "": renders/<integrator>/<name>
    pub out: String,
    /// the numbers after the scene's name: rtSceneArg reads them */
    pub scene_args: Vec<f32>,

    pub warp: String, /* --warptest WARP N [PARAM] (HW3): the warp, "" when not testing one */
    pub warp_count: i32, /*   how many samples to print */
    pub warp_param: f32, /*   uniform_cone's cosThetaMax, phong's exponent or ggx's alpha; 0 for the others */
    pub bsdf_test: bool, /* --bsdftest [ARG ...] (HW4): check the BSDFs instead of rendering */
    pub bsdf_test_args: Vec<String>, /* the arguments after it, up to the next option */
}

impl Options {
    #[inline]
    pub const fn default() -> Options {
        Options {
            aov: aov::AOVs::default(),
            integrator: Integrator::default(),
            ambient: None,
            sampler: None,
            seed: 0,
            lens: -1.,
            light_samples: 1,
            strategy: SampleStrategy::default(),
            env_uniform: false,
            bvh_midpoint: false,
            width: None,
            height: None,
            spp: None,
            max_depth: None,
            frames: None,
            threads: 0,
            time_limit: 0.,
            progress: false,
            scene: String::new(),
            tonemap: String::new(),
            exposure: None,
            pfm: false,
            format: image::ImageFormat::Png,
            out: String::new(),
            scene_args: Vec::new(),
            warp: String::new(),
            warp_count: 0,
            warp_param: 0.,
            bsdf_test: false,
            bsdf_test_args: Vec::new(),
        }
    }
}

impl Default for Options {
    fn default() -> Options {
        Options::default()
    }
}

pub static OPTIONS: RwLock<Options> = RwLock::new(Options::default());

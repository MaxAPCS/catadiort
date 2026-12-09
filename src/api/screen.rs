use core::num::NonZeroUsize;
use std::{
    ffi::{CStr, c_char},
    sync::Mutex,
};
use ultraviolet::Vec3;

use super::*;
use crate::engine::{Screen, ScreenBasis, integrators};
use crate::options::{Integrator, OPTIONS, Options, Sampler};
use crate::utils::{
    image, texture,
    timer::{RenderBudget, Timer},
};

/// Maximum Concurrent Rays
const RAY_CONCURRENCY: u32 = 2u32.pow(24);

struct ScreenBuilder {
    res: (u16, u16, u16),
    max_depth: u16,

    eye: RtVector,
    lookat: RtVector,
    up: RtVector,
    fovy: f32,

    ambient: RtColor,
    ao_distance: f32,
    sampler: Sampler,
    lens_radius: f32,
    focus_distance: f32,

    tonemap: String, /* rtTonemap: the PNG's tone map and exposure (stops) */
    exposure: f32,
    tint: RtColor,
    vignette: f32,
    display: String, /* rtDisplay's name, without extension */
}

impl ScreenBuilder {
    pub const fn default() -> Self {
        Self {
            res: (640, 480, 1),
            max_depth: 8,

            eye: Vec3::broadcast(0.),
            lookat: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::new(0.0, 1.0, 0.0),
            fovy: 45.0f32.to_radians(),

            ambient: Vec3::broadcast(0.),
            ao_distance: 0.0,
            sampler: Sampler::Independent,
            lens_radius: 0.0,
            focus_distance: 1.0,

            tonemap: String::new(),
            exposure: 0.,
            tint: Vec3::broadcast(1.),
            vignette: 0.,
            display: String::new(),
        }
    }
}

static SCREENBUILDER: Mutex<ScreenBuilder> = Mutex::new(ScreenBuilder::default());

/// A C string argument as a Rust String ("" for a null pointer).
/// # Safety
/// `s` is null or a NUL-terminated string.
#[inline]
fn text(s: *const c_char) -> String {
    if s.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
    }
}

/// Start a session and reset everything to these defaults:
/// 640 x 480, 1 spp, max depth 8, no ambient, a black background and no
/// environment, the camera at the origin looking down -z with +y up and
/// fovy 45, a pinhole, the independent sampler, no ambient occlusion, the
/// default material, no shaders, the CTM the identity with an empty stack.
/// rtEnd frees the textures and the geometry.
#[unsafe(no_mangle)]
pub extern "C" fn rtBegin() {
    let mut s = ScreenBuilder::default();
    s.display = "out".to_string();
    s.tonemap = "none".to_string();
    *SCREENBUILDER.lock().unwrap() = s;
    transform::clear();
    scene::clear();
    texture::clear();
}

#[unsafe(no_mangle)]
pub extern "C" fn rtEnd() {
    *SCREENBUILDER.lock().unwrap() = ScreenBuilder::default();
    scene::clear();
    texture::clear();
}

#[unsafe(no_mangle)]
pub extern "C" fn rtFormat(xres: RtInt, yres: RtInt) {
    let mut s = SCREENBUILDER.lock().unwrap();
    s.res.0 = xres.max(1) as _;
    s.res.1 = yres.max(1) as _;
}

#[unsafe(no_mangle)]
pub extern "C" fn rtPixelSamples(spp: RtInt) {
    SCREENBUILDER.lock().unwrap().res.2 = spp.max(1) as _
}

#[unsafe(no_mangle)]
pub extern "C" fn rtMaxDepth(depth: RtInt) {
    SCREENBUILDER.lock().unwrap().max_depth = depth.try_into().unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "C" fn rtCamera(eye: &Vec3, lookat: &Vec3, up: &Vec3, fovy: RtFloat) {
    let mut s = SCREENBUILDER.lock().unwrap();
    s.eye = *eye;
    s.lookat = *lookat;
    s.up = *up;
    s.fovy = fovy.to_radians();
}

#[unsafe(no_mangle)]
pub extern "C" fn rtAmbient(&ka: &RtVector) {
    SCREENBUILDER.lock().unwrap().ambient = ka;
}

#[unsafe(no_mangle)]
pub extern "C" fn rtAmbientOcclusion(ao_distance: RtFloat) {
    SCREENBUILDER.lock().unwrap().ao_distance = ao_distance.max(0.);
}

#[unsafe(no_mangle)]
pub extern "C" fn rtSampler(name: *const c_char) {
    let n = text(name);
    match n.as_str().try_into() {
        Ok(sampler) => SCREENBUILDER.lock().unwrap().sampler = sampler,
        Err(s) => eprintln!("rtSampler called with invalid \"{}\", keeping previous", s),
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn rtLens(lens_radius: RtFloat, focus_distance: RtFloat) {
    let mut s = SCREENBUILDER.lock().unwrap();
    s.lens_radius = lens_radius.max(0.);
    s.focus_distance = if focus_distance > 0. {
        focus_distance
    } else {
        1.0
    };
}

#[unsafe(no_mangle)]
pub extern "C" fn rtTonemap(op: *const c_char, exposure: RtFloat) {
    let t = text(op);
    let mut s = SCREENBUILDER.lock().unwrap();
    s.tonemap = if t.is_empty() { "none".to_string() } else { t };
    s.exposure = exposure;
}

#[unsafe(no_mangle)]
pub extern "C" fn rtColorGrade(&tint: &RtColor, vignette: RtFloat) {
    let mut s = SCREENBUILDER.lock().unwrap();
    s.tint = tint;
    s.vignette = vignette;
}

/// The output name without extension: rtWorldEnd writes
/// renders/<integrator>/<name>.png, plus the .pfm with --pfm (image_path in
/// cmdline.rs; --out replaces the whole path).
#[unsafe(no_mangle)]
pub extern "C" fn rtDisplay(name: *const c_char) {
    let n = text(name);
    SCREENBUILDER.lock().unwrap().display = if n.is_empty() { "out".to_string() } else { n };
}

/// The scene's own arguments: the numbers after its name on the command
/// line (cmdline.rs), or the default where none was given.
#[unsafe(no_mangle)]
pub extern "C" fn rtSceneArg(index: RtInt, default_value: RtFloat) -> RtFloat {
    let o = crate::options::OPTIONS.read().expect("options");
    if index >= 0 && (index as usize) < o.scene_args.len() {
        o.scene_args[index as usize]
    } else {
        default_value
    }
}

/* textures --------------------------------------------------------------- */

/// The texture table is given (texture.rs): texture::load reads the file
/// through read_image (image.rs: PNG, JPEG, BMP, TGA, HDR and PFM as linear
/// floats, the 8-bit color channels decoded from sRGB when asked), trying
/// the path as given and then under textures/, and returns a handle (-1
/// with a message when it cannot); handles live until rtEnd.
/// # Safety
/// `file` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub extern "C" fn rtMakeTexture(file: *const c_char, srgb: RtInt) -> RtInt {
    texture::load(&text(file), srgb != 0)
}

/// # Safety
/// `rgba` points at four floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rtTexture(handle: RtInt, s: RtFloat, t: RtFloat, rgba: *mut RtFloat) {
    let v = texture::lookup(handle, s, t);
    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), rgba, 4) };
}

/* world ------------------------------------------------------------------ */

#[unsafe(no_mangle)]
pub extern "C" fn rtWorldEnd() {
    let o = OPTIONS.read().unwrap();
    let mut s = SCREENBUILDER.lock().unwrap();
    if let Some(ambient) = o.ambient {
        s.ambient = ambient.into();
    }
    if let Some(sampler) = o.sampler {
        s.sampler = sampler;
    }
    let seed = o.seed;
    if let Some(width) = o.width {
        s.res.0 = width.into();
    }
    if let Some(height) = o.height {
        s.res.1 = height.into();
    }
    if let Some(spp) = o.spp {
        s.res.2 = spp.into();
    }
    if let Some(max_depth) = o.max_depth {
        s.max_depth = max_depth;
    }
    if o.lens_radius >= 0. {
        s.lens_radius = o.lens_radius;
    }
    let aovs: Vec<_> = o.aov.list().into_iter().collect();

    if matches!(o.integrator, Integrator::Whitted) {
        s.sampler = Sampler::Center;
        s.res.2 = 1;
    }

    let total = Timer::new();
    let (build_time, render_time, budget, frame, aovframes) = {
        let world = scene::build(&o);

        let mut frame = vec![Vec3::zero(); s.res.0 as usize * s.res.1 as usize].into_boxed_slice();
        let mut aovframes = Vec::from_fn(aovs.len(), |_| {
            vec![Vec3::zero(); s.res.0 as usize * s.res.1 as usize].into_boxed_slice()
        });
        let basis = ScreenBasis::new_normalize(
            s.eye,
            s.lookat,
            s.up,
            s.fovy,
            s.res.0 as f32 / s.res.1 as f32,
        );
        let res = (s.res.0 as _, s.res.1 as _, s.res.2 as _);

        let build_time = total.seconds();
        let render = Timer::new();
        let mut budget = RenderBudget::new(o.time_limit); /* --time-limit: the clock starts here (timer.rs) */
        if o.progress {
            budget.progress(s.res.0 as u64 * s.res.1 as u64); /* --progress: a line every two seconds */
        }

        let step = RAY_CONCURRENCY / (res.0 * res.2);
        for i in (0..res.1).step_by(step as usize) {
            let hslice = i..((i + step) as u32).min(res.1);
            let pixels = hslice.len() as u64 * (res.0 as u64);

            match o.integrator {
                Integrator::Whitted => {
                    let whit = integrators::Whitted { ambient: s.ambient };
                    let mut screen = Screen::create(&whit, s.sampler, seed, &basis, res, hslice);
                    for i in 0..aovs.len() {
                        screen.aov(&mut aovframes[i], &world, &aovs[i]);
                    }
                    screen.process(&mut frame, &world, s.max_depth);
                }
                Integrator::Cook => {
                    let cook = integrators::Cook {
                        ambient: s.ambient,
                        lens_radius: s.lens_radius,
                        focus_distance: s.focus_distance,
                        ao_distance: s.ao_distance,
                        light_samples: o.light_samples,
                    };
                    let mut screen = Screen::create(&cook, s.sampler, seed, &basis, res, hslice);
                    for i in 0..aovs.len() {
                        screen.aov(&mut aovframes[i], &world, &aovs[i]);
                    }
                    screen.process(&mut frame, &world, s.max_depth);
                }
                Integrator::Kajiya => {
                    let kajiya = integrators::Kajiya {
                        lens_radius: s.lens_radius,
                        focus_distance: s.focus_distance,
                        samplestrategy: o.strategy,
                        max_depth: s.max_depth,
                    };
                    let mut screen = Screen::create(&kajiya, s.sampler, seed, &basis, res, hslice);
                    for i in 0..aovs.len() {
                        screen.aov(&mut aovframes[i], &world, &aovs[i]);
                    }
                    screen.process(&mut frame, &world, s.max_depth);
                }
            };

            budget.done(pixels);
            if budget.expired() {
                break;
            }
        }

        let render_time = render.seconds();
        budget.finish();
        (build_time, render_time, budget, frame, aovframes)
    };

    let path = crate::cmdline::image_path(
        &s.display,
        o.out.clone(),
        o.integrator,
        o.strategy,
        o.env_uniform,
    );
    for (i, aovframe) in aovframes.into_iter().enumerate() {
        let path = format!("{}_{:?}", path, aovs[i]);
        if o.pfm {
            match image::write_pfm(&path, s.res.0 as _, s.res.1 as _, &aovframe) {
                Ok(path) => println!("wrote {} ({} x {})", path, s.res.0, s.res.1),
                Err(e) => eprintln!("image::write_pfm failed {}", e),
            }
        }
        match image::write_srgb(
            &path,
            s.res.0 as _,
            s.res.1 as _,
            aovframe,
            o.format,
            &"none",
            0.,
            Vec3::one(),
            0.,
        ) {
            Ok(path) => println!("wrote {} ({} x {})", path, s.res.0, s.res.1),
            Err(e) => eprintln!("image::write_srgb failed {}", e),
        };
    }

    if o.pfm {
        match image::write_pfm(&path, s.res.0 as _, s.res.1 as _, &frame) {
            Ok(path) => println!("wrote {} ({} x {})", path, s.res.0, s.res.1),
            Err(e) => eprintln!("image::write_pfm failed {}", e),
        }
    }
    if !o.tonemap.is_empty() {
        s.tonemap = o.tonemap.clone()
    }
    if let Some(exposure) = o.exposure {
        s.exposure = exposure
    }
    match image::write_srgb(
        &path,
        s.res.0 as _,
        s.res.1 as _,
        frame,
        o.format,
        &s.tonemap,
        s.exposure,
        s.tint,
        s.vignette,
    ) {
        Ok(path) => println!("wrote {} ({} x {})", path, s.res.0, s.res.1),
        Err(e) => eprintln!("image::write_srgb failed {}", e),
    };
    let scene_name = if !o.scene.is_empty() {
        o.scene.clone()
    } else {
        s.display.clone()
    };
    println!(
        "TIME {} build={:.3} render={:.3} total={:.3} threads={}",
        scene_name,
        build_time,
        render_time,
        total.seconds(),
        thread_count(&o)
    );
    budget.report(
        &scene_name,
        render_time,
        s.res.0 as u64 * s.res.1 as u64,
        s.res.2 as _,
    );
}

/// The worker count: --threads, or every core.
fn thread_count(o: &Options) -> NonZeroUsize {
    if let Some(t) = NonZeroUsize::new(o.threads) {
        return t;
    }
    std::thread::available_parallelism().unwrap_or(unsafe { NonZeroUsize::new_unchecked(1) })
}

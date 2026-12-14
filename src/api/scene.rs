use core::hash::{Hash, Hasher};
use std::ffi::c_char;
use std::sync::Mutex;
use ultraviolet::{Mat4, Vec3};

use super::worldbuilder::WorldBuilder;
use super::*;
use crate::engine::object;

pub(super) static SCENEBUILDER: Mutex<WorldBuilder> = Mutex::new(WorldBuilder::default());

#[inline]
pub fn build(o: &crate::options::Options) -> crate::engine::World {
    SCENEBUILDER
        .lock()
        .unwrap()
        .reset()
        .build(o.bvh_midpoint, o.env_uniform, o.light_importance)
}

#[inline]
pub fn clear() {
    SCENEBUILDER.lock().unwrap().clear();
}

/// rtWorldBegin starts a world: the lights and primitives drawn from here to
/// rtWorldEnd are what the image shows. The options and attributes set so
/// far carry over. Returns whether --frames wants this frame; a movie skips
/// the draw calls of one it does not (rt.h).
#[unsafe(no_mangle)]
pub extern "C" fn rtWorldBegin(frame: RtInt) -> RtInt {
    SCENEBUILDER.lock().unwrap().reset();
    if let Some((f, l)) = crate::options::OPTIONS.read().unwrap().frames {
        (f as i32 <= frame && frame <= l as i32) as RtInt
    } else {
        true as RtInt
    }
}

/* environment ------------------------------------------------------------ */

#[unsafe(no_mangle)]
pub extern "C" fn rtBackground(&radiance: &RtColor) {
    SCENEBUILDER.lock().unwrap().environmentcolor = radiance;
}

/// A latitude-longitude map in place of the background (Workflow, step 13):
/// loaded now as a texture (PFM or HDR, linear; an 8-bit image is decoded
/// from sRGB), looked up at render time by the direction turned by -rotateY
/// about +y (the map turns by +rotateY, as rtRotate turns a textured
/// sphere), at the sphere's u and v of that direction. NULL removes it; a
/// file that does not load leaves the background showing.
/// # Safety
/// `file` is null or a NUL-terminated string.
#[unsafe(no_mangle)]
pub extern "C" fn rtEnvironment(file: *const c_char, scale: RtFloat, rotate_y: RtFloat) {
    let mut sb = SCENEBUILDER.lock().unwrap();
    sb.environmenttex = if file.is_null() {
        -1
    } else {
        screen::rtMakeTexture(file, 1)
    };
    sb.environmentscale = scale;
    sb.environmentrotation = rotate_y.to_radians();
}

#[unsafe(no_mangle)]
pub extern "C" fn rtEnvironmentPortal(corners: *const [RtPoint; 4]) {
    if !corners.is_null() {
        let m = transform::get();
        SCENEBUILDER.lock().unwrap().environmentportal =
            Some(unsafe { *corners }.map(|c| m.transform_point3(c)));
    }
}

/* properties ------------------------------------------------------------- */

#[unsafe(no_mangle)]
pub extern "C" fn rtMaterial(m: *const RtMaterial) {
    SCENEBUILDER.lock().unwrap().set_material(if m.is_null() {
        RtMaterial::default()
    } else {
        // Safety: `m` is null or points at an RtMaterial.
        unsafe { *m }
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn rtSurface(f: RtShaderFn, params: *const core::ffi::c_void, nbytes: usize) {
    SCENEBUILDER.lock().unwrap().set_shader(
        f,
        if params.is_null() {
            None
        } else {
            // Safety: `params` is null or points at `nbytes` bytes.
            Some(unsafe { core::slice::from_raw_parts::<u8>(params.cast(), nbytes) }.into())
        },
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn rtCutout(f: RtCutoutFn, params: *const core::ffi::c_void, nbytes: usize) {
    SCENEBUILDER.lock().unwrap().set_cutout(
        f,
        if params.is_null() {
            None
        } else {
            // Safety: `params` is null or points at `nbytes` bytes.
            Some(unsafe { core::slice::from_raw_parts::<u8>(params.cast(), nbytes) }.into())
        },
    );
}

/* lights ----------------------------------------------------------------- */

#[unsafe(no_mangle)]
pub extern "C" fn rtPointLight(position: &Vec3, intensity: &RtColor) {
    let ctm = transform::get();
    SCENEBUILDER
        .lock()
        .unwrap()
        .pointlights
        .push(object::PointLight::new(
            ctm.transform_point3(*position),
            *intensity,
        ));
}

#[unsafe(no_mangle)]
pub extern "C" fn rtDirectionalLight(direction: &Vec3, &irradiance: &RtColor) {
    let ctm = transform::get();
    SCENEBUILDER
        .lock()
        .unwrap()
        .directionallights
        .push(object::DirectionalLight {
            dir: ctm.transform_vec3(*direction).normalized(),
            irradiance,
        });
}

/// The cone is stored as cosines; the penumbra is clamped into the cone.
#[unsafe(no_mangle)]
pub extern "C" fn rtSpotLight(
    position: &Vec3,
    direction: &Vec3,
    intensity: &RtColor,
    cone_angle: RtFloat,
    penumbra_angle: RtFloat,
    max_distance: RtFloat,
) {
    let ctm = transform::get();
    SCENEBUILDER
        .lock()
        .unwrap()
        .spotlights
        .push(object::SpotLight::new(
            ctm.transform_point3(*position),
            ctm.transform_vec3(*direction).normalized(),
            *intensity,
            cone_angle.to_radians(),
            penumbra_angle.to_radians(),
            max_distance,
        ));
}

/* primitives ------------------------------------------------------------- */

#[unsafe(no_mangle)]
pub extern "C" fn rtSphere(radius: RtFloat) {
    let ctm = transform::get();
    let mut os = SCENEBUILDER.lock().unwrap();
    let index = os.spheres.len() as _;
    let properties = os.properties();
    os.spheres.push(object::Sphere::create(
        index,
        ctm * Mat4::from_scale(radius),
        properties,
    ));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rtTriangleMesh(
    nverts: RtInt,
    p: *const RtPoint,
    n: *const RtNormal,
    st: *const [RtFloat; 2],
    cs: *const RtColor,
    ntris: RtInt,
    indexes: *const [RtInt; 3],
) {
    if nverts <= 0 || ntris <= 0 || p.is_null() || indexes.is_null() {
        #[cfg(debug_assertions)]
        println!("rtTriangleMesh: skipped nverts {}", nverts);
        return;
    }

    let nverts = nverts as usize;
    let p = unsafe { core::slice::from_raw_parts(p, nverts) };
    let n = if n.is_null() {
        None
    } else {
        Some(unsafe { core::slice::from_raw_parts(n, nverts) })
    };
    let st = if st.is_null() {
        None
    } else {
        Some(unsafe { core::slice::from_raw_parts(st, nverts) })
    };
    let cs = if cs.is_null() {
        None
    } else {
        Some(unsafe { core::slice::from_raw_parts(cs, nverts) })
    };
    let indexes = unsafe { core::slice::from_raw_parts(indexes, ntris as usize) };

    let hash = {
        let mut hasher = std::hash::DefaultHasher::new();
        let p: &[u8] = bytemuck::cast_slice(p);
        p.hash(&mut hasher);
        let n: &[u8] = n.map_or_default(|n| bytemuck::cast_slice(n));
        n.hash(&mut hasher);
        let st: &[u8] = st.map_or_default(|st| bytemuck::cast_slice(st));
        st.hash(&mut hasher);
        let cs: &[u8] = cs.map_or_default(|cs| bytemuck::cast_slice(cs));
        cs.hash(&mut hasher);
        indexes.hash(&mut hasher);
        hasher.finish()
    };

    let ctm = transform::get();
    let mut os = SCENEBUILDER.lock().unwrap();
    let properties = os.properties();

    if let Some(triref) = os.meshtris.iter().position(|(h, _)| *h == hash) {
        os.meshinstances.push(object::MeshReference {
            properties,
            owtrans: ctm,
            triref,
        });
    } else {
        let triref = os.meshtris.len();
        os.meshtris.push((
            hash,
            object::Mesh::tricreate(
                indexes,
                p.to_vec(),
                n.map(|n| n.to_vec()),
                cs.map(|cs| cs.to_vec()),
                st.map(|st| st.to_vec()),
            ),
        ));
        os.meshinstances.push(object::MeshReference {
            properties,
            owtrans: ctm,
            triref,
        });
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rtVolume(
    bounds: &[RtPoint; 2],
    absorption: RtFloat,
    scattering: RtFloat,
    detail: RtInt,
    edgefade: RtFloat,
    asymmetry: RtFloat,
) {
    let mut os = SCENEBUILDER.lock().unwrap();
    let index = os.volumes.len() as _;
    os.volumes.push(object::Volume::create(
        index,
        (*bounds).into(),
        absorption,
        scattering,
        detail as _,
        edgefade,
        asymmetry,
    ));
}

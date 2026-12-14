/*
 * ECE/CS 285 – HW4 Scene: NightStreet
 * A camera at eye height looks down an empty city street at night.
 * Warm street lamps line both sides; a thin volumetric night fog makes
 * their beams visible and fades the far end of the street into darkness.
 * Street trees line both widened sidewalks, and each building has a
 * door on its street face.
 *
 * Command line:  NightStreet [fog]     fog: 1 = fog on (default), 0 = off
 * Output:        renders/<integrator>/NightStreet.png
 */

#include "rt.h"
#include "obj.h"
#include "sceneutil.h"

#include <algorithm>
#include <cmath>

#ifdef __cplusplus
extern "C" {
#endif
RtVoid rtVolume(const RtPoint bounds[], RtFloat absorption, RtFloat scattering, RtInt detail, RtFloat edgefade, RtFloat asymmetry);
#ifdef __cplusplus
}
#endif

/* fast LCG for jittering the trees (same generator the tree scatter
 * excerpt uses) */
static float Random(unsigned &seed)
{
    seed = seed * 1664525u + 1013904223u;
    return (float)((seed >> 8) & 0xFFFFFFu) / 16777216.0f;
}

/* Lit windows on the buildings' street-facing walls at the settled
 * colour (0.55, 0.40, 0.30) scaled by a per-window brightness. Only adds
 * emission inside the window rectangles; the bound facade is untouched. */
static void BuildingShader(RtShadeContext *c)
{
    if (std::fabs(c->N[0]) > 0.5f && c->P[1] > 2.5f) {
        const float u  = c->P[2] / 3.0f;
        const float v  = c->P[1] / 3.5f;
        const float fu = u - std::floor(u);
        const float fv = v - std::floor(v);
        if (fu > 0.25f && fu < 0.75f && fv > 0.2f && fv < 0.8f) {
            const int iu = (int)std::floor(u);
            const int iv = (int)std::floor(v);
            const unsigned int h =
                (unsigned int)(iu * 73856093) ^ (unsigned int)(iv * 19349663);
            if ((h & 7) < 3) {                              /* 3 in 8 windows lit */
                const float b = 0.15f + 0.35f * ((h >> 8) & 15) / 15.0f;
                c->m.emission[0] = b * 0.55f;               /* settled temperature */
                c->m.emission[1] = b * 0.40f;
                c->m.emission[2] = b * 0.30f;
            }
        }
    }
}

/* One street lamp at (x, z): thin pole, arm reaching toward the street,
 * and a warm emissive globe at the end. whitted turns the globe into one
 * stand-in point light; cook and kajiya see it as an area light. */
static void StreetLamp(float x, float z)
{
    const float poleH    = 5.5f;
    const float poleR    = 0.06f;
    const float armLen   = 1.2f;
    const float armR     = 0.04f;
    const float lampR    = 0.22f;
    const float radiance = 400.0f;
    const float dir      = (x > 0.0f) ? -1.0f : 1.0f;
    const float lampX    = x + dir * armLen;

    RtMaterial pole = MATTE(0.04f, 0.04f, 0.045f);
    pole.specular[0] = pole.specular[1] = pole.specular[2] = 0.15f;
    pole.roughness   = 0.4f;

    rtMaterial(&pole);
    rtTransformBegin();
        rtTranslate(x, poleH * 0.5f, z);
        rtScale(poleR, poleH * 0.5f, poleR);
        rtSphere(1.0f);
    rtTransformEnd();

    rtMaterial(&pole);
    rtTransformBegin();
        rtTranslate(x + dir * armLen * 0.5f, poleH, z);
        rtScale(armLen * 0.5f, armR, armR);
        rtSphere(1.0f);
    rtTransformEnd();

    RtMaterial lamp = EMITTER(radiance, radiance * 0.55f, radiance * 0.22f);
    rtMaterial(&lamp);
    rtTransformBegin();
        rtTranslate(lampX, poleH - 0.12f, z);
        rtSphere(lampR);
    rtTransformEnd();
    
    /* Visible beam in the fog: a narrow downward cone, warm, fading out
     * by 25 m so it does not flood the far end of the street. */
    RtPoint  spotPos = {lampX, poleH - 0.12f, z};
    RtVector down    = {0.0f, -1.0f, 0.0f};
    RtColor  spotI   = {3000.0f, 3000.0f * 0.55f, 3000.0f * 0.22f};
    rtSpotLight(spotPos, down, spotI, 30.0f, 8.0f, 25.0f);
}

/* A door proud of the street-facing wall at x = wallX, centred on z = zc,
 * sitting on the sidewalk. sideSign = +1 for the left row (the door faces
 * +x, into the street) and -1 for the right row (it faces -x). The dark
 * slab protrudes 6 cm so it reads as a doorframe against the flat wall. */
static void Door(float wallX, float zc, float sideSign)
{
    const float wHalf = 0.55f;    /* half-width in z */
    const float y0    = 0.15f;    /* sit on the sidewalk */
    const float y1    = y0 + 2.4f;/* 2.4 m door */
    const float t     = 0.06f;    /* proud of the wall */
    const float xa    = wallX;
    const float xb    = wallX + sideSign * t;
    const float x0    = std::min(xa, xb);
    const float x1    = std::max(xa, xb);

    RtMaterial doorMat = MATTE(0.030f, 0.018f, 0.010f);   /* dark wood */
    doorMat.specular[0] = doorMat.specular[1] = doorMat.specular[2] = 0.05f;
    doorMat.roughness   = 0.7f;
    rtMaterial(&doorMat);
    Box(Vec3(x0, y0, zc - wHalf), Vec3(x1, y1, zc + wHalf));
}

void NightStreet(void)
{
    /* Fog is on by default; run "NightStreet 0" for a clear night. */
    const RtInt fogOn = rtSceneArg(0, 1.0f) != 0;

    rtBegin();
        rtFormat(1280, 720);
        rtDisplay("6_FinalProject/NightStreet");
        rtTonemap("aces", 0.5f);
        rtPixelSamples(1024);
        rtSampler("halton");
        rtMaxDepth(16);

        rtAmbient(Color(0.007f, 0.011f, 0.022f));
        rtBackground(Color(0.001f, 0.002f, 0.005f));

        RtPoint  eye    = {0.0f, 1.7f, 20.0f};
        RtPoint  lookat = {0.0f, 1.5f, -25.0f};
        RtVector up     = {0.0f, 1.0f, 0.0f};
        rtCamera(eye, lookat, up, 55.0f);

        rtWorldBegin(0);
            /* --- night fog ---
             * Thin particle volume spanning the street: each lamp's cone
             * reads as a beam, the far end fades into haze, and the near
             * buildings stay crisp. Forward scattering (g > 0) makes a
             * beam bright when looking down the street toward the lamp. */
            if (fogOn) {
                const RtPoint fogBounds[2] = {
                    {-22.0f, -0.5f, -88.0f},
                    { 22.0f, 25.0f,  32.0f},
                };
                rtVolume(fogBounds,
                         0.2f,   /* absorption */
                         0.6f,   /* scattering */
                         2,        /* fBM octaves */
                         3.0f,     /* edgefade, scene units */
                         0.15f);   /* forward-scattering asymmetry */
            }

            /* --- ground / asphalt ---
             * Dry matte tarmac: almost no specular and high roughness,
             * so lamps pool on it without streaking. */
            RtMaterial asphalt = MATTE(0.035f, 0.035f, 0.04f);
            asphalt.specular[0] = asphalt.specular[1] = asphalt.specular[2] = 0.04f;
            asphalt.roughness   = 0.85f;
            rtMaterial(&asphalt);
            Box(Vec3(-20.0f, -0.3f, -85.0f), Vec3(20.0f, 0.0f, 30.0f));

            /* --- sidewalks (raised curbs) ---
             * Widened from 2 m to 3.5 m per side so trees, lamps and
             * doors all fit on them. */
            RtMaterial concrete = MATTE(0.13f, 0.12f, 0.11f);
            rtMaterial(&concrete);
            Box(Vec3(-10.5f, 0.0f, -85.0f), Vec3(-7.0f, 0.15f, 30.0f));
            Box(Vec3(  7.0f, 0.0f, -85.0f), Vec3(10.5f, 0.15f, 30.0f));

            /* --- buildings on both sides ---
             * Pulled out to start at x = ±10.5 so the wider sidewalk has
             * room; the front of each building sits at z = 26 - i*9 with
             * 8 m depth (a 1 m gap between buildings). */
            struct Facade { float r, g, b, h; };
            static const Facade leftRow[] = {
                {0.06f, 0.050f, 0.055f, 14.0f},
                {0.09f, 0.070f, 0.060f, 20.0f},
                {0.05f, 0.050f, 0.060f, 11.0f},
                {0.08f, 0.060f, 0.050f, 17.0f},
                {0.07f, 0.070f, 0.070f, 23.0f},
                {0.05f, 0.040f, 0.040f, 12.0f},
                {0.09f, 0.080f, 0.070f, 19.0f},
                {0.06f, 0.060f, 0.050f, 15.0f},
                {0.07f, 0.055f, 0.045f, 21.0f},
                {0.05f, 0.050f, 0.050f, 13.0f},
                {0.08f, 0.070f, 0.060f, 18.0f},
                {0.06f, 0.050f, 0.050f, 16.0f},
            };
            static const Facade rightRow[] = {
                {0.08f, 0.060f, 0.050f, 18.0f},
                {0.06f, 0.060f, 0.070f, 22.0f},
                {0.09f, 0.070f, 0.050f, 13.0f},
                {0.05f, 0.050f, 0.055f, 16.0f},
                {0.07f, 0.060f, 0.050f, 20.0f},
                {0.08f, 0.075f, 0.065f, 12.0f},
                {0.06f, 0.050f, 0.045f, 17.0f},
                {0.07f, 0.070f, 0.060f, 24.0f},
                {0.05f, 0.050f, 0.060f, 14.0f},
                {0.09f, 0.080f, 0.070f, 19.0f},
                {0.06f, 0.060f, 0.050f, 15.0f},
                {0.08f, 0.070f, 0.060f, 21.0f},
            };
            const int   nLeft  = (int)(sizeof leftRow  / sizeof leftRow[0]);
            const int   nRight = (int)(sizeof rightRow / sizeof rightRow[0]);
            const float step   = 9.0f;
            const float depth  = 8.0f;

            rtSurface(BuildingShader, NULL, 0);
            for (int i = 0; i < nLeft; i++) {
                RtMaterial m = MATTE(leftRow[i].r, leftRow[i].g, leftRow[i].b);
                rtMaterial(&m);
                const float z = 26.0f - i * step;
                Box(Vec3(-18.0f, 0.0f, z - depth),
                    Vec3(-10.5f, leftRow[i].h, z));
            }
            for (int i = 0; i < nRight; i++) {
                RtMaterial m = MATTE(rightRow[i].r, rightRow[i].g, rightRow[i].b);
                rtMaterial(&m);
                const float z = 26.0f - i * step;
                Box(Vec3( 10.5f, 0.0f, z - depth),
                    Vec3( 18.0f, rightRow[i].h, z));
            }
            rtSurface(NULL, NULL, 0);

            /* --- doors ---
             * One door centred on the street face of each building. */
            for (int i = 0; i < 12; i++) {
                const float zc = 26.0f - i * step - depth * 0.5f;
                Door(-10.5f, zc, +1.0f);   /* left row, faces +x */
                Door( 10.5f, zc, -1.0f);   /* right row, faces -x */
            }

            /* --- street lamps lining both sides --- */
            for (float z = 14.0f; z > -72.0f; z -= 14.0f) {
                StreetLamp(-7.5f, z);
                StreetLamp( 7.5f, z);
            }

            /* --- street trees ---
             * The tree model's origin is the trunk base; translate it to
             * the sidewalk top (y = 0.15) at x = ±8.75 (the middle of the
             * widened sidewalk), one per gap between buildings, jittered,
             * turned and scaled by a fixed seed so the layout is stable.
             * The first and last gaps are skipped so the nearest tree is
             * not right in front of the camera and the last falls short
             * of the last building. */
            ObjMesh *tree = obj_load("models/tree/tree.mesh");
            if (tree) {
                unsigned seed = 12345u;
                for (int i = 1; i <= 10; i++) {
                    const float gapZ = 26.0f - 8.5f - i * step;
                    for (int side = 0; side < 2; side++) {
                        const float sign  = (side == 0) ? -1.0f : 1.0f;
                        const float x     = sign * 8.75f + 0.30f * (Random(seed) - 0.5f);
                        const float z     = gapZ          + 1.50f * (Random(seed) - 0.5f);
                        const float scale = 0.55f + 0.35f * Random(seed);  /* 6.3 – 10.4 m tall */
                        const float turn  = 360.0f * Random(seed);
                        rtTransformBegin();
                            rtTranslate(x, 0.15f, z);
                            rtRotate(turn, 0.0f, 1.0f, 0.0f);
                            rtScale(scale, scale, scale);
                            ObjDraw(tree);
                        rtTransformEnd();
                    }
                }
                obj_free(tree);
            }
        rtWorldEnd();
    rtEnd();
}
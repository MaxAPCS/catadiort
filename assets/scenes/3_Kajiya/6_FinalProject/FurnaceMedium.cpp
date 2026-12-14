/*
 * ECE/CS 285 – HW4 Test Scene: Furnace
 * The white furnace: five white spheres in a sky of radiance 1 in every
 * direction and nothing else. A Lambert sphere, a pigment under a coat
 * (specular 0.04, roughness 0.3), and three conductors of roughness 0.1,
 * 0.5 and 1.0: what each returns of a light that is 1 everywhere.
 * 960 x 320, 256 spp, independent, seed 0, max depth 32.
 *
 * Output: renders/<integrator>/1_TestScenes/Furnace.png
 */

#include "rt.h"
#include "sceneutil.h"

#ifdef __cplusplus
extern "C" {
#endif
// Axis-Aligned Particle Volume
// - absorption: [0, 1]
// - scattering: [0, 1]
// - detail: fBM octaves, 0 for uniform
// - edgefade: manhattan distance from bound edge to fade out density
// - asymmetry: [0, 1) Henyey–Greenstein anisotropy
RtVoid rtVolume(const RtPoint bounds[], RtFloat absorption, RtFloat scattering, RtInt detail, RtFloat edgefade, RtFloat asymmetry);
#ifdef __cplusplus
}
#endif

void FurnaceMedium(void)
{
    RtPoint eye = {0, 0, 9}, lookat = {0, 0, 0};
    RtVector up = {0, 1, 0};
    RtColor white = {1, 1, 1};
    rtBegin();
        rtFormat(960, 320);
        rtDisplay("6_FinalProject/FurnaceMedium");
        rtCamera(eye, lookat, up, 25);
        rtPixelSamples(256);
        rtMaxDepth(32);
        rtBackground(white);
        rtWorldBegin(0);
          RtPoint bounds1[2] = {{-2.0f, -10.0f, -10.0f}, {-1.0f, 10.0f, 10.0f}};
          rtVolume(bounds1, 0.0f, 1.0f, 0, 0.0f, 0.3f);
          RtPoint bounds2[2] = {{-1.0f, -10.0f, -10.0f}, {0.0f, 10.0f, 10.0f}};
          rtVolume(bounds2, 0.0f, 1.0f, 1, 0.0f, 0.0f);
          RtPoint bounds3[2] = {{0.0f, -10.0f, -10.0f}, {1.0f, 10.0f, 10.0f}};
          rtVolume(bounds3, 0.0f, 1.0f, 2, 0.0f, 0.7f);
          RtPoint bounds4[2] = {{1.0f, -10.0f, -10.0f}, {2.0f, 10.0f, 10.0f}};
          rtVolume(bounds4, 1.0f, 0.0f, 3, 0.0f, -0.8f);
        rtWorldEnd();
    rtEnd();
}

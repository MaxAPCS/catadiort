/*
 * ECE/CS 285 – Final Project Scene: GlassTorus
 * A matte torus inside a solid block of clear glass on aluminum legs, under
 * a sun and a sky. Light samples cannot pass the glass, so a path tracer
 * finds the light on the torus only by bouncing through the glass, and the
 * torus is noisy, with fireflies. The scene of the path guiding extension:
 * add your own switch to turn the extension on and off.
 * 640 x 480, 256 spp, halton, seed 0, paths of up to 12 bounces.
 * Based on a scene by Cline et al. [2005], as used by Müller et al. [2017].
 *
 * Output: renders/3_Kajiya/6_FinalProject/GlassTorus.png
 */

#include "rt.h"
#include "sceneutil.h"

#include <algorithm>
#include <cmath>
#include <vector>

static const float TWO_PI = 6.28318531f;

/* Draw a mesh from flat arrays, each triangle wound so that it faces the
 * side its vertex normals point to. */
static void DrawMesh(const std::vector<float> &P, const std::vector<float> &N, std::vector<RtInt> &idx)
{
    for (size_t t = 0; t + 2 < idx.size(); t += 3) {
        const float *a = &P[3 * idx[t]], *b = &P[3 * idx[t + 1]], *c = &P[3 * idx[t + 2]];
        const Vec3 e1(b[0] - a[0], b[1] - a[1], b[2] - a[2]), e2(c[0] - a[0], c[1] - a[1], c[2] - a[2]);
        const float *n = &N[3 * idx[t]];
        if (dot(cross(e1, e2), Vec3(n[0], n[1], n[2])) < 0) {
            std::swap(idx[t + 1], idx[t + 2]);
        }
    }
    rtTriangleMesh((RtInt)(P.size() / 3), (const RtPoint *)P.data(), (const RtNormal *)N.data(), NULL, NULL,
                   (RtInt)(idx.size() / 3), idx.data());
}

static void Push(std::vector<float> &v, const Vec3 &p)
{
    v.push_back(p.x);
    v.push_back(p.y);
    v.push_back(p.z);
}

/* A torus standing on edge: its ring in the plane y = 0 around center,
 * ring radius R, tube radius r, nu x nv quads. */
static void Torus(const Vec3 &center, float R, float r, int nu, int nv)
{
    std::vector<float> P, N;
    std::vector<RtInt> idx;
    for (int i = 0; i < nu; i++) {
        const float th = TWO_PI * i / nu;
        for (int j = 0; j < nv; j++) {
            const float ph = TWO_PI * j / nv;
            const Vec3 n(std::cos(ph) * std::cos(th), std::sin(ph), std::cos(ph) * std::sin(th));
            Push(P, center + Vec3(R * std::cos(th), 0, R * std::sin(th)) + n * r);
            Push(N, n);
        }
    }
    for (int i = 0; i < nu; i++) {
        for (int j = 0; j < nv; j++) {
            const RtInt a = i * nv + j, b = ((i + 1) % nu) * nv + j;
            const RtInt a1 = i * nv + (j + 1) % nv, b1 = ((i + 1) % nu) * nv + (j + 1) % nv;
            idx.insert(idx.end(), {a, b, b1, a, b1, a1});
        }
    }
    DrawMesh(P, N, idx);
}

/* A box of half extents H around center with its edges and corners rounded
 * by the radius r: every point of a finely divided box is pulled to the
 * distance r from the inner box of half extents H - r. */
static void RoundedBox(const Vec3 &center, const Vec3 &H, float r, int arc)
{
    const Vec3 h = H - Vec3(r, r, r);
    auto steps = [&](float Hk, float hk) {
        std::vector<float> s;
        for (int k = 0; k <= arc; k++) {
            s.push_back(-Hk + (Hk - hk) * k / arc);
        }
        for (int k = 0; k <= arc; k++) {
            s.push_back(hk + (Hk - hk) * k / arc);
        }
        return s;
    };
    const std::vector<float> sx = steps(H.x, h.x), sy = steps(H.y, h.y), sz = steps(H.z, h.z);
    std::vector<float> P, N;
    std::vector<RtInt> idx;
    for (int axis = 0; axis < 3; axis++) {
        for (int side = -1; side <= 1; side += 2) {
            const std::vector<float> &su = axis == 0 ? sy : sx;
            const std::vector<float> &sv = axis == 2 ? sy : sz;
            const RtInt base = (RtInt)(P.size() / 3);
            for (size_t i = 0; i < su.size(); i++) {
                for (size_t j = 0; j < sv.size(); j++) {
                    Vec3 v;
                    if (axis == 0) {
                        v = Vec3(side * H.x, su[i], sv[j]);
                    } else if (axis == 1) {
                        v = Vec3(su[i], side * H.y, sv[j]);
                    } else {
                        v = Vec3(su[i], sv[j], side * H.z);
                    }
                    const Vec3 q(std::max(-h.x, std::min(h.x, v.x)), std::max(-h.y, std::min(h.y, v.y)),
                                 std::max(-h.z, std::min(h.z, v.z)));
                    const Vec3 n = normalize(v - q);
                    Push(P, center + q + n * r);
                    Push(N, n);
                }
            }
            const RtInt m = (RtInt)sv.size();
            for (size_t i = 0; i + 1 < su.size(); i++) {
                for (size_t j = 0; j + 1 < sv.size(); j++) {
                    const RtInt a = base + (RtInt)(i * m + j), b = a + m;
                    idx.insert(idx.end(), {a, b, b + 1, a, b + 1, a + 1});
                }
            }
        }
    }
    DrawMesh(P, N, idx);
}

/* A tube of radius r along a path of points, its rings kept from twisting
 * from one point to the next. */
static void Tube(const std::vector<Vec3> &path, float r, int around)
{
    std::vector<float> P, N;
    std::vector<RtInt> idx;
    Vec3 tangent = normalize(path[1] - path[0]);
    Vec3 side = normalize(cross(tangent, std::fabs(tangent.x) < 0.9f ? Vec3(1, 0, 0) : Vec3(0, 1, 0)));
    for (size_t k = 0; k < path.size(); k++) {
        const Vec3 t = normalize(path[std::min(k + 1, path.size() - 1)] - path[k > 0 ? k - 1 : 0]);
        side = normalize(side - t * dot(side, t));
        const Vec3 up = cross(t, side);
        for (int j = 0; j < around; j++) {
            const float a = TWO_PI * j / around;
            const Vec3 n = side * std::cos(a) + up * std::sin(a);
            Push(P, path[k] + n * r);
            Push(N, n);
        }
    }
    for (size_t k = 0; k + 1 < path.size(); k++) {
        for (int j = 0; j < around; j++) {
            const RtInt a = (RtInt)(k * around + j), b = (RtInt)(k * around + (j + 1) % around);
            idx.insert(idx.end(), {a, a + around, b + around, a, b + around, b});
        }
    }
    DrawMesh(P, N, idx);
}

/* One leg piece in the plane x = x0: two posts with ball feet, joined by a
 * bar under the block and braces that curve up into the posts. */
static void LegPiece(float x0)
{
    const float r = 0.145f, yPost = 6.85f, zTop = 1.0f, zFoot = -1.432f;
    for (int s = -1; s <= 1; s += 2) {
        Tube({Vec3(x0, s * yPost, zFoot), Vec3(x0, s * yPost, zTop)}, r, 24);
        rtTransformBegin();
            rtTranslate(x0, s * yPost, zFoot);
            rtSphere(0.396f);
        rtTransformEnd();
    }
    /* the brace from a post down to the bar, the bar, and the brace up to
     * the other post: quarter ellipses of 1.35 by 0.9 at the two ends */
    std::vector<Vec3> path;
    for (int k = 0; k <= 16; k++) {
        const float t = 1.5707963f * k / 16;
        path.push_back(Vec3(x0, -5.5f - 1.35f * std::cos(t), 0.75f - 0.9f * std::sin(t)));
    }
    for (int k = 1; k <= 16; k++) {
        const float t = 1.5707963f * (16 - k) / 16;
        path.push_back(Vec3(x0, 5.5f + 1.35f * std::cos(t), 0.75f - 0.9f * std::sin(t)));
    }
    Tube(path, r, 24);
}

void GlassTorus(void)
{
    /* the camera of the scene's file, which is z-up; the world below is
     * turned so that its z is our y: (x, y, z) -> (x, z, -y) */
    RtPoint eye = {-24.173f, 30.0076f, 38.184f}, lookat = {-23.7753f, 29.4905f, 37.4261f};
    RtVector up = {0.261433f, 0.855673f, -0.446628f};
    RtColor black = {0, 0, 0};
    RtMaterial torus = MATTE(0.8f, 0.8f, 0.4f);
    RtMaterial floorMat = MATTE(0.5f, 0.5f, 0.5f);
    RtMaterial glass = GLASS;
    RtMaterial aluminum = {{0, 0, 0}, {0.913f, 0.922f, 0.924f}, 0, 1, 0, 1.5f, {0, 0, 0}};
    /* the sun at 9:00 on July 10 in Tokyo, 51.5 degrees up, its disc four
     * times the sun's 0.53 degrees, a little warm; the direction is that
     * of its light */
    const Vec3 sunDir(-0.4846f, -0.7829f, -0.3903f);
    RtColor sunE = {3.7f, 3.1f, 2.5f};

    rtBegin();
        rtFormat(640, 480);
        rtDisplay("6_FinalProject/GlassTorus");
        rtCamera(eye, lookat, up, 26.31f);
        rtPixelSamples(256);
        rtSampler("halton");
        rtMaxDepth(12);
        rtAmbient(black);
        rtBackground(black);
        /* a clear sky at turbidity 5 around the sun, its light on a level
         * surface about 0.3 of the sun's */
        rtEnvironment("env/torus_sky.pfm", 0.7f, 0);
        rtTonemap("filmic", 1.0f);
        rtWorldBegin(0);
            SunDisc(sunDir, sunE, 2.13f, Vec3(0, 6, 0), 2000.0f);
            rtTransformBegin();
                rtRotate(-90, 1, 0, 0);
                rtMaterial(&floorMat);
                Quad(Vec3(-48.5f, -27.0f, -1.828f), Vec3(97, 0, 0), Vec3(0, 94.5f, 0));
                rtMaterial(&torus);
                Torus(Vec3(0, 0, 5), 3.5f, 1.5f, 128, 64);
                rtMaterial(&glass);
                RoundedBox(Vec3(0, 0, 6), Vec3(7, 6, 6), 0.5f, 6);
                rtMaterial(&aluminum);
                LegPiece(-6.3527f);
                LegPiece(6.3527f);
            rtTransformEnd();
        rtWorldEnd();
    rtEnd();
}

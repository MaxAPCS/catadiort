/*
 * ECE/CS 285 – Final Project Animated Scenes: Agent327Pinned, SpriteFrightSnail
 * Two shots of open movies, played frame by frame from films/: the set,
 * the props that move rigidly, and the characters' deforming meshes and
 * hair, under the film's camera and lamps. The argument is the shot's
 * frame (the first when there is none). With -1 the scene renders every
 * frame as a movie, and --frames picks a range of them, numbered from 0.
 * 768 x 322, 128 spp, halton, seed 0; max depth 2 (Pinned), 3 (the snail).
 * Agent 327: Operation Barbershop (Blender Animation Studio) and Sprite
 * Fright (Blender Studio), both CC-BY 4.0.
 *
 * Output: renders/3_Kajiya/5_AnimatedScenes/Agent327Pinned.png and
 * SpriteFrightSnail.png; a movie's frames in Agent327PinnedMovie/ and
 * SpriteFrightSnailMovie/ there
 */
#include "obj.h"
#include "rt.h"
#include "sceneutil.h"
#include "shaders.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace {

/* shot.txt ------------------------------------------------------------- */

/* A shot's folder holds shot.txt, which names everything else: the meshes,
 * the frames, one camera per frame, the lamps, and the rules below that
 * stand in for the film's shading tricks. */

struct ShotCamera {
    int frame;
    RtPoint eye, lookat;
    RtVector up;
    float fovy, focus, lensRadius;
};

/* A lamp: its kind and that kind's numbers, and two flags. */
struct ShotLamp {
    string kind;
    vector<float> v;
    bool glossyHidden = false; /* no mirror shows it (LAMP_NOT_GLOSSY) */
    int falloffPower = -1;      /* "falloff n d smooth": its light fades as r^n r^2 / (smooth + r^2) (FALLOFF) */
    float falloffD = 0, falloffSmooth = 0;
};

/* A hair material's strands: how opaque a strand is at its middle, and
 * the shape of its radius from root to tip (0: an even taper). */
struct StrandRule {
    string prefix;
    float coverage, shape;
};

struct GlowRule {
    string prefix;
    RtColor rgb;
};

/* An iris's color by the distance from its center (IRIS): rows of r, red,
 * green and blue, with r from 0 at the center to 1 at the rim. */
struct IrisRule {
    string prefix;
    vector<float> table;
};

struct Shot {
    string folder;
    int first = 0, last = 0, width = 0, height = 0;
    string staticFile, instancesFile, rigidFile, deformFile;
    vector<pair<int, int>> rigid; /* each rigid instance's groups in rigidFile */
    vector<ShotCamera> cameras;
    vector<ShotLamp> lamps;
    int depth = 3;              /* "depth n": the longest path */
    string environment;         /* "environment file": the sky that lights the scene */
    vector<float> backdrop;     /* "backdrop r g b ...": the sky the camera sees, by elevation (drawBackdrop) */
    vector<string> blockers;    /* "hidden_from_camera prefix": light blockers (BLOCKER) */
    vector<StrandRule> strands; /* "strands prefix coverage shape": hair drawn as round strands (StrandSet) */
    vector<GlowRule> glows;     /* "glow prefix r g b": a glow only camera rays see (GLOW) */
    vector<IrisRule> irises;    /* "iris prefix n r R G B ...": an iris's color by radius (IRIS) */
    bool thinGlass = false;     /* "thin_glass 1": glass a ray passes with a probability (THIN_GLASS) */
    bool record = false;        /* a lamp has a falloff: every surface notes its hits (NOTE_HIT) */
    vector<string> glossySurfaces; /* "glossy_surface prefix": mirrors, which show no glossy-hidden lamp */
    /* "variant name a b ...": an object whose vertex count changes has one deforming object per topology,
       each drawn at its frames a to b only */
    vector<pair<string, vector<int>>> variants;

    /* Whether the deforming group `name` is drawn at `frame`. */
    bool shown(const char *name, int frame) const
    {
        for (const auto &v : variants) {
            if (v.first == name) {
                for (size_t k = 0; k + 1 < v.second.size(); k += 2) {
                    if (frame >= v.second[k] && frame <= v.second[k + 1]) {
                        return true;
                    }
                }
                return false;
            }
        }
        return true;
    }
};

bool readShot(const string &folder, Shot &s)
{
    s.folder = folder;
    ifstream file(folder + "shot.txt");
    if (!file) {
        fprintf(stderr, "AnimatedScenes: cannot open %sshot.txt (unzip the shot's download at the project's root)\n",
                folder.c_str());
        return false;
    }
    string line, key;
    while (getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        istringstream in(line);
        in >> key;
        if (key == "frames") {
            in >> s.first >> s.last;
        } else if (key == "resolution") {
            in >> s.width >> s.height;
        } else if (key == "depth") {
            in >> s.depth;
        } else if (key == "environment") {
            in >> s.environment;
        } else if (key == "backdrop") {
            float x;
            while (in >> x) {
                s.backdrop.push_back(x);
            }
        } else if (key == "hidden_from_camera") {
            string prefix;
            in >> prefix;
            s.blockers.push_back(prefix);
        } else if (key == "strands") {
            StrandRule rule;
            in >> rule.prefix >> rule.coverage;
            if (!(in >> rule.shape)) {
                rule.shape = 0;
            }
            s.strands.push_back(rule);
        } else if (key == "glow") {
            GlowRule rule;
            in >> rule.prefix >> rule.rgb[0] >> rule.rgb[1] >> rule.rgb[2];
            s.glows.push_back(rule);
        } else if (key == "thin_glass") {
            int on = 0;
            in >> on;
            s.thinGlass = on != 0;
        } else if (key == "glossy_surface") {
            string prefix;
            in >> prefix;
            s.glossySurfaces.push_back(prefix);
        } else if (key == "iris") {
            IrisRule rule;
            int n = 0;
            in >> rule.prefix >> n;
            rule.table.resize(4 * (size_t)max(n, 0));
            for (size_t k = 0; k < rule.table.size(); k++) {
                in >> rule.table[k];
            }
            s.irises.push_back(rule);
        } else if (key == "static") {
            in >> s.staticFile;
        } else if (key == "instances") {
            in >> s.instancesFile;
        } else if (key == "rigid") {
            in >> s.rigidFile;
        } else if (key == "deform") {
            in >> s.deformFile;
        } else if (key == "variant") {
            pair<string, vector<int>> v;
            in >> v.first;
            int f;
            while (in >> f) {
                v.second.push_back(f);
            }
            s.variants.push_back(v);
        } else if (key == "r") {
            pair<int, int> range;
            in >> range.first >> range.second;
            s.rigid.push_back(range);
        } else if (key == "c") {
            ShotCamera c;
            in >> c.frame >> c.eye[0] >> c.eye[1] >> c.eye[2] >> c.lookat[0] >> c.lookat[1] >> c.lookat[2] >> c.up[0] >> c.up[1] >>
                c.up[2] >> c.fovy >> c.focus >> c.lensRadius;
            s.cameras.push_back(c);
        } else if (key == "l") {
            ShotLamp lamp;
            in >> lamp.kind;
            float x;
            while (in >> x) {
                lamp.v.push_back(x);
            }
            in.clear();
            string flag;
            while (in >> flag) {
                lamp.glossyHidden = lamp.glossyHidden || flag == "glossy_hidden";
                if (flag == "falloff") {
                    in >> lamp.falloffPower >> lamp.falloffD >> lamp.falloffSmooth;
                    s.record = true;
                }
            }
            s.lamps.push_back(lamp);
        }
    }
    return !s.cameras.empty();
}

/* A number in [0, 1) from a point's coordinates: the bits of the three
 * floats, mixed (the finalizer of MurmurHash3), and `salt` gives another.
 * The cutouts below draw their probabilities from it, so a surface point
 * makes the same choice for every ray. */
float pointHash(const RtPoint P, unsigned int salt)
{
    unsigned int h = salt;
    for (int k = 0; k < 3; k++) {
        unsigned int bits;
        memcpy(&bits, &P[k], sizeof bits);
        h = (h ^ bits) * 0x9e3779b1u;
        h ^= h >> 16;
        h *= 0x85ebca6bu;
        h ^= h >> 13;
        h *= 0xc2b2ae35u;
        h ^= h >> 16;
    }
    return (float)(h >> 8) * (1.0f / 16777216.0f);
}

/* lamps ---------------------------------------------------------------- */

/* A lamp's surface: the camera does not see it and it casts no shadow,
 * and a bounce ray finds it. */
RtInt LAMP(RtShadeContext *c) { return c->depth > 0 ? 1 : 0; }

/* Two rules below remember where the path met a surface, one value per
 * thread. They hold in a path tracer that follows one path at a time on
 * a thread, asks a cutout about a hit only when it is nearer than the
 * nearest hit so far, and runs a light sample's cutout and surface shader
 * at the next bounce's depth. */

/* A lamp that the film hides from mirrors: no mirror shows it, and every
 * other surface sees it as LAMP does. A mirror's cutout (GLOSSY_SURFACE)
 * notes where the path met it. A ray one bounce later that left that
 * point, so that the lamp's point lies on its line, does not find the
 * lamp. */
thread_local float glossyHitP[3] = {0, 0, 0};
thread_local int glossyHitDepth = -100;

RtInt LAMP_NOT_GLOSSY(RtShadeContext *c)
{
    if (c->depth <= 0) {
        return 0;
    }
    if (c->depth == glossyHitDepth + 1) {
        float len2 = 0, along = 0;
        for (int k = 0; k < 3; k++) {
            const float d = c->P[k] - glossyHitP[k];
            len2 += d * d;
            along += d * c->I[k];
        }
        if (along > 0 && along * along > 0.99998f * len2) {
            return 0;
        }
    }
    return 1;
}

RtInt GLOSSY_SURFACE(RtShadeContext *c)
{
    if (c->depth >= 0) {
        memcpy(glossyHitP, c->P, sizeof glossyHitP);
        glossyHitDepth = c->depth;
    }
    return 1;
}

/* A lamp whose light falls off in its own way: the emission set for a
 * point at distance d is scaled by f(r) / f(d) at the distance r from the
 * point it lights, f(r) = r^n r^2 / (smooth + r^2). With n = 2 the light
 * does not fade with distance. The point lit is the hit the path made one
 * bounce before the lamp, which every surface's cutout notes in hitP
 * (NOTE_HIT). */
thread_local float hitP[8][3];

struct FalloffParams {
    int power;
    float d, smooth;
};

float falloffFactor(const FalloffParams &p, float r2)
{
    const float r = sqrtf(r2);
    return powf(r, (float)p.power) * r2 / (p.smooth + r2);
}

void FALLOFF(RtShadeContext *c)
{
    const FalloffParams *p = (const FalloffParams *)c->params;
    const int k = c->depth - 1;
    if (k < 0 || k >= 8) {
        return;
    }
    float r2 = 0;
    for (int i = 0; i < 3; i++) {
        r2 += (c->P[i] - hitP[k][i]) * (c->P[i] - hitP[k][i]);
    }
    const float scale = falloffFactor(*p, r2) / falloffFactor(*p, p->d * p->d);
    for (int i = 0; i < 3; i++) {
        c->m.emission[i] *= scale;
    }
}

bool has(const ShotLamp &lamp, size_t count)
{
    if (lamp.v.size() < count) {
        fprintf(stderr, "AnimatedScenes: a %s lamp needs %d numbers, shot.txt gives %d\n", lamp.kind.c_str(), (int)count,
                (int)lamp.v.size());
        return false;
    }
    return true;
}

/* Every lamp of the shot. One lamp of the film may be several here. The
 * sun is a disc 3 km from the point the camera looks at. */
void drawLamps(const Shot &s, const Vec3 &about)
{
    for (size_t n = 0; n < s.lamps.size(); n++) {
        const ShotLamp &lamp = s.lamps[n];
        const float *v = lamp.v.data();
        const FalloffParams falloff = {lamp.falloffPower, lamp.falloffD, lamp.falloffSmooth};
        rtSurface(lamp.falloffPower >= 0 ? FALLOFF : NULL, &falloff, sizeof falloff);
        if (lamp.kind == "quad" && has(lamp, 12)) {
            const Vec3 c(v), eu(v + 3), ev(v + 6);
            RtMaterial m = EMITTER(v[9], v[10], v[11]);
            rtMaterial(&m);
            rtCutout(lamp.glossyHidden ? LAMP_NOT_GLOSSY : LAMP, NULL, 0);
            Quad(c - eu * 0.5f - ev * 0.5f, eu, ev);
        } else if (lamp.kind == "disc" && has(lamp, 13)) {
            RtMaterial m = EMITTER(v[10], v[11], v[12]);
            rtMaterial(&m);
            rtCutout(lamp.glossyHidden ? LAMP_NOT_GLOSSY : LAMP, NULL, 0);
            Disc(Vec3(v), Vec3(v + 3), Vec3(v + 6), v[9]);
        } else if (lamp.kind == "sphere" && has(lamp, 7)) {
            RtMaterial m = EMITTER(v[4], v[5], v[6]);
            rtMaterial(&m);
            rtCutout(LAMP_SPHERE, NULL, 0);
            rtTransformBegin();
                rtTranslate(v[0], v[1], v[2]);
                rtSphere(v[3]);
            rtTransformEnd();
        } else if (lamp.kind == "spot" && has(lamp, 11)) {
            RtPoint p = {v[0], v[1], v[2]};
            RtVector d = {v[3], v[4], v[5]};
            RtColor I = {v[6], v[7], v[8]};
            rtSpotLight(p, d, I, v[9], v[10], 0);
        } else if (lamp.kind == "sun" && has(lamp, 7)) {
            RtColor E = {v[3], v[4], v[5]};
            rtCutout(LAMP, NULL, 0);
            SunDisc(Vec3(v), E, v[6], about, 3000.0f);
        } else {
            fprintf(stderr, "AnimatedScenes: a lamp of kind '%s' is not drawn\n", lamp.kind.c_str());
        }
    }
    rtCutout(NULL, NULL, 0);
    rtSurface(NULL, NULL, 0);
}

/* materials ------------------------------------------------------------ */

/* Glass that lets shadow rays through, as the film's panes do, so what
 * stands behind it is lit by the lamps directly. */
RtInt PANE(RtShadeContext *c) { return c->depth < 0 ? 0 : 1; }

/* Glass that is mostly clear and does not bend light (cabinet doors,
 * bottles, jars): a ray, a shadow ray too, passes it with the clear
 * share's probability, and otherwise meets the glass's reflection and
 * grime (THIN_GLASS). A ray that passes spends no bounce. */
RtInt THIN_GLASS_CUTOUT(RtShadeContext *c)
{
    if (pointHash(c->P, 0x2c1b3c6du) >= *(const float *)c->params) {
        return 0;
    }
    return GLOSSY_SURFACE(c); /* the share met is a reflection, so no glossy-hidden lamp shows in it */
}

/* The share a ray meets: the material's colors (its color map's, when it
 * has one) over that share, nothing passing, and a sharp reflection. */
struct ThinGlassParams {
    float k;  /* 1 over the share met */
    RtInt kd; /* the color map, or -1 */
};

void THIN_GLASS(RtShadeContext *c)
{
    const ThinGlassParams *p = (const ThinGlassParams *)c->params;
    const float k = p->k;
    if (p->kd >= 0) {
        RtFloat rgba[4];
        rtTexture(p->kd, c->u, c->v, rgba);
        for (int i = 0; i < 3; i++) {
            c->m.albedo[i] = rgba[i];
        }
    }
    for (int i = 0; i < 3; i++) {
        c->m.albedo[i] = min(1.0f, c->m.albedo[i] * k);
        c->m.specular[i] = min(1.0f, c->m.specular[i] * k);
    }
    c->m.transmission = 0;
    c->m.roughness = min(c->m.roughness, 0.05f);
}

/* A shell that is all but clear and bends nothing (an eye's glint) is
 * left out, since a ray through it would spend a bounce. */
RtInt NEVER(RtShadeContext *c)
{
    (void)c;
    return 0;
}

/* A light blocker: a shape put in a lamp's way. The camera does not see
 * it, and it shadows the set. */
RtInt BLOCKER(RtShadeContext *c) { return c->depth == 0 ? 0 : 1; }

/* A hair strand that is partly transparent: a ray stops at it with the
 * given probability and passes otherwise, a shadow ray too. This one is
 * for a strand drawn as a flat ribbon (a group StrandSet does not
 * rebuild). */
RtInt STRANDS(RtShadeContext *c) { return pointHash(c->P, 0x51ed270bu) < *(const float *)c->params ? 1 : 0; }

/* How opaque a round strand is around its front, as a share of its
 * middle's: it fades out toward its silhouette. u runs around the
 * strand's front (StrandSet), from one silhouette (0) over the middle
 * (0.5) to the other (1). */
float strandEdge(float u)
{
    static const float X[4] = {0, 0.175f, 0.499f, 1}, Y[4] = {1, 0.924f, 0.174f, 0};
    const float sine = sinf(3.14159265f * u);
    const float x = sine * sine; /* the squared cosine to the ray: 1 at the middle, 0 at the silhouette */
    for (int k = 0; k < 3; k++) {
        if (x <= X[k + 1]) {
            return 1 - (Y[k] + (Y[k + 1] - Y[k]) * (x - X[k]) / (X[k + 1] - X[k]));
        }
    }
    return 1;
}

/* A round strand (StrandSet): the ray stops with the strand's opacity at
 * that place around it. */
bool strandStops(const RtShadeContext *c, float coverage)
{
    return pointHash(c->P, 0x51ed270bu) < coverage * strandEdge(c->u);
}

RtInt SOFT_STRANDS(RtShadeContext *c) { return strandStops(c, *(const float *)c->params) ? 1 : 0; }

/* A surface that glows and that only camera rays see: an eye's highlight.
 * The glow is the shader's, so it is no light. */
void GLOW(RtShadeContext *c)
{
    const float *rgb = (const float *)c->params;
    for (int k = 0; k < 3; k++) {
        c->m.albedo[k] = c->m.specular[k] = 0;
        c->m.emission[k] = rgb[k];
    }
}

RtInt CAMERA_ONLY(RtShadeContext *c) { return c->depth == 0 ? 1 : 0; }

/* An iris, whose albedo is a table of the distance from the eye's axis
 * over the rim's. The axis runs from the eyeball's middle (the mean of
 * its white's vertices) through the iris's (the mean of the iris's), both
 * in the mesh's own coordinates (Po). */
struct IrisParams {
    float center[3], axis[3], rim;
    int n;
    float table[4 * 16];
};

void IRIS(RtShadeContext *c)
{
    const IrisParams *p = (const IrisParams *)c->params;
    float v[3], along = 0, perp2 = 0;
    for (int k = 0; k < 3; k++) {
        v[k] = c->Po[k] - p->center[k];
        along += v[k] * p->axis[k];
    }
    for (int k = 0; k < 3; k++) {
        const float d = v[k] - along * p->axis[k];
        perp2 += d * d;
    }
    const float r = sqrtf(perp2) / p->rim;
    const float *t = p->table;
    int i = 0;
    while (i + 1 < p->n - 1 && r > t[4 * (i + 1)]) {
        i++;
    }
    float f = p->n > 1 ? (r - t[4 * i]) / (t[4 * (i + 1)] - t[4 * i]) : 0;
    f = f < 0 ? 0 : f > 1 ? 1 : f;
    const int j = p->n > 1 ? i + 1 : i;
    for (int k = 0; k < 3; k++) {
        c->m.albedo[k] = t[4 * i + 1 + k] * (1 - f) + t[4 * j + 1 + k] * f;
    }
}

/* Every surface's cutout in a shot with a falloff lamp: the rule of the
 * surface's kind, and the accepted hit noted in hitP for FALLOFF. Since a
 * cutout is asked only about a hit nearer than the nearest so far, the
 * last hit a ray accepts is its nearest. */
struct NoteParams {
    int kind;       /* 0: a surface; 1: a light blocker; 2: a pane; 3: a clear shell, left out; 4: a strand drawn as
                       a flat ribbon; 5: a glow only camera rays see; 6: a round strand (StrandSet); 7: thin glass
                       (coverage: the share a ray meets); 8: a mirror (GLOSSY_SURFACE) */
    RtInt alphaTex; /* an alpha mask (its red channel), or -1 */
    float coverage; /* a strand's: the probability that a ray stops at it (kind 6: at its middle) */
};

RtInt kindRule(RtShadeContext *c)
{
    const NoteParams *p = (const NoteParams *)c->params;
    if (p->kind == 3 || (p->kind == 5 && c->depth != 0)) {
        return 0;
    }
    if (p->kind == 4 && pointHash(c->P, 0x51ed270bu) >= p->coverage) {
        return 0;
    }
    if (p->kind == 6 && !strandStops(c, p->coverage)) {
        return 0;
    }
    if (p->kind == 7 && pointHash(c->P, 0x2c1b3c6du) >= p->coverage) {
        return 0;
    }
    if (p->kind == 7 || p->kind == 8) {
        GLOSSY_SURFACE(c);
    }
    if (p->alphaTex >= 0) {
        RtFloat rgba[4];
        rtTexture(p->alphaTex, c->u, c->v, rgba);
        if (rgba[0] < 0.5f) {
            return 0;
        }
    }
    if (c->depth < 0) {
        return p->kind == 2 ? 0 : 1;
    }
    if (c->depth == 0) {
        return p->kind == 1 ? 0 : 1;
    }
    return 1;
}

RtInt NOTE_HIT(RtShadeContext *c)
{
    const RtInt keep = kindRule(c);
    if (keep && c->depth >= 0 && c->depth < 8) {
        memcpy(hitP[c->depth], c->P, sizeof hitP[0]);
    }
    return keep;
}

const Shot *hookShot = NULL; /* the shot being drawn, for the hook */

/* The cutout of a material of the given kind (NoteParams): NOTE_HIT when
 * the shot has a falloff lamp, else the plain rule of its kind. */
void bindCutout(int kind, RtInt alphaTex, float coverage = 1)
{
    if (hookShot && hookShot->record) {
        NoteParams p = {kind, alphaTex, coverage};
        rtCutout(NOTE_HIT, &p, sizeof p);
    } else if (kind == 4) {
        rtCutout(STRANDS, &coverage, sizeof coverage);
    } else if (kind == 6) {
        rtCutout(SOFT_STRANDS, &coverage, sizeof coverage);
    } else if (kind == 5) {
        rtCutout(CAMERA_ONLY, NULL, 0);
    } else if (kind == 7) {
        rtCutout(THIN_GLASS_CUTOUT, &coverage, sizeof coverage);
    } else if (kind == 8) {
        rtCutout(GLOSSY_SURFACE, NULL, 0);
    } else if (kind == 1) {
        rtCutout(BLOCKER, NULL, 0);
    } else if (kind == 2) {
        rtCutout(PANE, NULL, 0);
    } else if (kind == 3) {
        rtCutout(NEVER, NULL, 0);
    } /* else what ObjDraw bound stays: an alpha mask's cutout, or none */
}

/* The shot's rule for a hair material, or NULL. */
const StrandRule *strandRule(const char *material)
{
    for (size_t i = 0; hookShot && i < hookShot->strands.size(); i++) {
        const StrandRule &rule = hookShot->strands[i];
        if (strncmp(material, rule.prefix.c_str(), rule.prefix.size()) == 0) {
            return &rule;
        }
    }
    return NULL;
}

/* The shot's iris rule for a material, or NULL. */
const IrisRule *irisRule(const char *material)
{
    for (size_t i = 0; hookShot && i < hookShot->irises.size(); i++) {
        const IrisRule &rule = hookShot->irises[i];
        if (strncmp(material, rule.prefix.c_str(), rule.prefix.size()) == 0) {
            return &rule;
        }
    }
    return NULL;
}

/* IRIS's parameters for the group of `mesh` with this material, from its
 * vertices as they are in this frame. False if the mesh has no such group. */
bool irisParams(const ObjMesh *mesh, const char *material, const IrisRule &rule, IrisParams &p)
{
    const ObjGroup *iris = NULL;
    for (int k = 0; mesh && k < mesh->ngroups && !iris; k++) {
        if (strcmp(mesh->groups[k].material, material) == 0) {
            iris = &mesh->groups[k];
        }
    }
    if (!iris || iris->nvertices == 0 || rule.table.size() < 4 || rule.table.size() > 4 * 16) {
        return false;
    }
    Vec3 center(0, 0, 0), middle(0, 0, 0);
    for (RtInt i = 0; i < iris->nvertices; i++) {
        center += Vec3(iris->P[i]);
    }
    center /= (float)iris->nvertices;
    int count = 0; /* the eye's white: the object's other group */
    for (int k = 0; k < mesh->ngroups; k++) {
        const ObjGroup &g = mesh->groups[k];
        if (&g != iris && strcmp(g.name, iris->name) == 0) {
            for (RtInt i = 0; i < g.nvertices; i++) {
                middle += Vec3(g.P[i]);
            }
            count += g.nvertices;
        }
    }
    const Vec3 axis = count > 0 ? normalize(center - middle / (float)count) : Vec3(0, 0, 0);
    float rim = 0;
    for (RtInt i = 0; i < iris->nvertices; i++) {
        const Vec3 v = Vec3(iris->P[i]) - center;
        rim = max(rim, length(v - axis * dot(v, axis)));
    }
    if (!(rim > 0)) {
        return false;
    }
    const float c3[3] = {center.x, center.y, center.z}, a3[3] = {axis.x, axis.y, axis.z};
    memcpy(p.center, c3, sizeof c3);
    memcpy(p.axis, a3, sizeof a3);
    p.rim = rim;
    p.n = (int)(rule.table.size() / 4);
    memcpy(p.table, rule.table.data(), sizeof(float) * rule.table.size());
    return true;
}

/* ObjDraw's hook: the rule for each material. `user` is the mesh being
 * drawn, NULL for an instance's prototype. */
void paneHook(const char *material, void *user)
{
    const ObjMesh *mesh = (const ObjMesh *)user;
    for (size_t i = 0; hookShot && i < hookShot->blockers.size(); i++) {
        if (strncmp(material, hookShot->blockers[i].c_str(), hookShot->blockers[i].size()) == 0) {
            RtMaterial black = MATTE(0, 0, 0);
            rtMaterial(&black);
            rtSurface(NULL, NULL, 0);
            bindCutout(1, -1);
            return;
        }
    }
    for (size_t i = 0; hookShot && i < hookShot->glows.size(); i++) {
        const GlowRule &rule = hookShot->glows[i];
        if (strncmp(material, rule.prefix.c_str(), rule.prefix.size()) == 0) {
            RtMaterial black = MATTE(0, 0, 0);
            rtMaterial(&black);
            rtSurface(GLOW, rule.rgb, sizeof rule.rgb);
            bindCutout(5, -1);
            return;
        }
    }
    for (size_t i = 0; hookShot && i < hookShot->glossySurfaces.size(); i++) {
        if (strncmp(material, hookShot->glossySurfaces[i].c_str(), hookShot->glossySurfaces[i].size()) == 0) {
            bindCutout(8, -1);
            return;
        }
    }
    if (const IrisRule *rule = irisRule(material)) {
        IrisParams p;
        if (irisParams(mesh, material, *rule, p)) {
            rtSurface(IRIS, &p, sizeof p);
        }
        bindCutout(0, -1);
        return;
    }
    if (const StrandRule *rule = strandRule(material)) {
        /* A flat ribbon shows 0.64 of its width on average, and the round
         * strand's soft edge averages 0.75 of its middle's opacity. */
        bindCutout(4, -1, min(1.0f, rule->coverage * 0.75f / 0.64f));
        return;
    }
    for (int i = 0; mesh && i < mesh->nmaterials; i++) {
        const ObjMaterial &m = mesh->materials[i];
        if (strcmp(m.name, material) == 0) {
            const RtInt alpha = m.map_d[0] && m.dHandle >= 0 ? m.dHandle : -1;
            if (1 - m.d >= 0.98f && !m.map_d[0] && m.Ni < 1.01f) {
                bindCutout(3, -1);
            } else if (hookShot && hookShot->thinGlass && !m.map_d[0] && m.d > 0.005f &&
                       (1 - m.d > 0.5f ? m.Ni < 1.01f : 1 - m.d >= 0.3f)) {
                const ThinGlassParams glass = {1 / m.d, m.map_Kd[0] ? m.kdHandle : -1};
                rtSurface(THIN_GLASS, &glass, sizeof glass);
                bindCutout(7, -1, m.d);
            } else if (1 - m.d > 0.5f && !m.map_d[0]) {
                bindCutout(2, -1);
            } else {
                bindCutout(0, alpha);
            }
            return;
        }
    }
    bindCutout(0, -1);
}

/* the camera's sky ----------------------------------------------------- */

/* A film can show the camera one sky and light the scene with another.
 * The scene has one environment, the light's. The camera's is a sphere
 * around everything that only camera rays find, glowing with the color of
 * the ray's elevation. Its glow is the shader's, so it is no light. */
struct BackdropParams {
    int n;            /* colors, evenly spaced from straight down to straight up */
    float rgb[3 * 64];
};

void BACKDROP(RtShadeContext *c)
{
    const BackdropParams *p = (const BackdropParams *)c->params;
    const float y = c->I[1] < -1 ? -1 : c->I[1] > 1 ? 1 : c->I[1];
    const float x = (std::asin(y) / 3.14159265f + 0.5f) * (float)(p->n - 1);
    const int i = x >= (float)(p->n - 1) ? p->n - 2 : (int)x;
    const float t = x - (float)i;
    for (int k = 0; k < 3; k++) {
        c->m.albedo[k] = c->m.specular[k] = 0;
        c->m.emission[k] = p->rgb[3 * i + k] * (1 - t) + p->rgb[3 * (i + 1) + k] * t;
    }
}

void drawBackdrop(const Shot &s, const RtPoint eye)
{
    BackdropParams params;
    params.n = (int)(s.backdrop.size() / 3);
    if (params.n < 2 || params.n > 64) {
        return;
    }
    for (size_t k = 0; k < s.backdrop.size(); k++) {
        params.rgb[k] = s.backdrop[k];
    }
    RtMaterial black = MATTE(0, 0, 0);
    rtMaterial(&black);
    rtSurface(BACKDROP, &params, sizeof params);
    rtCutout(CAMERA_ONLY, NULL, 0);
    rtTransformBegin();
        rtTranslate(eye[0], eye[1], eye[2]);
        rtSphere(900);
    rtTransformEnd();
    rtSurface(NULL, NULL, 0);
    rtCutout(NULL, NULL, 0);
}

/* frames --------------------------------------------------------------- */

/* A vector in double, for the normals' sums below. */
struct Vec3d {
    double x, y, z;
    Vec3d(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    Vec3d operator-(const Vec3d &o) const { return Vec3d(x - o.x, y - o.y, z - o.z); }
    Vec3d operator/(double s) const { return Vec3d(x / s, y / s, z / s); }
};
double dot(const Vec3d &a, const Vec3d &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double length(const Vec3d &a) { return sqrt(dot(a, a)); }
Vec3d cross(const Vec3d &a, const Vec3d &b) { return Vec3d(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }

/* A deforming mesh's normals, computed from a frame's positions: each
 * triangle's unit normal weighted by its corner's angle, summed over the
 * corners that shared a position and a normal in deform.cmesh, and turned
 * to the side its stored normal faced there. So a hard edge stays hard
 * and a texture seam stays smooth. */
struct Welding {
    vector<int> key;      /* per vertex, over every group in order */
    vector<int> tri;      /* three vertices per triangle */
    vector<double> sign;  /* per key */
    vector<float> rest;   /* per key: the stored normal, for a key with no area */
    int nkeys = 0;

    void sums(const vector<double> &P, vector<double> &acc) const
    {
        acc.assign(3 * (size_t)nkeys, 0.0);
        for (size_t t = 0; t < tri.size(); t += 3) {
            const double *p[3] = {&P[3 * (size_t)tri[t]], &P[3 * (size_t)tri[t + 1]], &P[3 * (size_t)tri[t + 2]]};
            const Vec3d a(p[0][0], p[0][1], p[0][2]), b(p[1][0], p[1][1], p[1][2]), c(p[2][0], p[2][1], p[2][2]);
            Vec3d n = cross(b - a, c - a);
            const double ln = length(n);
            if (!(ln > 0)) {
                continue;
            }
            n = n / ln;
            const Vec3d corner[3][3] = {{a, b, c}, {b, c, a}, {c, a, b}}; /* the corner, then the other two */
            for (int j = 0; j < 3; j++) {
                const Vec3d e1 = corner[j][1] - corner[j][0], e2 = corner[j][2] - corner[j][0];
                const double l1 = length(e1), l2 = length(e2);
                if (!(l1 > 0 && l2 > 0)) {
                    continue;
                }
                const double w = acos(fmin(1.0, fmax(-1.0, dot(e1, e2) / (l1 * l2))));
                double *s = &acc[3 * (size_t)key[tri[t + j]]];
                s[0] += n.x * w;
                s[1] += n.y * w;
                s[2] += n.z * w;
            }
        }
    }

    /* From deform.cmesh as loaded, before any frame replaces its vertices. */
    void build(const ObjMesh *m)
    {
        struct Corner {
            uint32_t p[3];
            long long n[3];
            int vertex;
        };
        vector<Corner> corners;
        vector<double> P;
        int base = 0;
        for (int k = 0; k < m->ngroups; k++) {
            const ObjGroup &g = m->groups[k];
            for (int i = 0; i < g.nvertices; i++) {
                Corner c;
                memcpy(c.p, g.P[i], sizeof c.p);
                for (int j = 0; j < 3; j++) {
                    c.n[j] = (long long)nearbyint((double)g.N[i][j] * 1e4);
                    P.push_back(g.P[i][j]);
                }
                c.vertex = base + i;
                corners.push_back(c);
            }
            for (int i = 0; i < 3 * g.npolys; i++) {
                tri.push_back(base + g.verts[i]);
            }
            base += g.nvertices;
        }
        vector<Corner> sorted = corners;
        sort(sorted.begin(), sorted.end(), [](const Corner &x, const Corner &y) {
            const int c = memcmp(x.p, y.p, sizeof x.p);
            if (c != 0) {
                return c < 0;
            }
            for (int j = 0; j < 3; j++) {
                if (x.n[j] != y.n[j]) {
                    return x.n[j] < y.n[j];
                }
            }
            return x.vertex < y.vertex;
        });
        key.assign(corners.size(), 0);
        vector<int> first; /* each key's first vertex */
        for (size_t i = 0; i < sorted.size(); i++) {
            const bool same = i > 0 && memcmp(sorted[i].p, sorted[i - 1].p, sizeof sorted[i].p) == 0 &&
                              memcmp(sorted[i].n, sorted[i - 1].n, sizeof sorted[i].n) == 0;
            if (!same) {
                first.push_back(sorted[i].vertex);
            }
            key[sorted[i].vertex] = (int)first.size() - 1;
        }
        nkeys = (int)first.size();
        vector<double> acc;
        sums(P, acc);
        sign.assign(nkeys, 1.0);
        rest.assign(3 * (size_t)nkeys, 0.0f);
        vector<const RtNormal *> normalOf(corners.size());
        base = 0;
        for (int k = 0; k < m->ngroups; k++) {
            for (int i = 0; i < m->groups[k].nvertices; i++) {
                normalOf[base + i] = &m->groups[k].N[i];
            }
            base += m->groups[k].nvertices;
        }
        for (int q = 0; q < nkeys; q++) {
            const float *n0 = *normalOf[first[q]];
            const double *s = &acc[3 * (size_t)q];
            sign[q] = s[0] * n0[0] + s[1] * n0[1] + s[2] * n0[2] < 0 ? -1.0 : 1.0;
            memcpy(&rest[3 * (size_t)q], n0, 3 * sizeof(float));
        }
    }

    /* Every group's normals from its current positions, for the groups
     * whose frame did not carry them (`computed[k]`). */
    void apply(ObjMesh *m, const vector<char> &computed) const
    {
        vector<double> P;
        P.reserve(3 * key.size());
        for (int k = 0; k < m->ngroups; k++) {
            for (int i = 0; i < m->groups[k].nvertices; i++) {
                for (int j = 0; j < 3; j++) {
                    P.push_back(m->groups[k].P[i][j]);
                }
            }
        }
        vector<double> acc;
        sums(P, acc);
        size_t base = 0;
        for (int k = 0; k < m->ngroups; k++) {
            ObjGroup &g = m->groups[k];
            for (int i = 0; computed[k] && i < g.nvertices; i++) {
                const int q = key[base + i];
                const double *s = &acc[3 * (size_t)q];
                const double ln = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
                for (int j = 0; j < 3; j++) {
                    g.N[i][j] = ln > 0 ? (float)(s[j] / ln * sign[q]) : rest[3 * (size_t)q + j];
                }
            }
            base += g.nvertices;
        }
    }
};

/* A unit normal from two 16-bit octahedral coordinates. */
void octDecode(const uint16_t *q, float *n)
{
    float x = q[0] / 65535.0f * 2 - 1, y = q[1] / 65535.0f * 2 - 1;
    const float z = 1 - fabsf(x) - fabsf(y);
    if (z < 0) {
        const float ox = x;
        x = (1 - fabsf(y)) * (ox >= 0 ? 1.0f : -1.0f);
        y = (1 - fabsf(ox)) * (y >= 0 ? 1.0f : -1.0f);
    }
    const float ln = sqrtf(x * x + y * y + z * z);
    n[0] = x / ln;
    n[1] = y / ln;
    n[2] = z / ln;
}

/* compact meshes ------------------------------------------------------- */

/* One zigzag varint of up to 64 bits from p, advancing it. False past `end`. */
bool readVarint64(const unsigned char *&p, const unsigned char *end, int64_t &x)
{
    uint64_t z = 0;
    for (int shift = 0; shift < 70; shift += 7) {
        if (p >= end) {
            return false;
        }
        const unsigned char b = *p++;
        z |= (uint64_t)(b & 127) << shift;
        if (b < 128) {
            x = (int64_t)(z >> 1) ^ -(int64_t)(z & 1);
            return true;
        }
    }
    return false;
}

/* A section of a .cmesh file: its bytes, read from the front. */
struct Section {
    const unsigned char *p = NULL, *end = NULL;
    bool next(int64_t &x) { return readVarint64(p, end, x); }
};

/* n floats stored as byte planes (every float's first byte, then every
 * second byte, and so on) into dst. False when the section is short. */
bool fromPlanes(Section &s, size_t n, float *dst)
{
    if ((size_t)(s.end - s.p) < 4 * n) {
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        const uint32_t u = (uint32_t)s.p[i] | (uint32_t)s.p[n + i] << 8 | (uint32_t)s.p[2 * n + i] << 16 | (uint32_t)s.p[3 * n + i] << 24;
        memcpy(dst + i, &u, 4);
    }
    s.p += 4 * n;
    return true;
}

/* A compact mesh ("GRTCMSH1", little-endian): a header of 36 bytes, the
 * materials and the groups as obj.h's binary .mesh has them, then seven
 * sections, each a byte count and its bytes: the polygon sizes, the corner
 * indices (each less the one before), the positions (on a grid of
 * 2^-pbits m, a coordinate at a time, each less the one before, or exact
 * floats), the normals (two 16-bit octahedral numbers), the zero-length
 * normals, the texture coordinates (on a grid of 2^-uvbits), and the
 * colors. Every integer is a zigzag varint. Returns the mesh as obj_load
 * would, so obj_free frees it, or NULL and a message. */
ObjMesh *loadMesh(const string &file)
{
    const char *path = file.c_str();
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "AnimatedScenes: cannot open %s\n", path);
        return NULL;
    }
    vector<unsigned char> buf;
    fseek(f, 0, SEEK_END);
    buf.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    const bool read = buf.empty() || fread(buf.data(), 1, buf.size(), f) == buf.size();
    fclose(f);
    RtInt h[7];
    const size_t matBytes = 64 + 3 * sizeof(RtColor) + 4 * sizeof(RtFloat) + 6 * 256, groupBytes = 128 + 5 * sizeof(RtInt);
    if (!read || buf.size() < 36 || memcmp(buf.data(), "GRTCMSH1", 8) != 0) {
        fprintf(stderr, "AnimatedScenes: %s is not a GRTCMSH1 file\n", path);
        return NULL;
    }
    memcpy(h, buf.data() + 8, sizeof h);
    const RtInt nmaterials = h[1], ngroups = h[2], pbits = h[4], uvbits = h[5], exact = h[6];
    if (h[0] != 0x01020304 || nmaterials < 0 || ngroups < 0 || buf.size() < 36 + matBytes * nmaterials + groupBytes * ngroups) {
        fprintf(stderr, "AnimatedScenes: %s is damaged, or this machine is not little-endian\n", path);
        return NULL;
    }
    ObjMesh *mesh = new ObjMesh;
    mesh->nmaterials = nmaterials;
    mesh->ngroups = ngroups;
    mesh->ntriangles = h[3];
    mesh->materials = new ObjMaterial[(size_t)nmaterials + 1];
    mesh->groups = new ObjGroup[(size_t)ngroups + 1];
    const unsigned char *p = buf.data() + 36;
    for (int i = 0; i < nmaterials; i++) { /* as obj.h's mesh_save writes a material */
        ObjMaterial &mt = mesh->materials[i];
        memset(&mt, 0, sizeof mt);
        memcpy(mt.name, p, 64);
        memcpy(mt.Kd, p + 64, sizeof(RtColor));
        memcpy(mt.Ks, p + 76, sizeof(RtColor));
        memcpy(mt.Ke, p + 88, sizeof(RtColor));
        memcpy(&mt.Ns, p + 100, 4);
        memcpy(&mt.d, p + 104, 4);
        memcpy(&mt.Ni, p + 108, 4);
        memcpy(&mt.Pm, p + 112, 4);
        char *maps[6] = {mt.map_Kd, mt.map_d, mt.map_Ke, mt.map_Pm, mt.map_Pr, mt.map_norm};
        for (int k = 0; k < 6; k++) {
            memcpy(maps[k], p + 116 + 256 * k, 256);
        }
        mt.kdHandle = mt.dHandle = -2;
        p += matBytes;
    }
    vector<RtInt> totals((size_t)ngroups);
    bool ok = true;
    for (int k = 0; k < ngroups; k++) {
        ObjGroup &g = mesh->groups[k];
        RtInt v[5];
        memcpy(g.name, p, 64);
        memcpy(g.material, p + 64, 64);
        memcpy(v, p + 128, sizeof v);
        p += groupBytes;
        g.materialIndex = v[0];
        g.npolys = v[1];
        totals[k] = v[2];
        g.nvertices = v[3];
        ok = ok && v[1] >= 0 && v[2] >= 0 && v[3] >= 0;
        g.nverts = new RtInt[(size_t)max(v[1], 0) + 1];
        g.verts = new RtInt[(size_t)max(v[2], 0) + 1];
        g.P = new RtPoint[(size_t)max(v[3], 0) + 1];
        g.N = (v[4] & 1) ? new RtNormal[(size_t)max(v[3], 0) + 1] : NULL;
        g.st = (v[4] & 2) ? new RtFloat[2 * (size_t)max(v[3], 0) + 1] : NULL;
        g.Cs = (v[4] & 4) ? new RtColor[(size_t)max(v[3], 0) + 1] : NULL;
    }
    Section sec[7];
    const unsigned char *end = buf.data() + buf.size();
    for (int k = 0; ok && k < 7; k++) {
        int64_t n = 0;
        ok = end - p >= 8;
        if (ok) {
            memcpy(&n, p, 8);
            p += 8;
            ok = n >= 0 && n <= end - p;
        }
        if (ok) {
            sec[k].p = p;
            sec[k].end = p + n;
            p += n;
        }
    }
    ok = ok && p == end;
    const double pstep = ldexp(1.0, -pbits), ustep = ldexp(1.0, -uvbits);
    int64_t x = 0;
    /* 1 polygon sizes, 2 corner indices (each less the one before) */
    for (int k = 0; ok && k < ngroups; k++) {
        for (RtInt i = 0; ok && i < mesh->groups[k].npolys; i++) {
            ok = sec[0].next(x);
            mesh->groups[k].nverts[i] = (RtInt)x;
        }
    }
    for (int k = 0; ok && k < ngroups; k++) {
        int64_t at = 0;
        for (RtInt i = 0; ok && i < totals[k]; i++) {
            ok = sec[1].next(x);
            at += x;
            mesh->groups[k].verts[i] = (RtInt)at;
        }
    }
    /* 3 positions: a coordinate at a time on the grid, or float byte planes */
    if (exact) {
        size_t n = 0;
        for (int k = 0; k < ngroups; k++) {
            n += 3 * (size_t)mesh->groups[k].nvertices;
        }
        vector<float> all(n);
        ok = ok && fromPlanes(sec[2], n, all.data());
        for (int k = 0, at = 0; ok && k < ngroups; k++) {
            memcpy(mesh->groups[k].P, all.data() + at, sizeof(RtPoint) * (size_t)mesh->groups[k].nvertices);
            at += 3 * mesh->groups[k].nvertices;
        }
    } else {
        for (int a = 0; a < 3; a++) {
            for (int k = 0; ok && k < ngroups; k++) {
                int64_t q = 0;
                for (RtInt i = 0; ok && i < mesh->groups[k].nvertices; i++) {
                    ok = sec[2].next(x);
                    q += x;
                    mesh->groups[k].P[i][a] = (float)((double)q * pstep);
                }
            }
        }
    }
    /* 4 normals and 5 the zero-length ones: octahedral numbers, a coordinate at a time, over the vertices whose
     * normal is not zero-length, or float byte planes */
    size_t nn = 0;
    for (int k = 0; k < ngroups; k++) {
        nn += mesh->groups[k].N ? (size_t)mesh->groups[k].nvertices : 0;
    }
    vector<float> normals(3 * nn);
    if (exact) {
        ok = ok && fromPlanes(sec[3], 3 * nn, normals.data());
    } else if (ok) {
        vector<char> zero(nn, 0);
        int64_t count = 0, at = 0;
        ok = sec[4].next(count) && count >= 0 && (size_t)count <= nn;
        vector<size_t> zeros;
        for (int64_t i = 0; ok && i < count; i++) {
            ok = sec[4].next(x);
            at += x;
            ok = ok && at >= 0 && (size_t)at < nn;
            if (ok) {
                zero[(size_t)at] = 1;
                zeros.push_back((size_t)at);
            }
        }
        ok = ok && (size_t)(sec[4].end - sec[4].p) == 12 * zeros.size();
        for (size_t i = 0; ok && i < zeros.size(); i++) {
            memcpy(&normals[3 * zeros[i]], sec[4].p + 12 * i, 12);
        }
        vector<uint16_t> oct(2 * nn, 0);
        for (int c = 0; c < 2; c++) {
            size_t v = 0;
            for (int k = 0; ok && k < ngroups; k++) {
                if (!mesh->groups[k].N) {
                    continue;
                }
                int64_t q = 0;
                for (RtInt i = 0; ok && i < mesh->groups[k].nvertices; i++, v++) {
                    if (zero[v]) {
                        continue;
                    }
                    ok = sec[3].next(x);
                    q += x;
                    oct[2 * v + c] = (uint16_t)q;
                }
            }
        }
        for (size_t v = 0; ok && v < nn; v++) {
            if (!zero[v]) {
                octDecode(&oct[2 * v], &normals[3 * v]);
            }
        }
    }
    for (int k = 0, at = 0; ok && k < ngroups; k++) {
        if (mesh->groups[k].N) {
            memcpy(mesh->groups[k].N, normals.data() + at, sizeof(RtNormal) * (size_t)mesh->groups[k].nvertices);
            at += 3 * mesh->groups[k].nvertices;
        }
    }
    /* 6 texture coordinates on their grid, a coordinate at a time */
    for (int c = 0; c < 2; c++) {
        for (int k = 0; ok && k < ngroups; k++) {
            if (!mesh->groups[k].st) {
                continue;
            }
            int64_t q = 0;
            for (RtInt i = 0; ok && i < mesh->groups[k].nvertices; i++) {
                ok = sec[5].next(x);
                q += x;
                mesh->groups[k].st[2 * i + c] = (float)((double)q * ustep);
            }
        }
    }
    /* 7 colors, float byte planes */
    size_t nc = 0;
    for (int k = 0; k < ngroups; k++) {
        nc += mesh->groups[k].Cs ? 3 * (size_t)mesh->groups[k].nvertices : 0;
    }
    vector<float> colors(nc);
    ok = ok && fromPlanes(sec[6], nc, colors.data());
    for (int k = 0, at = 0; ok && k < ngroups; k++) {
        if (mesh->groups[k].Cs) {
            memcpy(mesh->groups[k].Cs, colors.data() + at, sizeof(RtColor) * (size_t)mesh->groups[k].nvertices);
            at += 3 * mesh->groups[k].nvertices;
        }
    }
    for (int k = 0; ok && k < 7; k++) {
        ok = sec[k].p == sec[k].end || k == 4; /* every section read to its end (5's floats were copied in place) */
    }
    if (!ok) {
        fprintf(stderr, "AnimatedScenes: %s is truncated or damaged\n", path);
        obj_free(mesh);
        return NULL;
    }
    return mesh;
}

/* Draw instances.txt: per line a prototype's file and the twelve numbers
 * of its 4 x 3 transformation. Each prototype is loaded once and kept in
 * `loaded` from one frame to the next (the caller frees them). */
int drawInstances(const string &path, map<string, ObjMesh *> &loaded)
{
    ifstream file(path.c_str());
    if (!file) {
        fprintf(stderr, "AnimatedScenes: cannot open %s\n", path.c_str());
        return 0;
    }
    const size_t slash = path.find_last_of("/\\");
    const string folder = slash == string::npos ? string() : path.substr(0, slash + 1);
    string line, name;
    int count = 0;
    while (getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        istringstream in(line);
        RtMatrix m = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
        in >> name;
        for (int r = 0; r < 4 && in; r++) {
            for (int c = 0; c < 3; c++) {
                in >> m[r][c];
            }
        }
        if (!in) {
            continue;
        }
        map<string, ObjMesh *>::iterator it = loaded.find(name);
        if (it == loaded.end()) {
            it = loaded.insert(make_pair(name, loadMesh(folder + name))).first;
        }
        if (!it->second) {
            continue;
        }
        rtTransformBegin();
            rtConcatTransform(m);
            ObjDraw(it->second, 0, paneHook, NULL);
        rtTransformEnd();
        count++;
    }
    return count;
}

/* A frame's file, frames/fNNNN.bin ("GRTFRAM4", little-endian), holds the
 * rigid instances' matrices and every deforming group's positions on a
 * grid of a step per group fixed over the shot, each frame stored as its
 * change since the previous one. So the last frame read is kept here, and
 * a frame that does not follow it is reached by reading every frame from
 * the shot's first. */
struct FrameStream {
    int last = -1;                /* the frame Q and oct hold, or -1 */
    vector<vector<int32_t>> Q;    /* per deforming group, the grid coordinates, 3 a vertex */
    vector<vector<uint16_t>> oct; /* per deforming group, 2 a vertex, when the group stores its normals */
};

/* One varint (zigzag LEB128, one to five bytes) from p, advancing it.
 * False past `end`. */
bool readVarint(const unsigned char *&p, const unsigned char *end, int32_t &x)
{
    uint32_t z = 0;
    for (int shift = 0; shift < 35; shift += 7) {
        if (p >= end) {
            return false;
        }
        const unsigned char b = *p++;
        z |= (uint32_t)(b & 127) << shift;
        if (b < 128) {
            x = (int32_t)(z >> 1) ^ -(int32_t)(z & 1);
            return true;
        }
    }
    return false;
}

/* A stream of a frame: n values of w numbers each, the change from `v`,
 * applied to it in place. It is stored either as a bit per vertex (set
 * when it moved) followed by the moved vertices' changes, or as every
 * vertex's change less the previous vertex's. */
template <class T> bool readStream(FILE *f, vector<T> &v, size_t n, int w, vector<unsigned char> &buf)
{
    RtInt head[2];
    if (fread(head, sizeof(RtInt), 2, f) != 2 || head[1] < 0) {
        return false;
    }
    buf.resize((size_t)head[1]);
    if (!buf.empty() && fread(buf.data(), 1, buf.size(), f) != buf.size()) {
        return false;
    }
    v.resize(n * w, 0);
    const unsigned char *p = buf.data(), *end = buf.data() + buf.size();
    int32_t d[3] = {0, 0, 0}, x;
    if (head[0] == 0) {
        if ((n + 7) / 8 > buf.size()) {
            return false;
        }
        const unsigned char *bits = p;
        p += (n + 7) / 8;
        for (size_t i = 0; i < n; i++) {
            if (!((bits[i >> 3] >> (7 - (i & 7))) & 1)) {
                continue;
            }
            for (int j = 0; j < w; j++) {
                if (!readVarint(p, end, x)) {
                    return false;
                }
                v[w * i + j] = (T)(v[w * i + j] + x);
            }
        }
        return p == end;
    }
    for (size_t i = 0; i < n; i++) {
        for (int j = 0; j < w; j++) {
            if (!readVarint(p, end, x)) {
                return false;
            }
            d[j] += x;
            v[w * i + j] = (T)(v[w * i + j] + d[j]);
        }
    }
    return p == end;
}

/* Read a frame: the rigid instances' matrices into `matrices` (twelve
 * floats each, a row-vector 4 x 3), and every deforming group's positions
 * and normals into the mesh (normals computed by `weld` unless the group
 * stores them). With apply false, a frame read only to reach a later one,
 * the stream advances and the mesh is left as it is. */
bool readFrame(const Shot &s, int frame, vector<float> &matrices, ObjMesh *deform, const Welding &weld, FrameStream &fs,
               bool apply = true)
{
    char name[32];
    snprintf(name, sizeof name, "frames/f%04d.bin", frame);
    const string path = s.folder + name;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "AnimatedScenes: cannot open %s\n", path.c_str());
        return false;
    }
    char magic[8];
    RtInt head[3] = {0, 0, 0};
    bool ok = fread(magic, 1, 8, f) == 8 && fread(head, sizeof(RtInt), 3, f) == 3 && memcmp(magic, "GRTFRAM4", 8) == 0 &&
              head[1] == (RtInt)s.rigid.size() && head[2] == (deform ? deform->ngroups : 0);
    RtInt previous = -1;
    if (ok) {
        ok = fread(&previous, sizeof previous, 1, f) == 1;
        if (ok && previous >= 0 && fs.last != previous) { /* not the next frame: read from the shot's first */
            fclose(f);
            fs.last = -1;
            vector<float> skip;
            for (int fr = s.first; fr < frame; fr++) {
                if (!readFrame(s, fr, skip, deform, weld, fs, false)) {
                    return false;
                }
            }
            if (fs.last != previous) {
                fprintf(stderr, "AnimatedScenes: %s follows frame %d, which the frames before it do not reach\n", path.c_str(),
                        (int)previous);
                return false;
            }
            return readFrame(s, frame, matrices, deform, weld, fs, apply);
        }
        if (ok && previous < 0) {
            fs.Q.assign(deform ? deform->ngroups : 0, vector<int32_t>());
            fs.oct.assign(deform ? deform->ngroups : 0, vector<uint16_t>());
        }
    }
    if (ok) {
        matrices.resize(12 * s.rigid.size());
        ok = fread(matrices.data(), sizeof(float), matrices.size(), f) == matrices.size();
    }
    vector<char> computed(deform ? deform->ngroups : 0, 0);
    vector<unsigned char> buf;
    for (int k = 0; ok && deform && k < deform->ngroups; k++) {
        ObjGroup &g = deform->groups[k];
        const size_t n = (size_t)g.nvertices;
        RtInt stored = 0;
        float step[3];
        ok = fread(&stored, sizeof stored, 1, f) == 1 && fread(step, sizeof step, 1, f) == 1 && g.N;
        ok = ok && readStream(f, fs.Q[k], n, 3, buf) && (!stored || readStream(f, fs.oct[k], n, 2, buf));
        const int32_t *Qp = fs.Q[k].data();
        for (size_t i = 0; ok && apply && i < n; i++) {
            for (int j = 0; j < 3; j++) { /* in double: a coordinate can pass float's 24 bits */
                g.P[i][j] = (float)((double)Qp[3 * i + j] * (double)step[j]);
            }
        }
        if (ok && stored) {
            const uint16_t *op = fs.oct[k].data();
            for (size_t i = 0; apply && i < n; i++) {
                octDecode(&op[2 * i], g.N[i]);
            }
        }
        computed[k] = !stored;
    }
    fclose(f);
    if (ok) {
        fs.last = frame;
    }
    if (ok && apply) {
        weld.apply(deform, computed);
    }
    if (!ok) {
        fs.last = -1;
        fprintf(stderr, "AnimatedScenes: %s does not match the shot's meshes\n", path.c_str());
    }
    return ok;
}

/* Each rigid instance under its matrix: its groups drawn as a mesh of
 * their own (a view into the loaded one, which keeps the materials). */
void drawRigid(const Shot &s, ObjMesh *rigid, const vector<float> &matrices)
{
    for (size_t i = 0; i < s.rigid.size(); i++) {
        const float *m = &matrices[12 * i];
        bool drawn = false; /* all zeros: the instance is not in this frame */
        for (int k = 0; k < 12; k++) {
            drawn = drawn || m[k] != 0;
        }
        if (!drawn) {
            continue;
        }
        RtMatrix M = {{m[0], m[1], m[2], 0}, {m[3], m[4], m[5], 0}, {m[6], m[7], m[8], 0}, {m[9], m[10], m[11], 1}};
        ObjMesh view = *rigid;
        view.groups = rigid->groups + s.rigid[i].first;
        view.ngroups = s.rigid[i].second - s.rigid[i].first;
        rtTransformBegin();
            rtConcatTransform(M);
            ObjDraw(&view, 0, paneHook, rigid);
        rtTransformEnd();
    }
}

/* strands -------------------------------------------------------------- */

/* The meshes hold a hair strand as a flat ribbon, a few straight pieces
 * long: two vertices per cross-section, in order from the root. The
 * film's strand is a round, smooth curve. A StrandSet holds a mesh's
 * strand groups rebuilt for one eye point: each strand a curve through its
 * cross-sections' middles (Catmull-Rom, STRAND_PIECES pieces per stored
 * one), as thick as the film's strand there, and of the round strand the
 * half that faces the eye: STRAND_FACES flat faces around it with round
 * normals, so light from the side lands on it as on a cylinder. s runs
 * around that half, where SOFT_STRANDS fades the strand out. */
const int STRAND_PIECES = 4, STRAND_FACES = 4;

struct StrandSet {
    vector<char> rebuilt;    /* per group of the mesh: drawn from `groups` instead */
    vector<ObjGroup> groups; /* the rebuilt groups: views into the arrays below */
    vector<vector<RtInt>> nverts, verts;
    vector<vector<float>> P, N, st;

    void build(const ObjMesh *mesh, const RtPoint eyePoint);
    void draw(ObjMesh *mesh);
};

/* The radius between root (t = 0) and tip (t = 1), as a share of the way
 * from the tip's radius to the root's, by the strand's shape. */
float strandTaper(float shape, float t)
{
    const float e = shape < 0 ? 1 + shape : 1 / (1 - shape);
    return powf(1 - t, e);
}

void StrandSet::build(const ObjMesh *mesh, const RtPoint eyePoint)
{
    const int ngroups = mesh ? mesh->ngroups : 0;
    rebuilt.assign(ngroups, 0);
    groups.clear();
    nverts.assign(ngroups, vector<RtInt>());
    verts.assign(ngroups, vector<RtInt>());
    P.assign(ngroups, vector<float>());
    N.assign(ngroups, vector<float>());
    st.assign(ngroups, vector<float>());
    const Vec3 eye(eyePoint);
    vector<char> joined;
    vector<Vec3> mid;
    vector<float> wide;
    for (int k = 0; k < ngroups; k++) {
        const ObjGroup &g = mesh->groups[k];
        const StrandRule *rule = strandRule(g.material);
        if (!rule) {
            continue;
        }
        /* Ribbons: every triangle joins two cross-sections that follow each other. */
        const int npairs = g.nvertices / 2;
        bool ribbons = g.nvertices % 2 == 0 && npairs >= 2;
        joined.assign(npairs, 0);
        const RtInt *corner = g.verts;
        for (RtInt p = 0; ribbons && p < g.npolys; p++) {
            const int a = corner[0] / 2, b = corner[1] / 2, c = corner[2] / 2;
            const int lo = min(a, min(b, c)), hi = max(a, max(b, c));
            ribbons = g.nverts[p] == 3 && hi == lo + 1;
            if (ribbons) {
                joined[lo] = 1;
            }
            corner += g.nverts[p];
        }
        if (!ribbons) {
            fprintf(stderr, "AnimatedScenes: %s (%s) is not made of ribbons, drawn as it is\n", g.name, g.material);
            continue;
        }
        vector<float> &outP = P[k], &outN = N[k], &outSt = st[k];
        vector<RtInt> &outVerts = verts[k];
        int section = 0; /* cross-sections written so far */
        for (int k0 = 0; k0 < npairs;) {
            int k1 = k0;
            while (k1 < npairs - 1 && joined[k1]) {
                k1++;
            }
            const int n = k1 - k0 + 1; /* the strand's cross-sections, k0 to k1 */
            mid.resize(n);
            wide.resize(n);
            for (int j = 0; j < n; j++) {
                const Vec3 a(g.P[2 * (k0 + j)]), b(g.P[2 * (k0 + j) + 1]);
                mid[j] = (a + b) * 0.5f;
                wide[j] = length(b - a);
            }
            k0 = k1 + 1;
            int m = n; /* less a strand cut short, whose last point is repeated */
            while (m > 1 && length(mid[m - 1] - mid[m - 2]) < 3e-5f) {
                m--;
            }
            if (m < 2) {
                continue;
            }
            const int count = (m - 1) * STRAND_PIECES + 1;
            Vec3 side(0, 0, 0);
            for (int i = 0; i < count; i++) {
                const int j = min(i / STRAND_PIECES, m - 2);
                const float f = (float)(i - j * STRAND_PIECES) / (float)STRAND_PIECES;
                const Vec3 p0 = mid[max(j - 1, 0)], p1 = mid[j], p2 = mid[j + 1], p3 = mid[min(j + 2, m - 1)];
                const Vec3 a = p2 - p0, b = p0 * 2.0f - p1 * 5.0f + p2 * 4.0f - p3, c = p1 * 3.0f - p0 - p2 * 3.0f + p3;
                const Vec3 at = (p1 * 2.0f + a * f + b * (f * f) + c * (f * f * f)) * 0.5f;
                const Vec3 along = a + b * (2 * f) + c * (3 * f * f);
                const float t = (float)i / (float)(count - 1);
                const float width = i == count - 1 ? 0 : wide[n - 1] + (wide[0] - wide[n - 1]) * strandTaper(rule->shape, t);
                const Vec3 T = length(along) > 0 ? normalize(along) : normalize(p2 - p1);
                const Vec3 turned = cross(at - eye, T);
                if (length(turned) > 1e-6f * length(at - eye) || i == 0) {
                    side = length(turned) > 0 ? normalize(turned) : Vec3(1, 0, 0);
                }
                const Vec3 facing = normalize(cross(side, T)); /* toward the eye */
                const int ring = STRAND_FACES + 1;
                for (int e = 0; e < ring; e++) {
                    const float angle = ((float)e / (float)STRAND_FACES - 0.5f) * 3.14159265f;
                    const Vec3 normal = side * sinf(angle) + facing * cosf(angle);
                    const Vec3 v = at + normal * (0.5f * width);
                    outP.insert(outP.end(), {v.x, v.y, v.z});
                    outN.insert(outN.end(), {normal.x, normal.y, normal.z});
                    outSt.insert(outSt.end(), {(float)e / (float)STRAND_FACES, (float)(section + i)});
                }
                for (int e = 0; i > 0 && e < STRAND_FACES; e++) {
                    const RtInt q = ring * (section + i - 1) + e;
                    outVerts.insert(outVerts.end(), {q, q + 1, q + ring, q + 1, q + 1 + ring, q + ring});
                }
            }
            section += count;
        }
        if (outVerts.empty()) {
            continue;
        }
        nverts[k].assign(outVerts.size() / 3, 3);
        ObjGroup out = g;
        out.npolys = (RtInt)nverts[k].size();
        out.nverts = nverts[k].data();
        out.verts = outVerts.data();
        out.nvertices = (RtInt)(outP.size() / 3);
        out.P = (RtPoint *)outP.data();
        out.N = (RtNormal *)outN.data();
        out.st = outSt.data();
        out.Cs = NULL;
        groups.push_back(out);
        rebuilt[k] = 1;
    }
}

/* ObjDraw's hook for the rebuilt strands. */
void strandHook(const char *material, void *)
{
    if (const StrandRule *rule = strandRule(material)) {
        bindCutout(6, -1, rule->coverage);
    }
}

/* Draw the mesh: its strands as rebuilt, everything else as it is. */
void StrandSet::draw(ObjMesh *mesh)
{
    if (!mesh) {
        return;
    }
    if (groups.empty()) {
        ObjDraw(mesh, 0, paneHook, mesh);
        return;
    }
    vector<ObjGroup> others;
    for (int k = 0; k < mesh->ngroups; k++) {
        if (!rebuilt[k]) {
            others.push_back(mesh->groups[k]);
        }
    }
    ObjMesh view = *mesh;
    view.groups = others.data();
    view.ngroups = (int)others.size();
    ObjDraw(&view, 0, paneHook, mesh);
    view.groups = groups.data();
    view.ngroups = (int)groups.size();
    ObjDraw(&view, 0, strandHook, mesh);
}

/* the shot ------------------------------------------------------------- */

/* Render the shot in `folder`: the frame `frame` alone as `display` (0:
 * the shot's first frame), or with frame -1 every frame as
 * displayMovie/displayMovie_NNN, numbered from 0. */
void playShot(const char *folder, const char *display, int frame)
{
    Shot s;
    if (!readShot(folder, s)) {
        return;
    }
    if (frame == 0) {
        frame = s.first;
    }
    hookShot = &s;
    rtBegin();
        /* 768 wide at the film's aspect (768 x 322 for its 2048 x 858) */
        rtFormat(768, s.width > 0 ? (int)(768.0 * s.height / s.width + 0.5) : 322);
        rtPixelSamples(128);
        rtSampler("halton");
        rtMaxDepth(s.depth);
        rtTonemap("filmic", 1.75); /* the look of Blender's Filmic view, which the films use */
        if (!s.environment.empty()) {
            rtEnvironment((s.folder + s.environment).c_str(), 1, 0);
        }

        ObjMesh *set = loadMesh(s.folder + s.staticFile);
        ObjMesh *rigid = s.rigidFile.empty() ? NULL : loadMesh(s.folder + s.rigidFile);
        ObjMesh *deform = s.deformFile.empty() ? NULL : loadMesh(s.folder + s.deformFile);
        map<string, ObjMesh *> prototypes; /* instances.txt's, loaded at the first frame */
        Welding weld; /* which corners share a normal */
        if (deform) {
            weld.build(deform);
        }
        vector<float> matrices;
        FrameStream stream; /* the last frame read, which the next one's changes apply to */
        StrandSet setStrands, deformStrands; /* the hair, rebuilt for each frame's camera */

        for (size_t i = 0; i < s.cameras.size(); i++) {
            ShotCamera &c = s.cameras[i];
            if (frame >= 0 && c.frame != frame) {
                continue;
            }
            char name[160];
            if (frame >= 0) {
                snprintf(name, sizeof name, "5_AnimatedScenes/%s", display);
            } else {
                snprintf(name, sizeof name, "5_AnimatedScenes/%sMovie/%sMovie_%03d", display, display, (int)i);
            }
            rtDisplay(name);
            rtCamera(c.eye, c.lookat, c.up, c.fovy);
            rtLens(c.lensRadius, c.focus);
            if (!rtWorldBegin(frame >= 0 ? 0 : (RtInt)i)) { /* --frames may leave a frame out */
                continue;
            }
            if (readFrame(s, c.frame, matrices, deform, weld, stream)) {
                drawLamps(s, Vec3(c.lookat));
                drawBackdrop(s, c.eye);
                setStrands.build(set, c.eye);
                setStrands.draw(set);
                if (!s.instancesFile.empty()) {
                    drawInstances(s.folder + s.instancesFile, prototypes);
                }
                if (rigid) {
                    drawRigid(s, rigid, matrices);
                }
                /* the deforming meshes less the topologies of a varying object that are not this frame's */
                vector<ObjGroup> shownGroups;
                ObjMesh shownDeform;
                ObjMesh *drawnDeform = deform;
                if (deform && !s.variants.empty()) {
                    for (int k = 0; k < deform->ngroups; k++) {
                        if (s.shown(deform->groups[k].name, c.frame)) {
                            shownGroups.push_back(deform->groups[k]);
                        }
                    }
                    shownDeform = *deform;
                    shownDeform.groups = shownGroups.data();
                    shownDeform.ngroups = (int)shownGroups.size();
                    drawnDeform = &shownDeform;
                }
                deformStrands.build(drawnDeform, c.eye);
                deformStrands.draw(drawnDeform);
            }
            rtWorldEnd();
        }
        obj_free(set);
        obj_free(rigid);
        obj_free(deform);
        for (map<string, ObjMesh *>::iterator it = prototypes.begin(); it != prototypes.end(); it++) {
            obj_free(it->second);
        }
    rtEnd();
    hookShot = NULL;
}

} // namespace

/* Agent 327, shot 11_02_A: Boris pins the agent against the dresser,
 * frames 152 to 201. */
void Agent327Pinned(void) { playShot("assets/films/agent327_pinned/", "Agent327Pinned", (int)rtSceneArg(0, 0)); }

/* Sprite Fright, shot 010_0020_A: Ellie and the snail, frames 101 to 418
 * (the film's shot with four seconds cut from its middle). */
void SpriteFrightSnail(void) { playShot("assets/films/spritefright_snail/", "SpriteFrightSnail", (int)rtSceneArg(0, 0)); }

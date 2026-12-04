
#include "rt.h"
#include "sceneutil.h"

void Ghost(void)
{
    RtPoint eye = {0, 2.5f, -6.0f}, lookat = {0, 0.5f, 0};
    RtVector up = {0, 1, 0};
    RtColor black = {0, 0, 0};
    RtMaterial matte = MATTE(0.7f, 0.7f, 0.7f);
    RtMaterial glass = GLASS;
    RtMaterial lamp = EMITTER(1800, 600, 400);
    CheckerParams checks = {32, 32, MATTE(0.9f, 0.9f, 0.9f), MATTE(0.04f, 0.04f, 0.04f)};

    rtBegin();
        rtFormat(960, 540);
        rtDisplay("1_TestScenes/Ghost");
        rtCamera(eye, lookat, up, 35);
        rtPixelSamples(64);
        rtSampler("halton");
        rtBackground(black);
        rtWorldBegin(0);
            rtMaterial(&lamp);
            rtTransformBegin(); rtTranslate(0.0f, 2.0f, 3.0f); rtSphere(0.2f); rtTransformEnd();

            rtMaterial(&matte);
            rtSurface(CHECKER, &checks, sizeof checks);
            Floor(16);

            rtMaterial(&glass);
            rtTransformBegin(); rtTranslate(0.5f, 1.0f, 1.5f); rtSphere(1.0f); rtTransformEnd();
        rtWorldEnd();
    rtEnd();
}

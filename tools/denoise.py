"""denoise.py: denoise a movie's frames with Intel's Open Image Denoise.

    python tools/denoise.py FOLDER [--exposure E] [--oidn PATH] [--force]

Run it on the folder of a movie's frames after you rendered the frames and
their two guides with --pfm --aov albedo,normal (the final project's
Suggested Workflow has the commands).
For every frame NAME_NNN.pfm in FOLDER that has its guides
NAME_NNN_albedo.pfm and NAME_NNN_normal.pfm, it runs the denoiser and
writes NAME_NNN_denoised.pfm and NAME_NNN_denoised.png. The PNG gets the
tone map of the two shots, filmic at exposure 1.75, as gauchoRT's own PNGs
of the shots do. For the frames of a scene of your own, give the exposure
of its rtTonemap() with --exposure. A frame that already has its
NAME_NNN_denoised.png is skipped, unless you give --force.

The denoiser is denoiser/bin/oidnDenoise (oidnDenoise.exe on Windows),
from the denoiser download for your system, unzipped at the project's
root. --oidn gives another path to it.

The normal guide is written as 0.5 n + 0.5, and black where the camera ray
hit nothing. This script turns it back into n, and into 0 where nothing was
hit, before the denoiser reads it.

A pixel that is not a finite number (NaN or infinity) in a frame or a guide
is set to black before denoising, because the denoiser would spread it over
its neighbors. The script prints how many such pixels each frame had. Such a
pixel is a bug in your renderer, so look for it in your raw frames too.

Needs NumPy.
"""
import argparse
import glob
import os
import re
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

SHOT_EXPOSURE = 1.75  # the exposure of rtTonemap("filmic", ...) in the scene file of the two shots


# PFM --------------------------------------------------------------------------------------------------------------


def read_pfm(path):
    """The image as rows from the top, three floats per pixel."""
    with open(path, "rb") as f:
        kind = f.readline().strip()
        if kind != b"PF":
            raise SystemExit("denoise: %s is not a color PFM" % path)
        w, h = (int(x) for x in f.readline().split())
        scale = float(f.readline())
        data = np.frombuffer(f.read(w * h * 12), dtype="<f4" if scale < 0 else ">f4")
    return data.reshape(h, w, 3)[::-1].astype(np.float32)


def write_pfm(path, img):
    h, w = img.shape[:2]
    with open(path, "wb") as f:
        f.write(b"PF\n%d %d\n-1.0\n" % (w, h))
        f.write(np.ascontiguousarray(img[::-1], dtype="<f4").tobytes())


def finite(img):
    """The image with every pixel that is not finite set to black, and how many there were."""
    bad = ~np.isfinite(img).all(axis=2)
    if bad.any():
        img = img.copy()
        img[bad] = 0
    return img, int(bad.sum())


# PNG, as gauchoRT writes it ---------------------------------------------------------------------------------------


def tone_filmic(x):
    """Hable 2010 ("Uncharted 2"), white at 11.2, and exactly 0 at 0 and below: the renderer's filmic."""
    A, B, C, D, E, F, W = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30, 11.2
    num = (x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F) - E / F
    white = (W * (A * W + C * B) + D * E) / (W * (A * W + B) + D * F) - E / F
    return np.where(x > 0, num / white, 0.0)


def srgb(v):
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 0.0031308), 1 / 2.4) - 0.055)


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def pixel_noise(n):
    """A number in [0, 1) per pixel index (the renderer's dither hash)."""
    h = (np.arange(n, dtype=np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(2246822519)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(3266489917)) & np.uint64(0xFFFFFFFF)
    h ^= h >> np.uint64(16)
    return (h >> np.uint64(8)).astype(np.float64) / 16777216.0


def to_8bit(img, exposure=0.0):
    """Exposure, the filmic tone map, sRGB, and the dither: a value between two 8-bit codes goes to the upper one
    with the probability of its place between them."""
    h, w = img.shape[:2]
    v = tone_filmic(np.where(img > 0, img.astype(np.float64) * 2.0 ** exposure, 0.0))
    v = np.clip(v, 0.0, 1.0)
    code = np.floor(srgb(v) * 255.0)
    code = np.clip(code, 0, 255)
    lo, hi = linear(code / 255.0), linear(np.minimum(code + 1, 255) / 255.0)
    code += (code < 255) & (v >= hi)  # the encode's rounding, as the renderer's table does it
    lo, hi = linear(code / 255.0), linear(np.minimum(code + 1, 255) / 255.0)
    u = pixel_noise(w * h).reshape(h, w, 1)
    step = np.where(hi > lo, (v - lo) / np.maximum(hi - lo, 1e-12), 0.0)
    code += (code < 255) & (u < step)
    code = np.where(v >= 1, 255, np.where(v > 0, code, 0))
    return code.astype(np.uint8)


def write_png(path, rgb8):
    h, w = rgb8.shape[:2]
    raw = b"".join(b"\0" + rgb8[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


# the denoiser -----------------------------------------------------------------------------------------------------


def find_oidn(given):
    """The denoiser's absolute path (Windows starts no program by a relative path with slashes)."""
    if given:
        if not os.path.isfile(given):
            raise SystemExit("denoise: %s not found" % given)
        return os.path.abspath(given)
    name = "oidnDenoise.exe" if os.name == "nt" else "oidnDenoise"
    path = os.path.join("denoiser", "bin", name)
    if not os.path.isfile(path):
        raise SystemExit("denoise: %s not found. Unzip the denoiser download for your system at the project's root, "
                         "or give --oidn PATH." % path)
    return os.path.abspath(path)


def main():
    ap = argparse.ArgumentParser(description="Denoise a movie's frames with Open Image Denoise.")
    ap.add_argument("folder", help="the folder of the frames, NAME_NNN.pfm with NAME_NNN_albedo.pfm and NAME_NNN_normal.pfm")
    ap.add_argument("--exposure", type=float, default=SHOT_EXPOSURE,
                    help="the exposure of the filmic tone map, as rtTonemap() takes it (default: %g, the shots')"
                         % SHOT_EXPOSURE)
    ap.add_argument("--oidn", help="the path of oidnDenoise (default: denoiser/bin/oidnDenoise)")
    ap.add_argument("--force", action="store_true", help="denoise every frame again")
    args = ap.parse_args()
    oidn = find_oidn(args.oidn)
    frames = sorted(p for p in glob.glob(os.path.join(args.folder, "*.pfm")) if re.search(r"_\d+\.pfm$", p))
    if not frames:
        raise SystemExit("denoise: no frames NAME_NNN.pfm in %s (render them with --pfm --aov albedo,normal)" % args.folder)
    tmp = tempfile.mkdtemp(prefix="denoise_")
    done = skipped = 0
    for color_path in frames:
        stem = color_path[:-4]
        albedo_path, normal_path = stem + "_albedo.pfm", stem + "_normal.pfm"
        out_pfm, out_png = stem + "_denoised.pfm", stem + "_denoised.png"
        if not (os.path.isfile(albedo_path) and os.path.isfile(normal_path)):
            print("denoise: %s has no %s or %s, skipped" % (os.path.basename(color_path), os.path.basename(albedo_path),
                                                            os.path.basename(normal_path)))
            skipped += 1
            continue
        if os.path.isfile(out_png) and not args.force:
            continue
        color, bad_color = finite(read_pfm(color_path))
        albedo, bad_albedo = finite(read_pfm(albedo_path))
        encoded, bad_normal = finite(read_pfm(normal_path))
        if not (color.shape == albedo.shape == encoded.shape):
            raise SystemExit("denoise: %s and its guides differ in size" % color_path)
        hit = encoded.max(axis=2, keepdims=True) > 0
        normal = np.where(hit, 2 * encoded - 1, 0).astype(np.float32)
        paths = [os.path.join(tmp, n) for n in ("color.pfm", "albedo.pfm", "normal.pfm")]
        for p, img in zip(paths, (color, albedo, normal)):
            write_pfm(p, img)
        r = subprocess.run([oidn, "--hdr", paths[0], "--alb", paths[1], "--nrm", paths[2], "-o", out_pfm],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(out_pfm):
            raise SystemExit("denoise: the denoiser failed on %s:\n%s%s" % (color_path, r.stdout, r.stderr))
        denoised, _ = finite(read_pfm(out_pfm))
        write_png(out_png, to_8bit(denoised, args.exposure))
        bad = bad_color + bad_albedo + bad_normal
        note = ""
        if bad:
            note = " (%d pixels not finite: %d in the frame, %d in the albedo, %d in the normal; set to black)" % (
                bad, bad_color, bad_albedo, bad_normal)
        print("denoise: %s%s" % (out_png, note))
        done += 1
    print("denoise: %d frames denoised, %d without guides" % (done, skipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())

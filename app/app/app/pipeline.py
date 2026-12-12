import io
import time
import numpy as np
from PIL import Image, ImageOps

from . import colorscience as cs
from .face import NoFaceError, get_sampler

MAX_SIDE = 1280


class PipelineError(ValueError):
    pass


def parse_bbox(s):
    try:
        x, y, w, h = [float(v) for v in s.split(",")]
    except Exception:
        raise PipelineError("ref_bbox must be 'x,y,w,h' normalized to 0-1")
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1.001 and y + h <= 1.001):
        raise PipelineError("ref_bbox out of range")
    return x, y, w, h


def _decode(data):
    try:
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise PipelineError("Could not decode image")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.asarray(im)


def _paper_patch(img, bbox):
    H, W = img.shape[:2]
    x, y, w, h = bbox
    # inner 60% of the box to avoid edges / shadows at the border
    x0, x1 = int((x + 0.2 * w) * W), int((x + 0.8 * w) * W)
    y0, y1 = int((y + 0.2 * h) * H), int((y + 0.8 * h) * H)
    patch = img[y0:y1, x0:x1].reshape(-1, 3)
    if len(patch) < 25:
        raise PipelineError("Reference box too small")
    lin = np.median(cs.srgb_to_linear(patch / 255.0), axis=0)
    if lin.max() > 0.98:
        raise PipelineError("White reference is overexposed/clipped; reduce exposure and retake")
    if cs.luminance(lin) < 0.12:
        raise PipelineError("White reference too dark; check lighting or box placement")
    return lin


def analyze(data, ref_bbox=None):
    T = {}
    t = time.perf_counter()

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        T[name] = now - t
        t = now

    img = _decode(data); lap("decode")
    try:
        skin_px, sclera_px = get_sampler().sample(img)
    except NoFaceError as e:
        raise PipelineError(str(e))
    lap("face")

    if ref_bbox is not None:
        mode, ref, quality = "paper", _paper_patch(img, parse_bbox(ref_bbox)), "high"
    elif sclera_px is not None:
        mode, ref, quality = "sclera", np.median(cs.srgb_to_linear(sclera_px / 255.0), axis=0), "medium"
    else:
        mode, ref, quality = "gray_world", cs.srgb_to_linear(img / 255.0).reshape(-1, 3).mean(0), "low"

    gains = cs.gains_from_reference(ref, mode)
    skin_lin = np.clip(cs.srgb_to_linear(skin_px / 255.0) * gains, 0, 1)  # gains act on samples only
    lab = cs.xyz_to_lab(cs.linear_to_xyz(skin_lin))
    L, a, b = cs.robust_lab(lab)
    lap("color")

    ita = cs.ita_degrees(L, b)
    tone, hue = cs.undertone(a, b)
    depth_reliable = mode == "paper"
    result = {
        "lab": {"L": round(float(L), 2), "a": round(float(a), 2), "b": round(float(b), 2)},
        "undertone": tone,
        "hue_deg": round(hue, 1),
        "ita_deg": round(ita, 1),
        "fitzpatrick_estimate": cs.fitzpatrick_from_ita(ita),
        "depth_reliable": depth_reliable,
        "calibration": {
            "mode": mode,
            "quality": quality,
            "gains": [round(float(g), 3) for g in gains],
            "cast_strength": round(float(np.log(gains.max() / gains.min())), 4),
        },
        "warnings": [] if depth_reliable else
            ["No white-paper reference: undertone is usable, depth/Fitzpatrick is NOT reliable."],
        "n_skin_pixels": int(len(skin_px)),
    }
    return result, T

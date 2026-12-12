"""Pure-numpy color math: sRGB <-> linear <-> XYZ <-> CIELAB, white-balance gains, skin metrics."""
import numpy as np

_M = np.array([[0.4124564, 0.3575761, 0.1804375],
               [0.2126729, 0.7151522, 0.0721750],
               [0.0193339, 0.1191920, 0.9503041]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_LUMA = np.array([0.2126, 0.7152, 0.0722])

# Assumed reflectance of plain white printer paper relative to a perfect diffuser.
PAPER_REFLECTANCE = 0.90

# Placeholder thresholds: FIT THESE on labeled data (see README).
HUE_COOL_MAX = 50.0     # degrees of atan2(b*, a*)
HUE_WARM_MIN = 57.0
OLIVE_A_MAX = 8.0


def srgb_to_linear(x):
    x = np.asarray(x, dtype=np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_xyz(rgb):
    return np.asarray(rgb) @ _M.T


def xyz_to_lab(xyz):
    t = np.asarray(xyz) / _WHITE_D65
    d = 6 / 29
    f = np.where(t > d ** 3, np.cbrt(t), t / (3 * d ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def luminance(lin_rgb):
    return np.asarray(lin_rgb) @ _LUMA


def gains_from_reference(ref_lin_rgb, mode):
    """Per-channel von Kries-style gains in LINEAR RGB.

    paper: map the reference to a neutral of fixed reflectance -> fixes cast AND exposure.
    sclera / gray_world: neutralize cast only; exposure is unknown, so depth is unreliable.
    """
    ref = np.maximum(np.asarray(ref_lin_rgb, dtype=np.float64), 1e-4)
    if mode == "paper":
        return PAPER_REFLECTANCE / ref
    return luminance(ref) / ref


def robust_lab(lab_pixels, trim=0.10):
    """Median Lab after trimming darkest/brightest L* tails (shadows, specular highlights)."""
    lab = np.asarray(lab_pixels).reshape(-1, 3)
    order = np.argsort(lab[:, 0])
    k = int(len(lab) * trim)
    core = lab[order][k: len(lab) - k] if len(lab) > 2 * k + 10 else lab
    return np.median(core, axis=0)


def ita_degrees(L, b):
    return float(np.degrees(np.arctan2(L - 50.0, b)))


def fitzpatrick_from_ita(ita):
    """ITA is a *proxy*; true Fitzpatrick is defined by sun reaction. Bands are approximate."""
    if ita > 55: return "I-II"
    if ita > 41: return "II"
    if ita > 28: return "III"
    if ita > 10: return "IV"
    if ita > -30: return "V"
    return "VI"


def undertone(a, b, cool_max=None, warm_min=None, olive_a_max=None):
    cool_max = HUE_COOL_MAX if cool_max is None else cool_max
    warm_min = HUE_WARM_MIN if warm_min is None else warm_min
    olive_a_max = OLIVE_A_MAX if olive_a_max is None else olive_a_max
    hue = float(np.degrees(np.arctan2(b, a)))
    if hue >= warm_min:
        label = "olive" if a < olive_a_max else "warm"
    elif hue <= cool_max:
        label = "cool"
    else:
        label = "neutral"
    return label, hue

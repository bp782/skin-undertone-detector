"""MediaPipe FaceMesh -> skin and sclera pixel samples."""
import threading
import cv2
import numpy as np
import mediapipe as mp

from .colorscience import luminance, srgb_to_linear

# NOTE: verify these index sets visually (draw the masks) before trusting them.
LEFT_CHEEK = [50, 101, 118, 117, 123, 187, 205]
RIGHT_CHEEK = [280, 330, 347, 346, 352, 411, 425]
FOREHEAD = [67, 109, 10, 338, 297, 336, 9, 107]
LEFT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
IRISES = [(468, [469, 470, 471, 472]), (473, [474, 475, 476, 477])]


class NoFaceError(ValueError):
    pass


def _poly_mask(shape, pts, idx):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [pts[idx]], 255)
    return m


class FaceSampler:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True)

    def sample(self, img_rgb):
        h, w = img_rgb.shape[:2]
        res = self.mesh.process(img_rgb)
        if not res.multi_face_landmarks:
            raise NoFaceError("No face detected")
        lm = res.multi_face_landmarks[0].landmark
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float64)
        ipts = pts.astype(np.int32)

        skin = np.zeros((h, w), np.uint8)
        for idx in (LEFT_CHEEK, RIGHT_CHEEK, FOREHEAD):
            skin |= _poly_mask(img_rgb.shape, ipts, idx)
        skin_px = img_rgb[skin > 0]
        if len(skin_px) < 500:
            raise NoFaceError("Face too small or too close to frame edge")

        sclera = _poly_mask(img_rgb.shape, ipts, LEFT_EYE) | _poly_mask(img_rgb.shape, ipts, RIGHT_EYE)
        for c, ring in IRISES:
            r = np.mean(np.linalg.norm(pts[ring] - pts[c], axis=1)) * 1.4
            cv2.circle(sclera, tuple(pts[c].astype(int)), int(r), 0, -1)
        sc = img_rgb[sclera > 0]
        sclera_px = None
        if len(sc) >= 30:
            y = luminance(srgb_to_linear(sc / 255.0))
            sclera_px = sc[y >= np.quantile(y, 0.6)]  # brightest = least veined/shadowed
            if len(sclera_px) < 15:
                sclera_px = None
        return skin_px, sclera_px


_local = threading.local()


def get_sampler():
    if not hasattr(_local, "s"):   # FaceMesh isn't thread-safe: one per worker thread
        _local.s = FaceSampler()
    return _local.s

"""HATRE: Highlight-Aware Temporal Retinex Enhancer for dashcam low-light video.

Adapted from dashcam_lowlight.py as a pluggable enhancement module:
  1. Low-res LIME-style illumination estimate refined via guided filter.
  2. Motion-gated temporal EMA smoothing to reduce frame-to-frame flicker.
  3. Highlight protection near headlights/lamps plus soft-clip shoulder.
  4. Gain-weighted spatial + temporal luma denoising, saturation restore, and CLAHE.
"""

from __future__ import annotations

import cv2
import numpy as np


def _box_filter(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(
        x,
        -1,
        (2 * r + 1, 2 * r + 1),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


def _guided_filter(guide: np.ndarray, src: np.ndarray, r: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Grayscale-guided edge-preserving filter (He et al.)."""
    mean_i = _box_filter(guide, r)
    mean_p = _box_filter(src, r)
    cov = _box_filter(guide * src, r) - mean_i * mean_p
    var = _box_filter(guide * guide, r) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    return _box_filter(a, r) * guide + _box_filter(b, r)


def _smoothstep(x: np.ndarray, e0: float, e1: float) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class HATRE:
    """Stateful Highlight-Aware Temporal Retinex Enhancer (BGR uint8 -> BGR uint8)."""

    def __init__(
        self,
        gamma: float = 0.6,
        gmax: float = 6.0,
        scale: float = 0.25,
        tau: float = 0.85,
        denoise: float = 1.0,
        sat_boost: float = 1.15,
        clahe: float = 1.5,
    ) -> None:
        self.gamma = float(gamma)
        self.gmax = float(gmax)
        self.scale = float(scale)
        self.tau = float(tau)
        self.denoise = float(denoise)
        self.sat_boost = float(sat_boost)
        self.clahe = cv2.createCLAHE(clipLimit=float(clahe), tileGridSize=(8, 8)) if clahe else None
        self.prev_L: np.ndarray | None = None
        self.prev_Y: np.ndarray | None = None
        self.prev_small: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None

    def reset(self) -> None:
        """Reset temporal state between independent video streams."""
        self.prev_L = None
        self.prev_Y = None
        self.prev_small = None
        self._shape = None

    def _denoise_luma(self, y: np.ndarray) -> np.ndarray:
        ys = _guided_filter(y, y, r=3, eps=2e-3)
        if self.prev_Y is None or self.prev_Y.shape != ys.shape:
            self.prev_Y = ys.copy()
        diff = cv2.GaussianBlur(np.abs(ys - self.prev_Y), (0, 0), 1.5)
        wt = 0.7 * (1.0 - _smoothstep(diff, 0.02, 0.10))
        yt = wt * self.prev_Y + (1.0 - wt) * ys
        self.prev_Y = yt
        return yt

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Enhance a BGR uint8 video frame, preserving temporal consistency."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected BGR 3-channel frame for HATRE enhancement.")

        h, w = frame.shape[:2]
        if self._shape != (h, w):
            self.reset()
            self._shape = (h, w)

        img = frame.astype(np.float32) / 255.0
        sw, sh = max(8, int(w * self.scale)), max(8, int(h * self.scale))

        # 1-2. Illumination map at low resolution + guided refinement
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        illum_init = small.max(axis=2)
        illum = _guided_filter(luma_s, illum_init, r=max(4, sw // 40), eps=1e-3)
        illum = np.clip(illum, 1e-3, 1.0)

        # 3. Motion-gated temporal smoothing of illumination
        if self.prev_L is None or self.prev_L.shape != illum.shape:
            self.prev_L = illum.copy()
            self.prev_small = luma_s.copy()
        motion = cv2.GaussianBlur(np.abs(luma_s - self.prev_small), (0, 0), 2.0)
        keep = self.tau * (1.0 - _smoothstep(motion, 0.03, 0.12))
        illum = keep * self.prev_L + (1.0 - keep) * illum
        self.prev_L = illum.copy()
        self.prev_small = luma_s.copy()

        # 4. Gain map upsampled after temporal smoothing
        gain = np.clip(illum ** (-self.gamma), 1.0, self.gmax)
        gain = cv2.resize(gain, (w, h), interpolation=cv2.INTER_CUBIC)

        # 5. Highlight protection around headlights / street lamps
        y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hl = _smoothstep(cv2.GaussianBlur(y, (0, 0), 3.0), 0.55, 0.85)
        hl = cv2.GaussianBlur(hl, (0, 0), 6.0)
        gain = 1.0 + (gain - 1.0) * (1.0 - hl)

        # 6. Noise-aware luma denoising weighted by local gain
        yd = self._denoise_luma(y)
        denoise_denom = max(self.gmax - 1.0, 1e-6)
        weight = np.clip((gain - 1.0) / denoise_denom * self.denoise * 1.5, 0.0, 1.0)
        y_mix = weight * yd + (1.0 - weight) * y
        img = img * (y_mix / (y + 1e-4))[..., None]

        # 7. Apply gain with soft-clip shoulder + saturation restore + CLAHE
        out = img * gain[..., None]
        out = out / (1.0 + np.maximum(out - 0.85, 0.0) * 1.5)
        out = np.clip(out, 0.0, 1.0)

        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * self.sat_boost, 0.0, 1.0)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        out8 = (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)

        if self.clahe is not None:
            lab = cv2.cvtColor(out8, cv2.COLOR_BGR2LAB)
            lab[..., 0] = self.clahe.apply(lab[..., 0])
            out8 = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return out8


def enhance_hatre(frame: np.ndarray, **kwargs) -> np.ndarray:
    """Stateless single-frame convenience wrapper around HATRE."""
    return HATRE(**kwargs)(frame)

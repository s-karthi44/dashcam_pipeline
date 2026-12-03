"""Classical low-light frame enhancement and blur scoring.

mode "none"           -> frame returned unchanged (baseline for ablations)
mode "classical_fast" -> Retinex illumination boost without NLM denoise (~10-20x faster)
mode "classical"      -> Retinex-style illumination boost + NLM denoise + CLAHE
"""

from __future__ import annotations

import cv2
import numpy as np


def enhance_none(frame: np.ndarray) -> np.ndarray:
    """Return BGR frame unchanged as baseline."""
    return frame


def enhance_classical(
    frame: np.ndarray,
    denoise_h: int = 6,
    gamma: float = 0.45,
    clip: float = 2.5,
    epsilon: float = 0.03,
) -> np.ndarray:
    """Retinex-style illumination boost + NLM denoise + LAB CLAHE."""
    den = cv2.fastNlMeansDenoisingColored(frame, None, denoise_h, denoise_h, 7, 21)
    img = den.astype(np.float32) / 255.0
    gray = cv2.cvtColor(den, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    illum = cv2.bilateralFilter(gray, d=9, sigmaColor=0.12, sigmaSpace=15)
    illum = np.repeat(illum[:, :, None], 3, axis=2)
    reflect = img / (illum + epsilon)
    out = reflect * np.power(illum, gamma)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def enhance_classical_fast(
    frame: np.ndarray,
    gamma: float = 0.45,
    clip: float = 2.5,
    epsilon: float = 0.03,
) -> np.ndarray:
    """Fast Retinex-style illumination boost + LAB CLAHE without NLM denoise."""
    img = cv2.bilateralFilter(frame, 5, 25, 25).astype(np.float32) / 255.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    small = cv2.bilateralFilter(small.astype(np.float32) / 255.0, 7, 0.12, 10)
    illum = cv2.resize(small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
    illum = np.repeat(illum[:, :, None], 3, axis=2)
    out = (img / (illum + epsilon)) * np.power(illum, gamma)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


CLASSICAL_ENHANCERS = {
    "none": enhance_none,
    "classical": enhance_classical,
    "classical_fast": enhance_classical_fast,
}


def blur_score(frame: np.ndarray) -> float:
    """Variance of Laplacian: lower values indicate a blurrier frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

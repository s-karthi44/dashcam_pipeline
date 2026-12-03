"""
HATRE: Highlight-Aware Temporal Retinex Enhancer for dashcam low-light video.

Pipeline (per frame):
 1. Illumination estimate  L0 = max(R,G,B)  (LIME-style initial map), at 1/4 res.
 2. Edge-preserving refinement with a guided filter (guide = luma) -> L.
 3. Temporal smoothing of L with a motion-gated EMA -> no flicker / pumping.
 4. Gain map  G = L^-gamma, clipped to [1, gmax]  (brightens dark areas most).
 5. Highlight protection: gain is faded to 1 near headlights / street lamps,
    so lights don't bloom and get clipped.
 6. Noise-aware denoise: noise grows with gain, so blend a denoised luma
    (spatial guided filter + motion-gated temporal recursion) in proportion
    to the local gain BEFORE applying it.
 7. Apply gain in linear-ish light, preserve colour ratios, mild CLAHE and
    saturation restore.

Usage:
    python dashcam_lowlight.py input.mp4 output.mp4 [--gamma 0.6] [--gmax 6]
    python dashcam_lowlight.py input.mp4 output.mp4 --side-by-side
"""
import argparse
import cv2
import numpy as np


# ---------- helpers ----------
def box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True,
                         borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r=8, eps=1e-3):
    """Grayscale-guided filter (He et al.), pure OpenCV/numpy."""
    mI, mp = box(I, r), box(p, r)
    cov = box(I * p, r) - mI * mp
    var = box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return box(a, r) * I + box(b, r)


def smoothstep(x, e0, e1):
    t = np.clip((x - e0) / (e1 - e0 + 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


# ---------- enhancer ----------
class HATRE:
    def __init__(self, gamma=0.6, gmax=6.0, scale=0.25, tau=0.85,
                 denoise=1.0, sat_boost=1.15, clahe=1.5):
        self.gamma, self.gmax, self.scale = gamma, gmax, scale
        self.tau = tau                # temporal EMA memory for illumination
        self.denoise = denoise
        self.sat_boost = sat_boost
        self.clahe = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8)) if clahe else None
        self.prev_L = None            # smoothed illumination (low-res)
        self.prev_Y = None            # temporally denoised luma (full-res)
        self.prev_small = None        # previous low-res luma (motion test)

    def __call__(self, bgr):
        img = bgr.astype(np.float32) / 255.0
        H, W = img.shape[:2]
        sw, sh = max(8, int(W * self.scale)), max(8, int(H * self.scale))

        # 1-2. illumination map at low res, edge-aware refinement
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        luma_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        L0 = small.max(axis=2)
        L = guided_filter(luma_s, L0, r=max(4, sw // 40), eps=1e-3)
        L = np.clip(L, 1e-3, 1.0)

        # 3. motion-gated temporal smoothing (reset where scene changes)
        if self.prev_L is None:
            self.prev_L, self.prev_small = L.copy(), luma_s.copy()
        motion = cv2.GaussianBlur(np.abs(luma_s - self.prev_small), (0, 0), 2)
        keep = self.tau * (1.0 - smoothstep(motion, 0.03, 0.12))
        L = keep * self.prev_L + (1 - keep) * L
        self.prev_L, self.prev_small = L.copy(), luma_s.copy()

        # 4. gain map (upsample after smoothing)
        G = np.clip(L ** (-self.gamma), 1.0, self.gmax)
        # scene-adaptive cap: very dark frames get a bit more headroom
        G = cv2.resize(G, (W, H), interpolation=cv2.INTER_CUBIC)
        L_full = cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)

        # 5. highlight protection (headlights, lamps, reflective signs)
        Y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hl = smoothstep(cv2.GaussianBlur(Y, (0, 0), 3), 0.55, 0.85)
        hl = cv2.GaussianBlur(hl, (0, 0), 6)        # also fade the halo around
        G = 1.0 + (G - 1.0) * (1.0 - hl)

        # 6. noise-aware denoising of luma, strength ~ local gain
        Yd = self._denoise_luma(Y)
        w = np.clip((G - 1.0) / (self.gmax - 1.0) * self.denoise * 1.5, 0, 1)
        Y_mix = w * Yd + (1 - w) * Y
        img = img * (Y_mix / (Y + 1e-4))[..., None]   # keep chroma ratios

        # 7. apply gain, soft-clip shoulder
        out = img * G[..., None]
        out = out / (1.0 + np.maximum(out - 0.85, 0) * 1.5)   # gentle shoulder
        out = np.clip(out, 0, 1)

        # saturation restore + local contrast
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * self.sat_boost, 0, 1)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        out8 = (np.clip(out, 0, 1) * 255).astype(np.uint8)
        if self.clahe is not None:
            lab = cv2.cvtColor(out8, cv2.COLOR_BGR2LAB)
            lab[..., 0] = self.clahe.apply(lab[..., 0])
            out8 = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return out8

    def _denoise_luma(self, Y):
        # spatial: self-guided filter (edge preserving)
        Ys = guided_filter(Y, Y, r=3, eps=2e-3)
        # temporal: recursive filter, weight drops where pixels moved
        if self.prev_Y is None:
            self.prev_Y = Ys.copy()
        diff = cv2.GaussianBlur(np.abs(Ys - self.prev_Y), (0, 0), 1.5)
        wt = 0.7 * (1.0 - smoothstep(diff, 0.02, 0.10))
        Yt = wt * self.prev_Y + (1 - wt) * Ys
        self.prev_Y = Yt
        return Yt


# ---------- video I/O ----------
def process(inp, outp, side_by_side=False, **kw):
    cap = cv2.VideoCapture(inp)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {inp}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ow = W * 2 if side_by_side else W
    vw = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, H))
    enh, i = HATRE(**kw), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        e = enh(f)
        vw.write(np.hstack([f, e]) if side_by_side else e)
        i += 1
        if i % 30 == 0:
            print(f"{i}/{n}", end="\r")
    cap.release(); vw.release()
    print(f"\nSaved {outp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--gamma", type=float, default=0.6, help="0.4 subtle .. 0.8 strong")
    ap.add_argument("--gmax", type=float, default=6.0, help="max gain")
    ap.add_argument("--denoise", type=float, default=1.0)
    ap.add_argument("--side-by-side", action="store_true")
    a = ap.parse_args()
    process(a.input, a.output, a.side_by_side,
            gamma=a.gamma, gmax=a.gmax, denoise=a.denoise)

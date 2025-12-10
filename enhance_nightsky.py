#!/usr/bin/env python3
"""
Enhancing Night Sky Images Using Digital Signal Processing

Pipeline per image:
1. Noise reduction (denoising + mild smoothing)
2. Object contrast enhancement (CLAHE on luminance)
3. Motion deblurring / sharpening (unsharp masking)

Usage:
    python enhance_nightsky.py --input_dir raw --output_dir processed
"""

import os
import argparse
from pathlib import Path

import cv2
import numpy as np


# ---------- Stage 1: Noise Reduction ----------

def denoise_image(img: np.ndarray) -> np.ndarray:
    """
    Apply denoising + mild smoothing suitable for low-light night sky images.
    """
    # First, use Non-local Means denoising on color image
    denoised = cv2.fastNlMeansDenoisingColored(
        img,
        None,
        h=5,               # luminance filter strength
        hColor=5,          # color filter strength
        templateWindowSize=7,
        searchWindowSize=21,
    )

    # Then, a gentle bilateral filter to smooth noise while preserving edges
    denoised = cv2.bilateralFilter(denoised, d=5, sigmaColor=20, sigmaSpace=20)
    return denoised


# ---------- Stage 2: Contrast Enhancement ----------

def enhance_contrast(img: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE on the luminance (L) channel in LAB color space.
    This boosts star contrast without blowing out highlights too much.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L)

    lab_clahe = cv2.merge((L_clahe, A, B))
    enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    return enhanced


# ---------- Stage 3: / Sharpening ----------

def unsharp_mask(img: np.ndarray,
                 sigma: float = 1.2,
                 amount: float = 1.0) -> np.ndarray:
    """
    Unsharp masking: approximate deblurring / sharpening.

    Parameters
    ----------
    sigma : std dev for Gaussian blur
    amount : strength of sharpening
    """
    blurred = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    sharp = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return sharp

def restore_color_from_original(original_bgr: np.ndarray,
                                processed_bgr: np.ndarray,
                                sat_gain: float = 1.1) -> np.ndarray:
    """
    Use brightness from processed image, color from original image.
    sat_gain > 1 slightly boosts saturation.
    """

    # original color
    orig_hsv = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_orig, s_orig, v_orig = cv2.split(orig_hsv)

    # processed brightness
    proc_hsv = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    _, _, v_proc = cv2.split(proc_hsv)

    # keep original hue + saturation (optionally boosted)
    s_new = np.clip(s_orig * sat_gain, 0, 255)
    v_new = np.clip(v_proc, 0, 255)

    hsv_new = cv2.merge((h_orig, s_new, v_new)).astype(np.uint8)
    color_restored = cv2.cvtColor(hsv_new, cv2.COLOR_HSV2BGR)

    return color_restored

def darken_night_background(
    img: np.ndarray,
    target_bg_L: float = 60.0,     # desired background level (0–255, lower = darker)
    bg_sigma: float = 400.0,        # scale of "background" in pixels (big = very smooth)
    darken_strength: float = 1.0,  # 0–1, how aggressively to pull background down
    gamma: float = 1.3,            # optional mild gamma on L (1.0 = off)
    gamma_thresh_V: float = 0.0,   # unused now, kept for signature compatibility
) -> np.ndarray:
    """
    Normalize and darken night-sky backgrounds by flattening low-frequency
    luminance structure instead of just scaling the global mean.

    Steps:
    1. Convert to LAB and work on L (luminance).
    2. Estimate a very smooth background via large Gaussian blur.
    3. For pixels where the background is brighter than target_bg_L, pull L
       down toward target_bg_L proportional to darken_strength.
    4. Never brighten pixels (only darken), then optionally apply a mild gamma.
    """

    # ---- 1. Convert to LAB and get luminance ----
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    Lf = L.astype(np.float32)

    # ---- 2. Very smooth background estimate (low-frequency component) ----
    # This captures the big sky gradient / circular pattern
    bg = cv2.GaussianBlur(Lf, ksize=(0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)

    # ---- 3. Pull bright background toward target_bg_L ----
    L_flat = Lf.copy()
    mask = bg > target_bg_L  # only adjust where background is too bright

    # How much to subtract: difference between bg and target, scaled
    delta = (bg - target_bg_L) * darken_strength
    L_flat[mask] = Lf[mask] - delta[mask]

    # Never brighten: if our computed L_flat is higher than original L, clamp it
    # L_flat = np.minimum(Lf, L_flat)

    # Clamp to valid range
    L_flat = np.clip(L_flat, 0, 255)

    # ---- 4. Optional mild gamma on flattened L (global) ----
    # gamma > 1 darkens midtones a bit more; gamma == 1 leaves as-is
    if gamma != 1.0:
        L_norm = L_flat / 255.0
        L_flat = np.clip((L_norm ** gamma) * 255.0, 0, 255)

    L_out = L_flat.astype(np.uint8)

    # ---- 5. Reconstruct LAB -> BGR ----
    lab_out = cv2.merge((L_out, A, B))
    result = cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)
    return result



def enhance_stars_only(
    img: np.ndarray,
    sigma: float = 5.0,
    detail_gain: float = 2.0,
    sky_L_thresh: float = 30.0,
) -> np.ndarray:
    """
    Enhance high-frequency bright detail (stars) while avoiding halos on dark
    silhouettes (trees).

    - sigma: background blur scale
    - detail_gain: boost on positive detail
    - sky_L_thresh: only enhance where luminance > this (approx. 'sky' mask)
    """

    # 0. Build a rough sky mask from luminance
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, _, _ = cv2.split(lab)
    sky_mask = L.astype(np.float32) > sky_L_thresh  # True = sky-ish

    # 1. Low-pass / base layer
    base = cv2.GaussianBlur(img, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)

    # 2. High-frequency detail
    img_f  = img.astype(np.float32)
    base_f = base.astype(np.float32)
    detail = img_f - base_f

    # 3. Keep only positive detail (bright points)
    detail_pos = np.maximum(detail, 0.0)

    # 4. Zero out detail inside dark regions (trees)
    # sky_mask has shape (H, W); expand to channels
    sky_mask_3 = np.repeat(sky_mask[:, :, None], 3, axis=2)
    detail_pos[~sky_mask_3] = 0.0

    # 5. Reconstruct
    out = base_f + detail_gain * detail_pos
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out



# ---------- Full Pipeline ----------

def process_image(img_path: Path,
                  output_path: Path,
                  use_motion_deblur: bool = False,
                  motion_length: int = 15,
                  motion_angle: float = 0.0) -> None:
    """Run the full enhancement pipeline on a single image."""

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"[WARN] Could not read {img_path}")
        return
    
    orig = img.copy()   # keep a copy of the original

    step1 = darken_night_background(img)
    step2 = denoise_image(step1)
    step3 = enhance_stars_only(step2, sigma=5.0, detail_gain=2.5)   # or multiscale thing
    step4 = unsharp_mask(step3, sigma=3.0, amount=0.5)

    # NEW: restore color at the end
    final = restore_color_from_original(orig, step4, sat_gain=1.0)

    cv2.imwrite(str(output_path), final)


    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), step4)
    print(f"[OK] Saved {output_path}")


def get_image_paths(input_dir: Path):
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    for path in input_dir.rglob("*"):
        if path.suffix.lower() in exts:
            yield path


def main():
    parser = argparse.ArgumentParser(
        description="Enhance night sky images (noise reduction, contrast, deblurring)."
    )
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory with raw night sky images.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save enhanced images.")
    parser.add_argument("--use_motion_deblur", action="store_true",
                        help="Use frequency-domain motion deblurring instead of simple sharpening.")
    parser.add_argument("--motion_length", type=int, default=15,
                        help="Approximate blur length in pixels (for motion deblur).")
    parser.add_argument("--motion_angle", type=float, default=0.0,
                        help="Blur angle in degrees (0 = horizontal).")

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        raise SystemExit(f"Input directory {input_dir} does not exist.")

    img_paths = list(get_image_paths(input_dir))
    if not img_paths:
        raise SystemExit(f"No images found in {input_dir}.")

    print(f"Found {len(img_paths)} images in {input_dir}")

    for img_path in img_paths:
        rel = img_path.relative_to(input_dir)
        out_path = output_dir / rel
        process_image(
            img_path,
            out_path,
            use_motion_deblur=args.use_motion_deblur,
            motion_length=args.motion_length,
            motion_angle=args.motion_angle,
        )


if __name__ == "__main__":
    main()

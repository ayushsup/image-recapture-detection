
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.fft import fft2, fftshift

FEATURE_NAMES = [
    "fft_peak_ratio",
    "hf_texture_energy",
    "black_clip_frac",
    "white_clip_frac",
    "sat_std",
    "long_line_score",
    "glare_blob_score",
    "local_contrast_uniformity",
    "noise_residual_energy",
    "chroma_misalignment",
    "rolling_shutter_banding",  
    "depth_of_field_flatness",
    "blue_light_emission",
    "jpeg_blockiness",
]

CROP_SIZE = 512  # full-resolution center crop side length (NOT a downscale)


def _load_gray_and_rgb(image_path: str):
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    side = min(CROP_SIZE, w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    rgb = np.asarray(img).astype(np.float32) / 255.0
    gray = np.asarray(img.convert("L")).astype(np.float32) / 255.0
    return gray, rgb


def fft_peak_ratio(gray: np.ndarray) -> float:
    """
    Detects periodic structure (subpixel grid / moire / printout halftone dots)
    by looking for energy concentrated in a mid-to-high frequency ring rather
    than smoothly falling off as in natural images.
    """
    h, w = gray.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    f = fftshift(fft2(gray * win))
    mag = np.abs(f)
    mag[mag == 0] = 1e-8
    log_mag = np.log1p(mag)

    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_norm = r / r.max()

    low_mask = r_norm < 0.08
    mid_mask = (r_norm >= 0.15) & (r_norm < 0.45)

    low_energy = log_mag[low_mask].mean() if low_mask.any() else 1e-8
    mid_energy = log_mag[mid_mask].mean() if mid_mask.any() else 0.0

    ratio = mid_energy / (low_energy + 1e-8)
    return float(np.clip(ratio, 0, 3) / 3)


def hf_texture_energy(gray: np.ndarray) -> float:
    """High-frequency texture energy via Laplacian."""
    lap = ndimage.laplace(gray)
    energy = np.mean(lap ** 2)
    return float(np.clip(energy * 50, 0, 1))


def black_white_clip(rgb: np.ndarray):
    """Fraction of near-pure-black and near-pure-white pixels."""
    gray = rgb.mean(axis=2)
    black_frac = float(np.mean(gray < 0.03))
    white_frac = float(np.mean(gray > 0.97))
    return black_frac, white_frac


def saturation_std(rgb: np.ndarray) -> float:
    """Std of saturation channel (HSV)."""
    maxc = rgb.max(axis=2)
    minc = rgb.min(axis=2)
    sat = np.where(maxc > 0, (maxc - minc) / (maxc + 1e-8), 0)
    return float(np.clip(np.std(sat) * 3, 0, 1))


def long_line_score(gray: np.ndarray) -> float:
    """Cheap bezel/edge detector: long, strong straight gradient runs near the border."""
    gy, gx = np.gradient(gray)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)

    row_sum = grad_mag.sum(axis=1)
    col_sum = grad_mag.sum(axis=0)

    row_score = (row_sum.max() - row_sum.mean()) / (row_sum.std() + 1e-8)
    col_score = (col_sum.max() - col_sum.mean()) / (col_sum.std() + 1e-8)

    score = max(row_score, col_score)
    return float(np.clip(score / 10, 0, 1))


def glare_blob_score(gray: np.ndarray) -> float:
    """Detects a compact, very bright, high-contrast blob (specular glare)."""
    bright_mask = gray > 0.92
    if bright_mask.sum() < 5:
        return 0.0
    labeled, n = ndimage.label(bright_mask)
    if n == 0:
        return 0.0
    sizes = ndimage.sum(bright_mask, labeled, range(1, n + 1))
    largest = sizes.max()
    total_px = gray.size
    frac = largest / total_px
    score = frac * (1 - frac) * 8
    return float(np.clip(score, 0, 1))


def local_contrast_uniformity(gray: np.ndarray) -> float:
    """Inverse of variance-of-local-variance: screens show unusually uniform micro-contrast."""
    patch = 16
    h, w = gray.shape
    h_c, w_c = (h // patch) * patch, (w // patch) * patch
    g = gray[:h_c, :w_c]
    blocks = g.reshape(h_c // patch, patch, w_c // patch, patch).swapaxes(1, 2)
    local_var = blocks.var(axis=(2, 3))
    uniformity = 1.0 / (1.0 + np.var(local_var) * 500)
    return float(np.clip(uniformity, 0, 1))


def noise_residual_energy(gray: np.ndarray) -> float:
    """
    Real camera sensor noise is fine-grained and roughly independent of local
    structure. A photo of a screen instead inherits whatever noise/compression
    the *original* displayed image already had, then has the camera's own
    noise layered on top of a regular subpixel grid -- so the high-frequency
    residual left after removing a 3x3 median-filtered version tends to be
    either much flatter (smooth screen regions, anti-glare filters) or much
    spikier/regular (subpixel grid) than genuine sensor grain.
    We measure the residual's local energy *variability* across the frame:
    natural sensor noise has fairly uniform grain everywhere; screen-recapture
    residual energy swings much more between "flat panel" and "grid" patches.
    """
    denoised = ndimage.median_filter(gray, size=3)
    residual = gray - denoised

    patch = 16
    h, w = residual.shape
    h_c, w_c = (h // patch) * patch, (w // patch) * patch
    r = residual[:h_c, :w_c]
    blocks = r.reshape(h_c // patch, patch, w_c // patch, patch).swapaxes(1, 2)
    block_energy = np.mean(blocks ** 2, axis=(2, 3))

    mean_energy = block_energy.mean() + 1e-8
    cv = block_energy.std() / mean_energy  # coefficient of variation of local noise energy
    return float(np.clip(cv / 4, 0, 1))


def chroma_misalignment(rgb: np.ndarray) -> float:
    """
    A real lens focuses R, G, B onto (almost) the same point, so edges in each
    color channel line up. Screens render color via separate, spatially
    offset R/G/B subpixels, and re-photographing that grid (especially with
    any chromatic aberration in a phone lens reacting to the screen's emitted
    spectrum) tends to *de-correlate* per-channel edges more than a normal
    photo does. We measure 1 - average correlation between the gradient-
    magnitude maps of each channel pair.
    """
    def grad_mag(ch):
        gy, gx = np.gradient(ch)
        return np.sqrt(gx ** 2 + gy ** 2)

    gr, gg, gb = (grad_mag(rgb[..., i]) for i in range(3))

    def corr(a, b):
        a = a.ravel() - a.mean()
        b = b.ravel() - b.mean()
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
        return float(np.dot(a, b) / denom)

    avg_corr = np.mean([corr(gr, gg), corr(gr, gb), corr(gg, gb)])
    misalignment = 1.0 - np.clip(avg_corr, 0, 1)
    return float(np.clip(misalignment, 0, 1))

def rolling_shutter_banding(gray: np.ndarray) -> float:
    """Detects faint, wide horizontal banding caused by screen refresh rates."""
    # Average across columns to get a 1D vertical brightness profile
    row_mean = np.mean(gray, axis=1)
    
    # Detrend the profile to remove macro lighting gradients (like a bright sky)
    detrended = row_mean - ndimage.gaussian_filter1d(row_mean, sigma=15)
    
    # Run 1D FFT to find periodic ripples
    fft_1d = np.abs(np.fft.rfft(detrended))
    
    # Exclude DC offset and very low frequencies; look for spikes in mid-frequencies
    if len(fft_1d) < 50:
        return 0.0
        
    peak_energy = np.max(fft_1d[5:100])
    total_energy = np.sum(fft_1d[5:100]) + 1e-8
    
    # A high ratio means a very specific, repeating horizontal band exists
    ratio = peak_energy / total_energy
    return float(np.clip(ratio * 10, 0, 1))

def depth_of_field_flatness(gray: np.ndarray) -> float:
    """
    Real photos have varying focal planes (depth of field). 
    Photos of screens are perfectly flat, resulting in uniform sharpness edge-to-edge.
    """
    lap = ndimage.laplace(gray)
    patch = 32
    h, w = gray.shape
    h_c, w_c = (h // patch) * patch, (w // patch) * patch
    
    l = lap[:h_c, :w_c]
    blocks = l.reshape(h_c // patch, patch, w_c // patch, patch).swapaxes(1, 2)
    
    # Calculate sharpness (variance of Laplacian) for each 32x32 patch
    sharpness = np.var(blocks, axis=(2, 3))
    
    # Ignore completely featureless patches (like plain walls or clear skies)
    active_patches = sharpness[sharpness > 0.001]
    if len(active_patches) < 5: 
        return 0.0
        
    # If the sharpness across all active patches is highly uniform, it's likely a flat screen.
    # If the variance is high, it's a 3D scene with real depth of field.
    cv = np.std(active_patches) / (np.mean(active_patches) + 1e-8)
    
    # We invert the Coefficient of Variation: higher score = more uniform (flatter)
    return float(np.clip(1.0 / (1.0 + cv * 2), 0, 1))

def blue_light_emission(rgb: np.ndarray) -> float:
    """Screens emit light via LEDs, often resulting in an unnatural blue peak in bright areas."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    
    # Isolate the brightest parts of the image (e.g., white text, bright skies on the TV)
    bright_mask = (r + g + b) > 1.5
    if not bright_mask.any():
        return 0.0
    
    # Calculate how much blue dominates the red/green channels in those bright areas
    b_mean = b[bright_mask].mean()
    rg_mean = (r[bright_mask].mean() + g[bright_mask].mean()) / 2.0
    
    # Normal natural white is roughly 1.0. Screens often push this ratio to 1.1 - 1.3
    ratio = b_mean / (rg_mean + 1e-8)
    
    # Clip and normalize
    return float(np.clip((ratio - 1.0) * 5, 0, 1))

def jpeg_blockiness(gray: np.ndarray) -> float:
    """
    Measures leftover 8x8 DCT block-grid energy: a classic JPEG-compression
    artifact. If the photographed scene was itself a screen displaying a
    (likely JPEG-compressed) image, the displayed image's block grid can
    survive into the recapture as faint periodic seams every 8 pixels,
    on top of whatever compression the recapture itself uses.
    Computed as the gradient energy concentrated exactly at multiples of 8
    versus at other offsets, averaged over rows and columns.
    """
    gy, gx = np.gradient(gray)

    def block_score(grad_1d_sum):
        n = len(grad_1d_sum)
        n_blocks = n // 8
        if n_blocks < 2:
            return 0.0
        boundary_idx = np.arange(8, n_blocks * 8, 8)
        boundary_energy = grad_1d_sum[boundary_idx].mean()
        all_energy = grad_1d_sum.mean() + 1e-8
        return float(boundary_energy / all_energy - 1.0)

    row_block = block_score(np.abs(gx).sum(axis=0))  # vertical seams -> sum over rows per column
    col_block = block_score(np.abs(gy).sum(axis=1))  # horizontal seams -> sum over cols per row

    score = max(row_block, col_block)
    return float(np.clip(score / 2, 0, 1))


def extract_features(image_path: str) -> np.ndarray:
    """Main entry point: image path -> 11-dim feature vector (np.float32)."""
    gray, rgb = _load_gray_and_rgb(image_path)

    black_frac, white_frac = black_white_clip(rgb)

    feats = [
        fft_peak_ratio(gray),
        hf_texture_energy(gray),
        black_frac,
        white_frac,
        saturation_std(rgb),
        long_line_score(gray),
        glare_blob_score(gray),
        local_contrast_uniformity(gray),
        noise_residual_energy(gray),
        chroma_misalignment(rgb),
        rolling_shutter_banding(gray), 
        depth_of_field_flatness(gray),
        blue_light_emission(rgb),
        jpeg_blockiness(gray),
    ]
    return np.array(feats, dtype=np.float32)
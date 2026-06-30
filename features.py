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
    "jpeg_blockiness",
    "subpixel_color_fringing",
    "oled_black_crush",
    "screen_border_signature",
    "global_brightness_uniformity",
    "digital_patch_uniformity",
    "ui_text_and_graphics_sharpness",
    "ui_grid_dominance",
    "white_point_coolness",
    "edge_color_consistency",
    "color_palette_sparsity",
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


def subpixel_color_fringing(rgb: np.ndarray) -> float:
    """
    Phone screens use sub-pixel rendering (R-G-B stripe layout). Even when
    there is no visible moiré, re-photographing a screen causes fine colour
    fringing along edges that is NOT present in real-world photos, where
    colour channels are focused onto the same physical point.

    We measure the mean absolute RGB difference *at* strong gradient edges
    versus *away from* edges.  On screen recaptures the ratio is elevated
    because the sub-pixel colour channels are spatially offset; on real
    photos the ratio is close to 1 (channels track each other at edges too).
    """
    gy, gx = np.gradient(rgb.mean(axis=2))
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    edge_mask = grad_mag > np.percentile(grad_mag, 85)
    non_edge_mask = grad_mag < np.percentile(grad_mag, 30)

    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg_diff = np.abs(r - g)
    rb_diff = np.abs(r - b)
    chroma_diff = (rg_diff + rb_diff) / 2.0

    edge_val = chroma_diff[edge_mask].mean() if edge_mask.any() else 1e-8
    flat_val = chroma_diff[non_edge_mask].mean() if non_edge_mask.any() else 1e-8

    ratio = edge_val / (flat_val + 1e-8)
    # Real photos: ratio ~1-2; screen recaptures: ratio often 2.5-5+
    return float(np.clip((ratio - 1.0) / 4.0, 0, 1))


def oled_black_crush(rgb: np.ndarray) -> float:
    """
    Modern phone screens are OLED, which produces true black (zero emission).
    A photo of an OLED phone screen therefore has an unusually *bimodal*
    luminance histogram: a hard spike at near-zero (the true blacks of the
    display) and content values above it, with very few mid-dark pixels in
    between.  Real photos of 3-D scenes have smooth dark-to-mid gradients
    (shadows, depth, surface variation) and no hard zero-emission floor.

    We measure the ratio of near-black pixels to slightly-above-black pixels.
    A very high ratio means there is a wall of pure-black with very little
    dark-grey transition -- characteristic of an OLED screen recapture.
    """
    lum = rgb.mean(axis=2)
    true_black = np.mean(lum < 0.04)
    dark_mid = np.mean((lum >= 0.04) & (lum < 0.15))
    if dark_mid < 1e-4:
        return 0.0
    ratio = true_black / (dark_mid + 1e-8)
    return float(np.clip(ratio / 5.0, 0, 1))


def screen_border_signature(gray: np.ndarray) -> float:
    """
    A phone screen held in the hand and photographed typically appears as a
    bright rectangular region surrounded by a darker bezel/hand/background.
    This creates a strong, coherent brightness step at the image border of
    the bright content region that is NOT present in real-world photos (which
    have natural, irregular edge content).

    We find the brightest 40% of the image and measure how much it clusters
    into a single connected rectangle vs. being scattered everywhere -- a
    high concentration of bright area in a central rectangle is a screen
    signature.
    """
    h, w = gray.shape
    bright_mask = gray > np.percentile(gray, 60)

    # Compare center 60% vs full image brightness density
    cy0, cy1 = int(h * 0.2), int(h * 0.8)
    cx0, cx1 = int(w * 0.2), int(w * 0.8)
    center_bright = bright_mask[cy0:cy1, cx0:cx1].mean()
    full_bright = bright_mask.mean() + 1e-8

    concentration = center_bright / full_bright
    # Real photos: roughly uniform bright distribution; screen: bright
    # content concentrated in a central rectangle
    return float(np.clip((concentration - 1.0) / 1.5, 0, 1))


def global_brightness_uniformity(gray: np.ndarray) -> float:
    """
    A phone screen emits light from a flat, uniform backlight, making its
    brightness distribution extremely even compared to a real 3-D scene,
    which has natural lighting gradients, shadowed areas, specular
    highlights, depth variation, and atmospheric effects.

    We divide the image into a coarse grid and measure the coefficient of
    variation of mean brightness across blocks.  A low CV (uniform) is a
    screen signature; a high CV (varied) is a natural scene.
    """
    patch = 64
    h, w = gray.shape
    h_c, w_c = (h // patch) * patch, (w // patch) * patch
    if h_c == 0 or w_c == 0:
        return 0.0
    g = gray[:h_c, :w_c]
    blocks = g.reshape(h_c // patch, patch, w_c // patch, patch).swapaxes(1, 2)
    block_means = blocks.mean(axis=(2, 3))
    cv = block_means.std() / (block_means.mean() + 1e-8)
    # Low CV = uniform = more screen-like
    uniformity = 1.0 / (1.0 + cv * 6)
    return float(np.clip(uniformity, 0, 1))

def digital_patch_uniformity(gray: np.ndarray) -> float:
    """
    Digital UIs have large areas of mathematically solid background colors.
    We apply a slight blur to wash away camera sensor grain, then look for 
    patches with near-zero variance.
    """
    # FIX: Wash away smartphone camera sensor grain first!
    smoothed = ndimage.gaussian_filter(gray, sigma=1.0)
    
    patch = 16
    h, w = smoothed.shape
    h_c, w_c = (h // patch) * patch, (w // patch) * patch
    if h_c == 0 or w_c == 0: 
        return 0.0
    
    g = smoothed[:h_c, :w_c]
    blocks = g.reshape(h_c // patch, patch, w_c // patch, patch).swapaxes(1, 2)
    
    variances = blocks.var(axis=(2, 3))
    
    # With noise removed, UI backgrounds will have exceptionally low variance
    flat_fraction = np.mean(variances < 1e-5) 
    return float(np.clip(flat_fraction * 10, 0, 1))

def ui_text_and_graphics_sharpness(gray: np.ndarray) -> float:
    """
    Digital text and UI icons have unnatural, mathematically sudden edges.
    We measure the ratio of 'extreme' gradients to 'moderate' gradients.
    """
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx**2 + gy**2)
    
    # Moderate edges (natural textures, shadows, real-world objects)
    moderate_edges = np.sum((mag > 0.05) & (mag < 0.2))
    
    # Extreme edges (digital text, UI borders, crisp vector graphics)
    extreme_edges = np.sum(mag > 0.4)
    
    if moderate_edges < 10:
        return 0.0
        
    ratio = extreme_edges / moderate_edges
    
    # Scale to 0-1. UIs often have ratios > 0.5, nature usually < 0.1
    return float(np.clip(ratio * 2, 0, 1))

def ui_grid_dominance(gray: np.ndarray) -> float:
    """
    Digital interfaces are dominated by perfect 90-degree orthogonal grids.
    We calculate the gradients and measure how much of the total edge energy 
    is concentrated in the dominant axis-aligned directions.
    """
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx**2 + gy**2)
    
    # Only look at the strongest edges to ignore background camera noise
    edge_mask = mag > np.percentile(mag, 85)
    if not edge_mask.any(): 
        return 0.0
    
    # Calculate the angle of every strong edge
    angles = np.abs(np.arctan2(gy[edge_mask], gx[edge_mask]))
    
    # Fold all angles into a 0 to pi/2 range (0 to 90 degrees). 
    # This makes perfectly horizontal and perfectly vertical lines fall into the same bucket.
    angles = angles % (np.pi / 2)
    
    # Create a histogram of the edge angles
    hist, _ = np.histogram(angles, bins=18, range=(0, np.pi/2))
    
    # If it's a UI grid, a massive majority of edge pixels will fall into just one 
    # or two angle bins. If it's a natural scene, edges are distributed everywhere.
    peak_ratio = np.max(hist) / (np.sum(hist) + 1e-8)
    
    # A natural scene rarely has more than 10-15% of its edges perfectly aligned.
    # UIs often have 30-50%+ alignment.
    return float(np.clip((peak_ratio - 0.15) * 3, 0, 1))

def white_point_coolness(rgb: np.ndarray) -> float:
    """
    Phone screens (especially OLED) are calibrated to a cool white point
    (D65 or bluer), and many manufacturers push the blue channel further for
    perceived brightness/vividness.  A photo of such a screen will have a
    systematically elevated blue-to-red ratio across mid-to-bright tones,
    distinct from the warmer, sun-illuminated whites of real-world scenes.

    We measure this across ALL mid-bright pixels (not just the very bright
    ones, which blue_light_emission already covers), to catch screens
    displaying dark or colourful content that still has cool greys.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = (r + g + b) / 3.0
    mid_mask = (lum > 0.25) & (lum < 0.85)
    if not mid_mask.any():
        return 0.0
    b_mean = b[mid_mask].mean()
    r_mean = r[mid_mask].mean() + 1e-8
    ratio = b_mean / r_mean
    # Natural daylit scene: B/R ~0.9-1.0; cool screen: often 1.05-1.3
    return float(np.clip((ratio - 0.95) * 6, 0, 1))

def color_palette_sparsity(rgb: np.ndarray) -> float:
    """
    UIs have massive areas of uniform background colors, resulting in a 
    highly sparse/peaky color distribution compared to natural scenes.
    """
    # Downsample to 32x32x32 color bins (5 bits per channel)
    quantized = (rgb * 31).astype(np.int32)
    r, g, b = quantized[..., 0], quantized[..., 1], quantized[..., 2]
    
    # Flatten into a single 1D array of 15-bit integers
    color_idx = (r << 10) | (g << 5) | b
    
    # Get the counts of the most common colors
    _, counts = np.unique(color_idx, return_counts=True)
    counts = np.sort(counts)[::-1]
    
    if len(counts) == 0:
        return 0.0
        
    # What percentage of the image is made up of just the top 3 most common colors?
    top_3_ratio = np.sum(counts[:3]) / np.sum(counts)
    
    # Real photos rarely have >10% of pixels in just 3 exact color bins.
    # UI backgrounds often push this to 30-60%.
    return float(np.clip((top_3_ratio - 0.1) * 2.5, 0, 1))

def edge_color_consistency(rgb: np.ndarray) -> float:
    """
    In a real photograph, strong luminance edges (object boundaries, textures)
    are created by *reflectance* changes in the scene, and all three colour
    channels change together and smoothly at those edges.

    On a phone screen the image is rendered by discrete R, G, B sub-pixels
    in a fixed stripe pattern. At sub-pixel scale the channels are spatially
    offset, so luminance edges in the displayed image have a *colour
    inconsistency*: one channel leads, one lags.  We quantify this as the
    variance of per-channel gradient direction at strong edges. High variance
    (channels point in different directions) = screen; low variance = real.
    """
    def grad_angle(ch):
        gy, gx = np.gradient(ch)
        return np.arctan2(gy, gx)

    lum = rgb.mean(axis=2)
    ly, lx = np.gradient(lum)
    edge_mask = (np.sqrt(lx ** 2 + ly ** 2) > np.percentile(
        np.sqrt(lx ** 2 + ly ** 2), 80))

    angles = np.stack([grad_angle(rgb[..., i]) for i in range(3)], axis=2)
    # Circular variance of the three per-channel angles at each edge pixel
    if not edge_mask.any():
        return 0.0
    edge_angles = angles[edge_mask]  # shape (N, 3)
    sin_mean = np.sin(edge_angles).mean(axis=1)
    cos_mean = np.cos(edge_angles).mean(axis=1)
    # Mean resultant length R: 1 = perfectly consistent, 0 = random
    R = np.sqrt(sin_mean ** 2 + cos_mean ** 2)
    inconsistency = 1.0 - R.mean()
    return float(np.clip(inconsistency * 3, 0, 1))


def extract_features(image_path: str) -> np.ndarray:
    """Main entry point: image path -> feature vector (np.float32)."""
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
        jpeg_blockiness(gray),
        subpixel_color_fringing(rgb),
        oled_black_crush(rgb),
        screen_border_signature(gray),
        global_brightness_uniformity(gray),
        digital_patch_uniformity(gray),
        ui_text_and_graphics_sharpness(gray),
        ui_grid_dominance(gray),
        white_point_coolness(rgb),
        color_palette_sparsity(rgb),
        edge_color_consistency(rgb),
    ]
    return np.array(feats, dtype=np.float32)
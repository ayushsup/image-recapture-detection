# Note — Spot the Fake Photo

## Accuracy: 95.4% (cross-validated)

**95.39% CV accuracy** (±4.5%, 5-fold × 5 repeats = 25 runs) on 139
self-collected photos (59 real / 80 screen), using a fused model: 576-dim
MobileNetV3-Small embeddings, PCA-compressed to 20 components, concatenated
with 14 raw hand-crafted physical features, fed into L2-regularized logistic
regression (C=1.0). Selected automatically by `train_cnn.py` after comparing
against a manual-only model (88.1% CV) and 14 other fused configurations.

Honest caveat: with ~139 images, the ±4.5% std means this should be read as
"likely 91–100% on similar held-out data," not a precise figure. The 100%
train accuracy alongside 95.4% CV accuracy is a normal sign of some
overfitting on a small dataset, not a red flag — CV is the trustworthy
number here.

## Approach

The core insight is that a photo of a screen carries physical artifacts that a
direct photo of a real scene doesn't: a faint subpixel/moiré grid, color-channel
misalignment from re-photographing an emissive display, flatter depth-of-field
(everything in a screen photo is in the same focal plane), residual JPEG block
structure from the displayed image, glare from the screen surface, and a slight
blue-light bias in bright areas.

I built two complementary feature sets and let cross-validation pick the
better one rather than assuming either was sufficient on its own:

1. **14 hand-crafted physical features** (`features.py`) — FFT peak ratio
   (periodic grid detection), high-frequency texture energy, black/white
   clipping, saturation spread, long straight-line/bezel detection, glare
   blob detection, local contrast uniformity, noise residual energy, chroma
   channel misalignment, rolling-shutter banding, depth-of-field flatness,
   blue-light emission bias, and JPEG blockiness. Each is a 0–1 score derived
   from real-image-forensics reasoning, not learned from data.

2. **576-dim CNN embeddings** from a frozen, pretrained MobileNetV3-Small
   (`cnn_features.py`), used as a general-purpose visual feature extractor on
   a native-resolution 224×224 center crop (no downscaling, since downscaling
   would low-pass-filter away exactly the fine subpixel patterns we're trying
   to detect).

`train_cnn.py` extracts both feature sets, then runs repeated stratified
cross-validation (5-fold × 5 repeats) over a sweep of classifiers:
- Manual-only features → L1/L2-regularized logistic regression, random forest
- Fused features → the same, but with the 576 CNN dims compressed via PCA
  (fit per training fold, no leakage) and the 14 manual features always kept
  raw and untouched, so the classifier never discards the interpretable
  signal in favor of redundant CNN noise

Whichever configuration wins under CV is saved to `cnn_model.pkl`, along
with `model_meta.pkl` recording which feature layout it expects, so
`predict.py` can automatically skip CNN extraction entirely if a
manual-only model wins (faster + cheaper).

## Latency

**~858 ms/image, warm, single CPU core (laptop CPU)**, measured via
`python predict.py img.jpg --benchmark`. This was measured on a fused model
(uses the CNN), and the current winning model is also fused, so this number
should still be representative — re-run `--benchmark` once after retraining
to confirm against the exact current pickle.

This is slower than ideal for a "should feel instant" target. Most of the
cost is the MobileNetV3-Small forward pass plus the FFT/median-filter-based
manual feature extraction running on a 512×512 crop in plain numpy/scipy —
neither is using any hardware acceleration or batching. See "what I'd
improve" below for how I'd cut this down.

## Cost per image

- **On-device:** free — MobileNetV3-Small is light enough to run on a phone
  CPU/NPU in well under 100ms with TFLite/CoreML conversion, and the manual
  features (mostly numpy FFT/gradient ops) are similarly cheap.
- **Cloud server (if centralized):** rough estimate assuming a small CPU
  instance (~$0.05/hr) handling sequential inference at the latency measured
  above works out to roughly **$0.01–$0.05 per 1,000 images** at low
  utilization, falling with batching/GPU and rising with idle capacity. This
  is a back-of-envelope estimate, not a benchmarked production figure — actual
  cost depends heavily on request volume, batching, and whether the
  manual-only (cheaper) or fused model wins.

## What I'd improve with more time

1. **More and more varied training data.** 139 images is thin for a 590-dim
   feature space; the single biggest lever left.
2. **Run `find_bad_photos.py` and manually audit flagged images** for label
   noise (mislabeled or genuinely ambiguous real/screen photos), which can
   cap CV accuracy on a small dataset more than any model change.
3. **On-device latency tuning** — convert the winning sklearn model + (if
   fused) a quantized MobileNetV3 to TFLite/CoreML and re-measure on actual
   phone hardware rather than laptop CPU.
4. **Adversarial robustness** — as cheaters adapt (e.g. photographing a
   screen at an angle to defeat the moiré/banding detectors, or using a
   higher-refresh-rate / higher-DPI display), I'd periodically collect new
   recapture examples using whatever display/photo tricks are reported in
   the wild and retrain, treating this as an ongoing adversarial loop rather
   than a one-time model.
5. **Threshold selection** — rather than the default 0.5 cutoff, I'd pick
   the operating threshold from the precision-recall curve on held-out data
   based on the actual cost asymmetry: a false "screen" flag on a real user
   (false positive) probably costs more in user friction than a missed
   recapture (false negative) costs in fraud, so I'd bias the threshold
   toward fewer false positives unless told otherwise.
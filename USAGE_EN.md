# AI Image Detector v2.1.1 — Usage Guide

Package: `com.aidetector.offline` · Min SDK: Android 8.0 (API 26) · Target: Android 14 (API 34)
ABIs: arm64-v8a, armeabi-v7a (x86 emulators unsupported)

---

## 1. What's in this release

### v2.1.1 — repository-wide review

- Fixed a Mesmer session-release race: switching modes while the async hotspot pass was still running could close a session that was in use, a potential native crash. Release is now mutually exclusive with inference.
- Download failures aggregate every source's error inside the thrown exception instead of a shared global field, so concurrent downloads cannot cross-contaminate their messages.
- Signing passwords are no longer baked into the build script: without `AIDETECTOR_STORE_PASSWORD` the build falls back to the debug key, and the repository stores no default password.
- Documentation corrected: six-class thresholds, TruFor output naming, total model size, and signing/version notes.

### v2.1.0 — dual-path model download

- 15 Hugging Face models now declare both a mirror URL (`url`, `hf-mirror.com`) and a primary URL (`urlHf`, `huggingface.co`).
- If the mirror times out, returns 5xx, or fails the size/SHA-256 check, the downloader retries on the primary site and resumes from the same `.part` file.
- Failure messages list every source attempted and its error, so network problems can be told apart from file problems.
- Full English documentation: `README_EN.md` and this guide.

### v2.0.0 — upstream alignment

- **TruFor**: upstream `forward` returns `pred, conf, det, npp`. The previous build treated `pred` as `det` and `conf` as the localization map, which made the tamper score saturate at 0/1 and drew boxes on the confidence map. Decoding is now shape-based.
- **Mesmer heatmap**: the grid follows the official `grid()` spacing, coordinates are mapped from the internally upscaled image, and only windows above the single-crop AI line are drawn.
- **Mesmer readiness**: `isReady()` used to construct an unloaded registry and returned false forever.
- **Mesmer resampling**: views now use the Pillow-compatible BICUBIC / LANCZOS3 kernels instead of bilinear.
- **Six-class**: `mixed` was never emitted; `fully generated` required the optional NPR model; the z-score hotspot rule mislabeled all-AI images as inpainted.
- **Ensemble**: reverse models are normalized with `1 - p`; uninformative and constant-high models no longer vote; consensus is AUC-weighted.
- **Preprocessing**: center-crop now uses Pillow BICUBIC (score difference against an independent PIL pipeline: mean 0.044 → 0.0004, max 0.61 → 0.0064).
- **Fixes**: npp grid overflow on non-16-divisible sizes, metadata scan failing when the provider reports an unknown length, TruFor evidence leaking across modes.

### v1.9.1 / v1.9.2 (historical)

Upstream feature completion (TruFor `conf`, Noiseprint++, C2PA/IPTC metadata, generator attribution) and the regression fixes on top of it. Their source snapshots keep the import-based model list; in-app download for all models landed in v2.0.0.

---

## 2. Install

1. Install `AIImageDetector_v2.1.1.apk`.
2. Allow installation from unknown sources when prompted.
3. The first launch downloads nothing.

APKs from v1.9 onward are signed with this project key (`CN=AI Detector`); the repository holds neither the keystore nor its password. Signatures of v1.8 and earlier were not re-verified — uninstall the old build if the installer reports a mismatch.

---

## 3. Models

Open the **Models** tab. All 26 models can be downloaded there:

- **Hugging Face (15)** — nine public ONNX detectors plus the six Mesmer components (PE-L 8-bit, four PE-G parts, linear head; ≈1.62 GB). Mirror first, primary site as fallback, both resumable.
- **GitHub assets (11)** — self-converted ONNX models attached to this repository's `models` release.
- Downloads verify size and SHA-256; a failed check deletes the file and reports the error.
- If the network blocks both sources, use **Import file** with a same-named `.onnx`.

---

## 4. Modes

| Mode | Models | Notes |
|---|---|---|
| Quick scan | openfake + DINOv2 (LPX + NYUAD fallback) | ≈0.3–1 s |
| **Standard** | openfake + DINOv2 + LPX + NYUAD + Nahrawy + NPR | default, no Mesmer |
| Deep analysis | Standard + 512 px tiling (≤36) | best six-class accuracy |
| Pure generation | openfake + LPX + Mesmer + SDXL + NYUAD | slower |
| Edit forensics | TruFor | splice/inpaint only |
| Face | deepfake_v2 + ai_vs_df_vs_real | whole image, threshold 0.75 |
| Mesmer | six Mesmer components | five views, async hotspots |
| Scene | Mirage SigLIP2 + SDXL | reference only |
| Detail | Community ViT-S/384 + ConvNeXt-T | NPR as explanation |
| Classic ensemble | seven classic/CLIP detectors | AUC-weighted |
| Single-model compare | any ready model | no verdict |
| Custom | selected models | needs a primary |

---

## 5. Six-class labels

| Label | Rule |
|---|---|
| Fully generated | primary ≥0.80 with low resampling trace; or ≥75% tiles ≥0.5 and median ≥0.55 |
| AI inpainted | minority of windows high (5–70%, max ≥0.70, concentration ≥0.30); or Mesmer view spread ≥1.2 with the primary score in 0.30–0.92 |
| AI edited | medium/high primary plus resampling or splice trace |
| Mixed | bimodal tiles plus edit trace; or diffuse generation plus edit trace |
| No trace found | primary ≤0.15, supporters ≤0.45, DINOv2 ≤0.40 |
| Undetermined | otherwise |

NPR is optional: "fully generated" is still produced without it. A uniformly AI image is never labeled "inpainted".

---

## 6. TruFor evidence

| Output | Meaning | Where it appears |
|---|---|---|
| `det` (sigmoid) | whole-image tamper probability | verdict and headline |
| anomaly map | `softmax(pred, dim=1)[1]` | cyan boxes |
| `conf` | pixel-wise confidence | "model confidence" evidence |
| `npp` | Noiseprint++ fingerprint | "noise fingerprint" evidence (energy mean/peak, peak location) |

---

## 7. Metadata declaration

The app scans the first 4 MB and last 1 MB of the file for C2PA/JUMBF containers, IPTC `DigitalSourceType` values (`trainedAlgorithmicMedia`, `compositeWithTrainedAlgorithmicMedia`), XMP `GenerativeAI`, AIGC markers and generator signatures (Midjourney, Stable Diffusion, ComfyUI, Adobe Firefly, DALL·E, FLUX.1).

Hits are reported as an informational item only. Metadata can be stripped or forged without signature verification, so it never changes the verdict.

---

## 8. Troubleshooting

- **Download fails on both sources** — the message lists each source's error. Retry later, switch networks, or import the file manually.
- **SHA-256 mismatch** — the file is deleted automatically; download again.
- **Low memory** — install DINOv2 (90 MB) and ConvNeXt (111 MB) first; Mesmer last (1.6 GB).
- **Storage** — all 26 downloadable models total ≈8.1 GB (Mesmer alone is 1.6 GB); keep at least 16 GB free.
- x86/x86_64 devices and emulators cannot install this APK.

---

## 9. Known limitations

- No device-level UI test was run in the build environment; logic is covered by 61 unit tests plus Pillow/numpy numerical comparisons.
- TruFor `conf`/`npp` are decoded by shape; if a custom export drops those outputs the corresponding evidence is omitted.
- C2PA signatures are not verified — detection is byte-level marker matching, informational only, with a small chance of coincidental hits.
- Scene, detail and classic modes only answer "AI or not"; they do not split the six classes.

---

## 10. Version history

| Version | versionCode | Highlights |
|---|---|---|
| v2.1.1 | 22 | Repository-wide review: Mesmer release race, download error aggregation, no built-in signing password |
| v2.1.0 | 21 | HF mirror + primary dual-path download; docs and English edition |
| v2.0.0 | 20 | Upstream alignment; six-class rework; ensemble debiasing |
| v1.9.2 | 13 | Regression fixes (npp grid, metadata size, evidence leakage) |
| v1.9.1 | 12 | TruFor conf/Noiseprint++, C2PA/IPTC, generator attribution |
| v1.9 | 11 | All models downloadable in-app |
| v1.8 | 10 | Hotspot boxes, async Mesmer, TruFor localization |
| v1.1 | — | Download-only shell APK |

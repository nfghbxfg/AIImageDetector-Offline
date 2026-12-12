# AIImageDetector-Offline

**A fully offline AI-image detection and forensics app for Android.** It runs 20+ public detection models on-device with ONNX Runtime and produces a six-class label, hotspot boxes, supporting evidence and an explicit uncertainty verdict. The APK ships without weights; all 26 models are downloadable in-app with resume support and SHA-256 verification.

> Research and forensic aid only. Verdicts are not proof and must not be used as the sole basis for legal or academic-misconduct decisions.

**Version 2.1.1** — the decision chain, Mesmer heatmap and TruFor output semantics are aligned with the upstream implementations; model downloads now fall back from the Hugging Face mirror to the primary site automatically.

**Languages**: English (this file) · [简体中文](README.md)

---

## Features

- **Six-class verdict**: fully generated, AI-edited, AI-inpainted, mixed, no trace found, undetermined.
  Classification does not depend on the optional NPR model, and a fully AI image is never mistaken for a local inpaint.
- **Layered decision**: primary detector → agreeing supporters → forensic explanation. No naive averaging; when the evidence is insufficient the app says so instead of guessing.
- **12 detection modes**: quick scan, standard, deep analysis, pure-generation, edit forensics, face, Mesmer, scene, detail, classic ensemble, single-model compare, custom combination.
- **Hotspot boxes**: Mesmer windows are drawn in red, TruFor anomaly regions in cyan. Mesmer hotspots are computed asynchronously and never delay the main verdict.
- **Model orientation and voting**: reverse models (AUC < 0.5) are normalized with `1 - p`; models with AUC ≈ 0.5 or constant-high outputs are shown but excluded from voting; ensembles are weighted by AUC margin.
- **Upstream parity**: all four TruFor outputs (`pred/conf/det/npp`) are consumed; metadata layer detects C2PA/JUMBF, IPTC `DigitalSourceType`, XMP markers and generator signatures as informational evidence only.
- **Offline by design**: images never leave the device; once models are downloaded all computation is local.
- **Model management**: in-app download, SHA-256 verification, delete confirmation; local import of a same-named `.onnx` remains available as a fallback.
- **History**: verdict, per-model scores and thumbnails, persisted with atomic writes.

---

## Quick start

### Build

Requires JDK 17 and the Android SDK (compileSdk 34, build-tools 35.0.0 — AGP 8.13 enforces 35).

```bash
cp local.properties.example local.properties
# set sdk.dir in local.properties
./gradlew :app:assembleRelease
```

The APK is written to `app/build/outputs/apk/release/`. Signing is optional and the repository ships **neither a private key nor any default password**: without `app/keystore/release.jks` and `AIDETECTOR_STORE_PASSWORD`, the release build falls back to the default debug signature (installable, but it cannot upgrade an already-published build). To sign with the same key as the published APK, provide the keystore and set `AIDETECTOR_STORE_PASSWORD`, `AIDETECTOR_KEY_ALIAS` and `AIDETECTOR_KEY_PASSWORD`.

### Models

All 26 models are downloadable from the in-app **Models** page:

- **Hugging Face (15)**: nine public ONNX detectors plus the six Mesmer components (PE-L 8-bit, four PE-G parts, linear head; ≈1.62 GB).
  Each entry declares both a mirror URL `url` (`hf-mirror.com`) and a primary URL `urlHf` (`huggingface.co`). If the mirror fails (timeout, 5xx, size or checksum mismatch) the downloader switches to the primary site and resumes from the shared `.part` file.
- **GitHub assets (11)**: self-converted ONNX models hosted in this repository's `models` release; no HF mirror.

Example manifest entry (`app/src/main/assets/manifest.json`):

```json
{
  "id": "openfake_swinv2",
  "file": "openfake_swinv2.onnx",
  "url": "https://github.com/<owner>/<repo>/releases/download/models/openfake_swinv2.onnx",
  "urlHf": "",
  "bytes": 366512681,
  "sha256": "8f739847...cec06",
  "flip": false,
  "vote": true
}
```

### Run a scan

Pick an image, choose a mode, start the scan. The result card shows the verdict, confidence tier, six-class label, per-model scores, forensic evidence and hotspot boxes.

---

## Detection modes

| Mode | What it runs | Notes |
|---|---|---|
| Quick scan | openfake + DINOv2; LPX + NYUAD as fallback | ≈0.3–1 s, direction only |
| **Standard** | openfake + DINOv2 + LPX + NYUAD + Nahrawy + NPR | default; does **not** load the 1.6 GB Mesmer |
| Deep analysis | Standard + 512 px tiling (≤36 tiles) | best for six-class labels |
| Pure generation | openfake + LPX + Mesmer + SDXL + NYUAD | Mesmer included, slower |
| Edit forensics | TruFor | splice/inpaint only, not generation |
| Face | deepfake_v2 + ai_vs_df_vs_real | whole image, AI threshold 0.75 |
| Mesmer | six Mesmer components | five views, two backbones, async hotspots |
| Scene | Mirage SigLIP2 + SDXL | news/photography and SDXL domain only |
| Detail | Community ViT-S/384 + ConvNeXt-T | NPR used as explanation only |
| Classic ensemble | seven classic/CLIP detectors | AUC-weighted, reverse models flipped |
| Single-model compare | any ready model | no aggregate verdict |
| Custom | selected models | needs at least one primary |

Standard deliberately excludes Mesmer: its session is 1.6 GB and 5–10 s per image, which would make the default mode unusable on mid-range devices. Use the Mesmer mode when you need that signal.

---

## Six-class output

| Label | Rule |
|---|---|
| Fully generated | primary ≥ 0.80 with low resampling trace; or ≥75% of tiles ≥0.5 with tile median ≥0.55 |
| AI inpainted | a minority of windows clearly high (5–70% high, max ≥0.70, concentration ≥0.30); or Mesmer five-view logit spread ≥1.2 with the primary score in 0.30–0.92 |
| AI edited | medium/high primary plus resampling or splice trace (NPR ≥0.55, TruFor det ≥0.60, or high noise inconsistency together with blockiness) |
| Mixed | bimodal tiles (about half high, max ≥0.75) plus edit trace; or diffuse generation plus edit trace |
| No trace found | primary ≤0.15, supporters ≤0.45, DINOv2 ≤0.40 |
| Undetermined | everything else |

The tile-based inpaint rule looks only at the score distribution, not at the whole-image score; the Mesmer-spread branch additionally requires the primary score to be in 0.30–0.92 so that a confident whole-image verdict is not re-labelled.

"No trace found" means the loaded models found no generator fingerprint — it does not mean the image is authentic.

---

## TruFor outputs

Upstream `forward` returns `(pred, conf, det, npp)`:

| Index | Tensor | Shape | Use |
|---|---|---|---|
| 0 | pred | `[1,2,H,W]` | `softmax(dim=1)[1]` → anomaly map, drives the boxes |
| 1 | conf | `[1,1,H,W]` | pixel-wise confidence (sigmoid mean reported as evidence) |
| 2 | det | `[1,1]` | `sigmoid` → image-level tamper score |
| 3 | npp | `[1,3,H,W]` | Noiseprint++ fingerprint (channel 0, energy/peak statistics) |

Decoding is shape-based, so it does not depend on export order. Boxes use an absolute floor `max(0.35, 0.55 × peak)`; a percentage-of-peak threshold would always emit at least one box on authentic photos.

---

## Model orientation and voting

`flip` marks reverse models whose output is "looks real"; they are normalized with `1 - p` downstream. `vote=false` marks models that are shown but never vote (AUC ≈ 0.5, constant-high outputs, or non-classifier evidence channels).

Ensemble weight is `(max(AUC, 1−AUC) − 0.5) × 4`, clipped to 0–1. With fewer than two effective models the weighted center must reach 0.82 before a verdict is issued.

---

## Numerical parity with upstream

- Mesmer's five views (BICUBIC/LANCZOS + native crops) differ from the official Pillow pipeline by ≤2 code values per pixel; through the real PE-L weights the five view logits differ by ≤0.017 (official tolerance 0.2).
- `rank_normalise` and `display_p` match the numpy reference to nine decimals; the PE-G head's fp16 rounding matches numpy bit-for-bit (3,511 cases).
- Preprocessing versus an independent PIL implementation: score difference mean 0.0004, max 0.0064 (27 images × 2 models).

---

## Verification

`./gradlew :app:testReleaseUnitTest` runs **61 unit tests** covering:

- decision layer: failed primary never becomes "not found", strong primary with one supporter, LPX fallback;
- six-class rules: uniform AI not labeled inpaint, pure generation without NPR, bimodal mixed;
- ensemble: reverse-model flip, exclusion of uninformative models, single-model guard;
- TruFor: shape-based decoding, conf mean, Noiseprint++ statistics, absolute-threshold boxes;
- resampling/fusion: Pillow-compatible kernels, rank-normalise, fp16 rounding, heatmap grid parity;
- regressions: npp grid overflow, unknown file size, dual-source download candidates.

---

## Version history

| Version | Highlights |
|---|---|
| v2.1.1 | Repository-wide review: Mesmer session-release race, aggregated download errors, no built-in signing password; documentation corrections |
| v2.1.0 | HF mirror + primary dual-path download; documentation and English edition |
| v2.0.0 | Decision chain, Mesmer heatmap and TruFor semantics aligned with upstream; six-class rework; ensemble debiasing |
| v1.9.2 | Regressions: npp grid overflow, unknown-size metadata, cross-mode evidence leakage |
| v1.9.1 | Upstream feature completion: TruFor conf/Noiseprint++, C2PA/IPTC metadata, generator attribution |
| v1.9 | All models downloadable in-app |
| v1.8 | Hotspot boxes, async Mesmer, TruFor localization |
| v1.1 | Download-only shell APK |

Check out any tag for the exact source snapshot (`git checkout v2.0.0`); APKs are attached to Releases. Every APK from v1.9 onward is signed with the same key (`CN=AI Detector`) and shares the package name, so it can upgrade in place. The v1.8 and earlier APKs were produced by earlier builds and their signatures were not re-verified here; uninstall the old build if the installer reports a signature mismatch.

---

## Project layout

```
app/src/main/java/com/aidetector/offline/
  core/     DecisionEngine / Classifier / Consensus, ONNX runtime, ImagePipeline /
            Resampler / Fusion / Fp16, Mesmer engine, TruFor decoder, Metadata,
            forensic features, download and install
  data/     history store, ViewModel
  ui/       Compose theme
  MainActivity.kt
app/src/main/assets/    manifest.json / fusion.json / policy.json
docs/                   historical research and evaluation reports
app/src/test/           unit tests
```

`docs/` contains historical reports reflecting the state at the time of writing, not the current implementation. The current behaviour is defined by this file, `CHANGELOG.md` and `app/src/main/assets/manifest.json`.

---

## License

Apache-2.0 for the source code. Model weights keep their upstream licences (see `THIRD_PARTY_NOTICES.md`). Mesmer components are CC-BY-NC-SA-4.0; TruFor is GRIP-UNINA nonprofit-use only.

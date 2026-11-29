# Aescore — Aesthetic Photo Scoring CLI

A **pure Rust CLI tool** for local aesthetic & composition scoring of photos. Works with RAW formats (RW2, NEF, CR2, ARW, …) and JPEG, and writes results into XMP sidecars — created only if missing, otherwise merged with (never destroying) existing metadata. Designed to feed RapidRAW culling via `xmp:Rating`/`xmp:Label` and searchable `dc:subject` tags.

## Features

- **Real local ONNX inference** via `ort` (ONNX Runtime), CPU by default; build with
  `--features coreml-ep` to also register Apple's Core ML execution provider (ANE+Metal).
  Models are downloaded once into `~/.cache/aescore/models` with SHA256 verification
  (`aescore models download`):
  - **CLIP ViT-B/32 (visual)** + **LAION aesthetic linear head** → learned aesthetic score 0–100
    (the LAION head is vendored in-repo at `assets/aes_head_vit_b32.json`, converted from
    `LAION-AI/aesthetic-predictor`'s `sa_0_4_vit_b_32_linear.pth` and SHA256-pinned — no download needed)
  - **U²-Net (u2netp)** → saliency map (spectral-residual fallback if unavailable)
  - **Depth Anything V2 Small** → subject/background depth separation
  - **YuNet** → face detection (size, thirds position, count)
- **Deterministic composition & technical metrics** (each with a 0–100 score + reason):
  subject placement vs. rule-of-thirds (saliency centroid + symmetry), horizon tilt & leading
  lines (custom Canny + Hough), negative space, color harmony (complementary/analogous/triadic),
  exposure, sharpness (Laplacian variance).
- Fusion: `0.80·learned + 0.20·technical` (+ composition kept for explainability), weights
  grid-searched on a 400-image AVA sample (Spearman 0.20 vs MOS; `aescore calibrate <dir>` to re-eval).



- **Local aesthetic & composition scoring** (pure Rust, no cloud):
  - Composition: subject placement vs. rule-of-thirds (saliency centroid + symmetry), horizon tilt
    & leading lines (custom Canny + Hough), negative space, color harmony (hue histogram:
    complementary/analogous/triadic).
  - Technical: exposure (histogram clipping / midtone / contrast), sharpness (Laplacian variance
    on full-res).
  - Each metric emits a 0–100 sub-score **and a human-readable reason**; overall =
    0.6·composition + 0.4·technical (weights calibrated on AVA in later phases — see PLAN.md).
- **Multi-format input**: JPEG/PNG via `image`, RAW (RW2, NEF, CR2, ARW, …) via `rawloader`
  with a real demosaic pipeline (black/white level, white balance, XYZ→camera matrix, bilinear
  CFA interpolation, sRGB gamma).
- **XMP-only output** (RapidRAW-friendly):
  - `xmp:Rating` (0–5), `xmp:Label` (color bands), `dc:subject` tags (`aescore`, score bucket
    `aescore-70-89`, issue tags `aescore-issue-exposure` for search-by-problem in RapidRAW's
    library search), and an `aescore:` namespace with `OverallScore`, `CompositionScore`,
    `TechnicalScore`, `PipelineVersion`, and a JSON `Breakdown` of every metric.
  - Sidecar naming follows **RapidRAW's convention: extension-stripped** (`IMG.RW2` →
    `IMG.xmp`, what RapidRAW's `resolve_xmp_path`/`sync_metadata_to_xmp` read and write).
    Existing Lightroom/LightCraft-style sidecars (`IMG.RW2.xmp`, `IMG.JPG.xmp`) are also
    found and merged (checked after the stripped name). New files are created as `IMG.xmp`.
  - **Creates the `.xmp` only if missing**; otherwise merges surgically — foreign metadata
    (LightCraft `lc:settings`, Lightroom, darktable blocks) is preserved verbatim. Atomic
    writes (tmp + rename). `--no-create` skips photos without a sidecar.
- **Smart file selection**: RAW+JPEG pairs in the same directory are grouped by
  `(parent dir, file stem)`; RAW wins.
- **Incremental**: skips files whose sidecar already has an aescore score (unless `-f`).
- **Parallel**: Rayon worker pool honoring `-w/--workers`; per-file error isolation.
- **Watch mode**: `aescore watch <dir>` scores newly arrived/changed images live.
- Output modes: `-o xmp` (default), `-o jsonl`, `-o stdout`; `--dry-run`, `--explain`.

## Installation

```bash
git clone https://github.com/aolwas/aescore
cd aescore
cargo build --release
```

The binary is at `target/release/aescore`.

## Usage

```bash
# Download models into ~/.cache/aescore/models (SHA256-verified)
aescore models download

# Score all images in a directory, write/merge XMP sidecars (created only if missing)
aescore score /path/to/photos

# Skip photos that have no .xmp sidecar yet
aescore score --no-create /path/to/photos

# Force re-scoring, 8 workers, human-readable breakdown
aescore score -f -w 8 --explain /path/to/photos

# Mark photos below 30 as rejected (xmp:Rating=-1)
aescore score --reject-low --reject-threshold 30 /path/to/photos

# Dry run (no writes), JSONL to stdout for scripting
aescore score --dry-run /path/to/photos
aescore score -o jsonl /path/to/photos > scores.jsonl

# Watch a folder and score new images as they land
aescore watch /path/to/photos

# Evaluate against an AVA-style dataset (images + meta.json with mos)
aescore calibrate /path/to/ava_sample

# Top-10 VLM-style rationale (feature `judge`)
aescore score -f --judge --top 10 /path/to/photos
```

## Development

Bootstrapped using [Mistral AI](https://mistral.ai) and [Pi](https://pi.dev).

# Personal-object retrieval study

This folder contains a reproducible, standalone Mac (Apple M2 MPS) retrieval
study on the frozen 120-photo archive split (`benchmarks/split_manifest.json`,
SHA-256 `93639208ac4e031ba1b72fdca406f54507c9966b754e9be79be39a488c56ef42`).
It is separate from the live GPU scanner stack:

- **Closed set:** 10 known personal objects (6 train / 6 test photos per object),
  with no unknown/out-of-gallery objects and no detector stage.
- **Encoder distinction:** the DINO baseline here is `facebook/dinov2-small`
  (`ed25f3a31f01632728cabb09d1542f84ab7b0056`), distinct from the scanner's
  DINOv3 backbone.
- **No production switch:** these experiments did not change the live scanner.
- **No controlled speedup claims:** Mac timings were measured alongside other
  background jobs on the workstation.

## UX acceptance criterion and headline takeaway

A blind or low-vision user should be able to teach a new object with minimal
effort—no typed descriptions or hand-written per-object prompts. Voice naming
can remain optional.

That requirement splits the evidence into two separate categories:

1. **Assisted comparisons (hand-authored descriptions in `retrieval/text.py`):**
   useful as an upper-bound reference for what semantic text adds, **not**
   representative of zero-effort enrollment. The original 53/60 development score
   and the frozen 46/60 holdout fusion score belong here.
2. **Zero-typing methods (image-only and automatic local VLM captions):**
   directly applicable to minimal-effort enrollment. On this dataset,
   **image-only SigLIP2 kernel ridge** is the strongest validated zero-typing
   method (**45/60** dev, **38/60** exploratory holdout). Automatic
   SmolVLM-500M captions beat identity-permutation controls, but are too short
   and noisy to beat image-only ridge or approach hand-authored prompts.

## 1. Original development grid and frozen holdout (assisted)

- **Development grid:** [evidence/development.json](evidence/development.json)
  evaluates **388 variants** with leave-one-photo-out (LOO) on the 60 train
  photos (query excluded from every fit).
- **Model selection:** `local/10/0.001/16` and `local/10/0.001/32` tied at
  **53/60** (top-1 `0.8833`, recall@3 `0.9833`, MRR `0.93667`). The simpler
  weight `16` was frozen before scoring holdout.
- **Recipe:** pinned `google/siglip2-base-patch16-224`
  (`75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`), 15 shifted crops (scales 0.4,
  0.25, 0.15; five offsets), normalized mean of the first 10 crops for kernel
  ridge (`penalty=0.001`), max over all 15 crops for prompt cosine, fused as
  `ridge + 16 * prompt`.
- **Frozen holdout (assisted):** [evidence/holdout.json](evidence/holdout.json)
  scores the 60 historical test photos against the 60 train photos (unique
  labels ranked for every query).

| Method | Type | Top-1 | Recall@3 | Recall@5 | MRR | Top-1 ties |
|---|---|---:|---:|---:|---:|---:|
| `global` (DINOv2-S CLS cosine) | Image-only | 3/60 (0.050) | 0.150 | 0.400 | 0.2169 | 0 |
| `local_cosine` (SigLIP2 shifted mean) | Image-only | 10/60 (0.167) | 0.450 | 0.650 | 0.3744 | 0 |
| `ridge` (SigLIP2 kernel ridge) | Image-only | 38/60 (0.633) | 0.850 | 0.950 | 0.7638 | 0 |
| `prompt` (`retrieval/text.py`) | **Assisted** | 48/60 (0.800) | 0.967 | 0.967 | 0.8824 | **12** |
| `fusion` (`ridge + 16 * prompt`) | **Assisted** | 46/60 (0.767) | 0.967 | 0.983 | 0.8621 | 0 |

Paired top-1 differences for `fusion` vs each baseline (10,000 object-cluster
bootstrap resamples, seed 42):

- vs `global`: +43 wins, 0 losses, delta `+0.7167` (95% CI `[+0.5667, +0.8500]`)
- vs `local_cosine`: +36 wins, 0 losses, delta `+0.6000` (95% CI `[+0.4833, +0.7167]`)
- vs `ridge`: +8 wins, 0 losses, delta `+0.1333` (95% CI `[+0.0500, +0.2333]`)
- vs `prompt`: +5 wins, 7 losses, delta `-0.0333` (95% CI `[-0.2167, +0.1167]`)

Key diagnostics on the historical holdout:

- **Prompt ties:** both receipt classes share the identical hand-authored prompt
  `"a paper receipt"`. Ties resolve alphabetically, giving `prompt` 6/6 on one
  receipt and 0/6 on the other (12 exact top-1 ties).
- **Clean vs messy backgrounds:** on clean backgrounds, `fusion` reached 27/29
  (`ridge` 25/29, `prompt` 24/29). On messy backgrounds, fixed center-crop
  `ridge` dropped to 13/31 while max-over-crops `prompt` held at 24/31,
  pulling `fusion` to 19/31.
- **Mac timings (concurrent load caveat):** `global_encode` p50/p95
  `255.6 / 524.6 ms`, `local_encode` p50/p95 `641.7 / 1038.2 ms`,
  `cached_rank` p50/p95 `0.087 / 0.106 ms`, index bytes `122,880`.
- The historical holdout has been read and inspected; any subsequent results on
  it are **exploratory**. Reserve fresh data for confirmation.

## 2. Image-only projection and encoder study (zero typing)

Evaluated across the same 15 shifted views on `SigLIP2`, `DINOv2-S`, and
`ResNet-18` (ImageNet-1K V1), using the repository's existing residual
`ProjectionHead` (`src/visual_memory/learning/projection_head.py`).

### Development grid (54 variants, LOO on 60 train photos)

[evidence/projection.json](evidence/projection.json) tests raw cosine, closed-form
kernel ridge, and five metric-learning losses (`triplet`, `hard`, `semi`,
`contrast`, `soft`) plus mean-centered variants (`center_semi`,
`center_contrast`, `center_hard`).

- **SigLIP2:** `ridge` **45/60** (0.750, MRR 0.8354, `0.001 s`) > `center_hard/50`
  39/60 (0.650, MRR 0.7795, `4.47 s`), `center_semi/50` 39/60 (0.650, MRR 0.7793),
  `semi/20` 39/60 (0.650, MRR 0.7758), `triplet/20` 35/60 (0.583, MRR 0.7113),
  `cosine` 22/60 (0.367, MRR 0.4776).
- **DINOv2-S:** `ridge` **35/60** (0.583, MRR 0.7143, `0.001 s`) >
  `center_semi/50` 31/60 (0.517), `semi/20` 26/60 (0.433), `triplet/20` 20/60
  (0.333), `cosine` 11/60 (0.183).
- **ResNet-18:** `center_hard/50` and `center_semi/50` **27/60** (0.450) >
  `ridge` 24/60 (0.400), `semi/20` 19/60 (0.317), `triplet/20` 12/60 (0.200),
  `cosine` 9/60 (0.150).

### Frozen secondary comparison (12 combinations, exploratory holdout)

Before scoring, both triplet runs were frozen at 20 steps, learning rate
`0.001`, margin `0.2`, seed `42` (`retrieval/secondary.py`). All 12 combinations
passed trace verification; aggregate results are in
[evidence/secondary.json](evidence/secondary.json) (private traces stay local
in `.audit/final/secondary-traces.json`).

| Encoder | Cosine | Triplet (20) | Semi-hard (20) | Ridge |
|---|---:|---:|---:|---:|
| SigLIP2 | 10/60 (0.167, MRR 0.374) | 34/60 (0.567, MRR 0.700) | 37/60 (0.617, MRR 0.731) | **38/60** (0.633, MRR 0.764) |
| DINOv2-S | 8/60 (0.133, MRR 0.329) | 18/60 (0.300, MRR 0.507) | 26/60 (0.433, MRR 0.600) | **33/60** (0.550, MRR 0.682) |
| ResNet-18 | 8/60 (0.133, MRR 0.281) | 10/60 (0.167, MRR 0.339) | 19/60 (0.317, MRR 0.478) | **27/60** (0.450, MRR 0.604) |

Paired exploratory holdout comparisons:

- `ridge` vs `cosine`: SigLIP2 +28 (28/0), DINOv2-S +25 (26/1), ResNet-18 +19 (20/1).
- `semi` vs `triplet`: SigLIP2 +3 (4/1), DINOv2-S +8 (10/2), ResNet-18 +9 (9/0).
- `ridge` vs `semi`: SigLIP2 +1 (2/1), DINOv2-S +7 (9/2), ResNet-18 +8 (10/2).
- `sig/ridge` vs `dino/ridge`: +5 (8/3); `sig/ridge` vs `resnet/ridge`: +11 (11/0).

Kernel ridge is deterministic, closed-form, ~1,000× faster to fit than 20-step
triplet optimization on CPU, and beats both triplet variants on all three
encoders on the exploratory holdout.

## 3. Automatic enrollment descriptions (local SmolVLM-500M)

To test minimal-effort automatic captioning without transmitting private photos
off-device, `retrieval/caption.py` runs `HuggingFaceTB/SmolVLM-500M-Instruct`
(revision `753c1752602b5e739af7a7fa6947a635051897a3`, verified SHA-256
`d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2`, `1,015,025,832`
bytes) strictly offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`,
`local_files_only=True`).

### Leakage controls

- Generator inputs are **pixels only** (EXIF-transposed `0.4` center crop,
  single-tile `512x512`, `do_image_splitting=False`, FP16 on MPS), opaque IDs
  (`p00`–`p59`), and one generic instruction (`max_new_tokens=32`, greedy).
- Filenames, semantic labels, hand-authored descriptions, and query images are
  never passed to the generator.
- In every development LOO fold, both kernel ridge weights and class text
  embeddings are built strictly from that fold's gallery photos (`j != i`).
- Raw captions and embeddings stay local under `.audit/vlm/run/`; only
  aggregate metrics are saved in [evidence/auto_caption.json](evidence/auto_caption.json).
- Evaluated on the **60 development photos only** (does not tune on the
  historical holdout).

### 6-reference LOO (development, n=60)

| Method | Top-1 | Recall@3 | Recall@5 | MRR | Paired vs `ridge` |
|---|---:|---:|---:|---:|---|
| `local_cosine` | 22/60 (0.367) | 0.417 | 0.517 | 0.4776 | — |
| `ridge` (image-only) | **45/60** (0.750) | **0.917** | 0.967 | 0.8354 | — |
| `auto_text` (SmolVLM-500M) | 18/60 (0.300) | 0.517 | 0.633 | 0.4821 | 3 wins, 30 losses |
| `auto_text` (permuted control) | 10/60 (0.167) | 0.383 | — | 0.3563 | — |
| `fusion_16` (`ridge + 16 * auto_text`) | **45/60** (0.750) | 0.883 | 0.967 | 0.8382 | 3 wins, 3 losses |
| `fusion_16` (permuted control) | 43/60 (0.717) | 0.867 | — | 0.8106 | — |

Caption diagnostics (aggregate only): 0/60 empty, 44 unique non-empty phrases,
6 phrases shared across distinct object labels, median length **1 word** (p95
`2.1`, max `5`). Per object, `auto_text` scored 6/6 on two classes, 4/6 on one,
2/6 on one, and **0/6 on six of ten classes**. On the public wallet fixture
`src/visual_memory/tests/input_images/wallet_1ft_table.jpg`, the same
single-tile crop prompt produced the hallucination `'Hunting vest.'`.

Sensitivity and corruption ablations on 6-ref LOO:

- Weight sweep (`w = 0, 4, 8, 12, 16, 24, 32`): `45, 46, 46, 46, 45, 46, 43 / 60`.
  No weight yielded a meaningful gain over image-only `ridge` (45/60).
- Missing captions (dropped to zero vectors, seed 42):
  20% missing -> `auto_text` 15/60, `fusion_16` 45/60;
  50% missing -> `auto_text` 18/60, `fusion_16` 44/60.
- Misleading captions (substituted with a wrong class's caption, seed 42):
  20% misleading -> `auto_text` 17/60, `fusion_16` 43/60 (2 wins, 4 losses vs `ridge`);
  50% misleading -> `auto_text` 10/60, `fusion_16` 44/60 (matches permuted control).

### One-shot enrollment (1 reference per object, 6 trials × 50 = 300 queries)

| Method | Top-1 | Recall@3 | Recall@5 | MRR |
|---|---:|---:|---:|---:|
| `local_cosine` | 84/300 (0.280) | 0.510 | 0.763 | 0.4683 |
| `ridge` (image-only) | 95/300 (0.317) | **0.693** | **0.827** | 0.5342 |
| `auto_text` (SmolVLM-500M) | 60/300 (0.200) | 0.413 | 0.573 | 0.3840 |
| `auto_text` (permuted control) | 37/300 (0.123) | 0.333 | — | 0.3129 |
| `fusion_16` | **104/300** (0.347) | 0.660 | 0.793 | **0.5355** |
| `fusion_16` (permuted control) | 90/300 (0.300) | 0.623 | — | 0.4997 |

Two practical lessons stand out for accessible teaching:

1. **Multi-view enrollment matters more than this small VLM:** image-only
   `ridge` drops from **75.0%** (5–6 references per class) to **31.7%** (1
   reference per class, `penalty=0.001` interpolating 10 single noisy views).
2. **Automatic captions gave weak incremental value vs overhead:** in one-shot
   enrollment, `fusion_16` beat `ridge` by 32 wins / 23 losses (+3.0 pts top-1)
   while lowering recall@3 (`0.693 -> 0.660`), and on 6-ref LOO it tied
   `ridge` (3 wins / 3 losses) while also lowering recall@3 (`0.917 -> 0.883`).

### Latency and UX tradeoffs

Measured on Apple M2 MPS (concurrent load caveat):

- **Single-tile FP16 VLM captioning:** warmup `511.6 ms`; steady-state per
  enrollment photo p50 `268.1 ms`, p95 `404.4 ms`, mean `289.1 ms`, max
  `493.3 ms`. (Default `Idefics3ImageProcessor` image splitting with
  `longest_edge=2048` and MPS `bfloat16` stalled >5 min on this setup;
  disabling splitting and using native FP16 avoided the bottleneck.)
- **SigLIP text encoding:** `6.98 s` total for 60 captions (includes model load).
- **Online query ranking:** p50 `0.25 ms`, p95 `0.46 ms` (versus `0.087 ms`
  cached ridge+prompt in `holdout.json`).
- **UX tradeoff:** image-only multi-photo enrollment avoids ~1 GB of extra VLM
  weights, avoids hallucinated descriptions that a blind user cannot easily
  spot, and matches or beats SmolVLM-500M fusion at 6 references. Optional
  voice naming (not yet evaluated with ASR) or a larger/better-prompted local
  VLM with multi-view framing remains future work.

## 4. Limitations

- **No abstention / unknown-object evaluation:** all 10 objects are always in
  the gallery; safe rejection and false-accept rates are unvalidated.
- **No detection or live camera test:** evaluation ranks full-frame photos
  with centered crops, not YOLOE proposals or mobile video streams.
- **Do not compare directly with historical scanner metrics:** May 2026 scanner
  traces ranked individual prototypes and tested acceptance thresholds on the
  full GPU stack.
- **Interactive demo status:** `.audit/demo.html` and `retrieval/demo.html` are
  mechanics demonstrations using cached SigLIP2 scores and **hand-authored**
  fixture descriptions. See [../demo-note.md](../demo-note.md).
- **Historical holdout reused:** the original holdout comparison is frozen;
  the secondary projection comparison and upgraded SigLIP2 comparisons on those
  same 60 photos are exploratory. Reserve fresh unviewed data and true external
  unknown distractors for final confirmation.
- **Compute split:** localization (`GroundingDINO-tiny`), Apple Vision masks,
  full-resolution Apple Vision OCR, and evaluation ran locally on Apple M2 MPS;
  larger encoders (`SigLIP2-SO400M-384/512`, `SigLIP2-Giant-384`,
  `SigLIP2-Large-384`, `DINOv2-reg-L`, `CLIP-ViT-L-336`) and the
  `Qwen2.5-VL-3B` verification test ran on Rutgers iLab (`NVIDIA RTX A4500`)
  using integer-anonymized staged images, which were removed immediately after
  embedding retrieval.

## 5. Upgraded dual-mode study (localization, OCR, and larger SigLIP2 backbones)

All model and parameter choices (`penalty=0.01`, `w_txt=8.0`, `w_ocr=2.0`,
`min_ocr_chars=20`, 23-view hybrid crop bank combining shifted center crops,
class-agnostic Grounding DINO-tiny `"object . item ."` boxes, and Apple Vision
foreground masks) were selected on the **60 dev photos only** before running a
single frozen exploratory pass on the 60 historical test photos. Aggregate
outputs are in [evidence/upgrade.json](evidence/upgrade.json) and
[evidence/ablations.json](evidence/ablations.json).

### Development (60 train, LOO + 1-shot/3-shot + 10-fold leave-one-class-out open-set)

| Model | Zero-typing LOO | Zero-typing R@3 | 3-shot | 1-shot | Voice-named + OCR | Open-set AUROC (ZT) | Open-set F1 (VN+OCR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior `siglip2-base-224` (blind-10) | 45/60 (0.750) | 0.917 | 0.622 | 0.317 | 53/60 (0.883, no OCR) | 0.617 | 0.735 (ZT) |
| `siglip2-so400m-patch14-384` | **50/60 (0.833)** | 0.967 | 0.767 | 0.507 | 55/60 (0.917) | **0.747** | 0.866 |
| `siglip2-so400m-patch16-512` | 49/60 (0.817) | 0.967 | **0.772** | **0.523** | 56/60 (0.933) | 0.736 | **0.888** |
| `siglip2-giant-opt-patch16-384` | 49/60 (0.817) | 0.950 | 0.756 | 0.483 | **57/60 (0.950)** | 0.724 | 0.881 |

### Frozen exploratory test (60 historical test photos, no test tuning)

| Model | Zero-typing | `1ft` ZT | `messy` ZT | Text-only (voice label) | Voice-named + OCR | Non-receipts (n=48, VN+OCR) |
|---|---:|---:|---:|---:|---:|---:|
| Prior `siglip2-base-224` (blind-10) | 38/60 (0.633) | 15/17 | 13/31 | 48/60 (0.800) | 46/60 (0.767, no OCR) | 42/48 (0.875) |
| `siglip2-so400m-patch14-384` | 43/60 (0.717) | **17/17** | 16/31 | 48/60 (0.800) | 48/60 (0.800) | 41/48 (0.854) |
| `siglip2-so400m-patch16-512` | **44/60 (0.733)** | **17/17** | **18/31** | **50/60 (0.833)** | 48/60 (0.800) | 42/48 (0.875) |
| `siglip2-giant-opt-patch16-384` | 43/60 (0.717) | 16/17 | 17/31 | 49/60 (0.817) | **49/60 (0.817)** | **44/48 (0.917)** |

Key findings and negative results ([evidence/ablations.json](evidence/ablations.json)):

- **Why blind center crops failed:** class-agnostic Grounding DINO-tiny detected
  60/60 dev objects with median frame area `4.58%` (`1ft`), `0.61%` (`3ft`),
  and `0.31%` (`6ft`). Cropping before full-resolution Apple Vision OCR lifted
  receipt nonzero coverage to `5/6` per class (`10/11 = 90.9%` precision at
  `thr>=0.15`, `272 ms/img`).
- **Why test receipts capped OCR gains:** 10/12 exploratory test receipts are
  `dim` (9/12 yielded 0 readable OCR chars). On the single readable test
  receipt (47 chars), OCR matched the correct receipt.
- **Negative results kept honestly:** unmasked OpenCV SIFT+RANSAC (`8/60`),
  `DINOv2-reg-L` 224px (`39/60`) and patch Chamfer (`20/60`),
  `Qwen2.5-VL-3B` 1-ref pairwise top-4 verifier (`31/60`, pairwise AUROC
  `0.714`, `332 ms/query` on A4500), and `CLIP-ViT-L-336` (`47/60` ZT, `51/60`
  VN+OCR) all underperformed single-model SigLIP2-SO400M / Giant.

- **Round 2 follow-ups ([evidence/round2.json](evidence/round2.json)):**
  - Split-view zero-typing ridge (`0.6*blind15 + 0.4*gdino4`) on
    `siglip2-so400m-patch16-512` reached **51/60 (85.0%)** dev LOO and
    **44/60 (73.3%)** exploratory test (+10.0 points over baseline on both).
  - Equal 50/50 ensemble (`siglip2-so400m-patch16-512` +
    `siglip2-giant-opt-patch16-384`, `VN8 + OCR2`) reached **57/60 (95.0%)**
    dev LOO and **50/60 (83.3%)** exploratory test.
  - Voice-named low-shot enrollment on `siglip2-giant-opt-patch16-384` reached
    **243/300 (81.0%) 1-shot** and **163/180 (90.6%) 3-shot** on dev.
  - Additional open-set signals (10-fold leave-one-class-out on dev):
    `giant_text_top1` **AUROC 0.768**, `so384 cos+ridge` **AUROC 0.753**,
    `so512 cos+ridge` **AUROC 0.752**.
  - Foreground-masked + GDINO-cropped SIFT+RANSAC improved from `8/60 → 13/60`
    (`R@3 17/60 → 26/60`), and CLAHE+gamma+sharpen OCR kept receipt coverage at
    `8/12` dev / `1/12` test (dim 3–6 ft thermal paper is resolution-limited).

## 6. Artifacts

Tracked aggregate JSON evidence (no private images, captions, or embeddings):

- [evidence/upgrade.json](evidence/upgrade.json) — upgraded SigLIP2 dev + open-set + exploratory test
- [evidence/round2.json](evidence/round2.json) — split-view ridge, 50/50 ensemble, voice low-shot, and open-set signals
- [evidence/ablations.json](evidence/ablations.json) — localization, OCR, local-geometry, and VLM ablations
- [evidence/development.json](evidence/development.json) — 388-variant dev grid
- [evidence/holdout.json](evidence/holdout.json) — frozen assisted holdout
- [evidence/projection.json](evidence/projection.json) — 54-variant image-only projection dev grid
- [evidence/secondary.json](evidence/secondary.json) — 12-combo exploratory projection holdout
- [evidence/auto_caption.json](evidence/auto_caption.json) — offline SmolVLM-500M dev study

Local-only private artifacts (under `.audit/`, excluded from Git):

- `.audit/dev/baseline.json` — global DINOv2-S development rankings
- `.audit/final/traces.json` — frozen holdout per-query rankings
- `.audit/final/secondary-traces.json` — secondary exploratory per-query rankings
- `.audit/vlm/run/captions.json` and `.audit/vlm/run/caption_emb.npy` — generated captions & embeddings (opaque IDs only)
- `.audit/vision/*`, `.audit/ilab_dev/*`, `.audit/ilab_test/*`, `.audit/stage_dev/*`, `.audit/stage_test/*` — private masks, OCR JSON, anonymized crops, and embeddings
- `.audit/demo.html` — local mechanics demo

## 7. Reproduction

Activate `.venv` (Python 3.12, pinned in `retrieval/requirements-mac.txt`) with
the private image archive outside Git:

```bash
source .venv/bin/activate
export PYTHONPATH=src
export ROOT="$HOME/Developer/inactive/archives/2026-10-12/portfolio/portfolio-evidence-archive/spaitra/benchmarks/images"

python -m retrieval.verify .audit/final
python -m retrieval.secondary "$ROOT" .audit/final
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m retrieval.caption \
  "$ROOT" .audit/vlm .audit/vlm/run retrieval/evidence/auto_caption.json \
  --device mps --features-path .audit/reproduction/shift.npy

ruff check --config retrieval/checks.toml retrieval
ruff format --check retrieval
mypy --config-file retrieval/mypy.ini retrieval
python -m pytest -q retrieval
for suite in top_k similarity_utils projection_head; do
  python -m visual_memory.tests.scripts.test_$suite
done
git diff --check
```

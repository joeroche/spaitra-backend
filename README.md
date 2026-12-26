# Spaitra

**A voice-first system that learns and recalls the objects that matter to one
person.**

Generic recognition can identify a wallet. Spaitra is designed to learn which
wallet is yours, recognize it in a new scene, remember where it was seen, and
answer through voice. It combines personal-object retrieval, spatial context,
and persistent memory for blind and low-vision users.

I built Spaitra's backend and ML system: the vision pipelines, multimodal
retrieval and personalization, voice state machine, persistence, evaluation
tooling, and GPU deployment. The complete application began as a team project
for the 2026 TSA Software Development event; the mobile client was shared team
work.

## What It Does

- **Teach**
  - The user names an object and photographs it.
  - Grounding DINO isolates the named object.
  - DINOv3 and optional OCR/CLIP features create a reusable personal memory.
- **Scan**
  - YOLOE proposes candidate regions without assuming which object is present.
  - Each crop is compared with the user's stored object memories.
  - Accepted matches include direction, optional distance, and accessible
    narration.
- **Ask**
  - Sightings answer questions such as "Where did I leave my wallet?"
  - OCR and the visual-language path handle documents, objects, and scene
    questions.

## Personal-Object Matching

- **Candidate generation**
  - YOLOE finds broad regions during Scan.
  - Grounding DINO uses the supplied label to isolate an object during Teach.
- **Multimodal representation**
  - DINOv3 produces a 1,024-dimensional visual embedding for each crop.
  - Text-like crops are sent to PaddleOCR.
  - OCR confidence controls the contribution of a 512-dimensional CLIP text
    embedding.
  - The normalized visual and text slots form a 1,536-dimensional memory.
- **Retrieval and decision**
  - Cosine similarity ranks stored prototypes by label.
  - Label-aware thresholds and an optional top-1/top-2 margin determine whether
    the best result is accepted or rejected.
  - Accepted regions are deduplicated, spatially ordered, and optionally passed
    through Depth Pro before narration.
- **Personalization**
  - Correct and incorrect feedback retains the query-memory relationship that
    produced the result.
  - Hard-negative mining forms triplets from similar objects.
  - A residual projection head adapts matching without overwriting the original
    embeddings in SQLite.

## Pipeline Visualization

![YOLOE candidate regions in a multi-object desk scene](media/pipeline/scan-result-cropped.jpg)

The boxes above are real YOLOE proposals from a multi-object demo scene. They
are unlabeled candidates: the low-cost detector finds possible objects, while the
personal-memory pipeline determines identity through semantic similarity.

The evaluation set tests the matcher beyond one favorable scene:

- 120 images across 10 personal objects;
- 12 conditions per object;
  - 1, 3, and 6 feet;
  - bright and dim lighting;
  - clean and cluttered backgrounds;
- a fixed seed-42 split;
  - 60 images for reference construction and projection-head training;
  - 60 held-out test images;
  - six train and six test images per label with no file overlap.

![One personal object photographed across all twelve controlled conditions](media/evaluation/12-condition-grid.jpg)

The benchmark records retrieval rank, accepted precision, coverage,
false-positive rate, abstention, condition slices, failure categories, and
latency. This makes the tuning target visible: whether the correct memory was
missing from the candidate list, or retrieved successfully but rejected or
misclassified by the final decision policy.

## Retrieval Results

Personal-object retrieval was evaluated across 120 controlled photos of 10
owned items (`1ft` / `3ft` / `6ft`, bright / dim, clean / cluttered; fixed
seed-42 split of 60 dev / 60 historical test, zero file overlap). Two
accessible enrollment modes are benchmarked side by side:

- **Voice-named enrollment:** the user speaks a short category label (e.g.,
  *"a trifold wallet"*, *"a water bottle"* — zero typing), combined with
  multi-view SigLIP2 visual features and gated full-resolution Apple Vision OCR.
- **Zero-typing enrollment:** pure visual matching using class-agnostic
  Grounding DINO-tiny localization (`"object . item ."`), Apple Vision
  foreground masks, and mean-centered kernel ridge—no spoken label or prompt.

For each enrolled gallery matrix $X$ with class mean $\mu$, queries are scored
against normalized centered views plus optional spoken-label similarity and
confidence-gated OCR lexical similarity:

$$
s(q, c) = \widehat{(q - \mu)}^{\top} W_c
\;+\; w_{\text{voice}}\,\max_{v}\, \hat{q}_v^{\top} \hat{t}_c
\;+\; w_{\text{ocr}}\,\mathbb{1}\!\left[\lvert\text{ocr}(q)\rvert \ge 20\right]
\max_{j \in c}\,\text{tfidf}_{\text{char+word}}(q, j)
$$

where $W = \tilde{X}^{\top}(\tilde{X}\tilde{X}^{\top} + \lambda I)^{-1}Y$
cancels the narrow embedding cone without iterative training.

### Development (60 train photos, leave-one-photo-out & 10-fold open-set)

| Pipeline | Zero-Typing Top-1 | R@3 | 3-Shot | 1-Shot | Voice-Named + OCR | Open-Set AUROC (ZT) | Open-Set F1 (VN+OCR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline `siglip2-base-224` (blind crops) | 45/60 (75.0%) | 91.7% | 62.2% | 31.7% | 53/60 (88.3%, no OCR) | 0.617 | 0.735 (ZT) |
| `siglip2-so400m-patch14-384` (23-view + centered) | 50/60 (83.3%) | **96.7%** | 76.7% | 50.7% | 55/60 (91.7%) | 0.747 | 0.866 |
| `siglip2-so400m-patch16-512` (split-view `0.6*blind+0.4*gd`) | **51/60 (85.0%)** | **96.7%** | **78.3%** (`p=0.05`) | **52.3%** | 56/60 (93.3%) | **0.752** (`cos+ridge`) | **0.888** |
| `siglip2-giant-opt-patch16-384` (23-view + centered) | 49/60 (81.7%) | 95.0% | 75.6% | 48.3% | **57/60 (95.0%)** | **0.768** (`text_top1`) | 0.881 |
| **Ensemble `so400m-512 + giant-384`** (equal 50/50, VN8+OCR2) | — | — | — | — | **57/60 (95.0%)** | — | — |

With `siglip2-giant-opt-patch16-384` (voice-named + OCR), development accuracy
reaches **31/31 (100%) on clean backgrounds**, **23/23 (100%) at 1 ft**,
**27/27 (100%) in dim lighting**, **11/12 (91.7%) on paper receipts**, and
**MRR 0.970**. With just a short spoken object label during enrollment,
**1-shot jumps to 81.0% (243/300)** and **3-shot reaches 90.6% (163/180)**—up
from 31.7% and 62.2% in the zero-typing baseline. Under hard-negative open-set
evaluation (10-fold leave-one-class-out against unseen lookalikes), zero-typing
`siglip2-so400m-patch14-384` reaches **AUROC 0.753** (`cos+ridge`) and cuts FRR
at 5% FAR from **0.907 → 0.526**, while `siglip2-giant-opt-patch16-384` reaches
**AUROC 0.768** (`text_top1`).

### Frozen Exploratory Holdout (60 historical test photos, zero test tuning)

| Pipeline | Zero-Typing | `1ft` ZT | `messy` ZT | Voice Label Only | Voice-Named + OCR | Non-Receipts (n=48) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `siglip2-base-224` (blind crops) | 38/60 (63.3%) | 15/17 | 13/31 | 48/60 (80.0%) | 46/60 (76.7%, no OCR) | 42/48 (87.5%) |
| `siglip2-so400m-patch14-384` | 43/60 (71.7%) | **17/17** | 16/31 | 48/60 (80.0%) | 48/60 (80.0%) | 41/48 (85.4%) |
| `siglip2-so400m-patch16-512` (split-view) | **44/60 (73.3%)** | **17/17** | **18/31** | **50/60 (83.3%)** | 48/60 (80.0%) | 42/48 (87.5%) |
| `siglip2-giant-opt-patch16-384` | 43/60 (71.7%) | 16/17 | 17/31 | 49/60 (81.7%) | 49/60 (81.7%) | **44/48 (91.7%)** |
| **Ensemble `so400m-512 + giant-384`** (equal 50/50) | — | — | — | — | **50/60 (83.3%)** | — |

On the exploratory holdout, zero-typing `siglip2-so400m-patch16-512` lifts
top-1 by **+10.0 points** (**+16.2 points on cluttered backgrounds**, **17/17 at
1 ft**), while the equal 50/50 **`so400m-512 + giant-384`** voice-named + OCR
ensemble lifts top-1 to **50/60 (83.3%, +6.6 points over the 46/60 fusion
baseline)**. Single-model `siglip2-giant-opt-patch16-384` reaches **100%
Recall@5** and **44/48 (91.7%)** across the eight non-receipt objects. Ten of
the twelve historical test receipts were dim, and nine fell below Apple
Vision's readability threshold even after CLAHE+gamma enhancement (the single
readable dim receipt matched correctly).

### Why These Changes Worked

- **Localization fixes distant small objects:** Grounding DINO-tiny (`"object .
  item ."`) localized 60/60 dev objects with median frame area **4.58% at
  1 ft**, **0.61% at 3 ft**, and **0.31% at 6 ft**—explaining why blind center
  crops washed distant items out in clutter and why adding localized views
  jumped 1-shot accuracy by **+20.6 points** (`31.7% → 52.3%`).
- **Crop-first full-res OCR disambiguates text items:** Running Apple Vision
  OCR on the full-resolution localized crop (272 ms/image) boosted receipt text
  coverage to **5/6 per class** with **90.9% precision** (`thr ≥ 0.15`), versus
  44% on unlocalized frames.
- **Mean-centering removes the embedding cone:** Subtracting the gallery mean
  before kernel ridge stabilized low-penalty calibration and added consistent
  gains across both dev and exploratory test splits.
- **Disciplined evaluation:** Every model and weight (`λ = 0.01`,
  `w_voice = 8.0`, `w_ocr = 2.0`) was selected solely on the 60 dev photos; the
  historical 60-photo test split is labeled exploratory, and leave-one-class-out
  open-set results use unseen same-cohort lookalikes. Earlier baselines and
  negative ablations (unmasked SIFT, DINOv2 patch Chamfer, `Qwen2.5-VL-3B`
  1-ref verifier, `SmolVLM-500M` captions) are preserved in full.

[Complete retrieval study](retrieval/README.md) ·
[Upgraded dual-mode results](retrieval/evidence/upgrade.json) ·
[Round 2 ensemble & low-shot results](retrieval/evidence/round2.json) ·
[Ablations & negative results](retrieval/evidence/ablations.json) ·
[Development grid](retrieval/evidence/development.json) ·
[Holdout results](retrieval/evidence/holdout.json) ·
[Projection study](retrieval/evidence/secondary.json) ·
[Auto-caption study](retrieval/evidence/auto_caption.json) ·
[Scanner benchmark spec](benchmarks/BENCHMARK_SPEC.md)

## System

- **Mobile client**
  - Captures camera frames and microphone audio.
  - Plays local TTS, haptics, and the interface state sent by the backend.
  - Communicates through HTTP and Socket.IO.
- **Core service**
  - Flask API and backend-authoritative Socket.IO session state.
  - Grounding DINO, YOLOE, DINOv3, CLIP, Depth Pro, Whisper, and visual-language
    inference.
  - Deterministic command routing with bounded Ollama interpretation when
    wording needs disambiguation.
- **OCR service**
  - FastAPI boundary around PaddleOCR.
  - Runs separately because the Torch and Paddle dependency stacks conflicted
    during integration.
- **Persistence**
  - SQLite stores prototypes, OCR metadata, feedback, projection weights,
    settings, and last-seen sightings.

The backend owns inference, persistence, intent routing, session transitions,
and narration decisions. The [client protocol](docs/CLIENT_PROTOCOL.md)
documents the server-driven event stream and the exact mobile boundary.

## Engineering Highlights

- Instance retrieval that distinguishes a specific taught object from other
  members of the same category.
- Conditional OCR that adds text evidence when useful without paying its full
  cost on every crop.
- Multiple prototypes per label for different viewpoints.
- Reversible feedback learning through a residual projection head and
  hard-negative triplet training.
- State-aware Whisper prompts built from known labels, recent rooms, and the
  current interaction mode.
- Model lifecycle controls that trade GPU memory between mutually exclusive
  Teach and Scan workloads.
- Structured logging, bounded scan caches, reproducible benchmark artifacts,
  and persistent GPU-container deployment.

## Code Tour

- [Scan pipeline](src/visual_memory/pipelines/scan_mode/pipeline.py): proposals,
  embeddings, selective OCR, retrieval, decisions, depth, and narration
- [Teach pipeline](src/visual_memory/pipelines/remember_mode/pipeline.py):
  prompt-guided crops, quality checks, representations, and prototype storage
- [Combined representation](src/visual_memory/engine/embedding/embed_combined.py):
  normalized visual/text slots and confidence-weighted OCR contribution
- [Projection head](src/visual_memory/learning/projection_head.py) and
  [trainer](src/visual_memory/learning/trainer.py): residual metric adaptation
  and triplet learning
- [Voice session](src/visual_memory/api/voice_session.py) and
  [Socket.IO routes](src/visual_memory/api/routes/voice_ws.py): real-time
  interaction state
- [Full benchmark](src/visual_memory/benchmarks/full_benchmark.py): fixed splits,
  retrieval traces, operating points, failure analysis, and latency
- [Architecture](docs/ARCHITECTURE.md): runtime boundaries, model lifecycle,
  storage, and API flow

## Run Locally

Accept access to the gated DINOv3 and Grounding DINO checkpoints before setup.

```bash
python3 -m venv .venv-core
source .venv-core/bin/activate
pip install -e ".[core]"
hf auth login
python setup_weights.py
```

Create the isolated OCR environment:

```bash
python3 -m venv .venv-ocr
source .venv-ocr/bin/activate
pip install -e ".[ocr]"
python -m services.ocr.run
```

Then start the core service:

```bash
export OCR_SERVICE_URL=http://127.0.0.1:8001/ocr
python -m services.core.run
```

Model-backed execution requires a GPU and local checkpoints. Lightweight test
entrypoints are listed in [Testing](src/visual_memory/tests/scripts/TESTING.md),
with runtime details in [Deployment](docs/DEPLOYMENT.md).

## Current Constraints

- Fine-grained matching remains difficult at distance, under blur, and when
  discriminating text is unreadable.
- The current verifier stage is a placeholder. Local-feature verification,
  larger embeddings, or a learned reranker could improve precision, but the
  project was constrained by GPU memory and per-frame inference cost.
- Current performance requires a fresh full-stack benchmark run; historical
  results are retained only to explain the tuning process.
- Full execution depends on gated checkpoints and a GPU-capable environment.
- The repository has no source-code license, and its model stack includes
  component-specific terms tracked in [LICENSES.md](docs/LICENSES.md).

## Project History

This repository continues the backend after the TSA event. The frozen 2026
competition submission remains in the
[original team repository](https://github.com/tsa-softwaredev-26/TSA-soft-dev-backend-2026).

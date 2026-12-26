# Interactive demo note

`.audit/demo.html` is a **mechanics demonstration only**. It caches precomputed SigLIP2 component scores and recalculates ranks in the browser across six fixture items and two real wallet scenes. Its six item descriptions in `retrieval/demo.py` are **hand-authored**, not generated automatically from enrollment photos. Do not present it as an automatic zero-effort enrollment experience or as live scanner performance.

## UX correction and target experience

The acceptance criterion for a portfolio-quality, accessible personal-object retrieval system is minimal user effort at enrollment: a blind or low-vision user should not have to type descriptions or write per-object prompts. Voice naming can remain optional.

Any public replacement demo should:

- clearly distinguish image-only matching, automatic description generation (e.g. local VLM captioning), and hand-authored descriptions;
- let visitors compare image-only, text-only, and combined ranking with top-3 candidates, winning crop, raw uncalibrated scores, and exact rank changes, including a failure state;
- label precomputed features and cached component scores honestly;
- avoid sending visitor photos to an external server by default;
- keep the archive benchmark completely separate from public fixture demos.

## What the benchmark numbers mean

- **53/60** was development top-1 on the archive training partition (`retrieval/evidence/development.json`), selected using leave-one-photo-out across those same 60 queries with **hand-authored** descriptions from `retrieval/text.py`.
- **46/60** top-1 (58/60 top-3) was the frozen historical holdout fusion result (`retrieval/evidence/holdout.json`), also using **hand-authored** descriptions. Prompt-only got 48/60 including 12 first-place ties resolved alphabetically (identical receipt prompts).
- Closed-set ranking of ten known objects says nothing about detection, unknown-object abstention, live camera performance, or generalization to other users.
- See `retrieval/README.md` for the full study, including the secondary projection comparison and the local SmolVLM-500M automatic-captioning development experiment.

## Exact local paths (relative to this repository)

- `.audit/dev/baseline.json` — global DINOv2-S development rankings (stays local).
- `.audit/final/traces.json` — frozen historical holdout rankings for `global`, `local_cosine`, `prompt`, `ridge`, and `fusion` (stays local).
- `.audit/final/secondary-traces.json` — exploratory holdout rankings for the 12 encoder × method projection combinations (stays local).
- `.audit/vlm/run/captions.json` — local SmolVLM-500M generated captions with opaque IDs only (stays local).
- `.audit/demo.html` — local interactive mechanics demonstration built from `retrieval/demo.html` and `retrieval/demo.py` (stays local).
- `src/visual_memory/tests/demo_database/cropped_*.png` and `src/visual_memory/tests/input_images/wallet_{1,3}ft_table.jpg` — tracked fixtures; review image content and publication rights before public use.
- Keep all archive photos, embeddings, raw captions, traces, and fitted private gallery weights out of Git and off public sites.

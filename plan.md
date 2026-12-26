# Spaitra retrieval study

Base 41fa829, personal split. The local archive holds 120 real photos and the same manifest as this checkout. The May report has 60 rows. The scanner's find_top_k ranks individual prototypes while its decision groups labels. A result at k=10 over ten labels cannot establish useful ranking. The verifier currently passes candidates through. Recheck each claim against executable evidence.

1. Freeze the manifest and test ranking, leakage, failure reporting and comparison gates before trying models. Keep private material outside Git.
2. Rank ten known instances from full camera frames. Use leave-one-photo-out on the 60 train photos for selection. Exclude the query from all fits. Compare global DINOv2-S cosine with max per label against spatial features, stronger encoders, local matching and learned scores. Rank by development top-1 then reciprocal rank. Prefer a simpler tie. Measure end-to-end retrieval separately from cached ranking.
3. Freeze the selected recipe before scoring 60 historical test photos against the 60 train photos. Report paired changes, uncertainty, per-condition failures and compute. This tests neither novel objects nor live detection. Never pool these results with historical scanner scores. Use only public imagery for external demos.
4. Check the implementation, remove explanatory code comments, update docs and record machine-readable evidence. Keep all work local.

## Frozen selection before holdout

The 388-row development grid tied at 53/60 and MRR 0.93667 for weights 16 and 32. Choose the smaller 16. Use pinned SigLIP2, 15 crops, normalized mean of first ten for kernel ridge (penalty 0.001) and maximum over all fifteen for prompt cosine. Compare global DINOv2, the same shifted SigLIP2 nearest prototype, prompt only, ridge only and fusion. Use the full ten labels for every query. Score top-1, recall, reciprocal rank and paired differences. Do not adjust the model after this point.

## Secondary projection study

Requested after the first holdout read. Compare the same shifted views across DINOv2-S, ResNet-18 and SigLIP2. For each, evaluate raw cosine, the standard all-positive nearest-negative triplet, semi-hard mining and ridge on the historical holdout. Freeze both triplet runs at 20 steps, learning rate 0.001, margin 0.2 before this secondary evaluation. Keep the results exploratory. The original comparison remains unchanged.

## Dual-mode localization, OCR, and scaled SigLIP2 study

Frozen on the 60 dev photos before a single exploratory pass on the 60 historical test photos: 23-view hybrid crop bank (15 shifted center crops, 4 Grounding DINO-tiny class-agnostic `"object . item ."` crops, Apple Vision foreground-masked and unmasked crops, plus 0.65 and 1.0 context views), mean-centered kernel ridge (`penalty=0.01`), full-resolution Apple Vision OCR (`min_chars=20`, `w_ocr=2.0`), and optional voice-named category similarity (`w_txt=8.0`). Evaluated across `siglip2-so400m-patch14-384`, `siglip2-so400m-patch16-512`, and `siglip2-giant-opt-patch16-384`, with 1-shot/3-shot and 10-fold leave-one-class-out hard-negative open-set benchmarks.

# Spaitra retrieval study

Base 41fa829, personal split. The local archive holds 120 real photos and the same manifest as this checkout. The May report has 60 rows. The scanner's find_top_k ranks individual prototypes while its decision groups labels. A result at k=10 over ten labels cannot establish useful ranking. The verifier currently passes candidates through. Recheck each claim against executable evidence.

1. Freeze the manifest and test ranking, leakage, failure reporting and comparison gates before trying models. Keep private material outside Git.
2. Rank ten known instances from full camera frames. Use leave-one-photo-out on the 60 train photos for selection. Exclude the query from all fits. Compare global DINOv2-S cosine with max per label against spatial features, stronger encoders, local matching and learned scores. Rank by development top-1 then reciprocal rank. Prefer a simpler tie. Measure end-to-end retrieval separately from cached ranking.
3. Freeze the selected recipe before scoring 60 historical test photos against the 60 train photos. Report paired changes, uncertainty, per-condition failures and compute. This tests neither novel objects nor live detection. Never pool these results with historical scanner scores. Use only public imagery for external demos.
4. Check the implementation, remove explanatory code comments, update docs and record machine-readable evidence. Keep all work local.

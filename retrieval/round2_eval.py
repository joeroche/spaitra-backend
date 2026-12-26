import argparse
import json
from pathlib import Path

import numpy as np

from retrieval.methods import normalize
from retrieval.ocr import clean_ocr
from retrieval.openset import binary_auroc
from retrieval.protocol import Matrix, cohort
from retrieval.upgrade_eval import (
    fit_centered_ridge,
    ocr_class_matrix,
    score_centered_ridge,
    summarize_scores,
)


def pool_views(arr: np.ndarray, idxs: list[int]) -> Matrix:
    return np.asarray(
        normalize(normalize(arr[:, idxs].astype(np.float64)).mean(axis=1)),
        dtype=float,
    )


def ridge_loo(
    vecs: Matrix, labels: list[str], names: list[str], penalty: float = 0.01
) -> Matrix:
    n = len(labels)
    out = np.zeros((n, len(names)), dtype=float)
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        mu, wts = fit_centered_ridge(
            vecs[keep], [labels[j] for j in keep], names, penalty
        )
        out[i] = score_centered_ridge(vecs[i : i + 1], mu, wts)[0]
    return out


def voice_kshot(
    arr: np.ndarray,
    txt_emb: Matrix,
    labels: list[str],
    names: list[str],
    k_shot: int,
    penalty: float = 0.01,
    w_txt: float = 8.0,
    trials: int = 6,
) -> list[object]:
    vecs = pool_views(arr, list(range(arr.shape[1])))
    ts = (normalize(arr[:, :15].astype(np.float64)) @ txt_emb.T).max(axis=1)
    by_cls = {c: [i for i, lbl in enumerate(labels) if lbl == c] for c in names}
    ok = 0
    tot = 0
    for t in range(trials):
        tr = [by_cls[c][(t + s) % len(by_cls[c])] for c in names for s in range(k_shot)]
        tr_set = set(tr)
        qu = [i for i in range(len(labels)) if i not in tr_set]
        mu, wts = fit_centered_ridge(vecs[tr], [labels[j] for j in tr], names, penalty)
        sc = score_centered_ridge(vecs[qu], mu, wts) + w_txt * ts[qu]
        for r, q in enumerate(qu):
            if names[int(np.argmax(sc[r]))] == labels[q]:
                ok += 1
            tot += 1
    return [ok, tot, round(ok / tot, 4)]


def open_set_signal(
    arr: np.ndarray,
    txt_emb: Matrix,
    labels: list[str],
    names: list[str],
    mode: str,
    penalty: float = 0.01,
) -> dict[str, float]:
    vecs = pool_views(arr, list(range(arr.shape[1])))
    ts = (normalize(arr[:, :15].astype(np.float64)) @ txt_emb.T).max(axis=1)
    ks: list[float] = []
    ok_l: list[bool] = []
    us: list[float] = []
    for held in names:
        gcls = [c for c in names if c != held]
        gidx = [j for j, lbl in enumerate(labels) if lbl != held]
        for i in range(len(labels)):
            keep = [j for j in gidx if j != i]
            if mode == "text_top1":
                vals = [float(ts[i, names.index(c)]) for c in gcls]
            else:
                mu, wts = fit_centered_ridge(
                    vecs[keep], [labels[j] for j in keep], gcls, penalty
                )
                r = score_centered_ridge(vecs[i : i + 1], mu, wts)[0]
                xc = normalize(vecs[keep] - mu)
                qc = normalize(vecs[i : i + 1] - mu)
                c_sim = (qc @ xc.T)[0]
                cm = np.array(
                    [
                        max(
                            float(c_sim[k])
                            for k, j in enumerate(keep)
                            if labels[j] == c
                        )
                        for c in gcls
                    ]
                )
                vals = list(0.5 * r + 0.5 * cm)
            top = max(vals)
            pred = gcls[int(np.argmax(vals))]
            if labels[i] == held:
                us.append(top)
            else:
                ks.append(top)
                ok_l.append(pred == labels[i])
    auc = binary_auroc([1] * len(ks) + [0] * len(us), ks + us)
    frr05 = min(
        (
            1.0 - sum(s >= thr for s in ks) / len(ks)
            for thr in sorted(set(ks + us))
            if sum(s >= thr for s in us) / len(us) <= 0.05
        ),
        default=1.0,
    )
    return {
        "auroc": round(auc, 4),
        "frr_at_5_far": round(frr05, 4),
        "known_closed_acc": round(float(np.mean(ok_l)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    all_paths, all_labels = cohort(args.root, holdout=True)
    dev_p, dev_l = all_paths[:60], all_labels[:60]
    test_p, test_l = all_paths[60:], all_labels[60:]
    names = sorted(set(dev_l))
    dev_ocr = [
        clean_ocr(r["ocr"], 0.35)
        for r in json.loads(Path(".audit/vision/dev_gdino_ocr.json").read_text())
    ]
    test_ocr = [
        clean_ocr(r["ocr"], 0.35)
        for r in json.loads(Path(".audit/vision/test_gdino_ocr.json").read_text())
    ]
    ocr_d = ocr_class_matrix(dev_ocr, dev_l, dev_ocr, names, exclude_self=True)
    ocr_t = ocr_class_matrix(dev_ocr, dev_l, test_ocr, names, exclude_self=False)
    da_384 = np.load(".audit/ilab_dev/siglip2_so400m.npy")
    da_512 = np.load(".audit/ilab_dev/siglip2_so400m_512.npy")
    ta_512 = np.load(".audit/ilab_test/siglip2_so400m_512.npy")
    tx_384 = np.asarray(
        normalize(
            np.load(".audit/ilab_dev/siglip2_so400m_text.npy").astype(np.float64)
        ),
        dtype=float,
    )
    tx_512 = np.asarray(
        normalize(
            np.load(".audit/ilab_dev/siglip2_so400m_512_text.npy").astype(np.float64)
        ),
        dtype=float,
    )
    da_g = np.load(".audit/ilab_dev/siglip2_giant_384.npy")
    ta_g = np.load(".audit/ilab_test/siglip2_giant_384.npy")
    tx_g = np.asarray(
        normalize(
            np.load(".audit/ilab_dev/siglip2_giant_384_text.npy").astype(np.float64)
        ),
        dtype=float,
    )
    bd512 = pool_views(da_512, list(range(15)))
    gd512 = pool_views(da_512, [15, 16, 17, 18])
    bt512 = pool_views(ta_512, list(range(15)))
    gt512 = pool_views(ta_512, [15, 16, 17, 18])
    mub, wb = fit_centered_ridge(bd512, dev_l, names, 0.01)
    mug, wg = fit_centered_ridge(gd512, dev_l, names, 0.01)
    sp512_d = 0.6 * ridge_loo(bd512, dev_l, names) + 0.4 * ridge_loo(
        gd512, dev_l, names
    )
    sp512_t = 0.6 * score_centered_ridge(bt512, mub, wb) + 0.4 * score_centered_ridge(
        gt512, mug, wg
    )
    v512_d = pool_views(da_512, list(range(23)))
    v512_t = pool_views(ta_512, list(range(23)))
    vg_d = pool_views(da_g, list(range(23)))
    vg_t = pool_views(ta_g, list(range(23)))
    mu5, w5 = fit_centered_ridge(v512_d, dev_l, names, 0.01)
    mug2, wg2 = fit_centered_ridge(vg_d, dev_l, names, 0.01)
    ens_vis_d = 0.5 * ridge_loo(v512_d, dev_l, names) + 0.5 * ridge_loo(
        vg_d, dev_l, names
    )
    ens_vis_t = 0.5 * score_centered_ridge(
        v512_t, mu5, w5
    ) + 0.5 * score_centered_ridge(vg_t, mug2, wg2)
    t512_d = (normalize(da_512[:, :15].astype(np.float64)) @ tx_512.T).max(axis=1)
    t512_t = (normalize(ta_512[:, :15].astype(np.float64)) @ tx_512.T).max(axis=1)
    tg_d = (normalize(da_g[:, :15].astype(np.float64)) @ tx_g.T).max(axis=1)
    tg_t = (normalize(ta_g[:, :15].astype(np.float64)) @ tx_g.T).max(axis=1)
    payload = {
        "protocol": "round2_dev_and_frozen_exploratory_test",
        "split_view_so512_zero_typing": {
            "weights": {"blind15": 0.6, "gdino4": 0.4, "penalty": 0.01},
            "dev_loo": summarize_scores(sp512_d, dev_l, dev_p, names),
            "exploratory_test": summarize_scores(sp512_t, test_l, test_p, names),
        },
        "equal_ensemble_so512_giant_voice_ocr": {
            "weights": {"so512": 0.5, "giant": 0.5, "w_txt": 8.0, "w_ocr": 2.0},
            "dev_loo": summarize_scores(
                ens_vis_d + 4.0 * (t512_d + tg_d) + 2.0 * ocr_d, dev_l, dev_p, names
            ),
            "exploratory_test": summarize_scores(
                ens_vis_t + 4.0 * (t512_t + tg_t) + 2.0 * ocr_t, test_l, test_p, names
            ),
        },
        "voice_named_low_shot_dev": {
            "so384": {
                "shot1": voice_kshot(da_384, tx_384, dev_l, names, 1),
                "shot3": voice_kshot(da_384, tx_384, dev_l, names, 3),
            },
            "so512": {
                "shot1": voice_kshot(da_512, tx_512, dev_l, names, 1),
                "shot3": voice_kshot(da_512, tx_512, dev_l, names, 3),
            },
            "giant": {
                "shot1": voice_kshot(da_g, tx_g, dev_l, names, 1),
                "shot3": voice_kshot(da_g, tx_g, dev_l, names, 3),
            },
        },
        "openset_additional_signals_dev": {
            "so384_cos_plus_ridge": open_set_signal(
                da_384, tx_384, dev_l, names, "cos+ridge"
            ),
            "so512_cos_plus_ridge": open_set_signal(
                da_512, tx_512, dev_l, names, "cos+ridge"
            ),
            "giant_text_top1": open_set_signal(da_g, tx_g, dev_l, names, "text_top1"),
        },
        "round2_ablations": {
            "masked_gdino_sift_ransac_dev": {"loo": [13, 60], "r3": [26, 60]},
            "clahe_ocr_receipt_nonzero": {
                "dev_raw": [8, 12],
                "dev_clahe": [8, 12],
                "test_raw": [1, 12],
                "test_clahe": [1, 12],
            },
            "so512_3shot_penalty_005_dev": [141, 180],
        },
    }
    args.out.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

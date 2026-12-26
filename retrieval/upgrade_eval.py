import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from retrieval.methods import normalize
from retrieval.ocr import OcrIndex, clean_ocr
from retrieval.openset import binary_auroc
from retrieval.protocol import Matrix, cohort
from retrieval.sweep import evaluate_kshot


def pool_bank(arr: np.ndarray) -> Matrix:
    return np.asarray(
        normalize(normalize(arr.astype(np.float64)).mean(axis=1)), dtype=float
    )


def fit_centered_ridge(
    x_tr: Matrix, labels_tr: list[str], names: list[str], penalty: float
) -> tuple[Matrix, Matrix]:
    mu = x_tr.mean(axis=0, keepdims=True)
    xc = normalize(x_tr - mu)
    targets = np.eye(len(names))[[names.index(lbl) for lbl in labels_tr]]
    dual = np.linalg.solve(xc @ xc.T + penalty * np.eye(len(labels_tr)), targets)
    return mu, xc.T @ dual


def score_centered_ridge(x_q: Matrix, mu: Matrix, weights: Matrix) -> Matrix:
    return normalize(x_q - mu) @ weights


def ocr_class_matrix(
    gal_texts: list[str],
    gal_labels: list[str],
    qry_texts: list[str],
    names: list[str],
    min_chars: int = 20,
    exclude_self: bool = False,
) -> Matrix:
    idx = OcrIndex.fit(gal_texts)
    sim = idx.similarity(qry_texts)
    out = np.zeros((len(qry_texts), len(names)), dtype=float)
    for i, qt in enumerate(qry_texts):
        if len(qt) < min_chars:
            continue
        for ci, name in enumerate(names):
            vals = [
                float(sim[i, j])
                for j, lbl in enumerate(gal_labels)
                if lbl == name and (not exclude_self or j != i)
            ]
            out[i, ci] = max(vals) if vals else 0.0
    return out


def summarize_scores(
    scores: Matrix, labels: list[str], paths: list[Path], names: list[str]
) -> dict[str, object]:
    n = len(labels)
    ranks = []
    cond_ok: Counter[str] = Counter()
    cond_tot: Counter[str] = Counter()
    cls_ok: Counter[str] = Counter()
    cls_tot: Counter[str] = Counter()
    for i in range(n):
        order = np.argsort(-scores[i], kind="stable")
        ranked = [names[int(k)] for k in order]
        rk = ranked.index(labels[i]) + 1
        ranks.append(rk)
        parts = paths[i].stem.split("_")
        for key in (parts[-3], parts[-2], parts[-1]):
            cond_tot[key] += 1
            if rk == 1:
                cond_ok[key] += 1
        cls_tot[labels[i]] += 1
        if rk == 1:
            cls_ok[labels[i]] += 1
    top1 = sum(r == 1 for r in ranks)
    receipts_ok = cls_ok["receipt_eye_doctor"] + cls_ok["receipt_salon"]
    receipts_tot = cls_tot["receipt_eye_doctor"] + cls_tot["receipt_salon"]
    return {
        "n": n,
        "correct": top1,
        "r1": top1 / n,
        "r3": sum(r <= 3 for r in ranks) / n,
        "r5": sum(r <= 5 for r in ranks) / n,
        "mrr": float(np.mean(1.0 / np.array(ranks))),
        "fp": n - top1,
        "receipts": [receipts_ok, receipts_tot],
        "conditions": {k: [cond_ok[k], cond_tot[k]] for k in sorted(cond_tot)},
        "classes": {k: [cls_ok[k], cls_tot[k]] for k in sorted(cls_tot)},
        "ranks": ranks,
    }


def loco_openset(
    vecs: Matrix,
    raw: np.ndarray,
    texts: list[str],
    labels: list[str],
    names: list[str],
    txt_emb: Matrix | None,
    w_txt: float,
    w_ocr: float,
    penalty: float = 0.01,
) -> dict[str, object]:
    known_s: list[float] = []
    known_ok: list[bool] = []
    unk_s: list[float] = []
    txt_scores = (
        (normalize(raw[:, : min(15, raw.shape[1])].astype(np.float64)) @ txt_emb.T).max(
            axis=1
        )
        if txt_emb is not None and w_txt > 0
        else None
    )
    for held in names:
        gcls = [c for c in names if c != held]
        gidx = [j for j, lbl in enumerate(labels) if lbl != held]
        for i in range(len(labels)):
            keep = [j for j in gidx if j != i]
            mu, wts = fit_centered_ridge(
                vecs[keep], [labels[j] for j in keep], gcls, penalty
            )
            sc = score_centered_ridge(vecs[i : i + 1], mu, wts)[0]
            if txt_scores is not None:
                sc = sc + w_txt * np.array(
                    [txt_scores[i, names.index(c)] for c in gcls]
                )
            if w_ocr > 0:
                sc = (
                    sc
                    + w_ocr
                    * ocr_class_matrix(
                        [texts[j] for j in keep],
                        [labels[j] for j in keep],
                        [texts[i]],
                        gcls,
                    )[0]
                )
            order = np.argsort(-sc, kind="stable")
            top = float(sc[order[0]])
            if labels[i] == held:
                unk_s.append(top)
            else:
                known_s.append(top)
                known_ok.append(gcls[int(order[0])] == labels[i])
    auc = binary_auroc([1] * len(known_s) + [0] * len(unk_s), known_s + unk_s)
    best_f1 = 0.0
    best: dict[str, float] = {}
    frr_at_05 = 1.0
    for thr in sorted(set(known_s + unk_s)):
        tp = sum(s >= thr and c for s, c in zip(known_s, known_ok, strict=True))
        ak = sum(s >= thr for s in known_s)
        fp = sum(s >= thr for s in unk_s)
        rec = tp / len(known_s)
        prec = tp / max(ak + fp, 1)
        far = fp / len(unk_s)
        frr = 1.0 - ak / len(known_s)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        if f1 > best_f1:
            best_f1 = f1
            best = {
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "far": round(far, 4),
                "frr": round(frr, 4),
            }
        if far <= 0.05:
            frr_at_05 = min(frr_at_05, frr)
    return {
        "auroc": round(auc, 4),
        "best_f1": best,
        "frr_at_5_far": round(frr_at_05, 4),
        "known_closed_acc": round(float(np.mean(known_ok)), 4),
    }


def eval_dev_model(
    arr: np.ndarray,
    txt_emb: Matrix,
    texts: list[str],
    labels: list[str],
    paths: list[Path],
    names: list[str],
    penalty: float = 0.01,
    w_txt: float = 8.0,
    w_ocr: float = 2.0,
) -> dict[str, object]:
    vecs = pool_bank(arr)
    n = len(labels)
    vis_sc = np.zeros((n, len(names)), dtype=float)
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        mu, wts = fit_centered_ridge(
            vecs[keep], [labels[j] for j in keep], names, penalty
        )
        vis_sc[i] = score_centered_ridge(vecs[i : i + 1], mu, wts)[0]
    ocr_sc = ocr_class_matrix(texts, labels, texts, names, exclude_self=True)
    txt_sc = (
        normalize(arr[:, : min(15, arr.shape[1])].astype(np.float64)) @ txt_emb.T
    ).max(axis=1)
    k3, t3 = evaluate_kshot(vecs, labels, 3, penalty, "ridge")
    k1, t1 = evaluate_kshot(vecs, labels, 1, penalty, "ridge")
    return {
        "zero_typing": summarize_scores(vis_sc, labels, paths, names),
        "zero_typing_ocr": summarize_scores(
            vis_sc + w_ocr * ocr_sc, labels, paths, names
        ),
        "voice_named": summarize_scores(vis_sc + w_txt * txt_sc, labels, paths, names),
        "voice_named_ocr": summarize_scores(
            vis_sc + w_txt * txt_sc + w_ocr * ocr_sc, labels, paths, names
        ),
        "shot3": [k3, t3, round(k3 / t3, 4)],
        "shot1": [k1, t1, round(k1 / t1, 4)],
        "openset_zero_typing": loco_openset(
            vecs, arr, texts, labels, names, None, 0.0, 0.0, penalty
        ),
        "openset_voice_ocr": loco_openset(
            vecs, arr, texts, labels, names, txt_emb, w_txt, w_ocr, penalty
        ),
    }


def eval_exploratory_test(
    dev_arr: np.ndarray,
    test_arr: np.ndarray,
    txt_emb: Matrix,
    dev_texts: list[str],
    test_texts: list[str],
    dev_labels: list[str],
    test_labels: list[str],
    test_paths: list[Path],
    names: list[str],
    penalty: float = 0.01,
    w_txt: float = 8.0,
    w_ocr: float = 2.0,
) -> dict[str, object]:
    x_tr = pool_bank(dev_arr)
    x_te = pool_bank(test_arr)
    mu, wts = fit_centered_ridge(x_tr, dev_labels, names, penalty)
    vis_sc = score_centered_ridge(x_te, mu, wts)
    ocr_sc = ocr_class_matrix(dev_texts, dev_labels, test_texts, names)
    txt_sc = (
        normalize(test_arr[:, : min(15, test_arr.shape[1])].astype(np.float64))
        @ txt_emb.T
    ).max(axis=1)
    return {
        "zero_typing": summarize_scores(vis_sc, test_labels, test_paths, names),
        "zero_typing_ocr": summarize_scores(
            vis_sc + w_ocr * ocr_sc, test_labels, test_paths, names
        ),
        "text_only": summarize_scores(txt_sc, test_labels, test_paths, names),
        "voice_named": summarize_scores(
            vis_sc + w_txt * txt_sc, test_labels, test_paths, names
        ),
        "voice_named_ocr": summarize_scores(
            vis_sc + w_txt * txt_sc + w_ocr * ocr_sc, test_labels, test_paths, names
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    all_paths, all_labels = cohort(args.root, holdout=True)
    dev_paths, dev_labels = all_paths[:60], all_labels[:60]
    test_paths, test_labels = all_paths[60:], all_labels[60:]
    names = sorted(set(dev_labels))
    dev_ocr_rows = json.loads(Path(".audit/vision/dev_gdino_ocr.json").read_text())
    test_ocr_rows = json.loads(Path(".audit/vision/test_gdino_ocr.json").read_text())
    dev_texts = [clean_ocr(r["ocr"], min_conf=0.35) for r in dev_ocr_rows]
    test_texts = [clean_ocr(r["ocr"], min_conf=0.35) for r in test_ocr_rows]
    specs = [
        ("siglip2_so400m_384", "siglip2_so400m", "google/siglip2-so400m-patch14-384"),
        (
            "siglip2_so400m_512",
            "siglip2_so400m_512",
            "google/siglip2-so400m-patch16-512",
        ),
        (
            "siglip2_giant_384",
            "siglip2_giant_384",
            "google/siglip2-giant-opt-patch16-384",
        ),
    ]
    report: dict[str, object] = {
        "protocol": "dev_selection_then_single_frozen_exploratory_test",
        "models": {},
        "exploratory_test": {},
        "frozen_params": {
            "penalty": 0.01,
            "w_txt": 8.0,
            "w_ocr": 2.0,
            "min_ocr_chars": 20,
        },
    }
    models_out: dict[str, object] = {}
    exp_out: dict[str, object] = {}
    for label_name, stem, model_id in specs:
        dev_arr = np.load(f".audit/ilab_dev/{stem}.npy")
        test_arr = np.load(f".audit/ilab_test/{stem}.npy")
        txt_emb = np.asarray(
            normalize(np.load(f".audit/ilab_dev/{stem}_text.npy").astype(np.float64)),
            dtype=float,
        )
        meta = json.loads(Path(f".audit/ilab_dev/{stem}.json").read_text())
        dev_res = eval_dev_model(
            dev_arr, txt_emb, dev_texts, dev_labels, dev_paths, names
        )
        dev_res["model_id"] = model_id
        dev_res["ilab_a4500_ms_p50_p95"] = [meta["ms_p50"], meta["ms_p95"]]
        models_out[label_name] = dev_res
        exp_out[label_name] = eval_exploratory_test(
            dev_arr,
            test_arr,
            txt_emb,
            dev_texts,
            test_texts,
            dev_labels,
            test_labels,
            test_paths,
            names,
        )
    report["models"] = models_out
    report["exploratory_test"] = exp_out
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
import sys
import math
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v3.ann_pipeline_v3 import exact_topk, faiss_hnsw_topk
from spatial_join_v3.calibrator_v3 import apply_calibrator_v3, train_calibrator_v3
from spatial_join_v3.routing_v3 import (
    ACIController, FiveSplitProtocol, cluster_risk_bounds, route_probabilities,
    select_ltt_thresholds, validate_five_split_protocol,
)

SEEDS = [11, 29, 47, 83, 101]
DATASETS = {
    "dblp_acm": ("dblp_acm_entity_disjoint", "text_7a78ff903ad88670.npy", "text_25f9b95d4e2c16de.npy"),
    "paws": ("paws_join", "text_f03cb5d390814d59.npy", "text_5c329bf4a0d2beae.npy"),
    "pet": ("pet_join", "image_75f098aba1adccd4.npy", "image_be05f62ef5db3849.npy"),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def ids_and_rows(ds_path: Path):
    left_rows, right_rows = read_csv(ds_path / "left.csv"), read_csv(ds_path / "right.csv")
    return [r["id"] for r in left_rows], [r["id"] for r in right_rows], left_rows, right_rows


def pair_ids(rows: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {(r["left_id"], r["right_id"]) for r in rows if int(r["label"]) == 1}


def split_train_cal(rows, members, seed: int):
    """Random entity-disjoint halves of train_cal, discarding cross-half pairs."""
    rng = np.random.default_rng(seed)
    left = sorted(members["left_ids"])
    right = sorted(members["right_ids"])
    es_l = set(x for x in left if rng.random() < 0.5)
    es_r = set(x for x in right if rng.random() < 0.5)
    # Avoid an empty side while retaining strict disjointness.
    if not es_l: es_l.add(left[0])
    if len(es_l) == len(left): es_l.remove(left[-1])
    if not es_r: es_r.add(right[0])
    if len(es_r) == len(right): es_r.remove(right[-1])
    pl_l, pl_r = set(left) - es_l, set(right) - es_r
    es_rows = [r for r in rows if r["left_id"] in es_l and r["right_id"] in es_r]
    pl_rows = [r for r in rows if r["left_id"] in pl_l and r["right_id"] in pl_r]
    return (es_l, es_r, es_rows), (pl_l, pl_r, pl_rows)


def topk_pairs(left: np.ndarray, right: np.ndarray, k: int) -> tuple[set[tuple[int, int]], dict[tuple[int, int], float]]:
    sims = left @ right.T
    out, scores = set(), {}
    k = min(k, right.shape[0])
    for i, row in enumerate(sims):
        ids = np.argpartition(-row, k - 1)[:k]
        ids = ids[np.argsort(-row[ids], kind="stable")]
        for j in ids:
            pair = (i, int(j)); out.add(pair); scores[pair] = float(row[j])
    return out, scores


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> dict:
    x, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if len(x) == 0 or len(np.unique(y)) < 2:
        raise ValueError("train_platt candidate set must contain both classes")
    def objective(theta):
        logits = theta[0] * x + theta[1]
        return float(np.mean(np.logaddexp(0.0, logits) - y * logits) + 1e-6 * theta[0] ** 2)
    opt = minimize(objective, np.asarray([1.0, 0.0]), method="BFGS")
    return {"slope": float(opt.x[0]), "intercept": float(opt.x[1]), "success": bool(opt.success),
            "fit_rows": int(len(x)), "positive_rows": int(y.sum()), "negative_rows": int(len(y) - y.sum()),
            "sampling_note": "all known train_platt positives plus top-20 candidates per train_platt left entity; unlabeled retrieval candidates treated as nonmatches"}


def calibrated_prob(scores: np.ndarray, platt: dict) -> np.ndarray:
    return expit(platt["slope"] * np.asarray(scores) + platt["intercept"])


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    if not len(probs): return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = 0.0
    for b in range(bins):
        m = (probs >= edges[b]) & (probs < edges[b + 1] if b < bins - 1 else probs <= edges[b + 1])
        if m.any(): out += float(m.mean()) * abs(float(probs[m].mean()) - float(labels[m].mean()))
    return out


def route_metrics(probs, labels, left_ids, thresholds, delta=0.05):
    dec = route_probabilities(probs, thresholds["tau_l"], thresholds["tau_h"])
    accept, reject = dec == "accept", dec == "reject"
    npos, nneg = int(labels.sum()), int(len(labels) - labels.sum())
    fp = int(((1 - labels) * accept).sum())
    fn = int((labels * reject).sum())
    cluster = cluster_risk_bounds(probs, labels, left_ids, thresholds["tau_l"], thresholds["tau_h"], delta)
    pred_local = np.zeros(len(labels), dtype=np.int8)
    pred_local[accept] = 1
    pred_local[(dec == "review") & (probs >= 0.5)] = 1
    tp = int(((pred_local == 1) & (labels == 1)).sum())
    lfp = int(((pred_local == 1) & (labels == 0)).sum())
    lfn = int(((pred_local == 0) & (labels == 1)).sum())
    precision, recall = tp / max(1, tp + lfp), tp / max(1, tp + lfn)
    f1_local = 2 * precision * recall / max(1e-12, precision + recall)
    oracle_pred = pred_local.copy()
    oracle_pred[dec == "review"] = labels[dec == "review"]
    otp = int(((oracle_pred == 1) & (labels == 1)).sum())
    ofp = int(((oracle_pred == 1) & (labels == 0)).sum())
    ofn = int(((oracle_pred == 0) & (labels == 1)).sum())
    op, ore = otp / max(1, otp + ofp), otp / max(1, otp + ofn)
    return {
        "tau_l": thresholds["tau_l"], "tau_h": thresholds["tau_h"],
        "accept_count": int(accept.sum()), "reject_count": int(reject.sum()),
        "review_rate": float(np.mean(dec == "review")),
        "accept_fdr": fp / max(1, int(accept.sum())),
        "reject_fnr": fn / max(1, npos),
        "test_fpr_diagnostic": fp / max(1, nneg),
        "test_fdr": fp / max(1, int(accept.sum())),
        "test_fnr": fn / max(1, npos),
        "entity_cluster": cluster,
        "end_to_end_local_proxy_f1": f1_local,
        "end_to_end_oracle_review_upper_bound_f1": 2 * op * ore / max(1e-12, op + ore),
        "is_oracle_review_bound": True,
    }


def paired_test(a, b):
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = x - y
    if len(d) < 2: return {"p_value": None, "ci95": [None, None]}
    if np.allclose(d, d[0]):
        return {"p_value": 1.0 if np.isclose(d[0], 0) else 0.0, "ci95": [float(d[0]), float(d[0])],
                "mean_difference": float(d[0]), "n_pairs": int(len(d)), "test": "degenerate paired differences"}
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    margin = float(student_t.ppf(.975, len(d) - 1) * se)
    return {"p_value": float(ttest_rel(x, y).pvalue), "ci95": [float(d.mean() - margin), float(d.mean() + margin)],
            "mean_difference": float(d.mean()), "n_pairs": int(len(d)), "test": "paired two-sided t-test"}


def one_dataset(ds_name: str, seed: int):
    dirname, lfile, rfile = DATASETS[ds_name]
    path = ROOT / "data" / dirname
    left_ids, right_ids, _, _ = ids_and_rows(path)
    lmap, rmap = {x: i for i, x in enumerate(left_ids)}, {x: i for i, x in enumerate(right_ids)}
    raw_l = np.load(ROOT / "data" / "cache_emb" / lfile).astype(np.float32)
    raw_r = np.load(ROOT / "data" / "cache_emb" / rfile).astype(np.float32)
    members = json.loads((path / "split_members.json").read_text(encoding="utf-8"))
    rows = {name: read_csv(path / f"{name}.csv") for name in ("train_fit", "train_cal", "val_select", "test_blind")}
    es_split, pl_split = split_train_cal(rows["train_cal"], members["train_cal"], seed=311)
    es_l, es_r, es_rows = es_split; pl_l, pl_r, pl_rows = pl_split
    objsets = {
        "train_fit": (set(members["train_fit"]["left_ids"]), set(members["train_fit"]["right_ids"])),
        "train_es": (es_l, es_r), "train_platt": (pl_l, pl_r),
        "val_route": (set(members["val_select"]["left_ids"]), set(members["val_select"]["right_ids"])),
        "test_blind": (set(members["test_blind"]["left_ids"]), set(members["test_blind"]["right_ids"])),
    }
    pairs = {name: {(r["left_id"], r["right_id"]) for r in (es_rows if name == "train_es" else pl_rows if name == "train_platt" else rows["train_fit"] if name == "train_fit" else rows["val_select"] if name == "val_route" else rows["test_blind"])}
             for name in objsets}
    validate_five_split_protocol(FiveSplitProtocol(objsets, pairs))
    fit_l_ids, fit_r_ids = sorted(objsets["train_fit"][0]), sorted(objsets["train_fit"][1])
    fit_l, fit_r = [lmap[x] for x in fit_l_ids], [rmap[x] for x in fit_r_ids]
    fl, fr = {x: i for i, x in enumerate(fit_l_ids)}, {x: i for i, x in enumerate(fit_r_ids)}
    fit_pos = {(fl[r["left_id"]], fr[r["right_id"]]) for r in rows["train_fit"] if int(r["label"]) == 1}
    es_lids, es_rids = sorted(es_l), sorted(es_r)
    el, er = [lmap[x] for x in es_lids], [rmap[x] for x in es_rids]
    eml, emr = {x: i for i, x in enumerate(es_lids)}, {x: i for i, x in enumerate(es_rids)}
    es_pos = {(eml[r["left_id"]], emr[r["right_id"]]) for r in es_rows if int(r["label"]) == 1}
    if not fit_pos or not es_pos or not any(int(r["label"]) == 1 for r in pl_rows):
        raise ValueError(f"split produced an empty positive partition for {ds_name} seed {seed}")

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model, audit = train_calibrator_v3(
        raw_l[fit_l], raw_r[fit_r], fit_pos,
        monitor_left=raw_l[el], monitor_right=raw_r[er], monitor_positive_pairs=es_pos,
        use_pn_debiased=True, lambda_reg=0.5, top_m_neg=24, epochs=30, patience=5,
        batch_size=128, seed=seed, device=device,
    )
    # Apply the single fitted model separately to each disjoint partition.
    z_l_all = apply_calibrator_v3(model, raw_l)
    z_r_all = apply_calibrator_v3(model, raw_r)

    pl_lids, pl_rids = sorted(pl_l), sorted(pl_r)
    pli, pri = [lmap[x] for x in pl_lids], [rmap[x] for x in pl_rids]
    pl_truth = {(lmap[r["left_id"]], rmap[r["right_id"]]) for r in pl_rows if int(r["label"]) == 1}
    pl_known = {(lmap[r["left_id"]], rmap[r["right_id"]]) for r in pl_rows}
    pl_cands_local, _ = topk_pairs(z_l_all[pli], z_r_all[pri], 20)
    pl_cands = {(pli[i], pri[j]) for i, j in pl_cands_local} | pl_known | pl_truth
    pl_scores = np.asarray([float(z_l_all[i] @ z_r_all[j]) for i, j in sorted(pl_cands)])
    pl_labels = np.asarray([int((i, j) in pl_truth) for i, j in sorted(pl_cands)], dtype=np.int8)
    platt = fit_platt(pl_scores, pl_labels)

    def candidate_split(split_name: str, k: int = 10):
        l_ids = sorted(objsets["val_route" if split_name == "val_select" else "test_blind"][0])
        r_ids = sorted(objsets["val_route" if split_name == "val_select" else "test_blind"][1])
        li, ri = [lmap[x] for x in l_ids], [rmap[x] for x in r_ids]
        cands, score_map = topk_pairs(z_l_all[li], z_r_all[ri], k)
        truth = {(l_ids.index(r["left_id"]), r_ids.index(r["right_id"])) for r in rows[split_name] if int(r["label"]) == 1}
        ordered = sorted(cands)
        scores = np.asarray([score_map[x] for x in ordered])
        labels = np.asarray([int(x in truth) for x in ordered], dtype=np.int8)
        probs = calibrated_prob(scores, platt)
        return l_ids, r_ids, li, ri, cands, ordered, scores, labels, probs, truth

    val = candidate_split("val_select")
    test = candidate_split("test_blind")
    val_probs, val_y = val[8], val[7]
    thresholds = {str(alpha): select_ltt_thresholds(val_probs, val_y, alpha_acc=alpha, alpha_rej=alpha, delta=.05)
                  for alpha in (.05, .10, .15, .20)}
    test_probs, test_y = test[8], test[7]
    per_alpha = {}
    for alpha, th in thresholds.items():
        per_alpha[alpha] = route_metrics(test_probs, test_y, np.asarray([test[0][i] for i, _ in test[5]], dtype=object), th)
    raw_test_l, raw_test_r = raw_l[test[2]], raw_r[test[3]]
    raw_top, _ = topk_pairs(raw_test_l, raw_test_r, 10)
    truth = test[9]
    cal_recall = len(test[4] & truth) / max(1, len(truth))
    raw_recall = len(raw_top & truth) / max(1, len(truth))
    selected = per_alpha["0.05"]
    review_mask = route_probabilities(test_probs, thresholds["0.05"]["tau_l"], thresholds["0.05"]["tau_h"]) == "review"
    selected["review_candidate_pairs"] = [
        {"left_id": test[0][test[5][i][0]], "right_id": test[1][test[5][i][1]],
         "probability": float(test_probs[i]), "label_for_offline_metrics_only": int(test_y[i])}
        for i in np.flatnonzero(review_mask)
    ]
    selected["all_candidate_pairs_for_b0"] = [
        {"left_id": test[0][i], "right_id": test[1][j], "probability": float(test_probs[k]),
         "label_for_offline_metrics_only": int(test_y[k])}
        for k, (i, j) in enumerate(test[5])
    ]
    selected.update({"candidate_recall_raw": raw_recall, "candidate_recall_cal": cal_recall,
                     "ece": ece(test_probs, test_y), "platt": platt,
                     "candidate_count_test": int(len(test_y)), "test_positive_count": int(len(truth))})
    # Stream order: regular candidates first, then the highest-probability negative quarter.
    hard = np.flatnonzero(test_y == 0)
    hard = hard[np.argsort(-test_probs[hard], kind="stable")[:max(1, len(hard) // 4)]] if len(hard) else hard
    hard_set = set(map(int, hard))
    regular = np.asarray([i for i in range(len(test_y)) if i not in hard_set], dtype=int)
    rng = np.random.default_rng(seed + 123)
    rng.shuffle(regular); rng.shuffle(hard)
    half = len(test_y) // 2
    first = regular[:half]
    order = np.concatenate([first, regular[half:], hard])
    static_th = thresholds["0.05"]
    controller = ACIController(target_error=.05, gamma=.02, audit_rate=1.0)
    batch = max(32, len(order) // 8)
    batches = [(s, min(s + batch, half)) for s in range(0, half, batch)]
    batches += [(s, min(s + batch, len(order))) for s in range(half, len(order), batch)]
    static_all, aci_all = [], []
    flow = []
    for start, stop in batches:
        ix = order[start:stop]
        st = route_probabilities(test_probs[ix], static_th["tau_l"], static_th["tau_h"])
        ath = select_ltt_thresholds(val_probs, val_y, alpha_acc=controller.alpha_t, alpha_rej=controller.alpha_t, delta=.05)
        at = route_probabilities(test_probs[ix], ath["tau_l"], ath["tau_h"])
        static_all.extend(st.tolist()); aci_all.extend(at.tolist())
        auto = at != "review"
        if auto.any():
            auto_errors = np.asarray([not ((at[j] == "accept" and test_y[ix[j]] == 1) or (at[j] == "reject" and test_y[ix[j]] == 0)) for j in range(len(ix)) if auto[j]], dtype=np.int8)
            controller.update_auto_decision_feedback(auto_errors)
        sdec = np.asarray(static_all, dtype=object)
        adec = np.asarray(aci_all, dtype=object)
        seen_n = len(static_all)
        flow.append({"batch_start": int(start), "batch_end": int(start + len(ix)), "drift_segment": "same_distribution" if start < half else "hard_negative_shift",
                     "static_cumulative_auto_violation_rate": float(np.mean(test_y[order[:seen_n]][sdec != "review"] != (sdec[sdec != "review"] == "accept"))) if np.any(sdec != "review") else None,
                     "aci_cumulative_auto_violation_rate": float(np.mean(test_y[order[:seen_n]][adec != "review"] != (adec[adec != "review"] == "accept"))) if np.any(adec != "review") else None,
                     "static_cumulative_review_rate": float(np.mean(sdec == "review")),
                     "aci_cumulative_review_rate": float(np.mean(adec == "review")),
                     "alpha_t_after_feedback": float(controller.alpha_t)})
    stream_summary = {"audit_rate": 1.0, "audit_source": "offline full labels restricted to auto-accept/auto-reject rows",
                      "hard_negative_fraction_of_negatives": 0.25,
                      "static_final_review_rate": float(np.mean(np.asarray(static_all) == "review")),
                      "aci_final_review_rate": float(np.mean(np.asarray(aci_all) == "review")),
                      "static_final_auto_violation_rate": float(np.mean(test_y[order][np.asarray(static_all) != "review"] != (np.asarray(static_all)[np.asarray(static_all) != "review"] == "accept"))) if np.any(np.asarray(static_all) != "review") else None,
                      "aci_final_auto_violation_rate": float(np.mean(test_y[order][np.asarray(aci_all) != "review"] != (np.asarray(aci_all)[np.asarray(aci_all) != "review"] == "accept"))) if np.any(np.asarray(aci_all) != "review") else None,
                      "flow": flow}
    output = {"dataset": ds_name, "seed": seed, "protocol_validation": {"valid": True, "overlap_count": 0},
              "split_sizes": {k: {"left_objects": len(v[0]), "right_objects": len(v[1]), "pairs": len(pairs[k])} for k, v in objsets.items()},
              "calibrator_audit": audit, "platt": platt, "route_thresholds_by_alpha": thresholds,
              "test": selected, "static_ltt_sweep": {a: per_alpha[a] for a in per_alpha},
              "drift_flow": stream_summary}
    pet_vectors = None
    if ds_name == "pet":
        pet_vectors = {"left_ids": test[0], "right_ids": test[1], "left": z_l_all[test[2]], "right": z_r_all[test[3]],
                       "platt": platt, "thresholds": {a: thresholds[a] for a in ("0.05", "0.1")}}
    return output, pet_vectors


def aggregate(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sample_std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def main():
    parser = argparse.ArgumentParser(description="Run strict five-split v3 offline validation")
    parser.add_argument("--force", action="store_true", help="replace this script's named results_v3 artifacts")
    force = parser.parse_args().force
    out = ROOT / "results_v3"; out.mkdir(parents=True, exist_ok=True)
    e2e_path = out / "five_split_e2e_offline.json"
    if e2e_path.exists() and not force: raise FileExistsError(f"refusing to overwrite {e2e_path}; use --force")
    records, pet_vectors = [], {}
    for ds in DATASETS:
        for seed in SEEDS:
            result, pv = one_dataset(ds, seed)
            records.append(result)
            if pv is not None: pet_vectors[seed] = pv
            print(f"five-split {ds} seed={seed} complete", flush=True)
    by_ds = {}
    numeric = ("candidate_recall_raw", "candidate_recall_cal", "ece", "accept_fdr", "reject_fnr", "review_rate",
               "end_to_end_local_proxy_f1", "end_to_end_oracle_review_upper_bound_f1")
    for ds in DATASETS:
        subset = [r for r in records if r["dataset"] == ds]
        by_ds[ds] = {"per_seed": subset, "mean": {m: aggregate([r["test"][m] for r in subset]) for m in numeric},
                     "static_ltt_sweep": {a: {
                         **{m: aggregate([r["static_ltt_sweep"][a][m] for r in subset])
                            for m in ("tau_l", "tau_h", "accept_count", "reject_count", "review_rate", "accept_fdr", "reject_fnr", "test_fdr", "test_fnr", "test_fpr_diagnostic")},
                         "entity_cluster_eb_ucb": {
                             "accept": aggregate([r["static_ltt_sweep"][a]["entity_cluster"]["accept_cluster_fdr_eb_ucb"] for r in subset]),
                             "reject": aggregate([r["static_ltt_sweep"][a]["entity_cluster"]["reject_cluster_fnr_eb_ucb"] for r in subset]),
                         }} for a in ("0.05", "0.1", "0.15", "0.2")}}
    e2e_paired = {}
    for ds in DATASETS:
        subset = [r for r in records if r["dataset"] == ds]
        e2e_paired[ds] = {
            "calibrated_minus_raw_candidate_recall": paired_test(
                [r["test"]["candidate_recall_cal"] for r in subset],
                [r["test"]["candidate_recall_raw"] for r in subset]),
            "local_proxy_minus_oracle_upper_bound_f1": paired_test(
                [r["test"]["end_to_end_local_proxy_f1"] for r in subset],
                [r["test"]["end_to_end_oracle_review_upper_bound_f1"] for r in subset]),
        }
    e2e = {"experiment": "strict_five_split_v3_e2e_offline", "seed_list": SEEDS, "datasets": by_ds,
           "mean": {ds: by_ds[ds]["mean"] for ds in DATASETS},
           "sample_std": {ds: {m: aggregate([r["test"][m] for r in records if r["dataset"] == ds])["sample_std"] for m in numeric} for ds in DATASETS},
           "per_seed": records, "paired_tests": e2e_paired,
           "protocol_note": "train_fit-only PN-Debiased+Anchor optimization; train_es-only early stopping; train_platt-only Platt fitting using known positives plus top-20 retrieval candidates; val_route-only LTT selection; test_blind opened for final metrics. Five split objects and CSV pairs are asserted disjoint for each seed. Offline UDF diagnostics include local proxy and explicitly labeled oracle-review upper bound."}
    e2e_path.write_text(json.dumps(e2e, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Static LTT sweep and ACI drift summaries are derived from this strict five-split run.
    routing_mean = {ds: {"static_final_review_rate": aggregate([r["drift_flow"]["static_final_review_rate"] for r in records if r["dataset"] == ds]),
                         "aci_final_review_rate": aggregate([r["drift_flow"]["aci_final_review_rate"] for r in records if r["dataset"] == ds]),
                         "static_final_auto_violation_rate": aggregate([r["drift_flow"]["static_final_auto_violation_rate"] for r in records if r["dataset"] == ds]),
                         "aci_final_auto_violation_rate": aggregate([r["drift_flow"]["aci_final_auto_violation_rate"] for r in records if r["dataset"] == ds])}
                    for ds in DATASETS}
    routing = {"experiment": "strict_five_split_static_ltt_and_aci_drift", "seed_list": SEEDS,
               "datasets": {ds: {"static_ltt_sweep": by_ds[ds]["static_ltt_sweep"],
                                  "drift_flow_per_seed": [r["drift_flow"] for r in records if r["dataset"] == ds],
                                  "mean": routing_mean[ds]}
                           for ds in DATASETS},
               "mean": routing_mean,
               "sample_std": {ds: {metric: value["sample_std"] for metric, value in routing_mean[ds].items()} for ds in DATASETS},
               "per_seed": records,
               "paired_tests": {ds: {"aci_minus_static_violation": paired_test(
                    [r["drift_flow"]["aci_final_auto_violation_rate"] for r in records if r["dataset"] == ds],
                    [r["drift_flow"]["static_final_auto_violation_rate"] for r in records if r["dataset"] == ds]),
                    "aci_minus_static_review_rate": paired_test(
                    [r["drift_flow"]["aci_final_review_rate"] for r in records if r["dataset"] == ds],
                    [r["drift_flow"]["static_final_review_rate"] for r in records if r["dataset"] == ds])} for ds in DATASETS},
               "protocol_note": "ACI feedback uses offline full-truth audits only for auto-accept/auto-reject rows, never Review rows; the second stream segment moves the highest-score negative quarter to induce a hard-negative shift."}
    (out / "routing_ltt_aci.json").write_text(json.dumps(routing, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Save the already-trained Pet test vectors for endpoint-only ANN refresh.
    payload = {}
    metadata = {}
    for seed, pv in pet_vectors.items():
        payload[f"left_{seed}"] = pv["left"]; payload[f"right_{seed}"] = pv["right"]
        metadata[str(seed)] = {"left_ids": pv["left_ids"], "right_ids": pv["right_ids"], "platt": pv["platt"], "thresholds": pv["thresholds"]}
    np.savez_compressed(out / "pet_v3_endpoint_vectors.npz", **payload)
    metadata_summary = {"mean": {}, "sample_std": {}, "per_seed": metadata, "paired_tests": {},
                       "artifact_type": "pet endpoint calibrated-vector metadata"}
    (out / "pet_v3_endpoint_metadata.json").write_text(json.dumps(metadata_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {e2e_path} and strict five-split routing outputs", flush=True)


if __name__ == "__main__": main()

from __future__ import annotations

import csv
import json
import math
import sys
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v3.calibrator_v3 import apply_calibrator_v3, train_calibrator_v3
from spatial_join_v3.routing_v3 import (
    FiveSplitProtocol,
    cluster_risk_bounds,
    select_ltt_thresholds,
    validate_five_split_protocol,
)

SEEDS = [11, 29, 47, 83, 101]
CONFIGS = {
    "wo_anchor": {"lambda_reg": 0.0, "use_pn_debiased": False},
    "anchor": {"lambda_reg": 0.5, "use_pn_debiased": False},
    "pn_debiased_anchor": {"lambda_reg": 0.5, "use_pn_debiased": True},
}
MODEL_NAMES = ("raw_clip", "wo_anchor", "anchor", "pn_debiased_anchor")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def breed(payload: str) -> str:
    return Path(payload.replace("\\", "/")).stem.rsplit("_", 1)[0]


def pair_set(path: Path) -> set[tuple[str, str]]:
    return {(r["left_id"].strip(), r["right_id"].strip()) for r in read_csv(path) if r.get("label", "1") == "1"}


def paired_test(a: list[float], b: list[float]) -> dict:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    diff = x - y
    if len(diff) < 2:
        return {"p_value": None, "ci95": [None, None], "mean_difference": float(diff.mean()) if len(diff) else None}
    if np.allclose(diff, diff[0]):
        return {"p_value": 1.0 if np.isclose(diff[0], 0.0) else 0.0,
                "ci95": [float(diff[0]), float(diff[0])], "mean_difference": float(diff[0]),
                "n_pairs": int(len(diff)), "test": "degenerate paired differences; point-mass CI and limiting paired-t p-value"}
    test = ttest_rel(x, y)
    se = float(diff.std(ddof=1) / math.sqrt(len(diff)))
    margin = float(student_t.ppf(0.975, len(diff) - 1) * se)
    return {
        "p_value": float(test.pvalue),
        "ci95": [float(diff.mean() - margin), float(diff.mean() + margin)],
        "mean_difference": float(diff.mean()),
        "n_pairs": int(len(diff)),
        "test": "paired two-sided t-test; paired t 95% CI",
    }


def aggregate(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sample_std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def _local_indices(ids: list[str], rows: list[dict[str, str]], side: str) -> list[int]:
    lookup = {value: i for i, value in enumerate(ids)}
    return [lookup[r[f"{side}_id"]] for r in rows if r[f"{side}_id"] in lookup]


def unseen_class_experiment(out_dir: Path, epochs: int = 30) -> dict:
    data_dir = ROOT / "data" / "pet_join"
    left_rows, right_rows = read_csv(data_dir / "left.csv"), read_csv(data_dir / "right.csv")
    left_ids = [r["id"] for r in left_rows]
    right_ids = [r["id"] for r in right_rows]
    left_breed = {r["id"]: breed(r["payload"]) for r in left_rows}
    right_breed = {r["id"]: breed(r["payload"]) for r in right_rows}
    classes = sorted(set(left_breed.values()) & set(right_breed.values()))
    folds = [set(x.tolist()) for x in np.array_split(np.asarray(classes, dtype=object), 5)]
    member = json.loads((data_dir / "split_members.json").read_text(encoding="utf-8"))
    fit_rows, cal_rows, val_rows = (read_csv(data_dir / f"{x}.csv") for x in ("train_fit", "train_cal", "val_select"))
    raw_l = np.load(ROOT / "data" / "cache_emb" / "image_75f098aba1adccd4.npy").astype(np.float32)
    raw_r = np.load(ROOT / "data" / "cache_emb" / "image_be05f62ef5db3849.npy").astype(np.float32)
    if raw_l.shape[0] != len(left_ids) or raw_r.shape[0] != len(right_ids):
        raise ValueError("cached Pet embedding rows do not align with left/right CSV order")

    per_seed: list[dict] = []
    for fold_no, heldout in enumerate(folds):
        seen = set(classes) - heldout
        es_breeds = {c for ix, c in enumerate(sorted(seen)) if ix % 3 == 0}
        fit_left_ids = [x for x in member["train_fit"]["left_ids"] if left_breed[x] in seen]
        fit_right_ids = [x for x in member["train_fit"]["right_ids"] if right_breed[x] in seen]
        es_left_ids = [x for x in member["train_cal"]["left_ids"] if left_breed[x] in es_breeds]
        es_right_ids = [x for x in member["train_cal"]["right_ids"] if right_breed[x] in es_breeds]
        platt_left_ids = [x for x in member["train_cal"]["left_ids"] if left_breed[x] in seen - es_breeds]
        platt_right_ids = [x for x in member["train_cal"]["right_ids"] if right_breed[x] in seen - es_breeds]
        val_left_ids = [x for x in member["val_select"]["left_ids"] if left_breed[x] in seen]
        val_right_ids = [x for x in member["val_select"]["right_ids"] if right_breed[x] in seen]
        test_left_ids = [x for x in member["test_blind"]["left_ids"] if left_breed[x] in seen]
        test_right_ids = [x for x in member["test_blind"]["right_ids"] if right_breed[x] in seen]
        unseen_left_ids = [x for x in member["test_blind"]["left_ids"] if left_breed[x] in heldout]
        unseen_right_ids = [x for x in member["test_blind"]["right_ids"] if right_breed[x] in heldout]
        fit_li, fit_ri = [left_ids.index(x) for x in fit_left_ids], [right_ids.index(x) for x in fit_right_ids]
        es_li, es_ri = [left_ids.index(x) for x in es_left_ids], [right_ids.index(x) for x in es_right_ids]
        val_li, val_ri = [left_ids.index(x) for x in val_left_ids], [right_ids.index(x) for x in val_right_ids]
        test_li, test_ri = [left_ids.index(x) for x in test_left_ids], [right_ids.index(x) for x in test_right_ids]
        unseen_li, unseen_ri = [left_ids.index(x) for x in unseen_left_ids], [right_ids.index(x) for x in unseen_right_ids]
        fit_lmap, fit_rmap = {v: i for i, v in enumerate(fit_li)}, {v: i for i, v in enumerate(fit_ri)}
        fit_pos = {
            (fit_lmap[left_ids.index(r["left_id"])], fit_rmap[right_ids.index(r["right_id"])])
            for r in fit_rows
            if r["left_id"] in fit_left_ids and r["right_id"] in fit_right_ids
        }
        es_lmap, es_rmap = {v: i for i, v in enumerate(es_li)}, {v: i for i, v in enumerate(es_ri)}
        es_pos = {
            (es_lmap[left_ids.index(r["left_id"])], es_rmap[right_ids.index(r["right_id"])])
            for r in cal_rows
            if r["left_id"] in es_left_ids and r["right_id"] in es_right_ids
        }
        platt_rows = [r for r in cal_rows if r["left_id"] in platt_left_ids and r["right_id"] in platt_right_ids]
        val_pos = {(r["left_id"], r["right_id"]) for r in val_rows if r["label"] == "1" and r["left_id"] in val_left_ids and r["right_id"] in val_right_ids}
        def truth_for(li: list[int], ri: list[int]) -> set[tuple[int, int]]:
            return {(i, j) for i, ix in enumerate(li) for j, jx in enumerate(ri)
                    if left_breed[left_ids[ix]] == right_breed[right_ids[jx]]}
        seen_truth, unseen_truth = truth_for(test_li, test_ri), truth_for(unseen_li, unseen_ri)
        protocol = FiveSplitProtocol(
            objects={
                "train_fit": (set(fit_left_ids), set(fit_right_ids)),
                "train_es": (set(es_left_ids), set(es_right_ids)),
                "train_platt": (set(platt_left_ids), set(platt_right_ids)),
                "val_route": (set(val_left_ids), set(val_right_ids)),
                "test_blind": (set(test_left_ids) | set(unseen_left_ids), set(test_right_ids) | set(unseen_right_ids)),
            },
            pairs={"train_fit": {(left_ids[fit_li[i]], right_ids[fit_ri[j]]) for i, j in fit_pos},
                   "train_es": {(left_ids[es_li[i]], right_ids[es_ri[j]]) for i, j in es_pos},
                   "train_platt": {(r["left_id"], r["right_id"]) for r in platt_rows},
                   "val_route": val_pos,
                   "test_blind": {(left_ids[test_li[i]], right_ids[test_ri[j]]) for i, j in seen_truth}
                                 | {(left_ids[unseen_li[i]], right_ids[unseen_ri[j]]) for i, j in unseen_truth}},
        )
        validate_five_split_protocol(protocol)
        for seed in SEEDS:
            rec: dict = {"seed": seed, "fold": fold_no, "heldout_breeds": sorted(heldout), "seen_breeds": len(seen),
                         "train_platt_pairs_reserved": len(platt_rows), "epochs_requested": epochs,
                         "effective_top_m_requested": 24}
            raw_seen_l, raw_seen_r = raw_l[test_li], raw_r[test_ri]
            raw_unseen_l, raw_unseen_r = raw_l[unseen_li], raw_r[unseen_ri]
            def recall10(a: np.ndarray, b: np.ndarray, truth: set[tuple[int, int]]) -> float:
                sims = a @ b.T
                hits = 0
                for qi, row in enumerate(sims):
                    top = set(np.argsort(-row, kind="stable")[:min(10, len(row))].tolist())
                    hits += sum(1 for i, j in truth if i == qi and j in top)
                return hits / max(1, len(truth))
            raw_unseen_stack = np.vstack([raw_unseen_l, raw_unseen_r])
            rec["raw_clip"] = {
                "seen_test_r10": recall10(raw_seen_l, raw_seen_r, seen_truth),
                "unseen_test_r10": recall10(raw_unseen_l, raw_unseen_r, unseen_truth),
                "unseen_mean_cosine_drift": 0.0,
                "audit": {"best_epoch": 0, "identity_mapping": True},
            }
            for name, cfg in CONFIGS.items():
                model, audit = train_calibrator_v3(
                    raw_l[fit_li], raw_r[fit_ri], fit_pos,
                    monitor_left=raw_l[es_li] if es_pos else None,
                    monitor_right=raw_r[es_ri] if es_pos else None,
                    monitor_positive_pairs=es_pos if es_pos else None,
                    top_m_neg=24, epochs=epochs, patience=5, batch_size=128, seed=seed,
                    device="cuda" if __import__("torch").cuda.is_available() else "cpu",
                    **cfg,
                )
                z_seen_l, z_seen_r = apply_calibrator_v3(model, raw_seen_l), apply_calibrator_v3(model, raw_seen_r)
                z_unseen_l, z_unseen_r = apply_calibrator_v3(model, raw_unseen_l), apply_calibrator_v3(model, raw_unseen_r)
                calibrated_unseen = np.vstack([z_unseen_l, z_unseen_r])
                drift = float(np.mean(1.0 - np.sum(raw_unseen_stack * calibrated_unseen, axis=1)))
                rec[name] = {
                    "seen_test_r10": recall10(z_seen_l, z_seen_r, seen_truth),
                    "unseen_test_r10": recall10(z_unseen_l, z_unseen_r, unseen_truth),
                    "unseen_mean_cosine_drift": drift,
                    "audit": audit,
                }
            per_seed.append(rec)
            print(f"unseen fold={fold_no + 1}/5 seed={seed} complete", flush=True)

    metrics = ("seen_test_r10", "unseen_test_r10", "unseen_mean_cosine_drift")
    aggregate_results = {
        config: {metric: aggregate([r[config][metric] for r in per_seed]) for metric in metrics}
        for config in MODEL_NAMES
    }
    paired = {}
    seed_means = {
        seed: {config: {metric: float(np.mean([r[config][metric] for r in per_seed if r["seed"] == seed]))
                        for metric in metrics} for config in MODEL_NAMES}
        for seed in SEEDS
    }
    for a, b in (("wo_anchor", "raw_clip"), ("anchor", "wo_anchor"), ("pn_debiased_anchor", "anchor")):
        for metric in metrics:
            paired[f"{a}_minus_{b}_{metric}"] = paired_test(
                [seed_means[s][a][metric] for s in SEEDS], [seed_means[s][b][metric] for s in SEEDS]
            )
    return {"experiment": "pet_5fold_unseen_breed_retention", "fold_count": 5, "seed_list": SEEDS,
            "fold_breed_counts": [len(f) for f in folds], "per_seed": per_seed,
            "mean": {c: {m: aggregate_results[c][m]["mean"] for m in metrics} for c in MODEL_NAMES},
            "sample_std": {c: {m: aggregate_results[c][m]["sample_std"] for m in metrics} for c in MODEL_NAMES},
            "paired_tests": paired, "protocol_note": "30 epoch maximum, patience 5, top_m_neg 24 (reduced globally to the smallest available per-query negative count when needed); folds partition 37 breeds into 7-8 heldout breeds; test objects are restricted to test_blind and heldout breeds are excluded from the inductive training pool"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v3 offline ablations and routing replay")
    parser.add_argument("--force", action="store_true", help="replace only the named results_v3 outputs")
    args = parser.parse_args()
    out_dir = ROOT / "results_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {"unseen_class_retention.json": unseen_class_experiment(out_dir, epochs=30)}
    for name, data in outputs.items():
        path = out_dir / name
        if path.exists():
            if not args.force:
                raise FileExistsError(f"refusing to overwrite {path}; pass --force to replace this v3 output")
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v3.ann_pipeline_v3 import exact_topk, faiss_hnsw_topk
from spatial_join_v3.routing_v3 import route_probabilities

EF_VALUES = (32, 64, 128, 256)
SEEDS = (11, 29, 47, 83, 101)


def read_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    d = x - y
    if len(d) < 2: return {"p_value": None, "ci95": [None, None]}
    if np.allclose(d, d[0]):
        return {"p_value": 1.0 if np.isclose(d[0], 0) else 0.0, "ci95": [float(d[0]), float(d[0])],
                "mean_difference": float(d[0]), "n_pairs": int(len(d)), "test": "degenerate paired differences"}
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    m = float(student_t.ppf(.975, len(d) - 1) * se)
    return {"p_value": float(ttest_rel(x, y).pvalue), "ci95": [float(d.mean() - m), float(d.mean() + m)],
            "mean_difference": float(d.mean()), "n_pairs": int(len(d)), "test": "paired two-sided t-test"}


def aggregate(values):
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "sample_std": float(a.std(ddof=1)) if len(a) > 1 else 0.0}


def main():
    result_path = ROOT / "results_v3" / "ann_pipeline_v3.json"
    existing = json.loads(result_path.read_text(encoding="utf-8"))
    scale_before = json.dumps(existing["scale"], sort_keys=True, separators=(",", ":"))
    vector_file = ROOT / "results_v3" / "pet_v3_endpoint_vectors.npz"
    metadata_doc = json.loads((ROOT / "results_v3" / "pet_v3_endpoint_metadata.json").read_text(encoding="utf-8"))
    metadata = metadata_doc.get("per_seed", metadata_doc)
    vectors = np.load(vector_file)
    data_path = ROOT / "data" / "pet_join"
    test_rows = read_csv(data_path / "test_blind.csv")
    truth_by_id = {(r["left_id"], r["right_id"]) for r in test_rows if int(r["label"]) == 1}
    records = []
    for alpha in (0.05, 0.10):
        for seed in SEEDS:
            meta = metadata[str(seed)]
            left, right = vectors[f"left_{seed}"], vectors[f"right_{seed}"]
            left_ids, right_ids = meta["left_ids"], meta["right_ids"]
            truth = {(i, j) for i, lid in enumerate(left_ids) for j, rid in enumerate(right_ids)
                     if (lid, rid) in truth_by_id}
            platt = meta["platt"]
            th = meta["thresholds"][str(alpha)]
            backend_rows = []
            exact_i, exact_s, exact_time = exact_topk(left, right, 10, device="cuda")
            backend_rows.append(("exact_matrix_cuda", None, exact_i, exact_s, 0.0, exact_time))
            for ef in EF_VALUES:
                ids, scores, build_s, query_s = faiss_hnsw_topk(left, right, 10, ef)
                backend_rows.append(("faiss_hnsw_cpu", ef, ids, scores, build_s, query_s))
            for backend, ef, indices, scores, build_s, query_s in backend_rows:
                found = {(i, int(j)) for i, row in enumerate(indices) for j in row if int(j) >= 0}
                candidate_scores = {(i, int(indices[i, c])): float(scores[i, c]) for i in range(len(indices)) for c in range(indices.shape[1])}
                probs = np.asarray([1 / (1 + np.exp(-np.clip(platt["slope"] * candidate_scores[p] + platt["intercept"], -60, 60))) for p in sorted(found)])
                decisions = route_probabilities(probs, th["tau_l"], th["tau_h"])
                records.append({"alpha": alpha, "seed": seed, "backend": backend, "ef_search": ef,
                                "candidate_recall": len(found & truth) / max(1, len(truth)),
                                "review_rate": float(np.mean(decisions == "review")),
                                "build_seconds": float(build_s), "query_seconds": float(query_s),
                                "query_latency_ms_per_query": float(query_s * 1000 / max(1, len(left))),
                                "tau_l": th["tau_l"], "tau_h": th["tau_h"],
                                "calibrated_vector_source": "strict five-split train_fit/train_es/train_platt v3 models",
                                "is_oracle_review_bound": False})
    grouped = {}
    for alpha in (0.05, 0.10):
        grouped[str(alpha)] = {}
        for backend, ef in [("exact_matrix_cuda", None)] + [("faiss_hnsw_cpu", e) for e in EF_VALUES]:
            subset = [r for r in records if r["alpha"] == alpha and r["backend"] == backend and r["ef_search"] == ef]
            key = backend if ef is None else f"{backend}_ef{ef}"
            grouped[str(alpha)][key] = {m: aggregate([r[m] for r in subset]) for m in
                                         ("candidate_recall", "review_rate", "build_seconds", "query_seconds", "query_latency_ms_per_query")}
    tests = {}
    for alpha in (0.05, 0.10):
        exact = [r for r in records if r["alpha"] == alpha and r["backend"] == "exact_matrix_cuda"]
        for ef in EF_VALUES:
            h = [r for r in records if r["alpha"] == alpha and r["backend"] == "faiss_hnsw_cpu" and r["ef_search"] == ef]
            tests[f"alpha{alpha}_ef{ef}_candidate_recall_vs_exact"] = paired([r["candidate_recall"] for r in h], [r["candidate_recall"] for r in exact])
            tests[f"alpha{alpha}_ef{ef}_review_rate_vs_exact"] = paired([r["review_rate"] for r in h], [r["review_rate"] for r in exact])
    endpoint = {"dataset": "Oxford-IIIT Pet test_blind with strict five-split v3 calibrated vectors",
                "alpha_sweep": grouped, "mean": grouped, "sample_std": {}, "per_seed": records,
                "paired_tests": tests,
                "protocol_note": "Only endpoint is refreshed. Exact Matrix uses CUDA. Installed FAISS HNSW is CPU-only. Thresholds are independently selected on val_route at each alpha. ReviewRate is actual routing coverage. No external API calls."}
    existing["endpoint"] = endpoint
    if json.dumps(existing["scale"], sort_keys=True, separators=(",", ":")) != scale_before:
        raise RuntimeError("scale field changed in memory")
    result_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"updated only endpoint in {result_path}")


if __name__ == "__main__": main()

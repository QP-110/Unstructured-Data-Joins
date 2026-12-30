from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v3.ann_pipeline_v3 import (
    candidate_pair_set,
    evaluate_candidate_route,
    exact_topk,
    faiss_hnsw_topk,
    normalize_rows,
)
from spatial_join_v3.routing_v3 import select_ltt_thresholds

SIZES = (10_000, 50_000, 100_000, 250_000, 500_000)
EF_VALUES = (32, 64, 128, 256)
REPEATS = (11, 29, 47, 83, 101)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def breed(payload: str) -> str:
    return Path(payload.replace("\\", "/")).stem.rsplit("_", 1)[0]


def paired_stats(a: list[float], b: list[float]) -> dict:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = x - y
    if len(d) < 2:
        return {"p_value": None, "ci95": [None, None]}
    if np.allclose(d, d[0]):
        return {"p_value": 1.0 if np.isclose(d[0], 0.0) else 0.0,
                "ci95": [float(d[0]), float(d[0])], "mean_difference": float(d[0]),
                "n_pairs": int(len(d)), "test": "degenerate paired differences; point-mass CI and limiting paired-t p-value"}
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    m = float(student_t.ppf(0.975, len(d) - 1) * se)
    return {"p_value": float(ttest_rel(x, y).pvalue), "ci95": [float(d.mean() - m), float(d.mean() + m)],
            "mean_difference": float(d.mean()), "n_pairs": len(d), "test": "paired two-sided t-test"}


def agg(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sample_std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}


def pet_endpoint() -> dict:
    import faiss
    data = ROOT / "data" / "pet_join"
    left_rows, right_rows = read_csv(data / "left.csv"), read_csv(data / "right.csv")
    left_ids, right_ids = [x["id"] for x in left_rows], [x["id"] for x in right_rows]
    left_breeds = {x["id"]: breed(x["payload"]) for x in left_rows}
    right_breeds = {x["id"]: breed(x["payload"]) for x in right_rows}
    emb_l = np.load(ROOT / "data" / "cache_emb" / "image_75f098aba1adccd4.npy").astype(np.float32)
    emb_r = np.load(ROOT / "data" / "cache_emb" / "image_be05f62ef5db3849.npy").astype(np.float32)
    members = json.loads((data / "split_members.json").read_text(encoding="utf-8"))

    def indices(split: str, side: str, labels: set[str]) -> list[int]:
        idmap = {value: i for i, value in enumerate(left_ids if side == "left" else right_ids)}
        source = members[split][f"{side}_ids"]
        breed_map = left_breeds if side == "left" else right_breeds
        return [idmap[x] for x in source if breed_map[x] in labels]

    # Validation and test each use their own disjoint object members.
    val_l, val_r = indices("val_select", "left", set(left_breeds.values())), indices("val_select", "right", set(right_breeds.values()))
    test_l, test_r = indices("test_blind", "left", set(left_breeds.values())), indices("test_blind", "right", set(right_breeds.values()))
    val_truth = {(i, j) for i, li in enumerate(val_l) for j, rj in enumerate(val_r) if left_breeds[left_ids[li]] == right_breeds[right_ids[rj]]}
    test_truth = {(i, j) for i, li in enumerate(test_l) for j, rj in enumerate(test_r) if left_breeds[left_ids[li]] == right_breeds[right_ids[rj]]}
    vi, vs, _ = exact_topk(emb_l[val_l], emb_r[val_r], 10)
    val_pairs = sorted(candidate_pair_set(vi))
    val_score_map = {(i, int(vi[i, c])): float(vs[i, c]) for i in range(len(vi)) for c in range(vi.shape[1])}
    val_scores = np.asarray([val_score_map[p] for p in val_pairs])
    val_labels = np.asarray([int(p in val_truth) for p in val_pairs], dtype=np.int8)
    thresholds = select_ltt_thresholds(np.clip((val_scores + 1) / 2, 0, 1), val_labels, alpha_acc=.05, alpha_rej=.05)

    rows = []
    for repeat in REPEATS:
        ids, scores, exact_seconds = exact_topk(emb_l[test_l], emb_r[test_r], 10)
        m = evaluate_candidate_route(ids, scores, test_truth, route_thresholds=thresholds)
        rows.append({"repeat_seed": repeat, "backend": "exact_matrix_cuda_if_available", "ef_search": None,
                     "build_seconds": 0.0, "query_seconds": exact_seconds, **m})
        for ef in EF_VALUES:
            idx, sc, build_s, query_s = faiss_hnsw_topk(emb_l[test_l], emb_r[test_r], 10, ef)
            m = evaluate_candidate_route(idx, sc, test_truth, route_thresholds=thresholds)
            rows.append({"repeat_seed": repeat, "backend": "faiss_hnsw", "ef_search": ef,
                         "build_seconds": build_s, "query_seconds": query_s, **m})
    grouped = {}
    for backend, ef in [("exact_matrix_cuda_if_available", None)] + [("faiss_hnsw", x) for x in EF_VALUES]:
        selected = [r for r in rows if r["backend"] == backend and r["ef_search"] == ef]
        key = backend if ef is None else f"{backend}_ef{ef}"
        grouped[key] = {
            metric: agg([r[metric] for r in selected])
            for metric in ("candidate_recall", "review_rate", "query_seconds", "build_seconds")
        }
        grouped[key]["end_to_end_f1_oracle_review_upper_bound"] = agg([
            r["end_to_end_oracle_review_upper_bound"]["f1"] for r in selected
        ])
        grouped[key]["per_seed"] = selected
        grouped[key]["end_to_end_is_oracle_review_upper_bound"] = True
    paired = {}
    exact_rows = [r for r in rows if r["backend"] == "exact_matrix_cuda_if_available"]
    for ef in EF_VALUES:
        h = [r for r in rows if r["backend"] == "faiss_hnsw" and r["ef_search"] == ef]
        paired[f"ef{ef}_candidate_recall_vs_exact"] = paired_stats([x["candidate_recall"] for x in h], [x["candidate_recall"] for x in exact_rows])
        paired[f"ef{ef}_f1_vs_exact"] = paired_stats([x["end_to_end_oracle_review_upper_bound"]["f1"] for x in h], [x["end_to_end_oracle_review_upper_bound"]["f1"] for x in exact_rows])
    mean = {key: {metric: value[metric]["mean"] for metric in value if isinstance(value[metric], dict) and "mean" in value[metric]}
            for key, value in grouped.items()}
    std = {key: {metric: value[metric]["sample_std"] for metric in value if isinstance(value[metric], dict) and "sample_std" in value[metric]}
           for key, value in grouped.items()}
    return {"dataset": "Oxford-IIIT Pet cached CLIP test_blind object split", "top_k": 10,
            "ef_search_values": list(EF_VALUES), "repeat_seeds": list(REPEATS), "thresholds_from_val_route": thresholds,
            "mean": mean, "sample_std": std, "per_seed": rows, "aggregate_details": grouped,
            "paired_tests": paired,
            "protocol_note": "zero API; exact matrix uses CUDA when available; IndexHNSWFlat is CPU-only in the installed FAISS build. Review rows use an explicit oracle upper bound, not real UDF. Exact and HNSW candidate sets use the same frozen objects."}


def choose_centers(pool: np.ndarray, n: int = 128) -> np.ndarray:
    pool = normalize_rows(pool)
    centers = [0]
    distance = 1.0 - pool @ pool[0]
    for _ in range(1, n):
        nxt = int(np.argmax(distance))
        centers.append(nxt)
        distance = np.minimum(distance, 1.0 - pool @ pool[nxt])
    return pool[np.asarray(centers)]


def sample_clustered_to_memmap(path: Path, centers: np.ndarray, size: int, seed: int) -> np.memmap:
    rng = np.random.default_rng(seed)
    result = np.memmap(path, mode="w+", dtype=np.float32, shape=(size, centers.shape[1]))
    for start in range(0, size, 16_384):
        stop = min(size, start + 16_384)
        c = centers[rng.integers(0, len(centers), size=stop - start)]
        noise = rng.standard_normal((stop - start, centers.shape[1]), dtype=np.float32) * 0.05
        x = c + noise
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        result[start:stop] = x
    result.flush()
    return result


def sample_independent_queries(centers: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Sample an independent query batch from the same manifold as the database."""
    rng = np.random.default_rng(seed)
    c = centers[rng.integers(0, len(centers), size=count)]
    q = c + rng.standard_normal((count, centers.shape[1]), dtype=np.float32) * 0.05
    return normalize_rows(q)


def scale_experiment(out_dir: Path) -> dict:
    import faiss
    faiss.omp_set_num_threads(4)
    pool = np.load(ROOT / "data" / "cache_emb" / "text_7a78ff903ad88670.npy", mmap_mode="r")
    centers = choose_centers(np.asarray(pool[: min(len(pool), 20_000)], dtype=np.float32))
    all_rows = []
    with tempfile.TemporaryDirectory(prefix="v3_ann_", dir=out_dir) as work:
        for n in SIZES:
            for repeat in REPEATS:
                path = Path(work) / f"vectors_{n}_{repeat}.f32"
                db = sample_clustered_to_memmap(path, centers, n, repeat + n)
                queries = sample_independent_queries(centers, 64, repeat * 13 + n)
                exact_ids, _, exact_seconds = exact_topk(queries, np.asarray(db), 10)
                all_rows.append({"size": n, "repeat_seed": repeat, "ef_search": None,
                                 "build_seconds": 0.0, "query_seconds": exact_seconds,
                                 "query_latency_ms_per_query": exact_seconds * 1000 / len(queries),
                                 "qps": len(queries) / max(exact_seconds, 1e-12), "ann_recall_at_10": 1.0,
                                 "backend": "exact_matrix_cuda_if_available", "queries": len(queries)})
                truth_set = [set(row.tolist()) for row in exact_ids]
                index = faiss.IndexHNSWFlat(db.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 200
                start = time.perf_counter(); index.add(np.asarray(db)); build_s = time.perf_counter() - start
                for ef in EF_VALUES:
                    index.hnsw.efSearch = ef
                    start = time.perf_counter(); _, got = index.search(queries, 10); query_s = time.perf_counter() - start
                    recall = float(np.mean([len(a & set(b.tolist())) / 10 for a, b in zip(truth_set, got)]))
                    all_rows.append({"size": n, "repeat_seed": repeat, "ef_search": ef,
                                     "build_seconds": build_s, "query_seconds": query_s,
                                     "query_latency_ms_per_query": query_s * 1000 / len(queries),
                                     "qps": len(queries) / max(query_s, 1e-12), "ann_recall_at_10": recall,
                                     "backend": "faiss.IndexHNSWFlat", "queries": len(queries),
                                     "synthetic_generator": "128 real-text-embedding centers plus Gaussian noise, L2-normalized"})
                del index, db
                path.unlink(missing_ok=True)
                print(f"ann scale {n} repeat {repeat} complete", flush=True)
    grouped = {}
    paired = {}
    for n in SIZES:
        exact_rows = [r for r in all_rows if r["size"] == n and r["backend"] == "exact_matrix_cuda_if_available"]
        grouped[f"n{n}_exact_matrix"] = {metric: agg([r[metric] for r in exact_rows]) for metric in
                                          ("build_seconds", "query_seconds", "query_latency_ms_per_query", "qps", "ann_recall_at_10")}
        grouped[f"n{n}_exact_matrix"]["per_seed"] = exact_rows
        for ef in EF_VALUES:
            selected = [r for r in all_rows if r["size"] == n and r["ef_search"] == ef]
            key = f"n{n}_ef{ef}"
            grouped[key] = {metric: agg([r[metric] for r in selected]) for metric in
                            ("build_seconds", "query_seconds", "query_latency_ms_per_query", "qps", "ann_recall_at_10")}
            grouped[key]["per_seed"] = selected
        exact_time = [r["query_seconds"] for r in exact_rows]
        exact_recall = [r["ann_recall_at_10"] for r in exact_rows]
        for ef in EF_VALUES:
            hnsw_rows = [r for r in all_rows if r["size"] == n and r["ef_search"] == ef]
            paired[f"n{n}_ef{ef}_query_seconds_vs_exact"] = paired_stats(
                [r["query_seconds"] for r in hnsw_rows], exact_time
            )
            paired[f"n{n}_ef{ef}_recall_vs_exact"] = paired_stats(
                [r["ann_recall_at_10"] for r in hnsw_rows], exact_recall
            )
    mean = {key: {metric: val["mean"] for metric, val in value.items() if isinstance(val, dict) and "mean" in val}
            for key, value in grouped.items()}
    std = {key: {metric: val["sample_std"] for metric, val in value.items() if isinstance(val, dict) and "sample_std" in val}
           for key, value in grouped.items()}
    return {"sizes": list(SIZES), "repeats": list(REPEATS), "ef_search_values": list(EF_VALUES),
            "mean": mean, "sample_std": std, "per_seed": all_rows, "aggregate_details": grouped,
            "paired_tests": paired,
            "protocol_note": "five repetitions per scale and efSearch. Exact matrix uses CUDA when available; IndexHNSWFlat remains CPU-only in the installed FAISS build. The same HNSW graph is reused while scanning efSearch. Synthetic vectors are clustered around cached real text-embedding centers; this is not a 500k real-record benchmark."}


def main() -> None:
    out = ROOT / "results_v3"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ann_pipeline_v3.json"
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    endpoint = pet_endpoint()
    scale = scale_experiment(out)
    result = {"experiment": "v3_faiss_endpoint_and_scale", "endpoint": endpoint, "scale": scale,
              "mean": {"endpoint": endpoint["mean"], "scale": scale["mean"]},
              "sample_std": {"endpoint": endpoint["sample_std"], "scale": scale["sample_std"]},
              "per_seed": {"endpoint": endpoint["per_seed"], "scale": scale["per_seed"]},
              "paired_tests": {"endpoint": endpoint["paired_tests"], "scale": scale["paired_tests"]}}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()

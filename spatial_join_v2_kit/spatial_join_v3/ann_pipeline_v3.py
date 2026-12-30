from __future__ import annotations

import time
from typing import Iterable

import numpy as np

from .routing_v3 import route_probabilities, select_ltt_thresholds


def normalize_rows(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or not np.isfinite(a).all():
        raise ValueError("vectors must be a finite matrix")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("zero-norm vector")
    return a / norms


def exact_topk(
    queries: np.ndarray, database: np.ndarray, k: int, *, device: str = "auto", batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray, float]:
    q, d = normalize_rows(queries), normalize_rows(database)
    if q.shape[1] != d.shape[1] or k < 1:
        raise ValueError("dimension mismatch or non-positive k")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for the exact-matrix backend") from exc
    chosen = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    if chosen.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    started = time.perf_counter()
    q_t = torch.as_tensor(q, dtype=torch.float32, device=chosen)
    d_t = torch.as_tensor(d, dtype=torch.float32, device=chosen)
    top_ids, top_scores = [], []
    for start in range(0, len(q_t), batch_size):
        sim = q_t[start : start + batch_size] @ d_t.T
        scores, ids = torch.topk(sim, min(k, len(d)), dim=1, largest=True, sorted=True)
        top_ids.append(ids.cpu().numpy())
        top_scores.append(scores.cpu().numpy())
    return np.concatenate(top_ids, axis=0), np.concatenate(top_scores, axis=0), time.perf_counter() - started


def faiss_hnsw_topk(
    queries: np.ndarray,
    database: np.ndarray,
    k: int,
    ef_search: int,
    *,
    m: int = 32,
    ef_construction: int = 200,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("FAISS is required for the v3 ANN pipeline") from exc
    q, d = normalize_rows(queries), normalize_rows(database)
    if q.shape[1] != d.shape[1] or k < 1 or ef_search < k:
        raise ValueError("invalid dimensions, k, or ef_search")
    idx = faiss.IndexHNSWFlat(d.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = ef_construction
    started = time.perf_counter()
    idx.add(d)
    build_seconds = time.perf_counter() - started
    idx.hnsw.efSearch = ef_search
    started = time.perf_counter()
    scores, ids = idx.search(q, min(k, len(d)))
    query_seconds = time.perf_counter() - started
    return ids, scores, build_seconds, query_seconds


def candidate_pair_set(indices: np.ndarray) -> set[tuple[int, int]]:
    return {(i, int(j)) for i, row in enumerate(indices) for j in row if int(j) >= 0}


def _metrics(predicted: set[tuple[int, int]], truth: set[tuple[int, int]]) -> dict:
    tp = len(predicted & truth)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / max(1e-12, p + r)}


def evaluate_candidate_route(
    candidate_indices: np.ndarray,
    candidate_scores: np.ndarray,
    candidate_truth: set[tuple[int, int]],
    *,
    route_thresholds: dict | None = None,
    val_scores: np.ndarray | None = None,
    val_labels: np.ndarray | None = None,
) -> dict:
    """Evaluate candidate reachability and an offline oracle-review routing bound.

    Labels in the review region are used only as an explicit offline oracle
    bound. This function performs no external or model-backed UDF calls.
    """
    pairs = candidate_pair_set(candidate_indices)
    candidate_labels = np.asarray([int(pair in candidate_truth) for pair in sorted(pairs)], dtype=np.int8)
    pair_order = sorted(pairs)
    score_by_pair = {
        (i, int(candidate_indices[i, col])): float(candidate_scores[i, col])
        for i in range(candidate_indices.shape[0])
        for col in range(candidate_indices.shape[1])
        if int(candidate_indices[i, col]) >= 0
    }
    scores = np.asarray([score_by_pair[pair] for pair in pair_order], dtype=np.float64)
    probs = np.clip((scores + 1.0) / 2.0, 0.0, 1.0)
    if route_thresholds is None:
        if val_scores is None or val_labels is None:
            raise ValueError("validation scores and labels or frozen route_thresholds are required")
        val_probs = np.clip((np.asarray(val_scores, dtype=np.float64) + 1.0) / 2.0, 0.0, 1.0)
        route_thresholds = select_ltt_thresholds(val_probs, np.asarray(val_labels, dtype=np.int8))
    decisions = route_probabilities(probs, route_thresholds["tau_l"], route_thresholds["tau_h"])
    predicted = {pair for pair, decision in zip(pair_order, decisions) if decision == "accept"}
    # An oracle review is only a mathematical upper bound and must never be
    # presented as real UDF or endpoint quality.
    predicted.update(pair for pair, decision in zip(pair_order, decisions) if decision == "review" and pair in candidate_truth)
    total_truth = len(candidate_truth)
    return {
        "candidate_count": len(pairs),
        "candidate_recall": len(pairs & candidate_truth) / max(1, total_truth),
        "route_thresholds": {"tau_l": route_thresholds["tau_l"], "tau_h": route_thresholds["tau_h"]},
        "review_rate": float(np.mean(decisions == "review")) if len(decisions) else 0.0,
        "review_count": int(np.sum(decisions == "review")),
        "end_to_end_oracle_review_upper_bound": _metrics(predicted, candidate_truth),
        "end_to_end_is_oracle_review_bound": True,
    }


def compare_exact_hnsw(
    queries: np.ndarray,
    database: np.ndarray,
    truth_pairs: set[tuple[int, int]],
    *,
    k: int = 10,
    ef_search_values: Iterable[int] = (32, 64, 128, 256),
    route_thresholds: dict | None = None,
    val_scores: np.ndarray | None = None,
    val_labels: np.ndarray | None = None,
) -> list[dict]:
    exact_i, exact_s, exact_time = exact_topk(queries, database, k)
    exact_set = candidate_pair_set(exact_i)
    rows = [{
        "backend": "exact_matrix",
        "ef_search": None,
        "build_seconds": 0.0,
        "query_seconds": exact_time,
        "query_latency_ms_per_query": exact_time * 1000 / max(1, len(queries)),
        "ann_recall_at_k_vs_exact": 1.0,
        **evaluate_candidate_route(exact_i, exact_s, truth_pairs, route_thresholds=route_thresholds,
                                   val_scores=val_scores, val_labels=val_labels),
    }]
    for ef in ef_search_values:
        ids, scores, build_s, query_s = faiss_hnsw_topk(queries, database, k, ef)
        pairs = candidate_pair_set(ids)
        rows.append({
            "backend": "faiss_hnsw",
            "ef_search": int(ef),
            "build_seconds": build_s,
            "query_seconds": query_s,
            "query_latency_ms_per_query": query_s * 1000 / max(1, len(queries)),
            "ann_recall_at_k_vs_exact": len(pairs & exact_set) / max(1, len(exact_set)),
            **evaluate_candidate_route(ids, scores, truth_pairs, route_thresholds=route_thresholds,
                                       val_scores=val_scores, val_labels=val_labels),
        })
    return rows

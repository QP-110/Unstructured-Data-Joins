from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np
from scipy.stats import beta as beta_distribution


@dataclass(frozen=True)
class FiveSplitProtocol:
    """Object and pair membership for fit, early-stop, Platt, route, test splits."""

    objects: Mapping[str, tuple[set[str], set[str]]]
    pairs: Mapping[str, set[tuple[str, str]]]


SPLIT_NAMES = ("train_fit", "train_es", "train_platt", "val_route", "test_blind")


def validate_five_split_protocol(protocol: FiveSplitProtocol) -> dict:
    if set(protocol.objects) != set(SPLIT_NAMES) or set(protocol.pairs) != set(SPLIT_NAMES):
        raise ValueError(f"exactly these five splits are required: {SPLIT_NAMES}")
    overlaps: list[dict] = []
    for ix, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[ix + 1 :]:
            for side, side_i in (("left", 0), ("right", 1)):
                common = protocol.objects[a][side_i] & protocol.objects[b][side_i]
                if common:
                    overlaps.append({"kind": "object", "side": side, "a": a, "b": b, "count": len(common)})
            common_pairs = protocol.pairs[a] & protocol.pairs[b]
            if common_pairs:
                overlaps.append({"kind": "pair", "a": a, "b": b, "count": len(common_pairs)})
    if overlaps:
        raise ValueError(f"five-split protocol has object/pair overlap: {overlaps}")
    return {"valid": True, "split_names": list(SPLIT_NAMES), "overlap_count": 0}


def fixed_probability_grid() -> np.ndarray:
    return np.linspace(0.0, 1.0, 101, dtype=np.float64)


def clopper_pearson_upper(errors: int, trials: int, delta: float) -> float:
    if trials < 0 or errors < 0 or errors > trials or not 0 < delta < 1:
        raise ValueError("invalid binomial bound arguments")
    if trials == 0 or errors == trials:
        return 1.0
    return float(beta_distribution.ppf(1.0 - delta, errors + 1, trials - errors))


def select_ltt_thresholds(
    probs: np.ndarray,
    labels: np.ndarray,
    *,
    alpha_acc: float = 0.05,
    alpha_rej: float = 0.05,
    delta: float = 0.05,
    min_accept: int = 10,
) -> dict:
    """Fixed-grid LTT selector for accept-side FDR and reject-side FNR.

    Exhaustive data-independent fixed-grid scan with a uniform Bonferroni
    family-wise correction across both directional threshold families.
    """
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int8)
    if p.ndim != 1 or y.shape != p.shape or len(p) == 0:
        raise ValueError("probs and labels must be non-empty aligned vectors")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or np.any((y != 0) & (y != 1)):
        raise ValueError("probabilities must be in [0,1] and labels binary")
    if not (0 < alpha_acc < 1 and 0 < alpha_rej < 1 and 0 < delta < 1) or min_accept < 1:
        raise ValueError("risk levels and delta must be in (0,1)")
    grid = fixed_probability_grid()
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    d_each = delta / (2.0 * len(grid))

    tau_l, low_bound, low_delta = -1.0, 1.0, None
    for t in grid:
        mask = p <= t
        if not mask.any() or n_pos == 0:
            continue
        bound = clopper_pearson_upper(int(y[mask].sum()), n_pos, d_each)
        if bound <= alpha_rej:
            tau_l, low_bound, low_delta = float(t), bound, d_each

    tau_h, high_bound, high_delta = 2.0, 1.0, None
    for t in grid:
        mask = p >= t
        accepted = int(mask.sum())
        if accepted < min_accept or not n_neg:
            continue
        errors = int((1 - y[mask]).sum())
        bound = clopper_pearson_upper(errors, accepted, d_each)
        if bound <= alpha_acc and (tau_h == 2.0 or float(t) < tau_h):
            tau_h, high_bound, high_delta = float(t), bound, d_each
    if tau_l >= tau_h:
        tau_l, tau_h = -1.0, 2.0
    decisions = route_probabilities(p, tau_l, tau_h)
    accept = decisions == "accept"
    reject = decisions == "reject"
    accept_n = int(accept.sum())
    accept_fp = int(((1 - y) * accept).sum())
    reject_fn = int((y * reject).sum())
    fdr = accept_fp / max(1, accept_n)
    fnr = reject_fn / max(1, n_pos)
    fpr = accept_fp / max(1, n_neg)
    return {
        "tau_l": tau_l,
        "tau_h": tau_h,
        "fallback_all_review": tau_l == -1.0 and tau_h == 2.0,
        "alpha_acc": alpha_acc,
        "alpha_rej": alpha_rej,
        "delta": delta,
        "grid_size": len(grid),
        "grid_source": "fixed np.linspace(0.0, 1.0, 101)",
        "min_accept": min_accept,
        "d_each": d_each,
        "accept_fdr": fdr,
        "reject_fnr": fnr,
        "accept_fpr_diagnostic": fpr,
        "accept_count": accept_n,
        "reject_count": int(reject.sum()),
        "review_count": int((decisions == "review").sum()),
        "review_rate": float(np.mean(decisions == "review")),
        "accept_fdr_ucb": high_bound,
        "reject_fnr_ucb": low_bound,
        "accept_delta_at_selected": high_delta,
        "reject_delta_at_selected": d_each if low_delta is not None else None,
    }


def route_probabilities(probs: np.ndarray, tau_l: float, tau_h: float) -> np.ndarray:
    if tau_l >= tau_h:
        raise ValueError("thresholds must be non-overlapping")
    p = np.asarray(probs, dtype=np.float64)
    d = np.full(len(p), "review", dtype=object)
    d[p <= tau_l] = "reject"
    d[p >= tau_h] = "accept"
    return d


def empirical_bernstein_upper(values: np.ndarray, delta: float = 0.05) -> float:
    """Empirical-Bernstein upper bound for independent cluster-level [0,1] values."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or np.any((x < 0) | (x > 1)) or not 0 < delta < 1:
        raise ValueError("values must be a non-empty [0,1] vector and delta in (0,1)")
    n = len(x)
    log_term = math.log(3.0 / delta)
    variance = float(np.var(x, ddof=1)) if n > 1 else 0.25
    return min(1.0, float(x.mean() + math.sqrt(2.0 * variance * log_term / n) + 3.0 * log_term / n))


def cluster_risk_bounds(
    probs: np.ndarray,
    labels: np.ndarray,
    left_entity_ids: np.ndarray,
    tau_l: float,
    tau_h: float,
    delta: float = 0.05,
) -> dict:
    p, y, ids = np.asarray(probs), np.asarray(labels), np.asarray(left_entity_ids)
    if not (len(p) == len(y) == len(ids)):
        raise ValueError("cluster arrays must align")
    decisions = route_probabilities(p, tau_l, tau_h)
    unique = np.unique(ids)
    accept_values, reject_values = [], []
    for uid in unique:
        mask = ids == uid
        accepted = mask & (decisions == "accept")
        positives = mask & (y == 1)
        rejected_fn = mask & (decisions == "reject") & (y == 1)
        if accepted.any():
            accept_values.append(float(np.any((y[accepted] == 0))))
        if positives.any():
            reject_values.append(float(rejected_fn.any()))
    return {
        "independent_unit": "left_entity_cluster",
        "cluster_count": int(len(unique)),
        "accept_cluster_fdr_mean": float(np.mean(accept_values)) if accept_values else None,
        "accept_cluster_fdr_eb_ucb": empirical_bernstein_upper(np.asarray(accept_values), delta) if accept_values else 1.0,
        "accept_clusters": len(accept_values),
        "reject_cluster_fnr_mean": float(np.mean(reject_values)) if reject_values else None,
        "reject_cluster_fnr_eb_ucb": empirical_bernstein_upper(np.asarray(reject_values), delta) if reject_values else 1.0,
        "positive_clusters": len(reject_values),
    }


@dataclass
class ACIController:
    target_error: float = 0.05
    gamma: float = 0.02
    alpha_t: float | None = None
    batches_seen: int = 0
    audit_rate: float = 0.05

    def __post_init__(self) -> None:
        if not 0 < self.target_error < 1 or self.gamma <= 0 or not 0 < self.audit_rate <= 1:
            raise ValueError("target_error/audit_rate must be in range and gamma positive")
        if self.alpha_t is None:
            self.alpha_t = self.target_error

    def update_auto_decision_feedback(self, auto_errors: np.ndarray) -> float:
        """Update from audited errors among automatic accept/reject decisions only."""
        errors = np.asarray(auto_errors)
        if errors.ndim != 1 or len(errors) == 0 or np.any((errors != 0) & (errors != 1)):
            raise ValueError("auto_errors must be a non-empty binary vector from auto-decision rows")
        observed_error = float(np.mean(errors))
        self.alpha_t = float(np.clip(
            self.alpha_t + self.gamma * (self.target_error - observed_error), 0.005, 0.30
        ))
        self.batches_seen += 1
        return self.alpha_t

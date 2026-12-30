from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PNDebiasedParameters:
    positive_mean: float
    positive_std: float
    positive_q10: float
    eta: float
    kappa: float
    gamma: float


class ResidualCalibratorV3(nn.Module):
    """Residual adapter with an exactly identity epoch-zero mapping."""

    def __init__(self, dim: int, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(x))))
        return F.normalize(x + self.fc2(h), p=2, dim=-1)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("embeddings must be a finite 2-D array")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("embeddings must have non-zero rows")
    return x / norms


def adaptive_false_negative_parameters(
    raw_left: np.ndarray,
    raw_right: np.ndarray,
    positive_pairs: Iterable[tuple[int, int]],
    gamma: float = 0.5,
) -> PNDebiasedParameters:
    """Estimate the modality-specific false-negative similarity scale."""
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    left, right = _unit(raw_left), _unit(raw_right)
    pairs = list(positive_pairs)
    if not pairs:
        raise ValueError("at least one positive pair is required")
    if any(i < 0 or i >= len(left) or j < 0 or j >= len(right) for i, j in pairs):
        raise IndexError("positive pair index outside embedding pool")
    sims = np.asarray([left[i] @ right[j] for i, j in pairs], dtype=np.float64)
    mu, sigma = float(sims.mean()), float(sims.std(ddof=0))
    return PNDebiasedParameters(
        positive_mean=mu,
        positive_std=sigma,
        positive_q10=float(np.quantile(sims, 0.10)),
        eta=float(mu - gamma * sigma),
        kappa=float(max(0.02, 0.5 * sigma)),
        gamma=float(gamma),
    )


def pn_debiased_infonce(
    q: torch.Tensor,
    p: torch.Tensor,
    negatives: torch.Tensor,
    raw_similarity: torch.Tensor,
    eta: float,
    kappa: float,
    temperature: float = 0.12,
    use_debias: bool = True,
) -> torch.Tensor:
    """Per-negative downweighting inside the InfoNCE denominator."""
    if temperature <= 0 or kappa <= 0:
        raise ValueError("temperature and kappa must be positive")
    if q.ndim != 2 or p.shape != q.shape:
        raise ValueError("q and p must have shape [batch, dim]")
    if negatives.ndim != 3 or negatives.shape[0] != len(q) or negatives.shape[2] != q.shape[1]:
        raise ValueError("negatives must have shape [batch, count, dim]")
    if raw_similarity.shape != negatives.shape[:2]:
        raise ValueError("raw_similarity must have shape [batch, count]")

    pos_logits = (q * p).sum(dim=-1) / temperature
    neg_logits = torch.einsum("bmd,bd->bm", negatives, q) / temperature
    # Clamp only protects floating point underflow. The mathematical sigmoid
    # remains strictly between zero and one.
    if use_debias:
        weights = torch.sigmoid(-(raw_similarity - eta) / kappa).clamp_min(torch.finfo(q.dtype).tiny)
    else:
        weights = torch.ones_like(raw_similarity)
    log_denominator = torch.logsumexp(
        torch.cat([pos_logits[:, None], neg_logits + torch.log(weights)], dim=1), dim=1
    )
    return (log_denominator - pos_logits).mean()


def vector_anchor_loss(q: torch.Tensor, p: torch.Tensor, n: torch.Tensor,
                       raw_q: torch.Tensor, raw_p: torch.Tensor, raw_n: torch.Tensor) -> torch.Tensor:
    """Dimension-independent mean squared L2 drift per embedding vector."""
    pairs = ((q, raw_q), (p, raw_p), (n, raw_n))
    if any(a.shape != b.shape or a.ndim < 2 for a, b in pairs):
        raise ValueError("calibrated and raw embedding batches must have matching [..., dim] shapes")
    return sum((a - b).pow(2).sum(dim=-1).mean() for a, b in pairs) / 3.0


def train_calibrator_v3(
    train_left: np.ndarray,
    train_right: np.ndarray,
    train_positive_pairs: set[tuple[int, int]],
    *,
    negative_pool_mode: str = "inductive",
    monitor_left: np.ndarray | None = None,
    monitor_right: np.ndarray | None = None,
    monitor_positive_pairs: set[tuple[int, int]] | None = None,
    gamma: float = 0.5,
    use_pn_debiased: bool = True,
    top_m_neg: int = 24,
    hidden_dim: int = 64,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 3e-4,
    temperature: float = 0.12,
    lambda_reg: float = 0.5,
    patience: int = 5,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[ResidualCalibratorV3, dict]:
    """Train strictly on supplied train arrays. Monitor vectors are evaluation-only."""
    if negative_pool_mode != "inductive":
        raise ValueError("v3 permits only the inductive negative pool")
    if top_m_neg < 1 or epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("top_m_neg, epochs, batch_size, patience must be positive")
    if (monitor_left is None) != (monitor_right is None):
        raise ValueError("monitor_left and monitor_right must be supplied together")
    if monitor_left is not None and not monitor_positive_pairs:
        raise ValueError("monitor_positive_pairs must be non-empty with monitor arrays")

    left, right = _unit(train_left), _unit(train_right)
    pairs = sorted(train_positive_pairs)
    if not pairs:
        raise ValueError("train_positive_pairs must be non-empty")
    if any(i < 0 or i >= len(left) or j < 0 or j >= len(right) for i, j in pairs):
        raise IndexError("training pair index outside inductive train pool")
    params = adaptive_false_negative_parameters(left, right, pairs, gamma=gamma)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ResidualCalibratorV3(left.shape[1], hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
    L = torch.as_tensor(left, dtype=torch.float32, device=device)
    R = torch.as_tensor(right, dtype=torch.float32, device=device)
    pair_by_left: dict[int, set[int]] = {}
    for i, j in pairs:
        pair_by_left.setdefault(i, set()).add(j)
    effective_top_m = min(top_m_neg, min(len(right) - len(pos_js) for pos_js in pair_by_left.values()))
    if effective_top_m < 1:
        raise ValueError("training queries have no available inductive negatives")
    xmon_l = None if monitor_left is None else torch.as_tensor(_unit(monitor_left), dtype=torch.float32, device=device)
    xmon_r = None if monitor_right is None else torch.as_tensor(_unit(monitor_right), dtype=torch.float32, device=device)

    def monitor_recall() -> float | None:
        if xmon_l is None or not monitor_positive_pairs:
            return None
        with torch.no_grad():
            a, b = model(xmon_l), model(xmon_r)
            sims = (a @ b.T).cpu().numpy()
        hit = 0
        for i, row in enumerate(sims):
            top = set(np.argsort(-row, kind="mergesort")[: min(10, len(row))].tolist())
            hit += sum(1 for li, rj in monitor_positive_pairs if li == i and rj in top)
        return hit / len(monitor_positive_pairs)

    best_state, best_metric, best_epoch, stale = deepcopy(model.state_dict()), monitor_recall(), 0, 0
    loss_history: list[float] = []
    for epoch in range(1, epochs + 1):
        model.eval()
        with torch.no_grad():
            cal_l, cal_r = model(L), model(R)
            sim = (cal_l @ cal_r.T).cpu().numpy()
        groups: list[tuple[int, int, list[int]]] = []
        for li, pos_js in pair_by_left.items():
            order = np.argsort(-sim[li], kind="mergesort")
            negs = [int(j) for j in order if int(j) not in pos_js][:effective_top_m]
            if len(negs) == effective_top_m:
                for pj in sorted(pos_js):
                    groups.append((li, pj, negs))
        if not groups:
            raise ValueError("no training group has enough inductive negatives")
        rng.shuffle(groups)
        model.train()
        losses = []
        for start in range(0, len(groups), batch_size):
            batch = groups[start : start + batch_size]
            ai = torch.tensor([x[0] for x in batch], device=device)
            pi = torch.tensor([x[1] for x in batch], device=device)
            ni = torch.tensor([x[2] for x in batch], device=device)
            q, p, n = model(L[ai]), model(R[pi]), model(R[ni])
            raw_sim = (L[ai, None, :] * R[ni]).sum(dim=-1)
            contrast = pn_debiased_infonce(
                q, p, n, raw_sim, params.eta, params.kappa, temperature, use_debias=use_pn_debiased
            )
            anchor = vector_anchor_loss(q, p, n, L[ai], R[pi], R[ni])
            loss = contrast + lambda_reg * anchor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        loss_history.append(float(np.mean(losses)))
        metric = monitor_recall()
        if metric is not None and (best_metric is None or metric > best_metric + 1e-12):
            best_metric, best_state, best_epoch, stale = metric, deepcopy(model.state_dict()), epoch, 0
        elif metric is not None:
            stale += 1
            if stale >= patience:
                break
        else:
            best_state, best_epoch = deepcopy(model.state_dict()), epoch
    if xmon_l is not None:
        model.load_state_dict(best_state)
    audit = {
        "negative_pool_mode": negative_pool_mode,
        "negative_pool_left_size": len(left),
        "negative_pool_right_size": len(right),
        "train_positive_count": len(pairs),
        "pn_debiased": params.__dict__,
        "use_pn_debiased": use_pn_debiased,
        "temperature": temperature,
        "lambda_reg": lambda_reg,
        "top_m_neg": top_m_neg,
        "effective_top_m_neg": effective_top_m,
        "best_epoch": best_epoch,
        "monitor_best_r10": best_metric,
        "epochs_run": len(loss_history),
        "loss_history": loss_history,
        "fc2_zero_initialized": True,
    }
    return model, audit


def apply_calibrator_v3(model: ResidualCalibratorV3, embeddings: np.ndarray, device: str = "cpu") -> np.ndarray:
    model = model.to(device).eval()
    with torch.no_grad():
        x = torch.as_tensor(_unit(embeddings), dtype=torch.float32, device=device)
        return model(x).cpu().numpy()

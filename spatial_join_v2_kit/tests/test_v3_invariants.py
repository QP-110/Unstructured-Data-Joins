from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v3.calibrator_v3 import (
    ResidualCalibratorV3,
    adaptive_false_negative_parameters,
    pn_debiased_infonce,
    vector_anchor_loss,
)
from spatial_join_v3.routing_v3 import (
    ACIController,
    FiveSplitProtocol,
    fixed_probability_grid,
    select_ltt_thresholds,
    validate_five_split_protocol,
)
from spatial_join_v3.ann_pipeline_v3 import exact_topk


def test_five_split_protocol_has_zero_object_and_pair_overlap() -> None:
    names = ("train_fit", "train_es", "train_platt", "val_route", "test_blind")
    objects = {name: ({f"L{name}"}, {f"R{name}"}) for name in names}
    pairs = {name: {(f"L{name}", f"R{name}")} for name in names}
    result = validate_five_split_protocol(FiveSplitProtocol(objects, pairs))
    assert result["valid"] and result["overlap_count"] == 0
    bad = dict(objects)
    bad["test_blind"] = (set(objects["train_fit"][0]), {"Rtest"})
    with pytest.raises(ValueError, match="overlap"):
        validate_five_split_protocol(FiveSplitProtocol(bad, pairs))


def test_zero_initialized_residual_is_exact_identity_after_normalization() -> None:
    torch.manual_seed(4)
    model = ResidualCalibratorV3(7, hidden_dim=5, dropout=0.0).eval()
    x = torch.randn(9, 7)
    y = model(x)
    expected = torch.nn.functional.normalize(x, dim=-1)
    assert torch.count_nonzero(model.fc2.weight).item() == 0
    assert torch.count_nonzero(model.fc2.bias).item() == 0
    assert torch.allclose(y, expected, atol=0, rtol=0)


def test_fixed_grid_and_safe_no_feasible_fallback() -> None:
    grid = fixed_probability_grid()
    assert len(grid) == 101 and grid[0] == 0 and grid[-1] == 1
    probs = np.asarray([0.0, 1.0])
    labels = np.asarray([0, 1])
    out = select_ltt_thresholds(probs, labels, alpha_acc=0.01, alpha_rej=0.01, delta=0.05)
    assert out["grid_size"] == 101
    assert out["tau_l"] == -1.0 and out["tau_h"] == 2.0
    assert out["fallback_all_review"] is True


def test_pn_debiased_is_per_negative_and_has_finite_gradients() -> None:
    q = torch.tensor([[1.0, 0.0]], requires_grad=True)
    p = torch.tensor([[0.8, 0.6]], requires_grad=True)
    neg = torch.tensor([[[0.99, 0.1], [0.0, 1.0]]], requires_grad=True)
    raw = torch.tensor([[0.99, 0.0]])
    loss = pn_debiased_infonce(q, p, neg, raw, eta=0.7, kappa=0.1, temperature=0.2)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(q.grad).all() and torch.isfinite(p.grad).all() and torch.isfinite(neg.grad).all()
    assert torch.count_nonzero(p.grad).item() > 0
    w = torch.sigmoid(-(raw - 0.7) / 0.1)
    assert 0 < float(w[0, 0]) < float(w[0, 1]) < 1


def test_adaptive_parameters_derive_from_positive_distribution() -> None:
    left = np.asarray([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    right = np.asarray([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    params = adaptive_false_negative_parameters(left, right, {(0, 0), (1, 1), (2, 2)}, gamma=0.5)
    assert params.eta == pytest.approx(params.positive_mean - 0.5 * params.positive_std)
    assert params.kappa == pytest.approx(max(0.02, 0.5 * params.positive_std))
    assert params.positive_q10 <= params.positive_mean


def test_aci_updates_from_auto_decision_feedback() -> None:
    ctl = ACIController(target_error=0.05, gamma=0.1)
    before = ctl.alpha_t
    ctl.update_auto_decision_feedback(np.asarray([1, 0, 1]))
    assert ctl.alpha_t < before
    assert ctl.batches_seen == 1


def test_anchor_loss_is_vector_scaled_at_512_dimensions() -> None:
    x = torch.zeros((3, 512)); x[:, 0] = 1.0
    y = torch.zeros((3, 512)); y[:, 0] = 0.3; y[:, 1] = np.sqrt(1 - 0.3**2)
    loss = vector_anchor_loss(x, x, x, y, y, y)
    assert float(loss) == pytest.approx(2 * (1 - 0.3), abs=1e-6)
    assert float(loss) > 1.0  # dimension averaging would incorrectly be about 0.0027


def test_ltt_full_scan_finds_non_degenerate_accept_threshold() -> None:
    probs = np.concatenate([np.full(100, 0.99), np.full(900, 0.2)])
    labels = np.concatenate([np.ones(100, dtype=np.int8), np.zeros(900, dtype=np.int8)])
    out = select_ltt_thresholds(probs, labels, alpha_acc=0.10, alpha_rej=0.05, min_accept=10)
    assert out["tau_h"] < 1.0
    assert out["accept_count"] >= 10
    assert out["grid_size"] == 101


def test_aci_zero_auto_errors_does_not_tighten_alpha() -> None:
    ctl = ACIController(target_error=0.05, gamma=0.1)
    before = ctl.alpha_t
    updated = ctl.update_auto_decision_feedback(np.zeros(20, dtype=np.int8))
    assert updated > before
    assert updated == pytest.approx(0.055)


def test_exact_topk_cuda_backend_matches_cpu_and_concatenates_batches() -> None:
    rng = np.random.default_rng(3)
    queries, database = rng.normal(size=(5, 12)).astype(np.float32), rng.normal(size=(31, 12)).astype(np.float32)
    ids, scores, _ = exact_topk(queries, database, 4, device="cuda", batch_size=2)
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    d = database / np.linalg.norm(database, axis=1, keepdims=True)
    reference = q @ d.T
    assert ids.shape == scores.shape == (5, 4)
    for i in range(len(queries)):
        assert set(ids[i]) == set(np.argsort(-reference[i], kind="stable")[:4])


def test_all_v3_result_jsons_follow_summary_schema() -> None:
    root = Path(__file__).resolve().parents[1] / "results_v3"
    paths = list(root.glob("*.json")) if root.exists() else []
    if not paths:
        pytest.skip("offline experiment summaries have not been generated yet")
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        json.dumps(data, allow_nan=False)
        assert "mean" in data and "sample_std" in data and "per_seed" in data, path.name
        assert "paired_tests" in data, path.name
        for test in data["paired_tests"].values():
            if isinstance(test, dict) and "p_value" in test:
                assert "ci95" in test, path.name
                assert test["p_value"] is not None, path.name

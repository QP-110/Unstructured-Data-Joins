"""Pet single-factor study. Transductive row is a leakage control only."""
from copy import deepcopy
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
from run_v4_routing_baselines import Dataset, SEEDS, train_calibrator_v3
from run_v4_pn_noise_ablation import evaluate, summary, save
from spatial_join_v3.calibrator_v3 import (
    ResidualCalibratorV3, _unit, adaptive_false_negative_parameters,
    vector_anchor_loss, pn_debiased_infonce,
)

class PlainMLP(ResidualCalibratorV3):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # Without the skip path, zero output cannot be unit normalized.
        self.fc2.reset_parameters()

    def forward(self,x):
        return F.normalize(self.fc2(self.drop(F.gelu(self.norm(self.fc1(x))))),dim=-1)


# Local copy of the v3 training loop for MLP and fixed mining only.
def variant_trainer(
    train_left: np.ndarray,
    train_right: np.ndarray,
    train_positive_pairs: set[tuple[int, int]],
    *,
    variant: str,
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
    cls=PlainMLP if variant=="mlp_no_residual" else ResidualCalibratorV3
    model=cls(left.shape[1], hidden_dim=hidden_dim).to(device)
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
        if epoch==1 or variant!="fixed_negatives":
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
        "fc2_zero_initialized": variant!="mlp_no_residual",
    }
    return model, audit



def main():
    assert torch.cuda.is_available()
    d=Dataset()
    names=("anchor","mlp_no_residual","fixed_negatives","no_early_stopping","no_anchor","transductive_pool")
    pending=[]
    for name in names:
        for seed in SEEDS:
            d.check()
            trainer=train_calibrator_v3
            if name in ("fixed_negatives","mlp_no_residual"):
                trainer=partial(variant_trainer,variant=name)
            if name=="transductive_pool":
                # Only the right mining pool changes. Keep fit indices as a prefix.
                extra=sorted(set(range(len(d.raw[1])))-set(d.ix["train_fit"][1]))
                def trainer(left,right,pairs,**kw):
                    pool=np.vstack((right,d.raw[1][extra]))
                    assert len(pool)==len(d.raw[1])
                    return train_calibrator_v3(left,pool,pairs,**kw)
            z,audit=d.train(seed,trainer=trainer,monitor=name!="no_early_stopping",
                            use_pn_debiased=False,lambda_reg=0. if name=="no_anchor" else .5)
            assert audit["negative_pool_right_size"]==(len(d.raw[1]) if name=="transductive_pool" else len(d.ids["train_fit"][1]))
            if name=="no_early_stopping":
                assert audit["epochs_run"]==30
            pending.append((name,seed,z,audit))
            print(name,seed,audit["best_epoch"])
    def score(truth):
        out={}
        for variant in names:
            recs=[]
            for name,seed,z,audit in pending:
                if name==variant:
                    recs.append(dict(seed=seed,best_epoch=audit["best_epoch"],pool_size=audit["negative_pool_right_size"],
                                     val_route=evaluate(d,z,"val_route",d.pos["val_route"]),
                                     test_blind=evaluate(d,z,"test_blind",truth)))
            out[variant]=dict(leakage_control=variant=="transductive_pool",per_seed=recs,
                              stats={s:summary([r[s] for r in recs]) for s in ("val_route","test_blind")})
        return out
    save("pet_five_split_ablation",dict(seeds=SEEDS,variants=d.final_score(score),
         protocol="Disjoint memberships. Transductive control alone mines all right vectors without held-out labels."))

if __name__=="__main__":
    main()

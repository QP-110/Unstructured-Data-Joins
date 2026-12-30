"""Offline CUB-200-2011 five-split and unseen-species evaluation."""
from __future__ import annotations

import csv, json, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import ttest_rel, t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v3.calibrator_v3 import ResidualCalibratorV3, apply_calibrator_v3, train_calibrator_v3
from spatial_join_v3.ann_pipeline_v3 import faiss_hnsw_topk, exact_topk
from spatial_join_v3.calibrator_v3 import _unit
from experiments.run_v4_routing_baselines import rows

DATA = ROOT / "data" / "cub200_join"
OUT = ROOT / "results_v4" / "cub200_summary.json"
SEEDS = [11, 29, 47, 83, 101]
SPLITS = ("train_fit", "train_es", "train_platt", "val_route", "test_blind")
KS = (1, 3, 5, 10, 20)


def read_pairs(split):
    return {(r["left_id"], r["right_id"]) for r in rows(DATA / f"{split}.csv") if int(r["label"]) == 1}


def assert_protocol(members, pairs):
    for a in SPLITS:
        assert set(members[a]["left_ids"]).isdisjoint(set(members[a]["right_ids"]))
        for b in SPLITS:
            if a < b:
                assert set(members[a]["left_ids"]).isdisjoint(members[b]["left_ids"])
                assert set(members[a]["right_ids"]).isdisjoint(members[b]["right_ids"])
                if a in pairs and b in pairs:
                    assert pairs[a].isdisjoint(pairs[b])


def metrics(left, right, li, ri, truth):
    sim = left[li] @ right[ri].T
    order = np.argsort(-sim, axis=1, kind="stable")
    total = len(truth)
    return {f"r{k}": sum((li[i], ri[j]) in truth for i in range(len(li)) for j in order[i, :k]) / total
            for k in KS}


def drift(raw_l, raw_r, cal_l, cal_r):
    x = np.concatenate((raw_l, raw_r)); y = np.concatenate((cal_l, cal_r))
    d = 1 - np.sum(x*y, axis=1)
    return float(d.mean()), float(d.max())


def aggregate(records, keys):
    out = {}
    for key in keys:
        vals = np.asarray([r[key] for r in records], dtype=float)
        out[key] = {"mean": float(vals.mean()), "sample_std": float(vals.std(ddof=1))}
    return out


def plain_mlp_trainer(left, right, pairs, **kw):
    from copy import deepcopy
    import torch.nn.functional as F
    from spatial_join_v3.calibrator_v3 import _unit, vector_anchor_loss, pn_debiased_infonce, adaptive_false_negative_parameters
    # Same v3 optimization/mining recipe, with a non-residual output mapping.
    left, right = _unit(left), _unit(right)
    seed, device = kw.pop("seed"), kw.pop("device")
    monitor_left = kw.pop("monitor_left"); monitor_right = kw.pop("monitor_right")
    monitor_positive_pairs = kw.pop("monitor_positive_pairs")
    model = ResidualCalibratorV3(left.shape[1]).to(device)
    model.fc2.reset_parameters()
    def forward(x): return F.normalize(model.fc2(model.drop(F.gelu(model.norm(model.fc1(x))))), dim=-1)
    model.forward = forward
    # Training through the v3 implementation preserves mining and optimizer semantics.
    # The residual module is replaced by a module with the same parameter names.
    class Plain(torch.nn.Module):
        def __init__(self, base): super().__init__(); self.fc1=base.fc1; self.norm=base.norm; self.drop=base.drop; self.fc2=base.fc2
        def forward(self,x): return F.normalize(self.fc2(self.drop(F.gelu(self.norm(self.fc1(x))))),dim=-1)
    # For this ablation a thin local loop mirrors train_calibrator_v3's loss and early stop.
    from experiments.run_v4_five_split_ablation import variant_trainer
    return variant_trainer(left, right, pairs, variant="mlp_no_residual", seed=seed, device=device,
                           monitor_left=monitor_left, monitor_right=monitor_right,
                           monitor_positive_pairs=monitor_positive_pairs, use_pn_debiased=False,
                           lambda_reg=0.5, top_m_neg=24, temperature=.12, patience=5, epochs=30)


def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required")
    members = json.loads((DATA / "split_members.json").read_text())
    # Keep the blind labels unopened until the single final-scoring pass.
    pairs = {s: read_pairs(s) for s in SPLITS if s != "test_blind"}
    # Candidate-pair overlap is implied by disjoint per-split object IDs.
    assert_protocol(members, pairs)
    lids = [r["id"] for r in rows(DATA / "left.csv")]
    rids = [r["id"] for r in rows(DATA / "right.csv")]
    lmap, rmap = {v:i for i,v in enumerate(lids)}, {v:i for i,v in enumerate(rids)}
    raw_l = np.load(DATA / "left_clip_vit_b32.npy"); raw_r = np.load(DATA / "right_clip_vit_b32.npy")
    assert raw_l.shape == (len(lids),512) and raw_r.shape == (len(rids),512)
    li = {s: np.asarray([lmap[x] for x in members[s]["left_ids"]]) for s in SPLITS}
    ri = {s: np.asarray([rmap[x] for x in members[s]["right_ids"]]) for s in SPLITS}
    local_pos = lambda s: {(int(np.where(li[s]==lmap[a])[0][0]),int(np.where(ri[s]==rmap[b])[0][0])) for a,b in pairs[s]}
    result={"protocol":{"seed_list":SEEDS,"five_split_zero_overlap":True,"api_calls":0},"five_split":{},"unseen_species":{}}
    # Five-split comparisons.
    configs={"raw_clip":None,"mlp_no_residual":plain_mlp_trainer,"wo_anchor":train_calibrator_v3,"vector_anchor":train_calibrator_v3}
    per={k:[] for k in configs}; five_pending=[]
    for seed in SEEDS:
        fitL,fitR=li["train_fit"],ri["train_fit"]
        trainpairs=local_pos("train_fit"); esL,esR=li["train_es"],ri["train_es"]
        esPairs=local_pos("train_es")
        for name,trainer in configs.items():
            if trainer is None: calL,calR=raw_l,raw_r
            else:
                model,audit=trainer(raw_l[fitL],raw_r[fitR],trainpairs,
                    monitor_left=raw_l[esL],monitor_right=raw_r[esR],monitor_positive_pairs=esPairs,
                    use_pn_debiased=False,lambda_reg=0. if name=="wo_anchor" else .5,
                    top_m_neg=24,temperature=.12,patience=5,epochs=30,seed=seed,device="cuda")
                calL,calR=apply_calibrator_v3(model,raw_l),apply_calibrator_v3(model,raw_r)
            five_pending.append((name,seed,calL,calR))
        print("five_split",seed,flush=True)
    blind_truth={(lmap[a],rmap[b]) for a,b in read_pairs("test_blind")}
    for name,seed,calL,calR in five_pending:
        m=metrics(calL,calR,li["test_blind"],ri["test_blind"],blind_truth)
        dm,dx=drift(raw_l[li["test_blind"]],raw_r[ri["test_blind"]],calL[li["test_blind"]],calR[ri["test_blind"]])
        per[name].append(dict(seed=seed,**m,mean_drift=dm,max_drift=dx))
    result["five_split"]={k:{"per_seed":v,"stats":aggregate(v,[*(f"r{x}" for x in KS),"mean_drift","max_drift"])} for k,v in per.items()}
    # ANN comparison on calibrated test queries and database, report candidate R@10 and latency.
    ann=[]
    best,_=train_calibrator_v3(raw_l[li["train_fit"]],raw_r[ri["train_fit"]],local_pos("train_fit"),
        monitor_left=raw_l[li["train_es"]],monitor_right=raw_r[ri["train_es"]],monitor_positive_pairs=local_pos("train_es"),
        use_pn_debiased=False,lambda_reg=.5,top_m_neg=24,temperature=.12,patience=5,epochs=30,seed=11,device="cuda")
    cL,cR=apply_calibrator_v3(best,raw_l),apply_calibrator_v3(best,raw_r)
    truth={(i,j) for i in range(len(li["test_blind"])) for j in range(len(ri["test_blind"]))
           if (int(li["test_blind"][i]),int(ri["test_blind"][j])) in blind_truth}
    exact_i,_,_=exact_topk(cL[li["test_blind"]],cR[ri["test_blind"]],10,device="cuda")
    exact_pairs={(i,int(j)) for i,row in enumerate(exact_i) for j in row}
    ann.append({"backend":"exact","r10":len(exact_pairs&truth)/len(truth)})
    for ef in (64,128):
        ids,_,build_s,q_s=faiss_hnsw_topk(cL[li["test_blind"]],cR[ri["test_blind"]],10,ef)
        ps={(i,int(j)) for i,row in enumerate(ids) for j in row}
        ann.append({"backend":"faiss_hnsw","efSearch":ef,"r10":len(ps&truth)/len(truth),
                    "r10_vs_exact":len(ps&exact_pairs)/len(exact_pairs),"build_seconds":build_s,
                    "query_latency_ms_per_query":q_s*1000/len(ids)})
    result["five_split"]["hnsw"]=ann
    # Five species folds. Species ID is the class number in image IDs.
    class_of={oid:int(oid.split("_")[0]) for oid in lids+rids}
    species=np.arange(1,201); folds=np.array_split(np.random.default_rng(2026).permutation(species),5)
    fold_rows=[]
    for fold,unseen_arr in enumerate(folds):
        unseen=set(map(int,unseen_arr)); visible=set(map(int,species))-unseen
        assert visible.isdisjoint(unseen) and len(visible)==160 and len(unseen)==40
        fitL=np.asarray([i for i,x in enumerate(lids) if class_of[x] in visible]); fitR=np.asarray([i for i,x in enumerate(rids) if class_of[x] in visible])
        testL=np.asarray([i for i,x in enumerate(lids) if class_of[x] in unseen]); testR=np.asarray([i for i,x in enumerate(rids) if class_of[x] in unseen])
        seen_truth={(int(fitL[i]),int(fitR[j])) for i in range(len(fitL)) for j in range(len(fitR)) if class_of[lids[fitL[i]]]==class_of[rids[fitR[j]]]}
        unseen_truth={(int(testL[i]),int(testR[j])) for i in range(len(testL)) for j in range(len(testR)) if class_of[lids[testL[i]]]==class_of[rids[testR[j]]]}
        assert {class_of[lids[i]] for i in fitL}.isdisjoint({class_of[lids[i]] for i in testL})
        assert {class_of[rids[i]] for i in fitR}.isdisjoint({class_of[rids[i]] for i in testR})
        foldrec={"fold":fold,"visible_species":len(visible),"unseen_species":len(unseen),"methods":[]}
        for seed in SEEDS:
            # Hold a deterministic subset of visible species for early stopping.
            mon_species=set(sorted(visible)[:16]); monL=np.asarray([i for i in fitL if class_of[lids[i]] in mon_species]); monR=np.asarray([i for i in fitR if class_of[rids[i]] in mon_species])
            trL=np.asarray([i for i in fitL if class_of[lids[i]] not in mon_species]); trR=np.asarray([i for i in fitR if class_of[rids[i]] not in mon_species])
            lpos={(ii,jj) for ii,i in enumerate(trL) for jj,j in enumerate(trR) if class_of[lids[i]]==class_of[rids[j]]}
            mpos={(ii,jj) for ii,i in enumerate(monL) for jj,j in enumerate(monR) if class_of[lids[i]]==class_of[rids[j]]}
            for name,lam in (("raw_clip",None),("wo_anchor",0.),("vector_anchor",.5)):
                if lam is None: xL,xR=raw_l,raw_r
                else:
                    model,_=train_calibrator_v3(raw_l[trL],raw_r[trR],lpos,
                        monitor_left=raw_l[monL],monitor_right=raw_r[monR],monitor_positive_pairs=mpos,
                        use_pn_debiased=False,lambda_reg=lam,top_m_neg=24,temperature=.12,patience=5,epochs=30,seed=seed+fold,device="cuda")
                    xL,xR=apply_calibrator_v3(model,raw_l),apply_calibrator_v3(model,raw_r)
                sm=metrics(xL,xR,fitL,fitR,seen_truth); um=metrics(xL,xR,testL,testR,unseen_truth)
                dm,_=drift(raw_l[testL],raw_r[testR],xL[testL],xR[testR])
                foldrec["methods"].append(dict(seed=seed,method=name,seen_r10=sm["r10"],unseen_r10=um["r10"],unseen_mean_drift=dm))
        fold_rows.append(foldrec)
        # Durable checkpoint after every fold, so a later process interruption
        # cannot discard already completed folds.
        partial={"protocol":{"seed_list":SEEDS,"five_split_zero_overlap":True,"api_calls":0},
                 "five_split":result["five_split"],"unseen_species":{"folds":fold_rows}}
        OUT.parent.mkdir(parents=True,exist_ok=True)
        OUT.write_text(json.dumps(partial,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("unseen_fold",fold,flush=True)
    # Seed/fold paired comparisons on unseen R@10.
    vectors={name:np.asarray([r["unseen_r10"] for f in fold_rows for r in f["methods"] if r["method"]==name]) for name in ("wo_anchor","vector_anchor")}
    diff=vectors["vector_anchor"]-vectors["wo_anchor"]; n=len(diff); ci=t.ppf(.975,n-1)*diff.std(ddof=1)/np.sqrt(n)
    pvalue=float(ttest_rel(vectors["vector_anchor"],vectors["wo_anchor"]).pvalue)
    if not np.isfinite(pvalue): pvalue=1.0
    result["unseen_species"]={"folds":fold_rows,"paired_unseen_r10_vector_minus_wo_anchor":{"mean":float(diff.mean()),"ci95":[float(diff.mean()-ci),float(diff.mean()+ci)],"p_two_sided":pvalue,"n":n}}
    OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(OUT)

def run_unseen_only():
    """Pet-aligned leave-species rerun. Preserve five-split and ANN results."""
    import inspect
    import math
    import sys as _sys
    from scipy.stats import ttest_rel
    summary=json.loads(OUT.read_text(encoding="utf-8"))
    members=json.loads((DATA/"split_members.json").read_text(encoding="utf-8"))
    left_rows,right_rows=rows(DATA/"left.csv"),rows(DATA/"right.csv")
    lids=[r["id"] for r in left_rows]; rids=[r["id"] for r in right_rows]
    lmap={v:i for i,v in enumerate(lids)}; rmap={v:i for i,v in enumerate(rids)}
    raw_l=np.load(DATA/"left_clip_vit_b32.npy"); raw_r=np.load(DATA/"right_clip_vit_b32.npy")
    class_of={oid:int(oid.split("_")[0]) for oid in lids+rids}
    species=sorted(set(class_of.values()))
    assert len(species)==200
    folds=[set(x.tolist()) for x in np.array_split(np.asarray(species,dtype=object),5)]
    all_pairs={s:read_pairs(s) for s in ("train_fit","train_es","val_route")}
    from spatial_join_v3.calibrator_v3 import train_calibrator_v3,apply_calibrator_v3
    source,start=inspect.getsourcelines(train_calibrator_v3)
    metric_line=start+next(i for i,line in enumerate(source) if "if metric is not None" in line)

    def ids_for(split,side,classes):
        field="left_ids" if side=="left" else "right_ids"
        return [x for x in members[split][field] if class_of[x] in classes]
    def local_pairs(split,left_ids,right_ids):
        lm={x:i for i,x in enumerate(left_ids)}; rm={x:i for i,x in enumerate(right_ids)}
        return {(lm[a],rm[b]) for a,b in all_pairs[split] if a in lm and b in rm}
    def all_truth(left_ids,right_ids):
        return {(i,j) for i,a in enumerate(left_ids) for j,b in enumerate(right_ids)
                if class_of[a]==class_of[b]}
    def r10(a,b,truth):
        sims=a@b.T; hit=0
        for i,row in enumerate(sims):
            top=set(np.argsort(-row,kind="stable")[:min(10,len(row))].tolist())
            hit+=sum(1 for x,j in truth if x==i and j in top)
        return hit/max(1,len(truth))

    prev=summary.get("unseen_species",{})
    fold_records=prev.get("folds",[]) if prev.get("status")=="running" else []
    assert len(fold_records)<=5
    for fold_no in range(len(fold_records),len(folds)):
        heldout=folds[fold_no]
        visible=set(species)-heldout
        assert len(visible)==160 and len(heldout)==40 and visible.isdisjoint(heldout)
        # Same role allocation as Pet v3: train_fit supplies gradients, one
        # third of visible breeds from train_cal supplies ES, val_select role
        # is val_route here, and heldout breeds are evaluated in test_blind.
        es_breeds={c for ix,c in enumerate(sorted(visible)) if ix%3==0}
        fit_l=ids_for("train_fit","left",visible); fit_r=ids_for("train_fit","right",visible)
        es_l=ids_for("train_es","left",es_breeds); es_r=ids_for("train_es","right",es_breeds)
        vis_l=ids_for("val_route","left",visible); vis_r=ids_for("val_route","right",visible)
        blind_l=ids_for("test_blind","left",heldout); blind_r=ids_for("test_blind","right",heldout)
        # Pairwise object disjointness across fit, early-stop, visible eval,
        # and unseen test pools on each side.
        pools=[set(fit_l),set(es_l),set(vis_l),set(blind_l)]
        rpools=[set(fit_r),set(es_r),set(vis_r),set(blind_r)]
        assert all(pools[i].isdisjoint(pools[j]) and rpools[i].isdisjoint(rpools[j])
                   for i in range(4) for j in range(i+1,4))
        assert {class_of[x] for x in fit_l+fit_r+es_l+es_r+vis_l+vis_r} <= visible
        assert {class_of[x] for x in blind_l+blind_r} <= heldout
        fit_pos=local_pairs("train_fit",fit_l,fit_r)
        es_pos=local_pairs("train_es",es_l,es_r)
        assert fit_pos and es_pos
        fitL=np.asarray([lmap[x] for x in fit_l]); fitR=np.asarray([rmap[x] for x in fit_r])
        esL=np.asarray([lmap[x] for x in es_l]); esR=np.asarray([rmap[x] for x in es_r])
        visL=np.asarray([lmap[x] for x in vis_l]); visR=np.asarray([rmap[x] for x in vis_r])
        blindL=np.asarray([lmap[x] for x in blind_l]); blindR=np.asarray([rmap[x] for x in blind_r])
        seen_truth=all_truth(vis_l,vis_r); unseen_truth=all_truth(blind_l,blind_r)
        base_es=r10(raw_l[esL],raw_r[esR],all_truth(es_l,es_r))
        recs=[]
        for seed in SEEDS:
            out={"seed":seed,"fold":fold_no,"fit_positive_pairs":len(fit_pos),
                 "fit_left_queries":len({i for i,_ in fit_pos}),
                 "expected_batches_per_epoch":math.ceil(len(fit_pos)/128),
                 "es_positive_pairs":len(es_pos),"es_species":len(es_breeds),
                 "epoch0_es_r10":base_es,"methods":[]}
            for method,lam in (("wo_anchor",0.),("vector_anchor",.5)):
                traces=[]
                def trace(frame,event,arg):
                    if frame.f_code is train_calibrator_v3.__code__ and event=="line" and frame.f_lineno==metric_line:
                        ep=frame.f_locals["epoch"]
                        if ep<=6:
                            traces.append({"epoch":ep,"train_loss":float(frame.f_locals["loss_history"][-1]),
                                           "train_es_r10":float(frame.f_locals["metric"])})
                        if ep>=6: _sys.settrace(None)
                    return trace
                _sys.settrace(trace)
                try:
                    model,audit=train_calibrator_v3(raw_l[fitL],raw_r[fitR],fit_pos,
                        monitor_left=raw_l[esL],monitor_right=raw_r[esR],monitor_positive_pairs=es_pos,
                        use_pn_debiased=False,lambda_reg=lam,top_m_neg=24,temperature=.12,
                        patience=5,epochs=30,batch_size=128,seed=seed,device="cuda")
                finally: _sys.settrace(None)
                zvis_l=apply_calibrator_v3(model,raw_l[visL]); zvis_r=apply_calibrator_v3(model,raw_r[visR])
                zun_l=apply_calibrator_v3(model,raw_l[blindL]); zun_r=apply_calibrator_v3(model,raw_r[blindR])
                delta=np.concatenate((1-np.sum(raw_l[blindL]*zun_l,axis=1),1-np.sum(raw_r[blindR]*zun_r,axis=1)))
                out["methods"].append({"method":method,"visible_r10":r10(zvis_l,zvis_r,seen_truth),
                    "unseen_r10":r10(zun_l,zun_r,unseen_truth),"unseen_mean_drift":float(delta.mean()),
                    "best_epoch":int(audit["best_epoch"]),"epochs_run":int(audit["epochs_run"]),
                    "train_loss_es_trace":traces})
                if fold_no==0 and seed==11:
                    print("DIAG",method,"fit_pairs",len(fit_pos),"fit_queries",out["fit_left_queries"],
                          "steps_per_epoch",out["expected_batches_per_epoch"],"epoch0_es_r10",base_es,
                          "first6",traces,flush=True)
            recs.append(out)
        fold_records.append({"fold":fold_no,"visible_species":len(visible),"unseen_species":len(heldout),
                             "early_stop_species":len(es_breeds),"records":recs})
        # Preserve each completed fold while the remaining seed/fold jobs run.
        summary["unseen_species"]={"protocol":"Pet v3 aligned; in progress",
                                   "folds":fold_records,"status":"running"}
        OUT.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print("fixed_unseen_fold",fold_no,flush=True)

    methods={"raw_clip":[],"wo_anchor":[],"vector_anchor":[]}
    raw_values=[]
    for fold_no,heldout in enumerate(folds):
        visible=set(species)-heldout; es_breeds={c for ix,c in enumerate(sorted(visible)) if ix%3==0}
        vis_l=ids_for("val_route","left",visible); vis_r=ids_for("val_route","right",visible)
        blind_l=ids_for("test_blind","left",heldout); blind_r=ids_for("test_blind","right",heldout)
        vL=np.asarray([lmap[x] for x in vis_l]); vR=np.asarray([rmap[x] for x in vis_r]); bL=np.asarray([lmap[x] for x in blind_l]); bR=np.asarray([rmap[x] for x in blind_r])
        raw_values.append({"fold":fold_no,"visible_r10":r10(raw_l[vL],raw_r[vR],all_truth(vis_l,vis_r)),
                           "unseen_r10":r10(raw_l[bL],raw_r[bR],all_truth(blind_l,blind_r)),"unseen_mean_drift":0.})
    # Repeat each fold's deterministic raw score for each matching seed.
    methods["raw_clip"]=[]
    for f in fold_records:
        for rec in f["records"]:
            methods["raw_clip"].append({"seed":rec["seed"],"fold":rec["fold"],**raw_values[f["fold"]]})
            for m in rec["methods"]: methods[m["method"]].append({"seed":rec["seed"],"fold":rec["fold"],**m})
    def mean_sd(vals): return {"mean":float(np.mean(vals)),"sample_std":float(np.std(vals,ddof=1))}
    aggregate={m:{k:mean_sd([r[k] for r in values]) for k in ("visible_r10","unseen_r10","unseen_mean_drift")}
               for m,values in methods.items()}
    seed_diffs=[]
    for seed in SEEDS:
        a=[r["unseen_r10"] for r in methods["vector_anchor"] if r["seed"]==seed]
        b=[r["unseen_r10"] for r in methods["wo_anchor"] if r["seed"]==seed]
        seed_diffs.append(float(np.mean(a)-np.mean(b)))
    d=np.asarray(seed_diffs); crit=t.ppf(.975,len(d)-1); ci=crit*d.std(ddof=1)/np.sqrt(len(d))
    vmeans=np.asarray([np.mean([r["unseen_r10"] for r in methods["vector_anchor"] if r["seed"]==seed]) for seed in SEEDS])
    wmeans=np.asarray([np.mean([r["unseen_r10"] for r in methods["wo_anchor"] if r["seed"]==seed]) for seed in SEEDS])
    p=float(ttest_rel(vmeans,wmeans).pvalue)
    summary["unseen_species"]={"protocol":"Pet v3 aligned: train_fit positives; train_es on one-third visible species using disjoint train_es objects; visible_eval=val_route; unseen=test_blind heldout species; all split object IDs disjoint",
        "folds":fold_records,"aggregate":aggregate,"paired_vector_minus_wo_anchor_unseen_r10":{"per_seed_mean_differences":seed_diffs,
        "mean":float(d.mean()),"ci95":[float(d.mean()-ci),float(d.mean()+ci)],"p_two_sided":p,"n_seeds":len(d)}}
    OUT.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("UPDATED",OUT)

if __name__ == "__main__":
    if "--unseen-only" in sys.argv: run_unseen_only()
    else: main()

"""Pet noise ablation. Observe first-epoch groups without changing v3."""
import inspect
import sys
import json
import numpy as np
import torch
from scipy.stats import ttest_rel
from run_v4_routing_baselines import Dataset, ROOT, SEEDS, rows, train_calibrator_v3

RATES=(0.,.1,.2,.3)
CONFIGS={"anchor":(False,.5),"pn05":(True,.5),"pn00":(True,0.)}

def mask_pairs(pairs,rate,seed):
    rng=np.random.default_rng(seed)
    by_left={}
    for i,j in sorted(pairs):
        by_left.setdefault(i,[]).append(j)
    pool=[]
    for i,js in by_left.items():
        rng.shuffle(js)
        pool.extend((i,j) for j in js[1:])
    rng.shuffle(pool)
    hidden=set(pool[:round(rate*len(pairs))])
    kept=pairs-hidden
    assert len(hidden)==round(rate*len(pairs))
    assert {i for i,j in kept}==set(by_left)
    assert kept.isdisjoint(hidden) and kept|hidden==pairs
    return kept,hidden

def observed_train(d,seed,kept,hidden,**options):
    # Read the actual groups once before shuffle, one Top-M list per query.
    src,start=inspect.getsourcelines(train_calibrator_v3)
    target=start+next(i for i,line in enumerate(src) if "rng.shuffle(groups)" in line)
    mined=set()
    stats={}
    previous=sys.gettrace()
    def trace(frame,event,arg):
        if frame.f_code is not train_calibrator_v3.__code__:
            return None
        if event=="line" and frame.f_lineno==target:
            assert frame.f_locals["epoch"]==1
            groups=frame.f_locals["groups"]
            for i,_,js in groups:
                assert len(js)==24
                mined.update((i,j) for j in js)
            stats["group_weighted_fn_ratio"]=sum((i,j) in hidden for i,_,js in groups for j in js)/(24*len(groups))
            sys.settrace(previous)
        return trace
    sys.settrace(trace)
    try:
        z,audit=d.train(seed,positive=kept,**options)
    finally:
        sys.settrace(previous)
    assert len(mined)==24*len({i for i,j in kept}) and mined.isdisjoint(kept)
    count=len(mined & hidden)
    assert not hidden or count>0
    return z,dict(stats,actual_mined_fn_ratio=count/len(mined),mined_fn=count,mined=len(mined),
                  best_epoch=audit["best_epoch"],masked=len(hidden),retained=len(kept))

def evaluate(d,z,s,truth):
    a,b=d.vectors(s,z)
    l,r=d.ids[s]
    rank=np.argsort(-(a@b.T),axis=1,kind="stable")[:,:20]
    result={}
    for k in (1,3,5,10,20):
        result[f"r{k}"]=sum((l[i],r[j]) in truth for i,row in enumerate(rank) for j in row[:k])/len(truth)
    drift=np.concatenate([1-(x*y).sum(1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1))
                          for x,y in zip(d.vectors(s),[a,b])])
    return dict(result,mean_drift=float(drift.mean()),max_drift=float(drift.max()))

def summary(records):
    return {key:{"mean":float(np.mean(x)),"std":float(np.std(x,ddof=1))}
            for key in records[0] for x in [[r[key] for r in records]]}

def save(name,obj):
    path=ROOT/"results_v4"/(name+"_summary.json")
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf8")

def main():
    assert torch.cuda.is_available()
    d=Dataset()
    original=Dataset()
    pairs=d.local("train_fit")
    breeds=[{r["id"]:r["payload"].rsplit("_",1)[0] for r in rows(d.path/f)} for f in ("left.csv","right.csv")]
    assert all(breeds[0][i]==breeds[1][j] for i,j in d.pos["train_fit"])
    pending=[]
    for rate in RATES:
        for seed in SEEDS:
            kept,hidden=mask_pairs(pairs,rate,seed)
            for name,(pn,gamma) in CONFIGS.items():
                d.check()
                assert d.obj==original.obj and d.pairs==original.pairs and d.pos==original.pos
                z,stats=observed_train(d,seed,kept,hidden,use_pn_debiased=pn,gamma=gamma)
                pending.append((rate,seed,name,z,stats))
            print(rate,seed,stats["actual_mined_fn_ratio"])
    def score(truth):
        assert d.ids==original.ids and d.pos==original.pos and d.pairs==original.pairs
        assert truth==frozenset((i,j) for i in original.ids["test_blind"][0]
                                for j in original.ids["test_blind"][1] if breeds[0][i]==breeds[1][j])
        result={}
        for rate in RATES:
            groups={name:[] for name in CONFIGS}
            for noise,seed,name,z,stats in pending:
                if noise==rate:
                    groups[name].append(dict(seed=seed,**stats,**evaluate(d,z,"test_blind",truth)))
            tests={}
            for name in ("pn05","pn00"):
                tests[name]={}
                for metric in ("r10","mean_drift"):
                    x,y=[np.array([r[metric] for r in groups[g]]) for g in (name,"anchor")]
                    p=float(ttest_rel(x,y,alternative="two-sided").pvalue) if np.any(x!=y) else 1.
                    tests[name][metric]=dict(delta=float(np.mean(x-y)),p=p)
            result[str(rate)]=dict(per_seed=groups,paired_tests=tests,stats={k:summary(v) for k,v in groups.items()})
        return result
    save("pn_noise_ablation",dict(seeds=SEEDS,protocol="five split; mask train_fit only; unique query negatives",rates=d.final_score(score)))

if __name__=="__main__":
    main()

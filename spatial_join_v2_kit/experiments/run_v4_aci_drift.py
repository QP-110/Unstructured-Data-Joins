"""Precommitted corruption and causal, batch-delayed feedback on Pet."""
import numpy as np
import torch
from run_v4_routing_baselines import Dataset, SEEDS, v3, select_ltt_thresholds
from run_v4_pn_noise_ablation import save
from spatial_join_v3.routing_v3 import ACIController

SIGMA=.05
BATCH=50
GAMMAS=(.01,.02,.05)

def prepare(d,seed):
    z,_=d.train(seed)
    fit=d.calibrate(z)
    keys,v=d.candidates("val_route",z,fit)
    labels=np.array([k in d.pos["val_route"] for k in keys],int)
    a,b=d.vectors("test_blind",z)
    l,r=d.ids["test_blind"]
    rng=np.random.default_rng(5000+seed)
    order=rng.permutation(len(a))
    assert len(order)%2==0
    noisy=order[len(a)//2:]
    a[noisy]+=rng.normal(0,SIGMA,size=a[noisy].shape).astype(a.dtype)
    a[noisy]/=np.linalg.norm(a[noisy],axis=1,keepdims=True)
    pairs,sm=v3.topk_pairs(a[order],b,10)
    keys=[(l[order[i]],r[j]) for i,j in sorted(pairs)]
    p=v3.calibrated_prob(np.array([sm[k] for k in sorted(pairs)]),fit)
    assert len(keys)==len(a)*10
    return seed,v,labels,keys,p

def replay(v,labels,p,y,gamma):
    ctrl=ACIController(target_error=.05,gamma=gamma,audit_rate=1.) if gamma else None
    result={}
    for phase,idx in zip(("clean","shift"),np.split(np.arange(len(p)),2)):
        auto=errors=0
        history=[]
        for start in range(0,len(idx),BATCH):
            ix=idx[start:start+BATCH]
            alpha=ctrl.alpha_t if ctrl else .05
            th=select_ltt_thresholds(v,labels,alpha_acc=alpha,alpha_rej=alpha,delta=.05)
            accept=p[ix]>=th["tau_h"]
            mask=accept | (p[ix]<=th["tau_l"])
            err=accept[mask]!=y[ix[mask]]
            auto+=len(err)
            errors+=int(err.sum())
            history.append(dict(alpha=alpha,auto=len(err),errors=int(err.sum()),tau_l=th["tau_l"],tau_h=th["tau_h"]))
            if ctrl and len(err):
                ctrl.update_auto_decision_feedback(err.astype(int))
        result[phase]=dict(auto=auto,errors=errors,violation=errors/auto if auto else None,
                           review_rate=1-auto/len(idx),match_rate=float(y[idx].mean()),
                           avg_probability=float(p[idx].mean()),ece=v3.ece(p[idx],y[idx]),batches=history)
    return result

def main():
    assert torch.cuda.is_available()
    d=Dataset()
    pending=[prepare(d,s) for s in SEEDS]
    def score(truth):
        recs=[]
        for seed,v,labels,keys,p in pending:
            y=np.array([k in truth for k in keys],int)
            recs.append(dict(seed=seed,methods={str(g) if g else "static":replay(v,labels,p,y,g)
                                               for g in (None,*GAMMAS)}))
        means={}
        for m in recs[0]["methods"]:
            means[m]={}
            for phase in ("clean","shift"):
                rows=[r["methods"][m][phase] for r in recs]
                metrics={}
                for f in ("violation","review_rate","match_rate","avg_probability","ece"):
                    x=[r[f] for r in rows if r[f] is not None]
                    metrics[f]=float(np.mean(x)) if x else None
                metrics["active_seeds"]=sum(r["auto"]>0 for r in rows)
                metrics["auto"]=sum(r["auto"] for r in rows)
                metrics["errors"]=sum(r["errors"] for r in rows)
                means[m][phase]=metrics
        return dict(mean=means,per_seed=recs,sigma=SIGMA,batch=BATCH,target=.05,
                    protocol="Random halves by left ID. Gaussian noise on calibrated left then normalize and retrieve. Feedback only after auto decisions. Undefined rates excluded.")
    out=d.final_score(score)
    save("aci_drift",out)
    print(out["mean"])

if __name__=="__main__":
    main()

from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v3.calibrator_v3 import train_calibrator_v3, apply_calibrator_v3
from spatial_join_v3.routing_v3 import FiveSplitProtocol, validate_five_split_protocol, select_ltt_thresholds


SEEDS = [11, 29, 47, 83, 101]
ALPHAS = (0.05, 0.10)
GRID = np.linspace(0.0, 1.0, 101)
DATA = {
    "dblp_acm": (ROOT / "data" / "dblp_acm_entity_disjoint", "text_7a78ff903ad88670.npy", "text_25f9b95d4e2c16de.npy"),
    "paws": (ROOT / "data" / "paws_join", "text_f03cb5d390814d59.npy", "text_5c329bf4a0d2beae.npy"),
    "pet": (ROOT / "data" / "pet_join", "image_75f098aba1adccd4.npy", "image_be05f62ef5db3849.npy"),
    "walmart_amazon": (ROOT / "results_v3" / "hard_er_dataset", "left_bge_small.npy", "right_bge_small.npy"),
}

def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))

class ReadOnlyCache:
    def __init__(self):
        self.data = {}; self.token_fields = set(); self.fallback_rows = 0; self.token_missing_fields=set()
        p = ROOT / "results_v3" / "real_udf_calls_deepseek.jsonl"
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip(): continue
                r = json.loads(line); k = (r["dataset"], r["left_id"], r["right_id"])
                self.data[k] = r; self.token_fields.update(x for x in ("input_tokens", "output_tokens", "in_tok", "out_tok") if x in r)
        self.v2 = {}
        for ds, folder in (("dblp_acm", "dblp_acm_test_deepseek"), ("paws", "paws_test_deepseek")):
            p = ROOT / "results_v2" / folder / "deepseek_union_predictions.jsonl"
            if p.exists():
                with p.open(encoding="utf-8") as f:
                    for line in f:
                        if line.strip(): self.v2[(ds, json.loads(line)["left_id"], json.loads(line)["right_id"])] = json.loads(line)
        self.missing = []
    def get(self, ds, left, right):
        k = (ds, str(left), str(right))
        r = self.data.get(k)
        if r is None: r = self.v2.get(k); self.fallback_rows += int(r is not None)
        if r is None:
            self.missing.append(k); raise KeyError(f"cache miss: {k}")
        if r.get("status", "ok") != "ok": raise KeyError(f"cache entry is not a successful judgment: {k}, status={r.get('status')}")
        if r["raw"] not in ("MATCH","NO_MATCH") or r["pred"] != (r["raw"]=="MATCH"):
            raise KeyError(k)
        fields=("input_tokens","output_tokens") if k in self.data else ("in_tok","out_tok")
        tokens=sum(int(r[f]) for f in fields)
        assert tokens>0
        return r["pred"],tokens,r

import torch
from experiments import run_v3_five_split as v3, run_hard_er_benchmark_v3 as hard
from itertools import combinations

def key(r):
    return r["left_id"],r["right_id"]

class Dataset:
    def __init__(self,ds="pet"):
        path,lf,rf=DATA[ds]
        self.path=path
        self.hard=ds=="walmart_amazon"
        base=path if self.hard else ROOT/"data"/"cache_emb"
        self.raw=[np.load(base/f).astype(np.float32) for f in (lf,rf)]
        self.index=[{r["id"]:i for i,r in enumerate(rows(path/f))} for f in ("left.csv","right.csv")]
        mem=json.loads((path/"split_members.json").read_text())
        if not self.hard:
            mem["val_route"]=mem["val_select"]
        names=["train_fit","train_es","train_platt","val_route","test_blind"]
        self.obj={s:tuple(set(mem[s][k]) for k in ("left_ids","right_ids")) for s in names if s in mem}
        data={}
        if not self.hard:
            for s,(l,r,part) in zip(names[1:3],v3.split_train_cal(rows(path/"train_cal.csv"),mem["train_cal"],311)):
                self.obj[s]=(l,r)
                data[s]=part
        for s in names[:-1]:
            if s not in data:
                data[s]=rows(path/("val_select.csv" if s=="val_route" and not self.hard else s+".csv"))
        self.ids={s:tuple(sorted(x) for x in self.obj[s]) for s in names}
        self.ix={s:[[d[x] for x in side] for d,side in zip(self.index,self.ids[s])] for s in names}
        self.pairs={s:set(map(key,part)) for s,part in data.items()}
        # Project only IDs before scoring, never parse the label column.
        with (path/"test_blind.csv").open(encoding="utf-8-sig") as f:
            reader=csv.reader(f)
            assert next(reader)[:2]==["left_id","right_id"]
            self.pairs["test_blind"]={(r[0],r[1]) for r in reader}
        self.pos={s:frozenset(key(r) for r in part if int(r["label"])) for s,part in data.items()}
        self.check()

    def check(self):
        for s,(l,r) in self.obj.items():
            assert all(i in l and j in r for i,j in self.pairs[s])
        for a,b in combinations(self.obj,2):
            assert all(x.isdisjoint(y) for x,y in zip(self.obj[a],self.obj[b]))
            assert self.pairs[a].isdisjoint(self.pairs[b])
        assert validate_five_split_protocol(FiveSplitProtocol(self.obj,self.pairs))["valid"]

    def vectors(self,s,z=None):
        return tuple(a[i] for a,i in zip(self.raw if z is None else z,self.ix[s]))

    def local(self,s):
        l,r=[{v:i for i,v in enumerate(side)} for side in self.ids[s]]
        return {(l[i],r[j]) for i,j in self.pos[s]}

    def train(self,seed,positive=None,trainer=train_calibrator_v3,monitor=True,**opts):
        self.check()
        l,r=self.vectors("train_es")
        kw=dict(monitor_left=l,monitor_right=r,monitor_positive_pairs=self.local("train_es")) if monitor else {}
        model,audit=trainer(*self.vectors("train_fit"),self.local("train_fit") if positive is None else positive,
                            seed=seed,device="cuda" if torch.cuda.is_available() else "cpu",**kw,**opts)
        return tuple(apply_calibrator_v3(model,a) for a in self.raw),audit

    def calibrate(self,z):
        s="train_platt"
        l,r=self.ix[s]
        c,_=v3.topk_pairs(*self.vectors(s,z),20)
        if self.hard:
            truth=self.local(s)
            order=sorted(c|truth)
            return hard.platt_fit([z[0][l[i]]@z[1][r[j]] for i,j in order],[int(x in truth) for x in order])
        def global_ids(pairs):
            return {(self.index[0][a],self.index[1][b]) for a,b in pairs}
        order=sorted({(l[i],r[j]) for i,j in c}|global_ids(self.pairs[s]))
        truth=global_ids(self.pos[s])
        return v3.fit_platt(np.array([float(z[0][i]@z[1][j]) for i,j in order]),
                            np.array([x in truth for x in order],dtype=np.int8))

    def candidates(self,s,z,fit):
        a,b=self.vectors(s,z)
        c,sm=v3.topk_pairs(a,b,10)
        if self.hard and s=="val_route":
            c |= self.local(s)
        order=sorted(c)
        l,r=self.ids[s]
        keys=[(l[i],r[j]) for i,j in order]
        if self.hard:
            p=hard.prob([a[i]@b[j] for i,j in order],fit)
        else:
            p=v3.calibrated_prob(np.array([sm[x] for x in order]),fit)
        return keys,p

    def final_score(self,callback):
        assert not getattr(self,"opened",False)
        self.opened=True
        truth=frozenset(key(r) for r in rows(self.path/"test_blind.csv") if int(r["label"]))
        assert truth and truth<=self.pairs["test_blind"]
        return callback(truth)

def eb(values, delta_prime=0.05/202):
    x=np.asarray(values,float); n=len(x); assert n>=2; mu=float(x.mean()); var=float(x.var(ddof=1)); q=math.log(2/delta_prime)
    return mu+math.sqrt(2*var*q/n)+7*q/(3*(n-1)), mu, var

def cluster_thresholds(probs, y, left_ids, alpha):
    ids, group=np.unique(np.asarray(left_ids,dtype=object),return_inverse=True); n=len(ids); assert n>=2
    pos=np.bincount(group,weights=y,minlength=n)
    acc=[]; rej=[]
    for t in GRID:
        accept=probs>=t; reject=probs<=t
        rej_pos=np.bincount(group,weights=(y*reject),minlength=n)
        accept_n=np.bincount(group,weights=accept,minlength=n)
        accept_fp=np.bincount(group,weights=((1-y)*accept),minlength=n)
        lrej=np.divide(rej_pos,pos,out=np.zeros_like(pos),where=pos>0)
        lacc=np.divide(accept_fp,accept_n,out=np.zeros_like(accept_fp),where=accept_n>0)
        rej.append(eb(lrej)[0]); acc.append(eb(lacc)[0])
    lows=[float(GRID[i]) for i,x in enumerate(rej) if x<=alpha]; highs=[float(GRID[i]) for i,x in enumerate(acc) if x<=alpha and np.sum(probs>=GRID[i])>=10]
    lo=max(lows) if lows else -1.; hi=min(highs) if highs else 2.; return (-1.,2.) if lo>=hi else (lo,hi)

def lotus_thresholds(p,y,alpha):
    pos=max(1,int(y.sum())); neg=max(1,int(len(y)-y.sum())); lo=-1.; hi=2.
    for t in GRID:
        m=p<=t
        if m.any() and float(np.sum(y[m]))/pos<=alpha: lo=float(t)
    for t in GRID:
        m=p>=t
        if m.any() and float(np.sum(1-y[m]))/neg<=alpha: hi=min(hi,float(t))
    if lo>=hi:
        lo=max((float(t) for t in GRID if t<hi and y[p<=t].sum()/pos<=alpha),default=-1.)
    return (-1.,2.) if lo>=hi else (lo,hi)

def metrics(p,y,lo,hi):
    dec=np.where(p>=hi,1,np.where(p<=lo,0,(p>=.5).astype(int))); acc=p>=hi; rej=p<=lo; tp=np.sum((dec==1)&(y==1)); fp=np.sum((dec==1)&(y==0)); fn=np.sum((dec==0)&(y==1));
    return {"precision":float(tp/max(1,tp+fp)),"recall":float(tp/max(1,tp+fn)),"f1":float(2*tp/max(1,2*tp+fp+fn)),"accept_fdr":float(np.sum((y==0)&acc)/max(1,np.sum(acc))),"reject_fnr":float(np.sum((y==1)&rej)/max(1,np.sum(y))),"review_rate":float(np.mean((p>lo)&(p<hi))),"accept_active":bool(np.any(acc)),"reject_active":bool(np.any(rej))}

def cached_route_metrics(p,y,lo,hi,review_predictions):
    accept=p>=hi; reject=p<=lo; review=(p>lo)&(p<hi)
    pred=accept | (review & np.asarray(review_predictions,dtype=bool))
    tp=int(np.sum(pred & (y==1))); fp=int(np.sum(pred & (y==0))); fn=int(np.sum((~pred)&(y==1)))
    precision=tp/max(1,tp+fp); recall=tp/max(1,tp+fn)
    return {"precision":float(precision),"recall":float(recall),"f1":float(2*precision*recall/max(1e-12,precision+recall)),
            "accept_fdr":float(np.sum((y==0)&accept)/max(1,np.sum(accept))),"reject_fnr":float(np.sum((y==1)&reject)/max(1,np.sum(y))),
            "review_rate":float(np.mean(review)),"accept_active":bool(np.any(accept)),"reject_active":bool(np.any(reject))}

def unit_tests():
    x=np.asarray([0.,1.,0.,1.]); ebv,mu,var=eb(x); q=math.log(2/(.05/202)); manual=.5+math.sqrt(2*.3333333333333333*q/4)+7*q/(3*3); assert abs(ebv-manual)<1e-9; assert abs(var-1/3)<1e-12
    c=ReadOnlyCache(); c.get("dblp_acm","0","117"); assert c.missing==[]; return {"eb_hand_check":True,"ddof_1_check":True,"zero_cache_miss_check":True}


def main():
    import gzip
    tests=unit_tests()
    assert lotus_thresholds(np.array([.01,.99]),np.array([0,1]),.05)==(.01,.02)
    cache=ReadOnlyCache()
    root=ROOT/"results_v3"
    def load(name):
        return json.loads((root/name).read_text(encoding="utf8"))
    ref=load("five_split_e2e_offline.json")
    assert ref["seed_list"]==SEEDS
    hard_ref={r["seed"]:r["models"]["pn_debiased_anchor"]["ltt"] for r in load("er_hard_benchmark_v3.json")["per_seed"]["walmart_amazon"]}
    b0=load("real_udf_e2e_v3.json")["datasets"]
    plans={}
    def register(q):
        pairs=q["all_candidate_pairs_for_b0"]
        mapping={key(r):r["probability"] for r in pairs}
        assert len(mapping)==len(pairs)
        plans[q["dataset"],q["seed"]]=mapping
    with gzip.open(root/"test_candidate_pairs_v3.jsonl.gz","rt") as f:
        for line in f:
            register(json.loads(line))
    for q in load("walmart_real_api_plan_v3.json")["per_seed"]:
        register(q)
    out=dict(unit_tests=dict(tests,lotus_overlap=True),consistency=[],datasets={},seed_list=SEEDS,
             token_policy="v3 input_tokens + output_tokens, v2 in_tok + out_tok",
             scope="Candidate-level, cached B0 for text, Pet local proxy only")
    for ds in DATA:
        d=Dataset(ds)
        pending=[]
        for seed in SEEDS:
            z,audit=d.train(seed)
            fit=d.calibrate(z)
            keys,v=d.candidates("val_route",z,fit)
            y=np.array([k in d.pos["val_route"] for k in keys],dtype=int)
            left=[i for i,j in keys]
            n=len(set(left))
            assert n>=2
            diag=dict(N_L=n,empty_pos_cluster_ratio=1-len({i for i,j in d.pos["val_route"]})/n,
                      eb_tail=7*math.log(2/(.05/202))/(3*(n-1)))
            tk,p=d.candidates("test_blind",z,fit)
            frozen=plans[ds,seed]
            assert set(tk)==set(frozen) and len(tk)==len(frozen)
            diff=float(max(abs(p-np.array([frozen[k] for k in tk]))))
            assert diff<1e-5,(ds,seed,diff)
            if d.hard:
                th=hard_ref[seed]
            else:
                old=next(r for r in ref["datasets"][ds]["per_seed"] if r["seed"]==seed)
                assert old["calibrator_audit"]["best_epoch"]==audit["best_epoch"]
                th=old["route_thresholds_by_alpha"]
            routes={}
            for k,r in th.items():
                a=float(k)
                h=select_ltt_thresholds(v,y,alpha_acc=a,alpha_rej=a,delta=.05)
                assert (h["tau_l"],h["tau_h"])==(r["tau_l"],r["tau_h"]),(ds,seed,k)
                if a in ALPHAS:
                    routes[k]=dict(micro_fdr_fnr_ltt=(h["tau_l"],h["tau_h"]),
                                   cluster_eb_select=cluster_thresholds(v,y,left,a))
                    if ds!="pet":
                        routes[k]["lotus_proxy_cascade"]=lotus_thresholds(v,y,a)
            out["consistency"].append(dict(dataset=ds,seed=seed,thresholds="exact",max_probability_abs_error=diff))
            pred,tokens=None,None
            if ds!="pet":
                entries=[cache.get(ds,*k) for k in tk]
                pred=np.array([r[0] for r in entries])
                tokens=np.array([r[1] for r in entries])
                assert tokens.sum()==next(r["b0_tokens"] for r in b0[ds]["per_seed"] if r["seed"]==seed)
            pending.append((seed,tk,p,routes,pred,tokens))
            print(ds,seed,diff,flush=True)

        def score(truth):
            recs=[]
            for seed,tk,p,routes,pred,tokens in pending:
                y=np.array([k in truth for k in tk],int)
                row=dict(seed=seed)
                for k,methods in routes.items():
                    for method,(lo,hi) in methods.items():
                        if pred is None:
                            m=metrics(p,y,lo,hi)
                        else:
                            m=cached_route_metrics(p,y,lo,hi,pred)
                            used=int(tokens[(p>lo)&(p<hi)].sum())
                            total=int(tokens.sum())
                            m.update(b0_tokens=total,review_tokens=used,token_savings=1-used/total)
                        row.setdefault(method,{})[k]=dict(m,tau_l=lo,tau_h=hi)
                recs.append(row)
            return recs
        recs=d.final_score(score)
        mean={}
        for method in set(recs[0])-{"seed"}:
            mean[method]={k:{f:float(np.mean([r[method][k][f] for r in recs])) for f in m}
                          for k,m in recs[0][method].items()}
        out["datasets"][ds]=dict(diag,mean=mean,per_seed=recs)
    assert not cache.missing
    out.update(cache_miss_count=0,v2_fallback_rows=cache.fallback_rows,token_missing_field_names=[],cache_token_fields=sorted(cache.token_fields))
    (ROOT/"results_v4"/"routing_baselines_summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()

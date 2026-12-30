from __future__ import annotations
import csv, json, sys, math
import os
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t, ttest_rel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spatial_join_v3.calibrator_v3 import train_calibrator_v3, apply_calibrator_v3
from spatial_join_v3.routing_v3 import FiveSplitProtocol, validate_five_split_protocol, select_ltt_thresholds, route_probabilities
SEEDS=[11,29,47,83,101]
NAMES=['raw_clip','wo_anchor','anchor','pn_debiased_anchor']
CONFIGS={'wo_anchor':(0.0,False),'anchor':(0.5,False),'pn_debiased_anchor':(0.5,True)}

def read(path):
 with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def stats(x):
 a=np.asarray(x,float);return {'mean':float(a.mean()),'sample_std':float(a.std(ddof=1)) if len(a)>1 else 0.0}
def paired(a,b):
 x,y=np.asarray(a,float),np.asarray(b,float);d=x-y
 if len(d)<2:return {'p_value':None,'ci95':[None,None]}
 if np.allclose(d,d[0]):return {'p_value':1.0 if np.isclose(d[0],0) else 0.0,'ci95':[float(d[0]),float(d[0])],'mean_difference':float(d[0]),'n_pairs':len(d)}
 se=d.std(ddof=1)/np.sqrt(len(d));m=student_t.ppf(.975,len(d)-1)*se
 return {'p_value':float(ttest_rel(x,y).pvalue),'ci95':[float(d.mean()-m),float(d.mean()+m)],'mean_difference':float(d.mean()),'n_pairs':len(d),'test':'paired two-sided t-test'}
def pairs(rows):return {(r['left_id'],r['right_id']) for r in rows if int(r['label'])==1}
def topk(a,b,k):
 sim=a@b.T;out=set()
 for i,row in enumerate(sim):
  ix=np.argpartition(-row,min(k-1,len(row)-1))[:min(k,len(row))];ix=ix[np.argsort(-row[ix],kind='stable')]
  out.update((i,int(j)) for j in ix)
 return out
def platt_fit(scores,y):
 from scipy.optimize import minimize
 from scipy.special import expit
 x=np.asarray(scores,float);y=np.asarray(y,float)
 def obj(t):return float(np.mean(np.logaddexp(0,t[0]*x+t[1])-y*(t[0]*x+t[1]))+1e-6*t[0]**2)
 z=minimize(obj,[1.,0.],method='BFGS').x
 return {'slope':float(z[0]),'intercept':float(z[1])}
def prob(x,m):
 from scipy.special import expit
 return expit(m['slope']*np.asarray(x)+m['intercept'])
def recall(cand,truth):return len(cand&truth)/max(1,len(truth))
def main():
 root=Path(os.environ.get('V3_HARD_ER_ROOT',str(ROOT/'results_v3'/'hard_er_dataset')));out=ROOT/'results_v3'/os.environ.get('V3_HARD_ER_OUTPUT','er_hard_benchmark_v3.json')
 if out.exists():raise FileExistsError(out)
 leftrows,rightrows=read(root/'left.csv'),read(root/'right.csv');lids=[r['id'] for r in leftrows];rids=[r['id'] for r in rightrows]
 lm={x:i for i,x in enumerate(lids)};rm={x:i for i,x in enumerate(rids)}
 L=np.load(root/'left_bge_small.npy');R=np.load(root/'right_bge_small.npy')
 members=json.loads((root/'split_members.json').read_text()); files={s:read(root/f'{s}.csv') for s in ('train_fit','train_es','train_platt','val_route','test_blind')}
 objects={s:(set(members[s]['left_ids']),set(members[s]['right_ids'])) for s in files}
 ps={s:{(r['left_id'],r['right_id']) for r in files[s]} for s in files}
 validate_five_split_protocol(FiveSplitProtocol(objects,ps))
 recs=[]
 for seed in SEEDS:
  flids,frids=sorted(objects['train_fit'][0]),sorted(objects['train_fit'][1]);fi,fj=[lm[x] for x in flids],[rm[x] for x in frids]
  fl,fr={x:i for i,x in enumerate(flids)},{x:i for i,x in enumerate(frids)}
  fitpos={(fl[r['left_id']],fr[r['right_id']]) for r in files['train_fit'] if int(r['label'])==1}
  elids,erids=sorted(objects['train_es'][0]),sorted(objects['train_es'][1]);ei,ej=[lm[x] for x in elids],[rm[x] for x in erids]
  eml,emr={x:i for i,x in enumerate(elids)},{x:i for i,x in enumerate(erids)}
  espos={(eml[r['left_id']],emr[r['right_id']]) for r in files['train_es'] if int(r['label'])==1}
  pli,pri=[lm[x] for x in sorted(objects['train_platt'][0])],[rm[x] for x in sorted(objects['train_platt'][1])]
  vli,vri=[lm[x] for x in sorted(objects['val_route'][0])],[rm[x] for x in sorted(objects['val_route'][1])]
  tli,tri=[lm[x] for x in sorted(objects['test_blind'][0])],[rm[x] for x in sorted(objects['test_blind'][1])]
  pos_pl=pairs(files['train_platt']);pos_val=pairs(files['val_route']);pos_test=pairs(files['test_blind'])
  seedrow={'seed':seed,'protocol_valid':True,'models':{}}
  for name in NAMES:
   if name=='raw_clip':zl,zr=L,R;audit={'best_epoch':0,'identity_mapping':True}
   else:
    lam,pnd=CONFIGS[name]
    model,audit=train_calibrator_v3(L[fi],R[fj],fitpos,monitor_left=L[ei],monitor_right=R[ej],monitor_positive_pairs=espos,
      lambda_reg=lam,use_pn_debiased=pnd,top_m_neg=24,epochs=30,patience=5,batch_size=128,seed=seed,
      device='cuda' if __import__('torch').cuda.is_available() else 'cpu')
    zl,zr=apply_calibrator_v3(model,L),apply_calibrator_v3(model,R)
   # Natural-split Platt fit. Rank candidates from train_platt, and retain all observed labels.
   plc=topk(zl[pli],zr[pri],20);pl_truth={(pli.index(lm[a]),pri.index(rm[b])) for a,b in pos_pl}
   plc |= pl_truth
   plscores=np.asarray([zl[pli[i]]@zr[pri[j]] for i,j in sorted(plc)])
   ply=np.asarray([int((i,j) in pl_truth) for i,j in sorted(plc)])
   pm=platt_fit(plscores,ply)
   def split(li,ri,positive,k):
    c=topk(zl[li],zr[ri],k); truth={(li.index(lm[a]),ri.index(rm[b])) for a,b in positive}
    return c,truth
   val10,valtruth=split(vli,vri,pos_val,10);test10,testtruth=split(tli,tri,pos_test,10);test20,_=split(tli,tri,pos_test,20)
   val_order=sorted(val10);vp=prob([zl[vli[i]]@zr[vri[j]] for i,j in val_order],pm);vy=np.asarray([int(x in valtruth) for x in val_order])
   test_order=sorted(test10);tp=prob([zl[tli[i]]@zr[tri[j]] for i,j in test_order],pm);ty=np.asarray([int(x in testtruth) for x in test_order])
   alphas={str(a):select_ltt_thresholds(vp,vy,alpha_acc=a,alpha_rej=a,delta=.05) for a in (.05,.10)}
   route={}
   for alpha,th in alphas.items():
    d=route_probabilities(tp,th['tau_l'],th['tau_h']); acc=d=='accept';rej=d=='reject';review=d=='review'
    fdr=int(((1-ty)*acc).sum())/max(1,int(acc.sum()));fnr=int((ty*rej).sum())/max(1,int(ty.sum()))
    # local proxy uses calibrated probability >=.5 for reviews
    pred=acc | (review & (tp>=.5));tpi=int((pred& (ty==1)).sum());fpi=int((pred&(ty==0)).sum());fni=int((~pred&(ty==1)).sum())
    prec=tpi/max(1,tpi+fpi);rec=tpi/max(1,tpi+fni)
    route[alpha]={'tau_l':th['tau_l'],'tau_h':th['tau_h'],'accept_count':int(acc.sum()),'reject_count':int(rej.sum()),'review_rate':float(review.mean()),'accept_fdr':fdr,'reject_fnr':fnr,'local_proxy_precision':prec,'local_proxy_recall':rec,'local_proxy_f1':2*prec*rec/max(1e-12,prec+rec)}
   seedrow['models'][name]={'candidate_recall_at_10':recall(test10,testtruth),'candidate_recall_at_20':recall(test20,testtruth),
       'platt':pm,'ltt':route,'audit':audit}
   print('hard-er',seed,name,flush=True)
  recs.append(seedrow)
 metrics=['candidate_recall_at_10','candidate_recall_at_20']
 summary={name:{metric:stats([r['models'][name][metric] for r in recs]) for metric in metrics} for name in NAMES}
 ptests={}
 for model in NAMES[1:]:
  for metric in metrics:ptests[f'{model}_minus_raw_{metric}']=paired([r['models'][model][metric] for r in recs],[r['models']['raw_clip'][metric] for r in recs])
 result={'dataset':json.loads((root/'manifest.json').read_text())['dataset'],'embedding_model':'BAAI/bge-small-en-v1.5 (same as main text domain), cached CUDA encoding','seed_list':SEEDS,'split_manifest':json.loads((root/'manifest.json').read_text()),'mean':summary,'sample_std':{name:{m:v['sample_std'] for m,v in summary[name].items()} for name in NAMES},'per_seed':recs,'paired_tests':ptests,'protocol_note':'Candidate Recall denominators use all known positive pairs retained in test_blind. Split protocol asserts zero object and pair intersections. Public source official splits are not used as independent folds because source product IDs overlap across them.'}
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('wrote',out)
if __name__=='__main__':main()

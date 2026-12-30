from __future__ import annotations
import csv,json,sys,math
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t,ttest_rel
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from spatial_join_v3.routing_v3 import FiveSplitProtocol,validate_five_split_protocol
SEEDS=[11,29,47,83,101]
SETS={'dblp_acm':(ROOT/'data'/'dblp_acm_entity_disjoint','text_7a78ff903ad88670.npy','text_25f9b95d4e2c16de.npy'),
      'paws':(ROOT/'data'/'paws_join','text_f03cb5d390814d59.npy','text_5c329bf4a0d2beae.npy'),
      'pet':(ROOT/'data'/'pet_join','image_75f098aba1adccd4.npy','image_be05f62ef5db3849.npy'),
      'walmart_amazon':(ROOT/'results_v3'/'hard_er_dataset','left_bge_small.npy','right_bge_small.npy')}
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def top(a,b,k):
 s=a@b.T;return [(i,int(j)) for i,row in enumerate(s) for j in np.argsort(-row,kind='stable')[:min(k,len(row))]]
def plattfit(s,y):
 s=np.asarray(s,float);y=np.asarray(y,float)
 def f(t):return np.mean(np.logaddexp(0,t[0]*s+t[1])-y*(t[0]*s+t[1]))+1e-6*t[0]**2
 t=minimize(f,[1,0],method='BFGS').x;return expit(t[0]*s+t[1]) if False else (float(t[0]),float(t[1]))
def probs(s,t):return expit(t[0]*np.asarray(s)+t[1])
def empirical_threshold(p,y,alpha=.05,min_accept=10):
 grid=np.linspace(0,1,101);pos=max(1,int(np.sum(y)))
 lo=-1.;hi=2.
 for x in grid:
  m=p<=x
  if m.any() and np.sum(y[m])/pos<=alpha:lo=float(x)
 for x in grid:
  m=p>=x
  if m.sum()>=min_accept and np.sum(1-y[m])/m.sum()<=alpha and hi==2.:hi=float(x)
 if lo>=hi:return -1.,2.
 return lo,hi
def metric(y,p):
 y=np.asarray(y,int);p=np.asarray(p,int);tp=int(((y==1)&(p==1)).sum());fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum());pr=tp/max(1,tp+fp);re=tp/max(1,tp+fn)
 return {'precision':pr,'recall':re,'f1':2*pr*re/max(1e-12,pr+re),'accept_fdr':fp/max(1,int((p==1).sum())),'reject_fnr':fn/max(1,int((y==1).sum()))}
def stats(v):
 a=np.asarray(v,float);return {'mean':float(a.mean()),'sample_std':float(a.std(ddof=1)) if len(a)>1 else 0.0}
def paired(a,b):
 x,y=np.asarray(a,float),np.asarray(b,float);d=x-y
 if len(d)<2:return {'p_value':None,'ci95':[None,None]}
 if np.allclose(d,d[0]):return {'p_value':1. if np.isclose(d[0],0) else 0.,'ci95':[float(d[0]),float(d[0])],'mean_difference':float(d[0]),'n_pairs':len(d)}
 se=d.std(ddof=1)/np.sqrt(len(d));m=student_t.ppf(.975,len(d)-1)*se
 return {'p_value':float(ttest_rel(x,y).pvalue),'ci95':[float(d.mean()-m),float(d.mean()+m)],'mean_difference':float(d.mean()),'n_pairs':len(d)}
def main():
 records=[]
 for ds,(path,lf,rf) in SETS.items():
  lr,rr=read(path/'left.csv'),read(path/'right.csv');L=np.load(path/lf) if lf.endswith('.npy') and lf.startswith('left_') else np.load(ROOT/'data'/'cache_emb'/lf) if (ROOT/'data'/'cache_emb'/lf).exists() else np.load(path/lf)
  R=np.load(path/rf) if rf.endswith('.npy') and rf.startswith('right_') else np.load(ROOT/'data'/'cache_emb'/rf) if (ROOT/'data'/'cache_emb'/rf).exists() else np.load(path/rf)
  idsL=[r['id'] for r in lr];idsR=[r['id'] for r in rr];lm={x:i for i,x in enumerate(idsL)};rm={x:i for i,x in enumerate(idsR)};mem=json.loads((path/'split_members.json').read_text())
  files={s:read(path/f'{s}.csv') for s in ('train_fit','test_blind')}
  if ds=='walmart_amazon':
   es=read(path/'train_es.csv');pl=read(path/'train_platt.csv');val=read(path/'val_route.csv');test=read(path/'test_blind.csv');vnm='val_route'
  else:
   cal=read(path/'train_cal.csv');rng=np.random.default_rng(311);calmem=mem['train_cal'];el={x for x in calmem['left_ids'] if rng.random()<.5};er={x for x in calmem['right_ids'] if rng.random()<.5};pl=[r for r in cal if r['left_id'] in set(calmem['left_ids'])-el and r['right_id'] in set(calmem['right_ids'])-er];es=[r for r in cal if r['left_id'] in el and r['right_id'] in er];val=read(path/'val_select.csv');test=read(path/'test_blind.csv');vnm='val_select'
  objects={'train_fit':(set(mem['train_fit']['left_ids']),set(mem['train_fit']['right_ids'])),'train_es':({r['left_id'] for r in es},{r['right_id'] for r in es}),
   'train_platt':({r['left_id'] for r in pl},{r['right_id'] for r in pl}),'val_route':(set(mem['val_route' if ds=='walmart_amazon' else 'val_select']['left_ids']),set(mem['val_route' if ds=='walmart_amazon' else 'val_select']['right_ids'])),'test_blind':(set(mem['test_blind']['left_ids']),set(mem['test_blind']['right_ids']))}
  pairsets={'train_fit':{(x['left_id'],x['right_id']) for x in files['train_fit']},'train_es':{(x['left_id'],x['right_id']) for x in es},'train_platt':{(x['left_id'],x['right_id']) for x in pl},'val_route':{(x['left_id'],x['right_id']) for x in val},'test_blind':{(x['left_id'],x['right_id']) for x in test}}
  validate_five_split_protocol(FiveSplitProtocol(objects,pairsets))
  for seed in SEEDS:
   plL=sorted(objects['train_platt'][0]);plR=sorted(objects['train_platt'][1]);vL=sorted(objects['val_route'][0]);vR=sorted(objects['val_route'][1]);tL=sorted(objects['test_blind'][0]);tR=sorted(objects['test_blind'][1])
   pli,pri=[lm[x] for x in plL],[rm[x] for x in plR];vli,vri=[lm[x] for x in vL],[rm[x] for x in vR];tli,tri=[lm[x] for x in tL],[rm[x] for x in tR]
   plc=top(L[pli],R[pri],20);pt={(plL.index(r['left_id']),plR.index(r['right_id'])) for r in pl if int(r['label'])==1};plc=list(set(plc)|pt)
   ps=[L[pli[i]]@R[pri[j]] for i,j in plc];py=[int(x in pt) for x in plc];pm=plattfit(ps,py)
   vc=top(L[vli],R[vri],10);vt={(vL.index(r['left_id']),vR.index(r['right_id'])) for r in val if int(r['label'])==1};vp=probs([L[vli[i]]@R[vri[j]] for i,j in vc],pm);vy=np.asarray([int(x in vt) for x in vc]);lo,hi=empirical_threshold(vp,vy,.05)
   tc=top(L[tli],R[tri],10);tt={(tL.index(r['left_id']),tR.index(r['right_id'])) for r in test if int(r['label'])==1};tp=probs([L[tli[i]]@R[tri[j]] for i,j in tc],pm);ty=np.asarray([int(x in tt) for x in tc]);dec=np.where(tp>=hi,1,np.where(tp<=lo,0,(tp>=.5).astype(int)))
   m=metric(ty,dec);m.update({'seed':seed,'tau_l':lo,'tau_h':hi,'review_rate':float(np.mean((tp>lo)&(tp<hi))),'logical_api_calls':int(np.sum((tp>lo)&(tp<hi))),'candidate_recall':len(set(tc)&tt)/max(1,len(tt))})
   records.append({'dataset':ds,**m})
 out=ROOT/'results_v3'/'proxy_cascade_v3.json';result={'experiment':'raw_embedding_platt_empirical_dual_threshold_proxy_cascade','seed_list':SEEDS,'datasets':{},'mean':{},'sample_std':{},'per_seed':records,'paired_tests':{},'protocol_note':'No spatial calibrator; raw frozen embeddings, train_platt-only Platt fit, val_route-only empirical (non-LTT) dual thresholds. Review region uses local probability>=0.5 proxy. No API calls.'}
 for ds in SETS:
  sub=[r for r in records if r['dataset']==ds];result['datasets'][ds]={'per_seed':sub,'mean':{k:stats([r[k] for r in sub]) for k in ('precision','recall','f1','accept_fdr','reject_fnr','review_rate','logical_api_calls','candidate_recall')},'sample_std':{k:stats([r[k] for r in sub])['sample_std'] for k in ('precision','recall','f1','accept_fdr','reject_fnr','review_rate','logical_api_calls','candidate_recall')}}
 result['mean']={ds:v['mean'] for ds,v in result['datasets'].items()};result['sample_std']={ds:v['sample_std'] for ds,v in result['datasets'].items()}
 out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('wrote',out)
if __name__=='__main__':main()

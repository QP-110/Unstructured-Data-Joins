from __future__ import annotations
import csv,json,sys,time,hashlib,random
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import t as student_t,ttest_rel
import torch
from torch.utils.data import DataLoader,TensorDataset
from transformers import AutoTokenizer,AutoModelForSequenceClassification

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results_v3'/'strong_baselines_v3.json'
sys.path.insert(0,str(ROOT))
MODEL=next((Path.home()/'.cache/huggingface/hub/models--cross-encoder--ms-marco-MiniLM-L-6-v2/snapshots').iterdir())
SEEDS=[11,29,47,83,101]
SETS={'dblp_acm':(ROOT/'data'/'dblp_acm_entity_disjoint',ROOT/'data'/'cache_emb'/'text_7a78ff903ad88670.npy',ROOT/'data'/'cache_emb'/'text_25f9b95d4e2c16de.npy'),
      'paws':(ROOT/'data'/'paws_join',ROOT/'data'/'cache_emb'/'text_f03cb5d390814d59.npy',ROOT/'data'/'cache_emb'/'text_5c329bf4a0d2beae.npy'),
      'walmart_amazon':(ROOT/'results_v3'/'hard_er_dataset',ROOT/'results_v3'/'hard_er_dataset'/'left_bge_small.npy',ROOT/'results_v3'/'hard_er_dataset'/'right_bge_small.npy')}
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def candidate_pairs(a,b,k=12):
 s=a@b.T;out=[]
 for i,row in enumerate(s):
  ix=np.argpartition(-row,min(k-1,len(row)-1))[:min(k,len(row))]
  out.extend((i,int(j)) for j in ix)
 return list(dict.fromkeys(out))
def fit_platt(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float)
 def f(t):return np.mean(np.logaddexp(0,t[0]*x+t[1])-y*(t[0]*x+t[1]))+1e-6*t[0]**2
 z=minimize(f,[1.,0.],method='BFGS').x;return float(z[0]),float(z[1])
def ltt(p,y):
 from spatial_join_v3.routing_v3 import select_ltt_thresholds
 return select_ltt_thresholds(np.asarray(p),np.asarray(y),alpha_acc=.05,alpha_rej=.05)
def main():
 if OUT.exists():raise FileExistsError(OUT)
 device='cuda' if torch.cuda.is_available() else 'cpu';records=[]
 for ds,(path,lf,rf) in SETS.items():
  lrows,rrows=read(path/'left.csv'),read(path/'right.csv');L=np.load(lf);R=np.load(rf)
  members=json.loads((path/'split_members.json').read_text())
  split={s:read(path/f'{s}.csv') for s in (('train_fit','train_es','train_platt','val_route','test_blind') if ds=='walmart_amazon' else ('train_fit','train_cal','val_select','test_blind'))}
  if ds=='walmart_amazon':
   es=read(path/'train_es.csv');pl=read(path/'train_platt.csv');vm=members['val_route'];tm=members['test_blind']
  else:
   cal=split['train_cal'];rng=np.random.default_rng(991)
   ll=sorted(members['train_cal']['left_ids']);rr=sorted(members['train_cal']['right_ids'])
   esL={x for x in ll if rng.random()<.5};esR={x for x in rr if rng.random()<.5}
   plL=set(ll)-esL;plR=set(rr)-esR
   es=[r for r in cal if r['left_id'] in esL and r['right_id'] in esR];pl=[r for r in cal if r['left_id'] in plL and r['right_id'] in plR]
   vm=members['val_select'];tm=members['test_blind']
  lid=[r['id'] for r in lrows];rid=[r['id'] for r in rrows];lm={x:i for i,x in enumerate(lid)};rm={x:i for i,x in enumerate(rid)}
  def idx(mem):return [lm[x] for x in sorted(mem['left_ids'])],[rm[x] for x in sorted(mem['right_ids'])]
  fitL,fitR=idx(members['train_fit']);esLidx,esRidx=idx({'left_ids':{r['left_id'] for r in es},'right_ids':{r['right_id'] for r in es}})
  plLidx,plRidx=idx({'left_ids':{r['left_id'] for r in pl},'right_ids':{r['right_id'] for r in pl}});valL,valR=idx(vm);testL,testR=idx(tm)
  textL=[r.get('payload','') for r in lrows];textR=[r.get('payload','') for r in rrows]
  posfit={(lm[r['left_id']],rm[r['right_id']]) for r in split['train_fit'] if int(r['label'])==1}
  for seed in SEEDS:
   random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
   # Pair-labeled positive examples plus frozen-embedding hard negatives.
   fitcand=candidate_pairs(L[fitL],R[fitR],8);labels_fit=[int((fitL[i],fitR[j]) in posfit) for i,j in fitcand]
   fitpairs=[(fitL[i],fitR[j],y) for (i,j),y in zip(fitcand,labels_fit)]
   if not any(y for _,_,y in fitpairs):
    fitpairs += [(lm[r['left_id']],rm[r['right_id']],1) for r in split['train_fit'] if int(r['label'])==1]
   espos={(lm[r['left_id']],rm[r['right_id']]) for r in es if int(r['label'])==1}
   escand=candidate_pairs(L[esLidx],R[esRidx],8)
   espairs=[(esLidx[i],esRidx[j],int((esLidx[i],esRidx[j]) in espos)) for i,j in escand]
   tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
   model=AutoModelForSequenceClassification.from_pretrained(str(MODEL),local_files_only=True).to(device)
   if hasattr(model,'set_use_kernels'): model.set_use_kernels(False)
   optimizer=torch.optim.AdamW(model.parameters(),lr=2e-5)
   best=None;bestloss=float('inf');stale=0
   # Three epochs maximum, early stopping exclusively on train_es.
   for epoch in range(3):
    random.shuffle(fitpairs);model.train()
    for start in range(0,len(fitpairs),16):
     batch=fitpairs[start:start+16];aa=[textL[i] for i,j,y in batch];bb=[textR[j] for i,j,y in batch]
     inp=tok(aa,bb,padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
     y=torch.tensor([z for i,j,z in batch],dtype=torch.long,device=device)
     logits=model(**inp).logits.squeeze(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y.float());optimizer.zero_grad();loss.backward();optimizer.step()
    model.eval();vals=[]
    with torch.no_grad():
     for start in range(0,len(espairs),32):
      b=espairs[start:start+32];inp=tok([textL[i] for i,j,y in b],[textR[j] for i,j,y in b],padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
      yy=torch.tensor([z for i,j,z in b],device=device).float();logits=model(**inp).logits.squeeze(-1);vals.append(float(torch.nn.functional.binary_cross_entropy_with_logits(logits,yy)))
    loss_es=float(np.mean(vals)) if vals else float('inf')
    if loss_es<bestloss-1e-6:bestloss=loss_es;best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
    else:stale+=1
    if stale>=1:break
   if best:model.load_state_dict(best)
   def score_pairs(li,ri,pair_list):
    out=[];model.eval()
    with torch.no_grad():
     for st in range(0,len(pair_list),32):
      b=pair_list[st:st+32];inp=tok([textL[li[i]] for i,j in b],[textR[ri[j]] for i,j in b],padding=True,truncation=True,max_length=256,return_tensors='pt').to(device)
      out.extend(model(**inp).logits.squeeze(-1).cpu().numpy().tolist())
    return np.asarray(out,float)
   plpos={(lm[r['left_id']],rm[r['right_id']]) for r in pl if int(r['label'])==1}
   plc=candidate_pairs(L[plLidx],R[plRidx],12);pltruth={(i,j) for i in range(len(plLidx)) for j in range(len(plRidx)) if (plLidx[i],plRidx[j]) in plpos};plc=list(set(plc)|pltruth)
   pls=score_pairs(plLidx,plRidx,plc);ply=np.asarray([int(p in pltruth) for p in plc]);a,b=fit_platt(pls,ply)
   val_rows=split['val_route'] if ds=='walmart_amazon' else split['val_select']
   vpos={(lm[r['left_id']],rm[r['right_id']]) for r in val_rows if int(r['label'])==1};vpairs=candidate_pairs(L[valL],R[valR],10);vtruth={(i,j) for i in range(len(valL)) for j in range(len(valR)) if (valL[i],valR[j]) in vpos}
   vs=score_pairs(valL,valR,vpairs);vprob=1/(1+np.exp(-np.clip(a*vs+b,-60,60)));vy=np.asarray([int(p in vtruth) for p in vpairs]);th=ltt(vprob,vy)
   tpos={(lm[r['left_id']],rm[r['right_id']]) for r in split['test_blind'] if int(r['label'])==1};tpairs=candidate_pairs(L[testL],R[testR],10);ttruth={(i,j) for i in range(len(testL)) for j in range(len(testR)) if (testL[i],testR[j]) in tpos}
   t0=time.perf_counter();ts=score_pairs(testL,testR,tpairs);elapsed=time.perf_counter()-t0;pr=1/(1+np.exp(-np.clip(a*ts+b,-60,60)));dec=__import__('spatial_join_v3.routing_v3',fromlist=['route_probabilities']).route_probabilities(pr,th['tau_l'],th['tau_h'])
   pred=np.asarray([d=='accept' or (d=='review' and p>=.5) for d,p in zip(dec,pr)]);y=np.asarray([int(p in ttruth) for p in tpairs]);tp=int((pred&(y==1)).sum());fp=int((pred&(y==0)).sum());fn=int((~pred&(y==1)).sum());precision=tp/max(1,tp+fp);recall=tp/max(1,tp+fn)
   recs={'dataset':ds,'seed':seed,'best_epoch':epoch+1-stale,'train_es_loss':bestloss,'test_candidate_count':len(tpairs),'candidate_recall_at_10':len(set(tpairs)&ttruth)/max(1,len(ttruth)),
         'precision':precision,'recall':recall,'f1':2*precision*recall/max(1e-12,precision+recall),'inference_ms_per_pair':elapsed*1000/max(1,len(tpairs)),
         'cuda_device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu','peak_cuda_memory_mb':torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else 0,
         'api_calls':0,'route_thresholds':{'tau_l':th['tau_l'],'tau_h':th['tau_h']}}
   records.append(recs);print('cross-encoder',ds,seed,recs['f1'],flush=True)
  del model
 by={}
 for ds in SETS:
  sub=[r for r in records if r['dataset']==ds]
  by[ds]={'per_seed':sub,'mean':{m:float(np.mean([r[m] for r in sub])) for m in ('candidate_recall_at_10','precision','recall','f1','inference_ms_per_pair','peak_cuda_memory_mb')},
          'sample_std':{m:float(np.std([r[m] for r in sub],ddof=1)) for m in ('candidate_recall_at_10','precision','recall','f1','inference_ms_per_pair','peak_cuda_memory_mb')}}
 result={'experiment':'fine_tuned_cross_encoder_v3_offline','model':str(MODEL),'device':device,'seed_list':SEEDS,'datasets':by,'mean':{d:by[d]['mean'] for d in by},'sample_std':{d:by[d]['sample_std'] for d in by},'per_seed':records,'paired_tests':{},'protocol_note':'Cross-encoder fine-tuned on train_fit retrieval candidates, selected by train_es loss, Platt fitted on train_platt retrieval candidates, LTT thresholds selected on val_route; test_blind evaluated once per seed. Proxy reviewed-label prediction uses probability 0.5 and is not a remote API result.'}
 OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('wrote',OUT)
if __name__=='__main__':main()

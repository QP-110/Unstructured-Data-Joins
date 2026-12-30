from __future__ import annotations
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from spatial_join_v3.calibrator_v3 import train_calibrator_v3,apply_calibrator_v3
from spatial_join_v3.routing_v3 import FiveSplitProtocol,validate_five_split_protocol,select_ltt_thresholds,route_probabilities
from experiments.run_hard_er_benchmark_v3 import topk,pairs,platt_fit,prob

def read(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 root=ROOT/'results_v3'/'hard_er_dataset';left=read(root/'left.csv');right=read(root/'right.csv');lids=[r['id'] for r in left];rids=[r['id'] for r in right];lm={x:i for i,x in enumerate(lids)};rm={x:i for i,x in enumerate(rids)}
 L=np.load(root/'left_bge_small.npy');R=np.load(root/'right_bge_small.npy');members=json.loads((root/'split_members.json').read_text());splits={s:read(root/f'{s}.csv') for s in ('train_fit','train_es','train_platt','val_route','test_blind')}
 objects={s:(set(members[s]['left_ids']),set(members[s]['right_ids'])) for s in splits};ps={s:{(r['left_id'],r['right_id']) for r in splits[s]} for s in splits};validate_five_split_protocol(FiveSplitProtocol(objects,ps))
 out=[]
 for seed in [11,29,47,83,101]:
  fi=[lm[x] for x in sorted(objects['train_fit'][0])];fj=[rm[x] for x in sorted(objects['train_fit'][1])];fl={x:i for i,x in enumerate(sorted(objects['train_fit'][0]))};fr={x:i for i,x in enumerate(sorted(objects['train_fit'][1]))}
  fitpos={(fl[r['left_id']],fr[r['right_id']]) for r in splits['train_fit'] if int(r['label'])==1}
  ei=[lm[x] for x in sorted(objects['train_es'][0])];ej=[rm[x] for x in sorted(objects['train_es'][1])];el={x:i for i,x in enumerate(sorted(objects['train_es'][0]))};er={x:i for i,x in enumerate(sorted(objects['train_es'][1]))}
  espos={(el[r['left_id']],er[r['right_id']]) for r in splits['train_es'] if int(r['label'])==1}
  zl,zr=model,audit=None,None
  model,audit=train_calibrator_v3(L[fi],R[fj],fitpos,monitor_left=L[ei],monitor_right=R[ej],monitor_positive_pairs=espos,lambda_reg=.5,use_pn_debiased=True,top_m_neg=24,epochs=30,patience=5,batch_size=128,seed=seed,device='cuda' if __import__('torch').cuda.is_available() else 'cpu')
  zl,zr=apply_calibrator_v3(model,L),apply_calibrator_v3(model,R)
  def ids(split):return [lm[x] for x in sorted(objects[split][0])],[rm[x] for x in sorted(objects[split][1])]
  pli,pri=ids('train_platt');vli,vri=ids('val_route');tli,tri=ids('test_blind')
  pospl=pairs(splits['train_platt']);posv=pairs(splits['val_route']);post=pairs(splits['test_blind'])
  plc=topk(zl[pli],zr[pri],20);truthpl={(pli.index(lm[a]),pri.index(rm[b])) for a,b in pospl};plc|=truthpl;order=sorted(plc)
  pm=platt_fit([zl[pli[i]]@zr[pri[j]] for i,j in order],[int((i,j) in truthpl) for i,j in order])
  vc=topk(zl[vli],zr[vri],10);vt={(vli.index(lm[a]),vri.index(rm[b])) for a,b in posv};vc|=vt;vo=sorted(vc);vp=prob([zl[vli[i]]@zr[vri[j]] for i,j in vo],pm);vy=np.array([int(x in vt) for x in vo])
  th=select_ltt_thresholds(vp,vy,alpha_acc=.05,alpha_rej=.05,delta=.05)
  tc=topk(zl[tli],zr[tri],10);tt={(tli.index(lm[a]),tri.index(rm[b])) for a,b in post};tc|=tt;to=sorted(tc);tp=prob([zl[tli[i]]@zr[tri[j]] for i,j in to],pm);ty=np.array([int(x in tt) for x in to]);dec=route_probabilities(tp,th['tau_l'],th['tau_h'])
  allpairs=[{'left_id':sorted(objects['test_blind'][0])[i], 'right_id':sorted(objects['test_blind'][1])[j], 'label_for_offline_metrics_only':int(ty[z]),'probability':float(tp[z])} for z,(i,j) in enumerate(to)]
  review=[{'left_id':p['left_id'],'right_id':p['right_id'],'label_for_offline_metrics_only':p['label_for_offline_metrics_only'],'probability':p['probability']} for p,d in zip(allpairs,dec) if d=='review']
  out.append({'dataset':'walmart_amazon','seed':seed,'tau_l':float(th['tau_l']),'tau_h':float(th['tau_h']),'candidate_count_test':len(to),'candidate_recall_cal':float(len(tc&tt)/max(1,len(tt))),'all_candidate_pairs_for_b0':allpairs,'review_candidate_pairs':review,'train_audit':audit,'is_oracle_review_bound':True})
  print(seed,'candidates',len(to),'review',len(review),'thresholds',th['tau_l'],th['tau_h'],flush=True)
 payload={'experiment':'walmart_amazon_five_split_real_api_plan','dataset':'Walmart-Amazon','seed_list':[11,29,47,83,101],'mean':{'candidate_count_test':float(np.mean([r['candidate_count_test'] for r in out])),'review_rate':float(np.mean([len(r['review_candidate_pairs'])/max(1,r['candidate_count_test']) for r in out]))},'sample_std':{'candidate_count_test':float(np.std([r['candidate_count_test'] for r in out],ddof=1)),'review_rate':float(np.std([len(r['review_candidate_pairs'])/max(1,r['candidate_count_test']) for r in out],ddof=1))},'per_seed':out,'paired_tests':{},'protocol_note':'FiveSplitProtocol validates disjoint object and pair sets. train_fit inductive calibration, train_es early stopping, train_platt probability fit, val_route LTT thresholds, test_blind one-pass candidate routing. Review labels are held only for offline evaluation.'}
 (ROOT/'results_v3'/'walmart_real_api_plan_v3.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('wrote walmart_real_api_plan_v3.json')
if __name__=='__main__':main()

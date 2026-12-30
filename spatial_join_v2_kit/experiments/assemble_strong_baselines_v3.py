from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t,ttest_rel
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results_v3'
def stats(v):
 a=np.asarray(v,float);return {'mean':float(a.mean()),'sample_std':float(a.std(ddof=1)) if len(a)>1 else 0.0}
def pt(a,b):
 x,y=np.asarray(a,float),np.asarray(b,float);d=x-y
 if len(d)<2:return {'p_value':None,'ci95':[None,None]}
 if np.allclose(d,d[0]):return {'p_value':1. if np.isclose(d[0],0) else 0.,'ci95':[float(d[0]),float(d[0])],'mean_difference':float(d[0]),'n_pairs':len(d)}
 se=d.std(ddof=1)/np.sqrt(len(d));m=student_t.ppf(.975,len(d)-1)*se
 return {'p_value':float(ttest_rel(x,y).pvalue),'ci95':[float(d.mean()-m),float(d.mean()+m)],'mean_difference':float(d.mean()),'n_pairs':len(d)}
def main():
 p=OUT/'strong_baselines_v3.json';d=json.loads(p.read_text());e=json.loads((OUT/'five_split_e2e_offline.json').read_text())
 proxy=OUT/'proxy_cascade_v3.json'
 if proxy.exists():d['proxy_cascade']=json.loads(proxy.read_text())
 if (OUT/'real_udf_e2e_v3.json').exists():d['real_deepseek_results']=json.loads((OUT/'real_udf_e2e_v3.json').read_text())
 d['mean']={'cross_encoder':{ds:x['mean'] for ds,x in d['datasets'].items()},'proxy_cascade':{ds:x['mean'] for ds,x in d['proxy_cascade']['datasets'].items()}}
 d['sample_std']={'cross_encoder':{ds:x['sample_std'] for ds,x in d['datasets'].items()}}
 d['per_seed']={ds:x['per_seed'] for ds,x in d['datasets'].items()}
 d['paired_tests']={}
 for ds,x in d['datasets'].items():
  ce=[r['f1'] for r in x['per_seed']]
  if ds in e['datasets']:
   ours=[r['test']['end_to_end_local_proxy_f1'] for r in e['datasets'][ds]['per_seed']]
   d['paired_tests'][ds]={'cross_encoder_minus_ours_local_proxy_f1':pt(ce,ours)}
  elif 'real_deepseek_results' in d and ds in d['real_deepseek_results'].get('datasets',{}):
   ours=[r['ours_v3']['f1'] for r in d['real_deepseek_results']['datasets'][ds]['per_seed']]
   d['paired_tests'][ds]={'cross_encoder_minus_ours_deepseek_e2e_f1':pt(ce,ours)}
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print('updated strong_baselines_v3.json')
if __name__=='__main__':main()

"""Automated thesis release audit with deterministic JSON reporting."""
from __future__ import annotations
import json,re,shutil,subprocess
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]; KIT=ROOT/"spatial_join_v2_kit"; ZJ=ROOT/"thesis"
TEX=ZJ/"body/graduate/content_original.tex"; REFS=ZJ/"body/graduate/post/references_original.tex"; MAIN=ZJ/"thesis.tex"

def _first_unescaped_percent(line):
 for i,ch in enumerate(line):
  if ch!="%": continue
  j=i-1
  while j>=0 and line[j]=="\\": j-=1
  if (i-1-j)%2==0:return i
 return -1
def active(s):
 lines=[]
 for line in s.splitlines():
  i=_first_unescaped_percent(line)
  lines.append(line if i<0 else line[:i])
 return "\n".join(lines)
def unescaped_percents(s):
 # A bare '%' in TeX starts a comment. It is a truncation hazard when prose or
 # commands follow on the same source line. Escaped '\\%' is always permitted.
 hazards=[]
 for lineno,line in enumerate(s.splitlines(),1):
  i=_first_unescaped_percent(line)
  if i>=0 and line[i+1:].strip():hazards.append({"line":lineno,"suffix":line[i+1:].strip()[:100]})
 return hazards
def balanced(s):
 d=0
 for i,c in enumerate(s):
  if c=='{' and (i==0 or s[i-1]!='\\'):d+=1
  elif c=='}' and (i==0 or s[i-1]!='\\'):
   d-=1
   if d<0:return False
 return d==0
def math_regions(s):
 out=[]; i=0
 while i<len(s):
  if s.startswith(r"\[",i):
   j=s.find(r"\]",i+2)
   if j>=0:out.append(s[i+2:j]);i=j+2;continue
  m=re.match(r"\\begin\{(equation\*?|align\*?)\}",s[i:])
  if m:
   end=r"\end{"+m.group(1)+"}";j=s.find(end,i+m.end())
   if j>=0:out.append(s[i+m.end():j]);i=j+len(end);continue
  if s[i]=='$' and (i==0 or s[i-1]!='\\'):
   delim="$$" if s.startswith("$$",i) else "$";j=i+len(delim)
   while j<len(s) and not (s.startswith(delim,j) and s[j-1]!='\\'):j+=1
   if j<len(s):out.append(s[i+len(delim):j]);i=j+len(delim);continue
  i+=1
 return out
def strip_text_commands(s):
 for cmd in ("text","mathrm","texttt","operatorname"):
  pos=0;needle="\\"+cmd
  while (k:=s.find(needle,pos))>=0:
   j=k+len(needle)
   while j<len(s) and s[j].isspace():j+=1
   if j>=len(s) or s[j]!='{':pos=j;continue
   dep=1;t=j+1
   while t<len(s) and dep:
    if s[t]=='{' and s[t-1]!='\\':dep+=1
    elif s[t]=='}' and s[t-1]!='\\':dep-=1
    t+=1
   if dep==0:s=s[:k]+" "+s[t:];pos=k+1
   else:pos=t
 return s
def add(g,n,ok,d):g.append({"gate":n,"passed":bool(ok),"detail":d})
def compile_tex(job):
 out=ZJ/'out_final_cases'
 out.mkdir(exist_ok=True)
 source=job+'.tex'
 job='release_'+job
 tex=['xelatex','-jobname='+job,'-halt-on-error','-interaction=nonstopmode','-output-directory=out_final_cases',source]
 chain=[]
 for i,cmd in enumerate([tex,['biber','--input-directory=out_final_cases','--output-directory=out_final_cases',job],tex,tex]):
  with (out/f'{job}-{i}.txt').open('wb') as stream:
   proc=subprocess.run(cmd,cwd=ZJ,stdout=stream,stderr=subprocess.STDOUT,timeout=300)
  chain.append((cmd[0],proc.returncode))
  if proc.returncode:break
 return chain
def evidence():
 import numpy as np
 from scipy.stats import ttest_rel
 def load(name):
  return json.loads((KIT/name).read_text(encoding="utf8"))
 def v(name):
  return load("results_v3/"+name+".json")
 c,p,n,r,a=[load("results_v4/"+f+"_summary.json") for f in ("cub200","pet_five_split_ablation","pn_noise_ablation","routing_baselines","aci_drift")]
 assert not r['cache_miss_count'] and c['protocol']['five_split_zero_overlap']
 rows={}
 def put(key,*values):
  rows.setdefault(key,[]).append(' & '.join(map(str,values))+r'\\')
 def f(x):return f'{x:.4f}'.replace("-0.0000","0.0000")
 def pct(x):return f'{100*x:.2f}'+r'\%'
 def pm(x):return '$'+f(np.mean(x))+r'\pm'+f(np.std(x,ddof=1))+'$'
 names=dict(dblp_acm='DBLP--ACM',paws='PAWS',walmart_amazon='Walmart--Amazon',pet='Pet')
 d=v('five_split_e2e_offline')['datasets']
 w=v('er_hard_benchmark_v3')['datasets']['walmart_amazon']['split_manifest']
 for key,name in names.items():
  if key=='walmart_amazon': sizes=[(t['left'],t['right']) for t in w['split_members'].values()]
  else:
   assert all(x['protocol_validation']['overlap_count']==0 for x in d[key]['per_seed'])
   sizes=[(t['left_objects'],t['right_objects']) for t in d[key]['per_seed'][0]['split_sizes'].values()]
  put('split-sizes',name,*[f'{i}/{j}' for i,j in sizes])
 manifest=load('data/cub200_join/manifest.json')
 members=load('data/cub200_join/split_members.json')
 import hashlib
 assert hashlib.sha256((KIT/'data/cub200_join/split_members.json').read_bytes()).hexdigest()==manifest['sha256']['split_members.json']
 for side in ['left_ids','right_ids']:
  ids=[i for m in members.values() for i in m[side]]
  assert len(ids)==len(set(ids))
 put('split-sizes','CUB-200',*[str(len(t['left_ids']))+'/'+str(len(t['right_ids'])) for t in members.values()])
 put('split-sizes','CUB 同类对',*manifest['positive_pairs'].values())
 for label,variant in zip(['完整残差','无残差 MLP','固定负例','无早停','无 Anchor','转导式（反例）'],['anchor','mlp_no_residual','fixed_negatives','no_early_stopping','no_anchor','transductive_pool']):
  xs=[x['test_blind'] for x in p['variants'][variant]['per_seed']]
  put('pet-ablation',label,*[f(np.mean([x[m] for x in xs])) for m in ['r1','r3','r5','r10','r20','mean_drift','max_drift']])
 for key,label in zip(['raw_clip','mlp_no_residual','wo_anchor','vector_anchor'],['Raw CLIP','无残差 MLP','w/o Anchor','Vector Anchor']):
  xs=c['five_split'][key]['per_seed']
  put('cub-five',label,*[(pm if m=='r10' else lambda y:f(np.mean(y)))([x[m] for x in xs]) for m in ['r1','r3','r5','r10','r20','mean_drift']])
 u=c['unseen_species']
 tests={}
 for metric in ['visible_r10','unseen_r10','unseen_mean_drift']:
  def matrix(key):
   y=np.array([[next(t[metric] for t in x['methods'] if t['method']==key) for x in sorted(fold['records'],key=lambda z:z['seed'])] for fold in u['folds']])
   assert y.shape==(5,5) and np.isclose(y.std(ddof=1),u['aggregate'][key][metric]['sample_std'])
   return y
  l,h=matrix('wo_anchor'),matrix('vector_anchor')
  tests[metric]=[float(ttest_rel(h.mean(axis=i),l.mean(axis=i)).pvalue) for i in (0,1)]
 for key,label in zip(['raw_clip','wo_anchor','vector_anchor'],['Raw CLIP','w/o Anchor','Vector Anchor']):
  put('cub-unseen',label,*['$'+f(t['mean'])+r'\pm'+f(t['sample_std'])+'$' for t in u['aggregate'][key].values()])
 for rate,t in n['rates'].items():
  put('pn-noise',str(round(float(rate)*100))+r'\%',pct(np.mean([q['actual_mined_fn_ratio'] for q in t['per_seed']['anchor']])),*[f'''${q['delta']:.5f}$（{q['p']:.5f}）''' for q in [t['paired_tests'][i]['r10'] for i in ['pn05','pn00']]])
 for key,record in v('routing_ltt_aci')['mean'].items():
  put('static',names[key],*[pmval for pmval in [('$'+f(x['mean'])+r'\pm'+f(x['sample_std'])+'$') for x in [record[m+'_final_auto_violation_rate'] for m in ['static','aci']]]])
 for key,t in a['mean'].items():
  put('aci','静态冻结 LTT' if key=='static' else r'ACI，$\gamma_{\mathrm{aci}}='+key+'$',*[f(t[part][m]) for part in ['clean','shift'] for m in ['review_rate','violation']])
 for key,name in names.items():
  ds=r['datasets'][key]
  for alpha in ['0.05','0.1']:
   for method,tag in [('micro_fdr_fnr_ltt','LTT'),('cluster_eb_select','EB')]:
    t=ds['mean'][method][alpha]
    put('eb',name,ds['N_L'],pct(ds['empty_pos_cluster_ratio']),f(ds['eb_tail']),tag+'/'+format(float(alpha),'.2f'),pct(t['review_rate']),f(t['accept_fdr']),f(t['reject_fnr']),f(t['f1']) if key!='pet' else '--')
  if key=='pet':continue
  ys=v('real_udf_e2e_v3')['datasets'][key]['per_seed']
  put('text',name,ys[0]['all_candidates_count'],ys[0]['review_count'],ys[0]['b0_tokens'],ys[0]['ours_review_tokens'])
  for method,label in [('b0','全复核 B0'),('clean_b1_empirical_proxy','原始特征 B1'),('lotus_proxy_cascade','Pop-FPR Cascade'),('cluster_eb_select','簇级 EB'),('micro_fdr_fnr_ltt','微观 LTT')]:
   if method=='lotus_proxy_cascade':
    ce=v('strong_baselines_v3')['mean']['cross_encoder'][key]
    put('real-routing',name,'Cross-Encoder',*[f(ce[m]) for m in ('precision','recall','f1')],pct(0),f"本地({ce['inference_ms_per_pair']:.3f}~ms)",'--','--')
   if method in ys[0]:
    t={m:np.mean([x[method][m] for x in ys]) for m in ['precision','recall','f1']}
    t['review_rate']=np.mean([x['logical_clean_b1_calls']/x['all_candidates_count'] for x in ys]) if method!='b0' else 1
    t['token_savings']=np.mean([x['clean_b1_token_savings_vs_b0'] for x in ys]) if method!='b0' else 0
   else:t=ds['mean'][method]['0.05']
   put('real-routing',name,label,*[f(t[m]) for m in ('precision','recall','f1')],*[pct(t[m]) if m in t else '--' for m in ('review_rate','token_savings','accept_fdr','reject_fnr')])
 held=v('unseen_class_retention')
 for variant,name in zip(['raw_clip','wo_anchor','anchor'],['Raw CLIP','无 Anchor','Vector Anchor']):
  put('pet-held',name,*[f(held['mean'][variant][m])+r' $\pm$ '+f(held['sample_std'][variant][m]) for m in ['seen_test_r10','unseen_test_r10','unseen_mean_cosine_drift']])
 # Stage 6A: construct the three added tables from the archived summaries.
 cal,rt,sy=[load('results_v6/'+n+'_summary.json') for n in ('calibrator_baselines','routing_upgrades','synergy_benchmark')]
 for method,label in [('raw_clip','Raw CLIP'),('wo_anchor','w/o Anchor'),('mse_anchor_0.5',r'MSE Anchor（$\lambda=0.5$）'),('mse_anchor_scaled',r'MSE Anchor（$\lambda=256$）'),('l2_weight_decay','L2 Weight Decay（0.5）'),('wise_ft_0.5','WiSE-FT（0.5）'),('vector_anchor',r'Vector Anchor（$\lambda=0.5$）')]:
  cells=[]
  for ds in ('pet_five_split','cub200_five_split'):
   def series(m,field):return np.array([x[field] for x in cal[ds]['methods'][m]['per_seed']])
   anchor=series('vector_anchor','mean_drift'); other=series(method,'mean_drift')
   if method=='vector_anchor':pv='--'
   elif method=='mse_anchor_scaled':
    assert np.array_equal(anchor,other) and np.array_equal(series(method,'r10'),series('vector_anchor','r10'))
    pv='1.0000'
   else:
    pval=ttest_rel(anchor,other).pvalue
    pv=f(pval) if pval>=.0001 else '$'+f'{pval*1e5:.2f}'+r'\times10^{-5}$'
   drift=other.mean()
   if method=='raw_clip':assert abs(drift)<1e-6;drift=0
   cells.extend([f(series(method,'r10').mean()),f(drift),pv])
  put('v6-cal-baselines',label,*cells)
 for ds in ('dblp_acm','paws','walmart_amazon'):
  route=rt['datasets'][ds]['mean']
  def vals(method,alpha):
   x=route[method][alpha]
   return [f(x['f1'])]+[pct(x[key]) for key in ('review_rate','token_savings','accept_fdr','reject_fnr')]
  put('v6-routing-fair',names[ds],r'Pop-FPR Guarded（$\tau_h\ge 0.50$）',*vals('pop_fpr_guarded','0.05'))
  put('v6-routing-fair',names[ds],'经验 FDR/FNR（无 UCB）',*vals('empirical_fdr_fnr','0.05'))
  if ds=='dblp_acm':put('v6-routing-fair',names[ds],'21 点网格 LTT',*vals('micro_ltt_grid21','0.05'))
  for alpha in (['0.05','0.15'] if ds=='walmart_amazon' else ['0.05']):
   suffix=r'，$\alpha='+alpha+'$' if ds=='walmart_amazon' else ''
   put('v6-routing-fair',names[ds],'修复交叠 LTT（本文'+suffix+'）',*vals('micro_ltt_fixed_overlap',alpha))
  if ds=='dblp_acm':sweep=list(zip(*(vals('micro_ltt_fixed_overlap',a) for a in ['0.10','0.15','0.20'])))
 put('v6-routing-fair','DBLP--ACM',r'修复交叠 LTT（$\alpha=0.10 / 0.15 / 0.20$）',*[' / '.join(v) for v in sweep])
 for ds,name in [('cub200','CUB-200-2011'),('pet','Oxford--IIIT Pet')]:
  for m,label in [('raw_clip','Raw CLIP'),('vector_anchor','Vector Anchor')]:
   for a in ([None,'0.05','0.10'] if m=='vector_anchor' else [None,'0.05'] if ds=='cub200' else [None]):
    key='micro_ltt_'+a if a else 'full_review_b0'
    obs=sy[ds]['aggregate'][m]['gbdt_platt'][key]
    assert obs['accept_rate']['mean']==obs['accept_fdr']['mean']==0
    put('v6-synergy',name,label+' + '+('微观 LTT（'+a+'）' if a else '全复核 B0'),*[(pct if field in ('review_rate','review_savings_rate') else f)(obs[field]['mean']) for field in ['candidate_r10','full_test_oracle_f1','full_test_local_proxy_f1','review_rate','review_savings_rate','reject_fnr']])
 return rows,tests
def score_frozen_cases():
 """Validate the published seed-11 decisions without refitting or issuing requests."""
 import csv,gzip,hashlib,itertools
 import numpy as np
 root=KIT/'results_v3'
 offline=json.loads((root/'five_split_e2e_offline.json').read_text('utf8'))
 manifest=offline['candidate_pair_manifest']
 source=root/manifest['path']
 assert hashlib.sha256(source.read_bytes()).hexdigest()==manifest['sha256']
 def read_csv(path):
  with path.open(encoding='utf-8-sig',newline='') as stream:
   return list(csv.DictReader(stream))
 def pair(x):return x['left_id'],x['right_id']
 datasets={'dblp_acm':'dblp_acm_entity_disjoint','paws':'paws_join'}
 runs={}
 for key,folder in datasets.items():
  path=KIT/'data'/folder
  run=next(x for x in offline['datasets'][key]['per_seed'] if x['seed']==11)
  members=json.loads((path/'split_members.json').read_text('utf8'))
  rng=np.random.default_rng(311)
  parts={}
  for side in ('left_ids','right_ids'):
   ids=sorted(members['train_cal'][side])
   es={i for i in ids if rng.random()<.5}
   parts[side]=[set(members['train_fit'][side]),es,set(ids)-es,
                set(members['val_select'][side]),set(members['test_blind'][side])]
  splits=[]
  for index,name in enumerate(('train_fit','train_es','train_platt','val_route','test_blind')):
   left,right=parts['left_ids'][index],parts['right_ids'][index]
   file=('train_fit','train_cal','train_cal','val_select','test_blind')[index]
   pairs={pair(x) for x in read_csv(path/(file+'.csv')) if x['left_id'] in left and x['right_id'] in right}
   assert run['split_sizes'][name]==dict(left_objects=len(left),right_objects=len(right),pairs=len(pairs))
   splits.append((left,right,pairs))
  for a,b in itertools.combinations(splits,2):
   assert all(u.isdisjoint(v) for u,v in zip(a,b))
  texts=[{x['id']:x['payload'] for x in read_csv(path/(side+'.csv'))} for side in ('left','right')]
  runs[key]=(run,splits[-1],texts)
 cache={}
 with (root/'real_udf_calls_deepseek.jsonl').open(encoding='utf8') as stream:
  for line in stream:
   x=json.loads(line)
   if x['dataset'] in datasets and x['status']=='ok':
    cache[x['dataset'],pair(x)]=x['pred']
 results={}
 with gzip.open(source,'rt',encoding='utf8') as stream:
  for line in stream:
   row=json.loads(line)
   key=row['dataset']
   if key not in runs or row['seed']!=11:continue
   run,(left,right,_),texts=runs[key]
   th=run['route_thresholds_by_alpha']['0.05']
   lo,hi=th['tau_l'],th['tau_h']
   review={pair(x) for x in row['review_candidate_pairs']}
   for x in row['all_candidate_pairs_for_b0']:
    i,j=pair(x)
    assert i in left and j in right
    prob=x['probability']
    route='reject' if prob<=lo else 'accept' if prob>=hi else 'review'
    assert ((i,j) in review)==(route=='review')
    pred=cache[key,(i,j)] if route=='review' else route=='accept'
    truth=x['label_for_offline_metrics_only']
    kind=('T' if truth==pred else 'F')+('P' if pred else 'N')
    results[key,i,j]=dict(route=route,kind=kind,p=prob,lo=lo,hi=hi,truth=truth,pred=pred,
                          left=texts[0][i],right=texts[1][j])
 return results

def main():
 import argparse,concurrent.futures,hashlib,pymupdf
 parser=argparse.ArgumentParser()
 parser.add_argument('--verify-built',action='store_true',help='Verify previously compiled Stage 4C outputs')
 args=parser.parse_args()
 out=ZJ/'out_final_cases'
 jobs=['thesis']
 if not args.verify_built:
  with concurrent.futures.ThreadPoolExecutor(2) as pool:
   chains=dict(zip(jobs,pool.map(compile_tex,jobs)))
  (out/'chains.json').write_text(json.dumps(chains))
 chains=json.loads((out/'chains.json').read_text())
 raw=TEX.read_text('utf8')
 tex=active(raw)
 abstract=(ZJ/'page/graduate/abstract_original.tex').read_text('utf8')
 g=[]
 issues=unescaped_percents(raw)+unescaped_percents(abstract)
 add(g,'1-percent',not issues,issues)
 math=strip_text_commands('\n'.join(math_regions(tex+'\n'+abstract)))
 issues=re.findall(r'\\_|(?<!\\)\b(?:lambda|alpha|beta|tau|gamma|delta)\b',math)
 add(g,'2-math-markdown',not issues and chr(96) not in tex,issues)
 add(g,'3-scope',balanced(tex) and balanced(abstract) and all(re.match(r'\\scriptsize[^\n]*\n\\begin\{longtable\}',tex[x.start():]) for x in re.finditer(r'\\scriptsize',tex)), 'brace balance and scoped small tables')
 labels=re.findall(r'\\label\{([^}]+)\}',tex)
 refs=set(re.findall(r'\\(?:ref|eqref|autoref)\{([^}]+)\}',tex))
 objects={x for x in labels if x.startswith(('fig:','tab:','tbl:','alg:'))}
 missing=(objects-refs)|(refs-set(labels))
 add(g,'4-dynamic-labels',not missing and len(set(labels))==len(labels) and not re.search(r'(?:表|图)\s*\d+[.-]\d+',tex),dict(objects=len(objects),missing=sorted(missing)))
 rl=re.findall(r'\\label\{ref:(\d+)\}',REFS.read_text('utf8'))
 cited=re.findall(r'\\hyperref\[ref:(\d+)\]\{\[(\d+)\]\}',tex)
 first=list(dict.fromkeys(x for x,_ in cited))
 inversions=sum(int(x)>int(y) for i,x in enumerate(first) for y in first[i+1:])
 cub_ref=re.search(r'\\label\{ref:32\}[^\n]*Caltech-UCSD Birds-200-2011',REFS.read_text('utf8'))
 add(g,'5-manual-references',rl==list(map(str,range(1,109))) and first==rl and not inversions and cub_ref and tex.count('hyperref[ref:32]')==4 and set(cited)=={(x,x) for x in rl},dict(entries=len(rl),cited=len(set(cited)),inversions=inversions))
 rows,tests=evidence()
 wrong=[]
 for key,values in rows.items():
  label=key if key.startswith('v6-') else 'v4-'+key
  block=tex.split('label{tab:'+label+'}')[-1].split(r'\end{table}')[0]
  actual=block.split(r'\midrule',1)[-1].split(r'\bottomrule')[0].replace(r'\midrule','').strip().splitlines()
  actual=[line for line in actual if line.strip()]
  if [''.join(line.split()) for line in actual]!=[''.join(line.split()) for line in values]:wrong.append(key)
 ledger=KIT/'results_v3/real_udf_calls_deepseek_vlm_pet_seed11.jsonl'
 def v(name):return json.loads((KIT/'results_v3'/(name+'.json')).read_text('utf8'))
 pet=v('pet_vlm_e2e_seed11')
 base=v('pet_vlm_b0_raw_e2e_seed11')
 assert hashlib.sha256(ledger.read_bytes()).hexdigest()==pet['ledger_sha256']
 records=[json.loads(x) for x in ledger.read_text('utf8').splitlines()]
 valid={(x['left_id'],x['right_id']):x for x in records if x['status']=='ok' and x['raw']}
 tokens=sum(x['input_tokens']+x['output_tokens'] for x in valid.values())
 assert len(valid)==pet['valid_unique_predictions']
 counts=Counter(x['status'] for x in records)
 # Stage 6B reports aggregate billing and per-pair net usage in Table 6.4.
 # Verify both historical exception counts directly in the locked ledger.
 invalid=counts['invalid_empty_or_unparsed']
 if (invalid,invalid+counts['validation_probe'])!=(1054,1056):wrong.append('Pet exception counts')
 if len(records)-counts['error']!=pet['actual_api_calls']:wrong.append('Pet calls')
 audit6=json.loads((KIT/'results_v6/routing_upgrades_summary.json').read_text('utf8'))['pet_vlm_token_audit']
 b0_pairs=base['protocol']['candidates_total'];b0_tokens=base['api']['net_effective_tokens']
 if [b0_pairs,b0_tokens,len(valid),tokens]!=[audit6[x] for x in ['b0_total_unique_pairs','b0_net_effective_tokens','ours_valid_unique_pairs','ours_net_effective_tokens']]:wrong.append('Pet V6 audit')
 for val in [tokens,len(valid),b0_pairs,b0_tokens,len(valid)+base['api']['new_unique_pairs_requested'],pet['total_tokens'],pet['actual_api_calls']]:
  if f'{val:,}' not in tex:wrong.append(val)
 if f"{100*(1-tokens/base['api']['net_effective_tokens']):.2f}" not in tex:wrong.append('Pet tokens')
 for val in [tokens/len(valid),b0_tokens/b0_pairs,100*(1-len(valid)/b0_pairs)]:
  if f"{val:.2f}" not in tex:wrong.append(val)
 frozen=score_frozen_cases()
 cases=[]
 lines=tex.split('label{tab:4c-cases}')[-1].split(r'\end{table}')[0].split(r'\midrule')[-1].split(r'\bottomrule')[0].strip().splitlines()
 lines=[line for line in lines if line!=r'\addlinespace']
 def norm(value):return ''.join(ch for ch in value.replace(r'\ldots','').lower() if ch.isalnum())
 for line in lines:
  ids,kind,prob,left,right=[x.strip() for x in line.removesuffix(r'\\').split('&')]
  match=re.fullmatch(r'\\shortstack\[l\]\{(DBLP--ACM|PAWS)\\\\\(([^,]+), ([^)]+)\)\}',ids)
  if not match:
   wrong.append(ids)
   continue
  ds,i,j=match.groups()
  key='paws' if ds=='PAWS' else 'dblp_acm'
  if key=='paws':
   i='test_blind_'+i.replace('-','_')
   j='test_blind_'+j.replace('-','_')
  record=frozen[key,i,j]
  actual={'reject':'自动拒绝','review':'DeepSeek','accept':'自动接受'}[record['route']]+' '+record['kind']
  p=record['p']
  expected=f'{p:.5f}' if p>=1e-5 else ('$'+f'{p:.2e}'.split('e')[0]+r'\times10^{'+str(int(f'{p:.2e}'.split('e')[1]))+'}$')
  if (kind!=actual or prob!=expected or any(not norm(part) or norm(part) not in norm(record[side])
       for side,desc in [('left',left),('right',right)] for part in desc.split('；'))):
   wrong.append(ids)
  cases.append(dict(dataset=key,left_id=i,right_id=j,seed=11,alpha=.05,**record))
 if [(x['dataset'],x['route'],x['kind']) for x in cases]!=[
     ('dblp_acm','reject','FN'),('dblp_acm','review','FP'),('dblp_acm','reject','TN'),('paws','reject','FN')]:
  wrong.append('case coverage')
 if '992/978' not in tex or r'$s_{\mathrm{cal}} - s_{\mathrm{raw}}$' not in tex or '训练损失继续下降' in tex:wrong.append('Stage 4C prose')
 if tex.count('种子 11 固定端点，相对精确检索无损')!=2:wrong.append('HNSW scope')
 held=v('unseen_class_retention')
 for metric in ['seen_test_r10','unseen_test_r10','unseen_mean_cosine_drift']:
  value=held['paired_tests']['anchor_minus_wo_anchor_'+metric]['p_value']
  if (f'{value:.4f}' if value>.001 else f'{value*1e5:.2f}'+r'\times10^{-5}') not in tex:wrong.append(metric)
 pet_runs=v('five_split_e2e_offline')['datasets']['pet']['per_seed']
 if not all('loss_history' in x['calibrator_audit'] for x in pet_runs):wrong.append('loss')
 if f"{next(x for x in pet_runs if x['seed']==11)['test']['candidate_recall_cal']:.4f}" not in tex:wrong.append('Pet seed 11')
 if not all(x in tex for x in ('优化性质（维度无关向量级 Anchor 正则与单步漂移约束）','可选扩展机制（基于训练正例相似度的逐负例 PN 去偏）','fig_stage6_pet_es_r10.pdf')):wrong.append('Stage 6B structure')
 es=json.loads((KIT/'results_v6/calibrator_baselines_summary.json').read_text('utf8'))['pet_five_split']['methods']['vector_anchor']['per_seed']
 if len(es)!=5:wrong.append('ES seeds')
 for record in es:
  hist=record['audit']['es_r10_history'];best=record['audit']['best_epoch']
  if not (hist.index(max(hist))==best=={11:4,29:10,47:7,83:6,101:13}[record['seed']] and len(hist)==best+6 and f'{hist[0]:.4f}'=='0.6254'):wrong.append('ES history')
 add(g,'6-results',not wrong,dict(cases=len(cases),cross_encoder=3,tables=len(rows),rows=sum(map(len,rows.values())),failures=wrong,pet_ledger=counts))
 summary=tex.split('label{tab:v4-summary}')[1].split(r'\end{table}')[0]
 sections=[*abstract.split(r'\chapternonum{Abstract}'),tex.split(r'\chapter{系统实现')[1].split(r'\chapter{总结')[0],summary]
 keys='0.6979 0.7146 0.3501 0.4791 0.5845 0.3670 0.1007 72.6 34.33 82.33 51.35 0.00 0.3710 0.9640 0.3267 0.4851 0.0040 91.41 78.79 0.5331 0.6540 12.90 6.78 0.4955 21.91 83.7 0.5011 6.25 0.9695 0.4473'.split()
 inconsistencies=[(i,x) for i,section in enumerate(sections) for x in keys if not re.search(r'(?<![\d.])'+re.escape(x)+r'(?!\d)',section)]
 for metric,values in tests.items():
  for x in values:
   target=f'{x:.4f}' if x>.001 else f'{x:.2e}'.split('e')[0]+r'\times10^{'+str(int(f'{x:.2e}'.split('e')[1]))+'}'
   if target not in sections[2]:inconsistencies.append(target)
 add(g,'7-cross-chapter',not inconsistencies and '可选扩展' in abstract and 'optional extension' in abstract and 'Title' not in abstract and 'PN' not in tex.split(r'\section{研究内容')[1].split(r'\section')[0],dict(checks=4*len(keys)+6,failures=inconsistencies))
 result={}
 for job in jobs:
  prefix=out/('release_'+job)
  log=prefix.with_suffix('.log').read_text('utf8',errors='replace')
  aux=prefix.with_suffix('.aux').read_text('utf8',errors='replace')
  numbers=dict(re.findall(r'\\newlabel\{([^}]+)\}\{\{([\d.]+)\}',aux))
  desired={'tab:v4-split-sizes': '6.2', 'tab:v4-config': '6.4', 'tab:v4-pet-ablation': '6.8', 'tab:v4-pet-held': '6.9', 'tab:v4-eb': '6.16', 'tab:v4-real-routing': '6.17', 'tab:v4-system-summary': '6.19', 'tab:4c-cases': '6.21', 'tab:v4-scale': '6.22', 'tab:v4-summary': '7.1', 'fig:pet-loss': '6.3', 'fig:v4-pet-ablation': '6.4', 'fig:v4-routing-comparison': '6.9', 'sec:4-1-v3-theory': '4.2.2', 'tab:v6-cal-baselines': '6.12', 'tab:v6-routing-fair': '6.18', 'tab:v6-synergy': '6.20', 'tab:stage5-deploy': '6.23', 'fig:stage5-ltt-pareto': '6.8', 'fig:stage5-e2e-frontier': '6.10', 'fig:stage5-ann-scaling': '6.11'}
  with pymupdf.open(prefix.with_suffix('.pdf')) as doc:
   doc_author=doc.metadata.get('author')
   pages=[pg.get_text() for pg in doc]
   text=re.sub(r'\s+','',''.join(pages)+str(doc.metadata)+str(doc.get_toc()))
   xmax=max(x[2] for pg in doc for x in pg.get_text('words'))
   body_chars=sum(len(span['text']) for pg in list(doc)[11:-8] for block in pg.get_text('dict',flags=0)['blocks'] for line in block.get('lines',[]) for span in line['spans'] if abs(span['size']-12)<.5)
  over=[float(x) for x in re.findall(r'Overfull \\[hv]box \(([0-9.]+)pt',log)]
  errors=len(re.findall(r'^!|LaTeX Error|Missing character:',log,re.M))
  undef=len(re.findall(r'(?:Citation|Reference) .*?undefined|There were undefined',log,re.I))
  bad=sum(text.count(x) for x in ('[?]','??','\ufffd'))
  title=re.sub(r'\s+','',pages[0])
  titles=re.findall(r'^\s*Title(?:Eng)?\s*=\s*(.*)',MAIN.read_text('utf8'),re.M)
  titleok=all(re.sub(r'[\s{},]','',x) in title for x in titles) and len(titles)==2
  source=MAIN.read_text('utf8')
  fields=re.findall(r'^\s*(?:StudentName|StudentID|AdvisorName|Grade|Department|Major|SubmitDate|ColaboratorName|Topic)\s*=\s*([^,\n]*)',source,re.M)
  pii=sum(bool(x.strip()) for x in fields)+int(bool(doc_author))
  compact=[re.sub(r'\s+','',pg) for pg in pages]
  near=[i+1 for i,pg in enumerate(compact) if '图6.3Pet主配置' in pg and 'R@10收敛轨迹' in pg and '0.6254' in pg and '触发早停并回滚至最优快照' in pg]
  forbidden=['作者简历','个人简历','致谢','论文作者签名','申请人姓名','指导教师','学号','独创性声明']
  indirect=[v for v in forbidden if v in text]
  privacy_ok=len(fields)==9 and not pii and not indirect and '参考文献' in compact[-1] and not re.search(r'[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}',text)
  info=dict(es_note_pages=near,pages=len(pages),errors=errors,undefined=undef,broken=bad,overfull=over,over5=sum(x>5 for x in over),xmax=round(xmax,2),body12=body_chars,pii_hits=pii,title=titleok,chain=chains[job])
  result[job]=info
  chainok=chains[job]==[[x,0] for x in ('xelatex','biber','xelatex','xelatex')]
  ok=chainok and len(near)==1 and not (errors or undef or bad or over) and titleok and body_chars>0 and xmax<=535 and all(numbers.get(x)==y for x,y in desired.items())
  add(g,job,ok,info)
 add(g,'9-reader-privacy',privacy_ok,dict(indirect_hits=indirect,scope='source fields, full text, metadata and bookmarks'))
 report=dict(frozen_cases=cases,passed=sum(x['passed'] for x in g),total=len(g),gates=g,pairing_seed_then_fold=tests)
 dst=KIT/'analysis_outputs/v4/final_cases/thesis_release_audit.json'
 dst.parent.mkdir(exist_ok=True,parents=True)
 dst.write_text(json.dumps(report,ensure_ascii=False,indent=2),'utf8')
 print(json.dumps(report,ensure_ascii=False))
 if report['passed']!=len(g):return 1
 for job in jobs:shutil.copyfile(out/('release_'+job+'.pdf'),ZJ/(job+'.pdf'))
 return 0
if __name__=='__main__':raise SystemExit(main())

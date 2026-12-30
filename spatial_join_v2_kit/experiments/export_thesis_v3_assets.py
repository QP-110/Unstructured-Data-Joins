from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results_v3';FIG=OUT/'figures_v3'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],'axes.unicode_minus':False,'figure.dpi':120,'savefig.dpi':300})
def load(name):
 p=OUT/name
 return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
def fmt(v):
 if isinstance(v,dict) and 'mean' in v and 'sample_std' in v:return f"{v['mean']:.4f} ± {v['sample_std']:.4f}"
 if isinstance(v,(int,float)):return f'{v:.4f}'
 return v
def round_tree(x):
 if isinstance(x,dict):
  out={k:round_tree(v) for k,v in x.items() if k not in {'all_candidate_pairs_for_b0','review_candidate_pairs'}}
  if isinstance(out.get('mean'),(int,float)) and isinstance(out.get('sample_std'),(int,float)):
   out['mean_pm_std']=f"{out['mean']:.4f} ± {out['sample_std']:.4f}"
  return out
 if isinstance(x,list):return [round_tree(v) for v in x]
 if isinstance(x,(float,np.floating)):return round(float(x),4)
 if isinstance(x,(int,np.integer)) and not isinstance(x,bool):return int(x)
 return x
def savefig(fig,name):
 fig.tight_layout();fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight');fig.savefig(FIG/f'{name}.png',dpi=300,bbox_inches='tight');plt.close(fig)
def star(p):return '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'n.s.'
def main():
 FIG.mkdir(parents=True,exist_ok=True)
 unseen=load('unseen_class_retention.json');routing=load('routing_ltt_aci.json');ann=load('ann_pipeline_v3.json');e2e=load('five_split_e2e_offline.json');hard=load('er_hard_benchmark_v3.json');strong=load('strong_baselines_v3.json');real=load('real_udf_e2e_v3.json')
 pet_real=load('pet_vlm_e2e_seed11.json')
 tables={'source_files':{},'tables':{},'precision_digits':4,'mean':{},'sample_std':{},'per_seed':{},'paired_tests':{}}
 for name,obj in [('unseen_class_retention.json',unseen),('routing_ltt_aci.json',routing),('ann_pipeline_v3.json',ann),('five_split_e2e_offline.json',e2e),('er_hard_benchmark_v3.json',hard),('strong_baselines_v3.json',strong),('real_udf_e2e_v3.json',real),('pet_vlm_e2e_seed11.json',pet_real)]:
  if obj is not None:
   tables['source_files'][name]='loaded';tables['tables'][name]=round_tree(obj)
   for key in ('mean','sample_std','per_seed','paired_tests'):
    if key in obj:tables[key][name]=round_tree(obj[key])
 (OUT/'thesis_tables_summary.json').write_text(json.dumps(tables,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
 # Anchor retention, three panels keep distinct metric scales readable.
 if unseen:
  names=['raw_clip','wo_anchor','anchor','pn_debiased_anchor'];labels=['Raw CLIP','w/o Anchor','Anchor','PN-Debiased + Anchor']
  fig,axs=plt.subplots(1,3,figsize=(13,4.4));metrics=[('seen_test_r10','Seen R@10'),('unseen_test_r10','Unseen R@10'),('unseen_mean_cosine_drift','Unseen cosine drift')]
  for ax,(metric,title) in zip(axs,metrics):
   vals={n:np.asarray([r[n][metric] for r in unseen['per_seed']],float) for n in names}
   means=[float(vals[n].mean()) for n in names];ci=[]
   for n in names:
    x=vals[n];margin=student_t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x));ci.append((float(x.mean()-margin),float(x.mean()+margin)))
   yerr=np.asarray([[means[i]-ci[i][0] for i in range(4)],[ci[i][1]-means[i] for i in range(4)]])
   ax.bar(range(4),means,yerr=yerr,capsize=4,color=['#8da0cb','#fc8d62','#66c2a5','#e78ac3']);ax.set_xticks(range(4),labels,rotation=22,ha='right');ax.set_title(f'{title} (95% CI)');ax.grid(axis='y',alpha=.25)
   if metric=='unseen_test_r10':
    p=unseen['paired_tests']['anchor_minus_wo_anchor_unseen_test_r10']['p_value'];y=max(ci[1][1],ci[2][1])+.025
    ax.plot([1,1,2,2],[y-.01,y,y,y-.01],color='black',linewidth=1.1);ax.text(1.5,y+.008,star(p),ha='center',va='bottom',fontsize=11)
  savefig(fig,'fig_v3_anchor_unseen')
 # LTT risk-review tradeoff.
 if routing:
  fig,ax=plt.subplots(figsize=(8,5.2));colors={'dblp_acm':'#1b9e77','paws':'#d95f02','pet':'#7570b3'}
  for ds,obj in routing['datasets'].items():
   x=[];y=[]
   for a in ('0.05','0.1','0.15','0.2'):
    q=obj['static_ltt_sweep'][a];x.append(q['review_rate']['mean']);y.append(max(q['accept_fdr']['mean'],q['reject_fnr']['mean']))
   ax.plot(x,y,'o-',label=ds,color=colors.get(ds));
  ax.set_xlabel('ReviewRate');ax.set_ylabel('max(test FDR, test FNR)');ax.set_title('LTT risk–review sweep');ax.grid(alpha=.25);ax.legend()
  savefig(fig,'fig_v3_ltt_pareto')
 # ANN latency / recall with five-repeat error bars.
 if ann:
  sizes=ann['scale']['sizes'];keys=[None,32,64,128,256];labels=['Exact CUDA','HNSW 32','HNSW 64','HNSW 128','HNSW 256'];fig,axs=plt.subplots(1,2,figsize=(11,4.5))
  for key,label in zip(keys,labels):
   lat=[];latstd=[];rec=[];recstd=[]
   for n in sizes:
    group_key=f'n{n}_exact_matrix' if key is None else f'n{n}_ef{key}'
    q=ann['scale']['aggregate_details'][group_key];lat.append(q['query_latency_ms_per_query']['mean']);latstd.append(q['query_latency_ms_per_query']['sample_std']);rec.append(q['ann_recall_at_10']['mean']);recstd.append(q['ann_recall_at_10']['sample_std'])
   axs[0].errorbar(sizes,lat,yerr=latstd,marker='o',capsize=3,label=label);axs[1].errorbar(sizes,rec,yerr=recstd,marker='o',capsize=3,label=label)
  axs[0].set_xscale('log');axs[0].set_yscale('log');axs[0].set_xlabel('database size');axs[0].set_ylabel('ms/query');axs[0].set_title('Query latency')
  axs[1].set_xscale('log');axs[1].set_xlabel('database size');axs[1].set_ylabel('Recall@10');axs[1].set_ylim(0,1.04);axs[1].set_title('ANN recall')
  for a in axs:a.grid(alpha=.25);a.legend(fontsize=8)
  savefig(fig,'fig_v3_ann_scaling')
 # E2E frontier separates datasets and encodes methods consistently.
 fig,axs=plt.subplots(1,4,figsize=(14,4.8),sharey=True);method_style={
  'B0 (DeepSeek)':('o','#1f77b4'),'Clean B1 proxy':('x','#ff7f0e'),'Ours v3 (DeepSeek)':('o','#2ca02c'),
  'Cross-Encoder local':('s','#17becf'),'Proxy-Cascade offline':('^','#8c564b'),'Pet VLM full Review':('D','#e377c2')}
 proxy=load('proxy_cascade_v3.json') or {}
 for ax,ds in zip(axs,['dblp_acm','paws','walmart_amazon','pet']):
  ax.set_title({'dblp_acm':'DBLP–ACM','paws':'PAWS','walmart_amazon':'Walmart–Amazon','pet':'Oxford–IIIT Pet'}[ds])
  if real and ds in real.get('datasets',{}):
   items=real['datasets'][ds]
   for field,label,token_field in [('b0','B0 (DeepSeek)','b0_tokens'),('clean_b1_empirical_proxy','Clean B1 proxy','clean_b1_tokens'),('ours_v3','Ours v3 (DeepSeek)','ours_review_tokens')]:
    rows=items.get('per_seed',[])
    if rows and field in rows[0]:
     xx=float(np.mean([r.get(token_field,0) for r in rows]));yy=float(np.mean([r[field]['f1'] for r in rows]));marker,color=method_style[label]
     ax.scatter(xx,yy,marker=marker,color=color,s=45,label=label)
  if ds in (strong or {}).get('datasets',{}):
   yy=strong['datasets'][ds]['mean']['f1'];marker,color=method_style['Cross-Encoder local'];ax.scatter(0,yy,marker=marker,color=color,s=45,label='Cross-Encoder local')
  if ds in proxy.get('datasets',{}):
   yy=proxy['datasets'][ds]['mean']['f1']['mean'];marker,color=method_style['Proxy-Cascade offline'];ax.scatter(0,yy,marker=marker,color=color,s=45,label='Proxy-Cascade offline')
  if ds=='pet' and pet_real and pet_real.get('complete'):
   marker,color=method_style['Pet VLM full Review'];ax.scatter(pet_real['total_tokens'],pet_real['end_to_end']['f1'],marker=marker,color=color,s=55,label='Pet VLM full Review')
  ax.set_xscale('symlog',linthresh=1000);ax.set_xlabel('tokens / seed');ax.set_xlim(left=0);ax.set_ylim(0,1.03);ax.grid(alpha=.25)
 axs[0].set_ylabel('end-to-end F1')
 handles=[]
 for label,(marker,color) in method_style.items():
  handles.append(plt.Line2D([],[],marker=marker,color=color,linestyle='None',label=label))
 fig.legend(handles=handles,loc='upper center',ncol=3,fontsize=8,bbox_to_anchor=(.5,1.04));fig.suptitle('End-to-end quality vs API token cost',y=1.12)
 savefig(fig,'fig_v3_e2e_frontier')
 print('wrote',OUT/'thesis_tables_summary.json','and 4 PDF/PNG figure pairs')
if __name__=='__main__':main()

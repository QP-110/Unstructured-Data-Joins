"""Render Chinese thesis figures from repository JSON artifacts only."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT.parent / "thesis" / "figure" / "thesis"

def configure_chinese() -> str:
    names = {fm.FontProperties(fname=p).get_name(): p for p in fm.findSystemFonts()}
    for wanted in ("SimHei", "Noto Sans CJK SC", "Noto Sans SC", "WenQuanYi Micro Hei", "Microsoft YaHei", "STSong"):
        if wanted in names:
            matplotlib.rcParams["font.family"] = [wanted]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return wanted
    matplotlib.rcParams["axes.unicode_minus"] = False
    return "sans-serif"

def load(name: str, filename: str = "summary.json") -> dict:
    return json.loads((ROOT / "results_v2" / name / filename).read_text(encoding="utf-8"))

def save(fig, path: Path, pad_inches=0.12):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    plt.close(fig)

def render_pipeline(path: Path):
    fig, ax = plt.subplots(figsize=(14, 5.6), dpi=240)
    ax.set_xlim(0, 15); ax.set_ylim(0, 7); ax.axis("off")
    ax.set_title("可审计的空间校准数据连接流程", fontsize=18, pad=12)
    labels = ["输入对象", "冻结 BGE / CLIP\n编码", "残差空间\n校准", "Top-k / 缺口\n候选生成", "GBDT + Platt\n双阈值路由"]
    xs = [0.3, 3.2, 6.1, 9.0, 11.9]; y = 4.1; w, h = 2.35, 1.2
    for x, label in zip(xs, labels):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.06", fc="#eaf2f8", ec="#1f4e79", lw=1.8))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=11)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + w, y + h / 2), (x + 2.9, y + h / 2), arrowstyle="-|>", mutation_scale=14, lw=1.5, color="#555555"))
    for x, label in ((9.0, "自动接受 / 自动拒绝"), (11.9, "Pair-UDF 复核\n与审计日志")):
        ax.add_patch(FancyBboxPatch((x, 1.45), w, h, boxstyle="round,pad=0.03,rounding_size=0.06", fc="#fef5e7", ec="#9a6500", lw=1.8))
        ax.text(x + w / 2, 2.05, label, ha="center", va="center", fontsize=11)
    ax.add_patch(FancyArrowPatch((13.075, y), (13.075, 2.65), arrowstyle="-|>", mutation_scale=14, lw=1.5, color="#555555"))
    ax.add_patch(FancyArrowPatch((11.075, y), (10.175, 2.65), connectionstyle="arc3,rad=0.15", arrowstyle="-|>", mutation_scale=14, lw=1.5, color="#555555"))
    ax.text(10.7, 3.15, "按风险分流", ha="center", va="center", fontsize=10, color="#555555")
    save(fig, path)

def render_ablation(data: dict, path: Path):
    ag = data["aggregates"]; names = list(ag); x = np.arange(len(names)); width = 0.15
    name_zh = {"baseline":"完整配置", "mlp_no_residual":"无残差路径 MLP", "fixed_negatives":"固定负例", "no_early_stopping":"无早停", "transductive_pool":"Transductive 负例池", "fn_debiased_infonce":"假负例抑制 InfoNCE", "no_anchor":"无 Anchor 正则"}
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=240)
    for i, k in enumerate(["1", "3", "5", "10", "20"]):
        ax.bar(x + (i - 2) * width, [ag[n]["recall"]["mean"][k] for n in names], width, label=f"R@{k}")
    ax.set_xticks(x, [name_zh.get(n,n) for n in names]); ax.set_ylim(0, 1.0)
    ax.set_ylabel("验证集候选召回率"); ax.set_title("Pet 五种子单因素消融对比"); ax.grid(axis="y", ls="--", alpha=.3); ax.legend(ncol=3)
    save(fig, path)

def render_sensitivity(data: dict, path: Path):
    keys = list(data["aggregates"]); lambdas = [float(k) for k in keys]
    r10 = [data["aggregates"][k]["recall"]["R@10"]["mean"] for k in keys]; drift = [data["aggregates"][k]["drift"]["mean_cosine_displacement"]["mean"] for k in keys]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=240); ax2 = ax.twinx()
    ax.plot(lambdas, r10, marker="o", lw=2, label="R@10", color="#1f77b4"); ax2.plot(lambdas, drift, marker="s", lw=2, label="平均余弦漂移", color="#d62728")
    ax.set_xlabel(r"Anchor 正则 $\lambda_{reg}$"); ax.set_ylabel("R@10"); ax2.set_ylabel("平均余弦漂移"); ax.set_title("Anchor 正则敏感性"); ax.grid(ls="--", alpha=.3)
    lines = ax.lines + ax2.lines; ax.legend(lines, [l.get_label() for l in lines], loc="best"); save(fig, path)

def render_ucb(data: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), dpi=240, sharey=True)
    for ax, (dataset, ds) in zip(axes, data["datasets"].items()):
        alpha = list(ds["grid"])
        if "violations" in ds["grid"][alpha[0]]["empirical"]:
            denominator = len(data.get("protocol", {}).get("seeds", [1]))
            emp = [ds["grid"][a]["empirical"]["violations"] / denominator for a in alpha]
            ucb = [ds["grid"][a]["ucb"]["0.05"]["violations"] / denominator for a in alpha]
        else:
            emp = [float(ds["grid"][a]["empirical"].get("risk_violation", False)) for a in alpha]
            ucb = [float(ds["grid"][a].get("ucb_delta_0.05", {}).get("risk_violation", False)) for a in alpha]
        ax.plot([float(a) for a in alpha], emp, "o-", label="经验阈值")
        ax.plot([float(a) for a in alpha], ucb, "s--", label="UCB，δ=0.05")
        dataset_label = {"pet": "Pet", "dblp_acm": "DBLP–ACM", "dblp_acm_entity_disjoint": "DBLP–ACM（实体隔离）", "paws": "PAWS"}.get(dataset, dataset)
        ax.set_title(dataset_label); ax.set_xlabel("风险上限 α"); ax.set_xticks([float(a) for a in alpha]); ax.set_ylim(-.05, 1.05); ax.grid(ls="--", alpha=.3)
    axes[0].set_ylabel("五种子风险违约率"); axes[-1].legend(fontsize=8); fig.suptitle("UCB 与经验双阈值的实际风险违约对比"); save(fig, path)

def render_recall(data: dict, path: Path, title: str):
    recall = data.get("topk_candidate_recall", {})
    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=240)
    for key, label in (("raw", "原始向量"), ("calibrated", "校准向量")):
        vals = recall.get(key, {})
        if vals:
            ks = sorted((int(k) for k in vals), key=int)
            ax.plot(ks, [vals[str(k)] for k in ks], marker="o", label=label)
    ax.set_xlabel("候选预算 Top-k"); ax.set_ylabel("候选召回率"); ax.set_ylim(0, 1.05)
    ax.set_title(title, pad=18); ax.grid(ls="--", alpha=.3); ax.legend(); fig.subplots_adjust(top=.86); save(fig, path)

def render_reliability(data: dict, path: Path, title: str, pet_test: bool = False):
    diag = data.get("calibration_diagnostics", {})
    if pet_test:
        before = diag.get("bins_uncalibrated_raw_gbdt", [])
        after = diag.get("bins_calibrated_platt", [])
    else:
        before = diag.get("bins_before", [])
        after = diag.get("bins_after", [])
    fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=240)
    ax.plot([0,1],[0,1],"k--",lw=1,label="理想校准")
    for bins, label, marker in ((before,"校准前","o"),(after,"校准后","s")):
        if bins:
            ax.plot([b.get("avg_conf",0) for b in bins],[b.get("avg_acc",0) for b in bins],marker=marker,lw=1.5,label=label)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel="平均预测置信度",ylabel="实际匹配比例",title=title)
    ax.grid(ls="--",alpha=.3); ax.legend(); save(fig,path)

def render_pet_risk(data: dict, path: Path):
    results=data.get("results",[]); fig,ax=plt.subplots(figsize=(7,4.7),dpi=240)
    for key,label in (("calibrated_platt","校准概率 + Platt"),("uncalibrated_raw_gbdt","原始特征 + GBDT")):
        rows=[r for r in results if key in r]
        if rows: ax.plot([r["alpha"] for r in rows],[r[key]["review_rate"] for r in rows],marker="o",label=label)
    ax.set(xlabel="允许风险上限 α",ylabel="复核比例",title="Pet 风险—复核覆盖曲线"); ax.grid(ls="--",alpha=.3); ax.legend(); save(fig,path)

def render_error_counts(datasets, path: Path):
    names=[]; tp=[]; fp=[]; fn=[]; auto_reject=[]
    for dataset,data in datasets:
        for variant,metric in data.get("variants",{}).items():
            names.append(f"{dataset}\n{variant.replace('_',' ')}")
            tp.append(metric.get("tp",0)); fp.append(metric.get("fp",0)); fn.append(metric.get("fn",0))
            auto_reject.append(metric.get("auto_reject_count",0))
    fig,ax=plt.subplots(figsize=(14,5.6),dpi=240); x=np.arange(len(names)); w=.19
    for i,(values,label,color) in enumerate(((tp,"真阳性 TP","#4c78a8"),(fp,"误连 FP","#e45756"),(fn,"漏失 FN","#f2cf5b"),(auto_reject,"自动拒绝数","#72b7b2"))):
        ax.bar(x+(i-1.5)*w,values,w,label=label,color=color)
    ax.set_xticks(x,names,rotation=70,ha="right",fontsize=7); ax.set_ylabel("对象对数量"); ax.set_title("各数据集 TP、FP、FN 与自动拒绝数量"); ax.legend(ncol=4); ax.grid(axis="y",ls="--",alpha=.25); fig.tight_layout(); save(fig,path)

def render_latency(path_jsonl: Path, path: Path):
    vals=[]
    for line in path_jsonl.read_text(encoding="utf-8").splitlines():
        try:
            row=json.loads(line); v=row.get("latency_ms")
            if v is not None: vals.append(float(v))
        except (ValueError,TypeError): pass
    fig,ax=plt.subplots(figsize=(6.4,4.5),dpi=240)
    if vals:
        x=np.sort(vals); y=np.arange(1,len(x)+1)/len(x); ax.plot(x,y)
    ax.set(xlabel="单次请求延迟（毫秒）",ylabel="累计比例",title="DeepSeek 复核请求延迟分布"); ax.grid(ls="--",alpha=.3); save(fig,path)

def render_seed_curves(data: dict, path: Path):
    rows=data.get("per_seed",[]); fig,ax=plt.subplots(figsize=(7.2,4.6),dpi=240)
    name_zh = {"baseline":"完整配置", "mlp_no_residual":"无残差路径 MLP", "fixed_negatives":"固定负例", "no_early_stopping":"无早停", "transductive_pool":"Transductive 负例池", "fn_debiased_infonce":"假负例抑制 InfoNCE", "no_anchor":"无 Anchor 正则"}
    for name in data.get("configs",{}):
        curves=[]
        for row in rows:
            rec=row.get(name,{}).get("recall",{})
            if rec: curves.append([rec.get(str(k),np.nan) for k in (1,3,5,10,20)])
        if curves:
            vals=np.asarray(curves,dtype=float); ax.plot([1,3,5,10,20],np.nanmean(vals,axis=0),marker="o",label=name_zh.get(name,name))
    ax.set(xlabel="候选预算 Top-k",ylabel="候选召回率",ylim=(0,1),title="Pet 校准器消融的五种子候选召回"); ax.grid(ls="--",alpha=.3); ax.legend(fontsize=7,ncol=2); save(fig,path)

def render_v4_pet_ablation(data: dict, path: Path):
    variants=data["variants"]
    names=["anchor","mlp_no_residual","fixed_negatives","no_early_stopping","transductive_pool","no_anchor"]
    labels={"anchor":"完整\nVector Anchor","mlp_no_residual":"无残差 MLP","fixed_negatives":"静态固定负例",
            "no_early_stopping":"无早停监控","transductive_pool":"转导式负例池","no_anchor":"无 Anchor 正则"}
    fig,ax=plt.subplots(figsize=(12.4,6.0),dpi=240)
    x=np.arange(len(names)); width=.14
    for ki,k in enumerate((1,3,5,10,20)):
        vals=[variants[n]["stats"]["test_blind"][f"r{k}"]["mean"] for n in names]
        ax.bar(x+(ki-2)*width,vals,width,label=f"R@{k}")
    ax.set_xticks(x,[labels[n] for n in names],rotation=0,ha="center")
    ax.set_ylim(0,1.02); ax.set_ylabel("测试集候选召回率")
    ax.grid(axis="y",ls="--",alpha=.28)
    ax.legend(ncol=5,loc="upper center",bbox_to_anchor=(.5,.99),frameon=True,fontsize=8)
    fig.suptitle("Pet 五分片零重叠单因素消融",y=.98)
    fig.subplots_adjust(top=.87,bottom=.20,left=.08,right=.99); save(fig,path,pad_inches=0.20)

def render_v4_pet_seed(data: dict, path: Path):
    variants=data["variants"]; names=["anchor","mlp_no_residual","fixed_negatives","no_early_stopping","no_anchor"]
    labels={"anchor":"完整 Vector Anchor","mlp_no_residual":"无残差 MLP","fixed_negatives":"静态固定负例",
            "no_early_stopping":"无早停监控","no_anchor":"无 Anchor 正则"}
    fig,ax=plt.subplots(figsize=(8.4,5.2),dpi=240)
    for name in names:
        vals=[next(r["test_blind"]["r10"] for r in variants[name]["per_seed"] if r["seed"]==seed) for seed in data["seeds"]]
        ax.plot(data["seeds"],vals,marker="o",lw=1.7,label=labels[name])
    ax.set(xlabel="随机种子",ylabel="测试集 R@10",ylim=(0,1),title="Pet 五分片消融的种子间稳定性")
    ax.grid(ls="--",alpha=.3); ax.legend(fontsize=8,ncol=2); save(fig,path)

def render_v4_bins(path: Path):
    specs=[("DBLP–ACM","dblp_acm_test_deepseek","bins_after","summary_v2.json"),
           ("PAWS","paws_test_deepseek","bins_after","summary_v2.json"),
           ("Pet","pet_test_blind_frozen","bins_calibrated_platt","summary_pet_test_blind.json")]
    fig,axs=plt.subplots(1,3,figsize=(11.6,4.2),dpi=240)
    for ax,(title,ds,key,fn) in zip(axs,specs):
        d=json.loads((ROOT/"results_v2"/ds/fn).read_text(encoding="utf-8"))
        bins=d["calibration_diagnostics"][key]; x=np.arange(len(bins))
        ax.bar(x,[b["count"] for b in bins],color="#5b9bd5")
        ax.set_title(title); ax.set_xlabel("置信度分箱"); ax.set_ylabel("样本数")
        ax.set_xticks(x,[f"{b['bin_lo']:.1f}" for b in bins],rotation=35)
        ax.grid(axis="y",ls="--",alpha=.25)
    fig.suptitle("校准置信度分箱样本数量",y=.99); fig.subplots_adjust(top=.82,bottom=.22,wspace=.28); save(fig,path)

def paired_seed_p(data, metric, left="vector_anchor", right="wo_anchor"):
    from scipy.stats import ttest_rel
    x=[]; y=[]
    for seed in data["protocol"]["seed_list"]:
        x.append(np.mean([m[metric] for f in data["unseen_species"]["folds"] for r in f["records"] if r["seed"]==seed for m in r["methods"] if m["method"]==left]))
        y.append(np.mean([m[metric] for f in data["unseen_species"]["folds"] for r in f["records"] if r["seed"]==seed for m in r["methods"] if m["method"]==right]))
    return float(ttest_rel(x,y).pvalue)

def render_v4_cub(data: dict, pdf: Path, png: Path):
    fig,axes=plt.subplots(1,3,figsize=(15.2,5.2),dpi=240)
    fs=data["five_split"]
    labels={"raw_clip":"Raw CLIP","mlp_no_residual":"无残差 MLP","wo_anchor":"w/o Anchor","vector_anchor":"Vector Anchor"}
    for name,label in labels.items():
        stats=fs[name]["stats"]
        axes[0].plot((1,3,5,10,20),[stats[f"r{k}"]["mean"] for k in (1,3,5,10,20)],marker="o",lw=1.8,label=label)
    axes[0].set(xlabel="候选预算 k",ylabel="候选召回率",title="(a) 五分片召回消融",ylim=(0,1))
    axes[0].grid(ls="--",alpha=.28); axes[0].legend(fontsize=7)
    us=data["unseen_species"]["aggregate"]
    methods=("raw_clip","wo_anchor","vector_anchor"); x=np.arange(3); w=.34
    axes[1].bar(x-w/2,[us[m]["visible_r10"]["mean"] for m in methods],w,label="可见品种",color="#4c78a8")
    axes[1].bar(x+w/2,[us[m]["unseen_r10"]["mean"] for m in methods],w,label="未见品种",color="#f58518")
    axes[1].set_xticks(x,["Raw CLIP","w/o Anchor","Vector Anchor"],rotation=12,ha="right")
    axes[1].set(ylabel="R@10",title="(b) 五折留类泛化",ylim=(0,.75)); axes[1].grid(axis="y",ls="--",alpha=.28); axes[1].legend(fontsize=8)
    drift=[us[m]["unseen_mean_drift"]["mean"] for m in methods]
    axes[2].bar(x,drift,color=["#9ecae9","#e45756","#54a24b"])
    p_drift=paired_seed_p(data,"unseen_mean_drift")
    p_seen=paired_seed_p(data,"visible_r10")
    reduction=100*(1-drift[2]/drift[1])
    axes[2].set_xticks(x,["Raw CLIP","w/o Anchor","Vector Anchor"],rotation=12,ha="right")
    axes[2].set(ylabel="平均余弦漂移",title="(c) 未见品种漂移",ylim=(0,max(drift)*1.35))
    axes[2].text(.5,.97,f"漂移降低 {reduction:.1f}%\n配对检验 p={p_drift:.3g}\n可见 R@10 p={p_seen:.3g}",transform=axes[2].transAxes,ha="center",va="top",fontsize=9)
    axes[2].grid(axis="y",ls="--",alpha=.28)
    fig.suptitle("CUB-200 跨数据集校准与未见品种泛化",fontsize=15,y=1.02)
    fig.tight_layout(rect=(0,0,1,.96),w_pad=2.0)
    for dest in (pdf,png): save(fig,dest)

def render_v4_routing(routing: dict, aci: dict, pdf: Path, png: Path):
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(1,2,figsize=(13.6,5.4),dpi=240)
    datasets=("dblp_acm","paws","walmart_amazon"); dslabels=("DBLP–ACM","PAWS","Walmart–Amazon")
    methods=("lotus_proxy_cascade","cluster_eb_select","micro_fdr_fnr_ltt")
    mlabels=("总体分母级联","簇级 EB","微观 FDR/FNR-LTT")
    colors=("#e45756","#72b7b2","#4c78a8")
    ax=axes[0]; x=np.arange(3); w=.23
    for j,(method,label,color) in enumerate(zip(methods,mlabels,colors)):
        f1=[routing["datasets"][d]["mean"][method]["0.05"]["f1"] for d in datasets]
        fdr=[routing["datasets"][d]["mean"][method]["0.05"]["accept_fdr"] for d in datasets]
        ax.bar(x+(j-1)*w,f1,w,color=color,label=f"{label} F1")
        ax.scatter(x+(j-1)*w,fdr,marker="x",s=40,color="#222222",zorder=5)
        if method=="lotus_proxy_cascade":
            for xx,yy,bar in zip(x+(j-1)*w,fdr,f1):
                ax.annotate(f"FDR {yy:.1%}",(xx,yy),xytext=(xx,max(yy,bar)+.05),
                    textcoords="data",ha="center",va="bottom",fontsize=8,color="black",
                    fontweight="bold",zorder=7,bbox=dict(facecolor="white",alpha=.85,edgecolor="none",pad=1.5))
    ax.set_xticks(x,dslabels); ax.set_ylim(-.04,1.12); ax.set_yticks(np.arange(0,1.01,.2)); ax.set_ylabel("端到端 F1（柱）与条件 Accept FDR（×）")
    ax.set_title("(a) 真实缓存端到端质量与接受风险"); ax.grid(axis="y",ls="--",alpha=.25)
    handles,labels0=ax.get_legend_handles_labels()
    handles.append(Line2D([],[],marker="x",ls="none",color="#222222",label="条件 Accept FDR"))
    ax.legend(handles=handles,fontsize=7,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.25))
    ax=axes[1]; phases=("clean","shift"); pnames=("漂移前","漂移后")
    mkeys=(("static","静态冻结 LTT"),("0.05","在线 ACI，γ=0.05")); xx=np.arange(2); ww=.18
    for i,(key,label) in enumerate(mkeys):
        review=[aci["mean"][key][p]["review_rate"] for p in phases]
        viol=[aci["mean"][key][p]["violation"] for p in phases]
        ax.bar(xx+(i-.5)*ww,review,ww,label=f"{label} 复核率",alpha=.78,color=("#4c78a8" if i==0 else "#f58518"))
        ax.plot(xx+(i-.5)*ww,viol,marker="D",ls="--",lw=1.8,color=("#1f3b5b" if i==0 else "#9c5700"),label=f"{label} 自动区错误率")
    ax.set_xticks(xx,pnames); ax.set_ylim(0,1.08); ax.set_ylabel("比例"); ax.set_title("(b) Pet 强漂移流路由表现")
    ax.grid(axis="y",ls="--",alpha=.25); ax.legend(fontsize=7,ncol=2,loc="lower center",bbox_to_anchor=(.5,-.25))
    fig.suptitle("风险约束路由基线与在线漂移适应",fontsize=15,y=1.02)
    fig.tight_layout(rect=(0,.08,1,.94),w_pad=2.2)
    for dest in (pdf,png): save(fig,dest)

def render_stage4a(output_dir: Path):
    configure_chinese(); output_dir.mkdir(parents=True,exist_ok=True)
    from analyze_thesis_ch5 import save_fig_latency,save_fig_pet
    pet=json.loads((ROOT/"results_v2"/"pet_test_blind_frozen"/"summary_pet_test_blind.json").read_text(encoding="utf-8"))
    ablation=json.loads((ROOT/"results_v4"/"pet_five_split_ablation_summary.json").read_text(encoding="utf-8"))
    render_recall(pet,output_dir/"fig5-v2-pet-test-recall.png","Pet 测试集候选召回")
    render_v4_pet_ablation(ablation,output_dir/"fig5-v2-pet-ablation.png")
    save_fig_pet(ROOT/"results_v2"/"pet_ablation_5seeds"/"ablation_summary.json",output_dir/"fig5-v2-pet-5seed-curves.png")
    render_v4_bins(output_dir/"fig5-v2-cal-bin-counts.png")
    save_fig_latency({},output_dir/"fig5-v2-deepseek-latency-cdf.png")
    v4=ROOT/"results_v4"; cub=json.loads((v4/"cub200_summary.json").read_text(encoding="utf-8"))
    route=json.loads((v4/"routing_baselines_summary.json").read_text(encoding="utf-8"))
    aci=json.loads((v4/"aci_drift_summary.json").read_text(encoding="utf-8"))
    vout=output_dir.parent/"v4"; vout.mkdir(parents=True,exist_ok=True)
    render_v4_cub(cub,vout/"fig_v4_cub200_eval.pdf",vout/"fig_v4_cub200_eval.png")
    render_v4_routing(route,aci,vout/"fig_v4_routing_comparison.pdf",vout/"fig_v4_routing_comparison.png")

def render_ann(data: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=240)
    ax2 = ax.twinx()
    if "rows" in data:
        synthetic = [r for r in data.get("rows", []) if str(r.get("dataset", "")).startswith("synthetic_")]
        sizes = sorted({int(r["N"]) for r in synthetic})
        if not sizes:
            raise ValueError("FAISS ANN summary contains no synthetic scaling rows")
        for ef in (32,64,128,256):
            chosen = [next(r for r in synthetic if int(r["N"]) == n and int(r["efSearch"]) == ef) for n in sizes]
            ax.plot(sizes,[r["latency_ms_p50"] for r in chosen],marker="o",lw=1.7,label=f"HNSW P50，ef={ef}")
        recall_rows = [next(r for r in synthetic if int(r["N"]) == n and int(r["efSearch"]) == 128) for n in sizes]
        ax2.plot(sizes,[r["recall_at_10"] for r in recall_rows],marker="D",ls=":",color="#222222",label="HNSW Recall@10，ef=128")
        ax.set_xticks(sizes,labels=[f"{n//1000}k" for n in sizes])
        ax.set_xscale("log")
        ax.set_xlabel("聚类流形库规模 N")
        ax.set_ylabel("单查询 P50 延迟（毫秒）")
        ax2.set_ylabel("Recall@10")
        ax2.set_ylim(0,1.05)
        ax.set_title("FAISS HNSW 延迟与召回扩展性")
        ax.grid(ls="--",alpha=.3)
        lines=ax.lines+ax2.lines; ax.legend(lines,[line.get_label() for line in lines],fontsize=8,ncol=2,loc="best")
        save(fig,path); return
    for dim, sizes in data.get("synthetic_scaling", {}).items():
        ns=sorted(int(n) for n in sizes)
        exact=[]; fallback=[]; recall=[]
        for n in ns:
            rec=sizes[str(n)]; qn=max(1,int(rec.get("query_count",64)))
            exact.append(rec["exact_query_total_seconds"]*1000/qn)
            ann=next(a for a in rec["ann"] if a["efSearch"]==64)
            fallback.append(ann["query_latency_ms"]); recall.append(ann["top10_recall_vs_exact"])
        ax.plot(ns,exact,marker="o",lw=1.8,label=f"{dim}维精确检索")
        ax.plot(ns,fallback,marker="s",lw=1.8,ls="--",label=f"{dim}维 NumPy 回退")
        ax2.plot(ns,recall,marker=".",lw=1,alpha=.55,label=f"{dim}维 Top-10 召回")
    ax.set_xscale("log"); ax.set_xlabel("右侧对象规模 N（对数刻度）")
    ax.set_ylabel("单查询延迟（毫秒）"); ax2.set_ylabel("相对精确检索 Top-10 召回率")
    ax.set_title("精确检索与近似检索回退的规模—延迟—召回")
    ax.text(.02,.02,"说明：当前环境无 hnswlib/faiss，虚线为 NumPy 精确查询回退，不代表 HNSW 性能",transform=ax.transAxes,fontsize=7,color="#555555")
    ax.grid(ls="--",alpha=.3)
    lines=ax.lines+ax2.lines; ax.legend(lines,[line.get_label() for line in lines],fontsize=7,ncol=2,loc="best")
    save(fig,path)

def _pareto_points(data: dict):
    points = []
    for key, metric in data.get("variants", {}).items():
        if "f1" not in metric:
            continue
        ledger = metric.get("udf_ledger", {})
        calls = metric.get("review_count", ledger.get("api_requests", ledger.get("unique_pairs_requested", 0)))
        points.append((float(calls), float(metric["f1"]), key))
    return points


def render_pareto(data: dict, path: Path, title: str):
    points = _pareto_points(data)
    if not points:
        return
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=240)
    labels = {"B0_raw_all_llm": "B0", "B1_raw_calibrated_route": "B1", "B2_cal_uncalibrated_route": "B2", "B3_cal_no_llm": "B3", "Ours_full": "Ours"}
    colors = {"B0_raw_all_llm": "#7f8c8d", "B1_raw_calibrated_route": "#2e86c1", "B2_cal_uncalibrated_route": "#e67e22", "B3_cal_no_llm": "#8e44ad", "Ours_full": "#c0392b"}
    for i, (x, y, key) in enumerate(points):
        label = labels.get(key, key)
        ax.scatter(x, y, s=65, color=colors.get(key, "#333333"), zorder=3, label=label)
        offsets = {"B0": (-28, 12), "B1": (-34, 22), "B2": (16, 22), "B3": (12, 12), "Ours": (16, -22)}
        offset = offsets.get(label, (12, 12 if i % 2 == 0 else -18))
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=9,
                    arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#555555"},
                    bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    xspan = max(max(xs) - min(xs), 1.0); yspan = max(max(ys) - min(ys), 0.05)
    ax.set_xlim(min(xs) - 0.12 * xspan, max(xs) + 0.12 * xspan)
    ax.set_ylim(min(ys) - 0.12 * yspan, max(ys) + 0.12 * yspan)
    ax.set_xlabel("复核调用数"); ax.set_ylabel("F1"); ax.set_title(title)
    ax.grid(ls="--", alpha=.3); ax.legend(ncol=3, fontsize=8, loc="best")
    save(fig, path)

def render_external(data: dict, path: Path):
    fig, ax = plt.subplots(figsize=(8, 5), dpi=240)
    points = []
    for dataset, record in data["datasets"].items():
        for name, metric in record["external_baselines"].items():
            if "f1" in metric:
                ds_label = "DBLP–ACM" if dataset.startswith("dblp") else "PAWS"
                model_label = {
                    "BM25_TFIDF_Lexical_GBDT_Platt_no_cache": "词面无缓存",
                    "BM25_TFIDF_Lexical_GBDT_Platt_cached_union": "词面缓存并集",
                    "TFIDF_Cosine_GBDT_Platt_no_cache": "TF-IDF无缓存",
                    "TFIDF_Cosine_GBDT_Platt_cached_union": "TF-IDF缓存并集",
                    "CrossEncoder_local": "Cross-Encoder",
                }.get(name,name)
                points.append((float(metric["review_rate"]), float(metric["f1"]), f"{ds_label} {model_label}"))
    offset_cycle = [(-24, 14), (12, 20), (16, -18), (-25, -18), (22, 3), (-32, 2)]
    for i, (x, y, label) in enumerate(points):
        ax.scatter(x, y, s=55, zorder=3, label=label)
        ax.annotate(label, (x, y), xytext=offset_cycle[i % len(offset_cycle)], textcoords="offset points", fontsize=7,
                    arrowprops={"arrowstyle": "->", "lw": 0.7, "color": "#555555"},
                    bbox={"boxstyle":"round,pad=0.12","fc":"white","ec":"none","alpha":0.8})
    if points:
        xs, ys = zip(*[(x, y) for x, y, _ in points])
        xspan = max(max(xs) - min(xs), 0.05); yspan = max(max(ys) - min(ys), 0.05)
        ax.set_xlim(min(xs) - .12*xspan, max(xs) + .12*xspan)
        ax.set_ylim(min(ys) - .12*yspan, max(ys) + .12*yspan)
    ax.set_xlabel("复核比例"); ax.set_ylabel("F1"); ax.set_title("外部基线质量—复核负担")
    ax.grid(ls="--", alpha=.3); ax.legend(fontsize=7, ncol=2, loc="best"); save(fig, path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--stage4a-only", action="store_true")
    parser.add_argument("--stage4c-only", action="store_true", help="Redraw only figures 6.4 and 6.6")
    args = parser.parse_args()
    if args.stage4c_only:
        configure_chinese()
        matplotlib.rcParams.update({"pdf.fonttype":42,"font.family":"Microsoft YaHei"})
        def summary(name):
            return json.loads((ROOT/"results_v4"/(name+"_summary.json")).read_text(encoding="utf8"))
        render_v4_pet_ablation(summary("pet_five_split_ablation"),args.output_dir/"fig5-v2-pet-ablation.png")
        folder=args.output_dir.parent/"v4"
        render_v4_routing(summary("routing_baselines"),summary("aci_drift"),
                          folder/"fig_v4_routing_comparison.pdf",folder/"fig_v4_routing_comparison.png")
        return
    if args.stage4a_only:
        render_stage4a(args.output_dir)
        return
    font = configure_chinese()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dblp = load("dblp_acm_test_deepseek", "summary_v2.json")
    paws = load("paws_test_deepseek", "summary_v2.json")
    pet_val = load("pet_val_mock_v2", "summary_v2.json")
    pet_test = load("pet_test_blind_frozen", "summary_pet_test_blind.json")
    render_pipeline(args.output_dir / "fig3-1-system-pipeline.png")
    render_recall(dblp,args.output_dir/"fig5-v2-dblp-recall.png","DBLP–ACM 候选召回")
    render_reliability(dblp,args.output_dir/"fig5-v2-dblp-cal.png","DBLP–ACM 概率可靠性")
    render_pareto(dblp,args.output_dir/"fig5-v2-dblp-pareto.png","DBLP–ACM 质量—复核调用帕累托图")
    render_recall(paws,args.output_dir/"fig5-v2-paws-recall.png","PAWS 候选召回")
    render_reliability(paws,args.output_dir/"fig5-v2-paws-cal.png","PAWS 概率可靠性")
    render_pareto(paws,args.output_dir/"fig5-v2-paws-pareto.png","PAWS 质量—复核调用帕累托图")
    render_recall(pet_val,args.output_dir/"fig5-v2-pet-val-recall.png","Pet val_select 候选召回")
    render_reliability(pet_val,args.output_dir/"fig5-v2-pet-val-cal.png","Pet val_select 概率可靠性")
    render_pareto(load("pet_val_mock","summary_v2.json"),args.output_dir/"fig5-v2-pet-val-pareto.png","Pet Mock Oracle 质量—复核调用帕累托图")
    render_pet_risk(load("pet_val_mock_v2","risk_coverage_sweep.json"),args.output_dir/"fig5-v2-pet-risk-coverage.png")
    render_recall(pet_test,args.output_dir/"fig5-v2-pet-test-recall.png","Pet test_blind 候选召回")
    render_reliability(pet_test,args.output_dir/"fig5-v2-pet-test-cal.png","Pet test_blind 概率可靠性",pet_test=True)
    render_error_counts([("DBLP–ACM",dblp),("PAWS",paws)],args.output_dir/"fig5-v2-error-decomp-bars.png")
    render_latency(ROOT/"results_v2"/"dblp_acm_test_deepseek"/"deepseek_union_predictions.jsonl",args.output_dir/"fig5-v2-deepseek-latency-cdf.png")
    render_ablation(load("phase2_calibrator_ablation"),args.output_dir/"fig6-phase2-ablation.png")
    render_sensitivity(load("phase2_calibrator_sensitivity"),args.output_dir/"fig6-phase2-lambda-sensitivity.png")
    render_ucb(load("phase2_ucb_routing"),args.output_dir/"fig6-phase2-ucb-risk.png")
    render_ann(load("real_ann_benchmark","ann_benchmark_summary.json"),args.output_dir/"fig6-phase3-ann-scaling.png")
    render_external(load("phase3_external_baselines"),args.output_dir/"fig6-phase3-external-baselines.png")
    render_ablation(load("phase2_calibrator_ablation"),args.output_dir/"fig5-v2-pet-ablation.png")
    render_seed_curves(load("phase2_calibrator_ablation"),args.output_dir/"fig5-v2-pet-5seed-curves.png")
    print(f"[OK] font={font}; figures written to {args.output_dir}")

if __name__ == "__main__":
    main()

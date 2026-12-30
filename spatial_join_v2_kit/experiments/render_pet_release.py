"""Five-split Pet figures from aggregate and training records only."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

kit=Path(__file__).resolve().parents[1]
output=kit.parent/"thesis/figure/v4"
pet=json.loads((kit/"results_v3/five_split_e2e_offline.json").read_text("utf8"))["datasets"]["pet"]
variants=json.loads((kit/"results_v4/pet_five_split_ablation_summary.json").read_text("utf8"))["variants"]
plt.rcParams.update({"font.family":"Microsoft YaHei","pdf.fonttype":42,"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
def finish(name,axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y",alpha=.24)
    plt.savefig(output/("fig_v4_pet_"+name+".pdf"),bbox_inches="tight",pad_inches=.12)
    plt.close()
_,ax=plt.subplots(figsize=(7.5,3.2))
values=[pet["mean"][k]["mean"] for k in ("candidate_recall_raw","candidate_recall_cal")]+[np.mean([x["test_blind"]["r10"] for x in variants["anchor"]["per_seed"]])]
bars=ax.bar(["冻结 CLIP","锁定配置","纯向量锚定"],values,width=.52,color=["#91a7b6","#e79442","#166596"])
ax.bar_label(bars,fmt="%.4f",padding=4)
ax.set(ylim=(0,.84),ylabel="测试集 R@10")
finish("recall",ax)
_,ax=plt.subplots(figsize=(7.5,3.2))
for key,label,color in zip(["anchor","no_anchor","fixed_negatives","no_early_stopping"],["完整残差","无锚定","固定负例","无早停"],["#166596","#e79442","#549d88","#915693"]):
    for i,x in enumerate(variants[key]["per_seed"]):
        ax.scatter(x["test_blind"]["mean_drift"],x["test_blind"]["r10"],label=label if i==0 else None,color=color,s=42,alpha=.85)
ax.set(xlabel="平均余弦漂移",ylabel="测试集 R@10")
ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
finish("drift",ax)
_,ax=plt.subplots(figsize=(7.5,3.2))
for run in pet["per_seed"]:
    history=run["calibrator_audit"]["loss_history"]
    ax.plot(range(1,len(history)+1),history,marker="o",ms=3,label=str(run["seed"]))
ax.set(xlabel="训练轮次",ylabel="训练损失")
ax.legend(title="随机种子",frameon=False,bbox_to_anchor=(1,1))
finish("loss",ax)

# Original illustrations use outlined text. Replace only affected label areas
# on copies, preserving the vector artwork and the archived source PDFs.
from io import BytesIO
import pymupdf
from matplotlib.patches import Rectangle
white="#ffffff"
blue="#f0f5fa"
green="#f0f9f8"
orange="#fdf7ee"
ink="#233149"
teal="#117e80"
labels={
 "ch1_roadmap":[(195,242,240,13,white,"归纳式挖掘与近邻检索",9)],
 "ch2_taxonomy":[(379,299,186,17,white,"零初始化残差、向量锚定与近邻索引",8.5)],
 "ch3_architecture":[(281,154,135,23,blue,"残差映射与向量锚定",10)],
 "ch3_fivesplit":[
  *[(86.5+142.5*i,102,112,27,bg,"$"+r"\mathcal{D}_{\mathrm{"+key+"}}$",13) for i,(key,bg) in enumerate(zip(["fit","es","platt","val","test"],[blue,blue,orange,orange,green]))],
  (371,201,270,21,green,"测试分片的评估流程",11),
  (457,234,134,22,white,"③ 合并预测",10),
  (457,259,134,18,white,"按策略汇总判定",9),
  (627,234,134,22,white,"④ 评价",10),
  (627,259,134,18,white,"质量与复核成本",9)],
 "ch4_network":[(557,64,260,22,blue,r"归纳式负例池（仅限 $\mathcal{D}_{\mathrm{fit}}$）",11),
  (472,148,144,23,white,"逐负例降权（可选）",10),
  (472,174,144,22,white,r"拟合集正例统计量 $(\mu_{\rm pos},\sigma_{\rm pos})$",9),
  (472,200,144,21,white,"按原始相似度调整权重",9),
  (557,294,296,22,green,r"对比损失与向量锚定联合优化，在 $\mathcal{D}_{\mathrm{es}}$ 监控 R@10",9.5)],
 "ch4_anchor_geom":[(554,12,314,21,white,"(b) 向量级锚定与可选逐负例降权",11),
  (552,152,82,14,green,r"$L_{\rm vec}=2\bar d_{\rm cos}$",10),
  (701,180,85,12,white,"（示意）",9)]}
for name,changes in labels.items():
    with pymupdf.open(output.parent/"v3"/("fig_"+name+".pdf")) as doc:
        page=doc[0]
        width,height=page.rect.width,page.rect.height
        fig=plt.figure(figsize=(width/72,height/72))
        ax=fig.add_axes([0,0,1,1],xlim=(0,width),ylim=(height,0))
        ax.axis("off")
        for x,y,w,h,bg,text,size in changes:
            ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,color=bg,lw=0))
            ax.text(x,y,text,fontsize=size,ha="center",va="center",color=teal if bg==green else ink)
        stream=BytesIO()
        fig.savefig(stream,format="pdf",transparent=True)
        plt.close(fig)
        with pymupdf.open(stream=stream.getvalue(),filetype="pdf") as overlay:
            page.show_pdf_page(page.rect,overlay,0)
        doc.save(output/("fig_"+name+".pdf"),garbage=4,deflate=True)
